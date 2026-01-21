# encoding: utf-8
import os
from sklearn.cluster import KMeans
import copy
import numpy as np
import logging
from collections import OrderedDict

import torch
from torch import nn
import torch.nn.functional as tF
from torch import optim
from torch.distributions.multivariate_normal import MultivariateNormal
from timm.models.layers import trunc_normal_

from fastreid.config import configurable
from fastreid.modeling.meta_arch.build import META_ARCH_REGISTRY
from fastreid.data.datasets import DATASET_REGISTRY
from fastreid.utils import comm
from fastreid.data.build import fast_batch_collator

from .base import BaseLearner
from ufgvc.data.transforms import build_transforms
from ufgvc.data import OffsetClasDataset


lgr=logging.getLogger(f"fastreid.{__name__}")
_root = os.getenv("UFGVC_DATASETS", "Data")

@META_ARCH_REGISTRY.register()
class HiDeTII(BaseLearner):
    @configurable
    def __init__(
            self,
            tii_layer,
            tii_n_clusters,
            tii_ca_lr,
            tii_crct_epochs,
            cfg_backup,# NOTE using cfg keyword will cause unexpected initialization
            *args,**kws
    ):
        super().__init__(*args,**kws)
        self.tii_layer=tii_layer
        self.tii_n_clusters=tii_n_clusters

        self.tii_ca_lr=tii_ca_lr
        self.tii_crct_epochs=tii_crct_epochs

        self.cfg =cfg_backup
        self.register_buffer("tii_cls_mean",torch.zeros(sum(self.episode_n_classes),self.tii_n_clusters,self.vit.embed_dim))
        self.register_buffer("tii_cls_var",torch.zeros(sum(self.episode_n_classes),self.tii_n_clusters,self.vit.embed_dim))

        # NOTE classification head is created and initialized in ViT
        # freeze parameters
        kwords=['blocks', 'patch_embed', 'cls_token', 'norm', 'pos_embed']
        for n,p in self.vit.named_parameters():
            if n.startswith(tuple(kwords)):
                p.requires_grad = False
        
        self.register_buffer("cur_epoch",torch.tensor(-1,dtype=torch.int32))
    @classmethod
    def from_config(cls, cfg):
        ret=super(HiDeTII,cls).from_config(cfg)
        ret["tii_n_clusters"]=cfg.MODEL.PROMPT.HIDE.TII.N_CLUSTERS_PER_CLS
        if isinstance(ret["vit"].fc_norm,nn.Identity):
            fc_with_norm=False
        else:
            fc_with_norm=True
        mlp=MlpMapping(dim=ret["vit"].embed_dim,hidden=[2],fc_with_norm=fc_with_norm)
        for mod in mlp.children():
            if isinstance(mod, nn.Linear):
                trunc_normal_(mod.weight, std=.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        tii_layer=nn.Sequential(mlp,copy.deepcopy(ret["vit"].fc_norm),copy.deepcopy(ret["vit"].head))
        ret["tii_layer"]=tii_layer
        ret["tii_ca_lr"]=cfg.MODEL.PROMPT.HIDE.TII.CA_LR
        ret["tii_crct_epochs"]=cfg.MODEL.PROMPT.HIDE.TII.CRCT_EPOCHS
        ret["cfg_backup"]=cfg
        return ret

    @classmethod
    def _build_peft(cls,vit_model,cfg):        
        return nn.ParameterDict({})
    def select_peft(self,images):
        return {},torch.tensor(0,device=images.device),torch.zeros(images.shape[0],device=images.device)

    def losses(self,vit_features,select_metric,gt_labels):
        cls_logits=self.predict(vit_features)
        # class mask
        if len(self.episode_n_classes)>1:
            start=0 if self.cur_episode==0 else sum(self.episode_n_classes[:self.cur_episode])
            end=sum(self.episode_n_classes[:self.cur_episode+1])
            cls_logits=cls_logits[:,start:end]
            gt_labels-=start
        losses={}
        ce_kws=self.loss_kwargs.get('ce')
        losses["loss_cls"]=tF.cross_entropy(cls_logits,gt_labels,label_smoothing=ce_kws.get('eps'))*ce_kws.get('scale')
        losses["loss_prompt"]=torch.tensor(0,dtype=cls_logits.dtype,device=cls_logits.device)
        return losses
        
    def predict(self,vit_features):
        x = vit_features[:,0]
        res= self.tii_layer(x)
        return res
    def forward(self, batched_inputs):
        if self.training:
            return super().forward(batched_inputs)
        images = self.preprocess_image(batched_inputs)
        peft_dict,_,infer_episode=self.select_peft(images)
        vit_features=self.vit.forward_features(images,peft_dict)
        all_logits=self.predict(vit_features)
        logits_learned=all_logits[:,:sum(self.episode_n_classes[:self.cur_episode+1])]
        max_idx=torch.argmax(logits_learned,dim=-1)
        task_ids=[]
        for i in range(self.cur_episode+1):
            task_ids.extend([i]*self.episode_n_classes[i])
        task_ids=torch.tensor(task_ids,dtype=torch.long,device=max_idx.device)
        infer_episode=task_ids[max_idx]
        ret=(infer_episode,logits_learned)
        return ret
    def before_epoch(self):
        self.cur_epoch=self.cur_epoch+1
    def _compute_data_statistics(self):
        vit_mode=self.vit.training
        # compute class statistics
        # build dataset, NOTE not dataloader for compatibility with distributed training
        # use test transform
        lgr.info("Computing data statistics.")
        data = DATASET_REGISTRY.get(self.cfg.DATASETS.NAMES[0])(root=_root)
        if comm.is_main_process():
            data.show_train()
        transforms = build_transforms(self.cfg, is_train=False)

        label_offset=sum(self.episode_n_classes[:self.cur_episode]) if self.cur_episode>0 else 0

        clustering_set = OffsetClasDataset(label_offset,data.train, transforms) # , cls.idx2class)

        features_per_cls={}
        with torch.no_grad():
            self.vit.eval()
            for datadict in clustering_set:
                batched_input=fast_batch_collator([datadict])
                image = self.preprocess_image(batched_input)
                img_embed=self.vit.forward_features(image)[:,0]
                img_cls=batched_input["targets"][0].item()
                if img_cls in features_per_cls:
                    features_per_cls[img_cls].append(img_embed)
                else:
                    features_per_cls[img_cls]=[img_embed]
            self.vit.train(vit_mode)
        for cls_i,cls_embeds in features_per_cls.items():
            embed_array=torch.cat(cls_embeds,dim=0).cpu().numpy()
            kmeans = KMeans(n_clusters=self.tii_n_clusters)
            kmeans.fit(embed_array)
            cluster_lables = kmeans.labels_
            cluster_means = []
            cluster_vars = []
            for i in range(self.tii_n_clusters):
               cluster_data = embed_array[cluster_lables == i]
               cluster_mean = torch.tensor(np.mean(cluster_data, axis=0), dtype=torch.float64).to(self.device)
               cluster_var = torch.tensor(np.var(cluster_data, axis=0), dtype=torch.float64).to(self.device)
               cluster_means.append(cluster_mean)
               cluster_vars.append(cluster_var)
            
            self.tii_cls_mean[cls_i] = torch.stack(cluster_means)
            self.tii_cls_var[cls_i] = torch.stack(cluster_vars)
    def _tap_learn(self):
        start_mode=self.training
        assert comm.get_world_size()==1, "Currently only supports single GPU training!"
        param_list = [p for n,p in self.named_parameters() if p.requires_grad and n.startswith("tii_layer")]
        lgr.info("Running TAP:")
        self.train()
        network_params = [{'params': param_list, 'lr': self.tii_ca_lr, 'weight_decay': self.cfg.SOLVER.WEIGHT_DECAY}]
        if "mae" in self.cfg.MODEL.VIT.NAME or "beit" in self.cfg.MODEL.VIT.NAME:
            optimizer = optim.AdamW(network_params, lr=self.tii_ca_lr / 10, weight_decay=self.cfg.SOLVER.WEIGHT_DECAY)
        else:
            optimizer = optim.SGD(network_params, lr=self.tii_ca_lr, momentum=0.9, weight_decay=5.0e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=self.tii_crct_epochs)
        criterion = torch.nn.CrossEntropyLoss().to(self.device)
        crct_num=sum(self.episode_n_classes[:self.cur_episode+1])
        for epoch in range(self.tii_crct_epochs):
            sampled_data = []
            sampled_label = []
            num_sampled_pcls = self.cfg.SOLVER.IMS_PER_BATCH
            for ci in range(sum(self.episode_n_classes[:self.cur_episode+1])):
                for ci_mean_j,ci_var_j in zip(self.tii_cls_mean[ci],self.tii_cls_var[ci]):
                    m = MultivariateNormal(ci_mean_j.float(), (torch.diag(ci_var_j) + 1e-4 * torch.eye(ci_mean_j.shape[0]).to(ci_mean_j.device)).float())
                    sampled_data_single = m.sample(sample_shape=(num_sampled_pcls,))
                    sampled_data.append(sampled_data_single)
                    sampled_label.extend([ci] * num_sampled_pcls)
            sampled_data = torch.cat(sampled_data, dim=0).float().to(self.device)
            sampled_label = torch.tensor(sampled_label).long().to(self.device)

            inputs = sampled_data
            targets = sampled_label

            sf_indexes = torch.randperm(inputs.size(0))
            inputs = inputs[sf_indexes]
            targets = targets[sf_indexes]

            for _iter in range(crct_num):
                inp = inputs[_iter * num_sampled_pcls:(_iter + 1) * num_sampled_pcls]
                tgt = targets[_iter * num_sampled_pcls:(_iter + 1) * num_sampled_pcls]
                logits = self.tii_layer(inp)
                
                start=0
                end=sum(self.episode_n_classes[:self.cur_episode+1+1])
                logits=logits[:,start:end]
                tgt-=start

                loss = criterion(logits, tgt)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                batch_size = tgt.size(0)
                _, pred = logits.topk(1, 1, True, True)
                pred = pred.t()
                correct = pred.eq(tgt.reshape(1, -1).expand_as(pred))
                acc=correct[:1].reshape(-1).float().sum(0) / batch_size

                if _iter%20==0:
                    lgr.info("Epoch {}/{}: iter {}, cls_loss = {:.4f}, cls_acc = {:.4f}, lr = {:.4f}".format(epoch+1,self.tii_crct_epochs,_iter,loss.item(),acc.item(),optimizer.param_groups[0]["lr"]))
            scheduler.step()
        self.train(start_mode)
    def after_epoch(self):
        if (self.cur_epoch+1)%self.cfg.SOLVER.MAX_EPOCH==0:
            self._compute_data_statistics()
            if self.cur_episode>0:
                self._tap_learn()
        

@META_ARCH_REGISTRY.register()
class HiDeWTP_TAP(HiDeTII):
    @configurable
    def __init__(
            self,
            prompted_layers,
            clas_rep_type,
            out_prompt_len,
            n_clusters,
            prompt_momentum,
            reg_factor,
            ca_lr,
            crct_epochs,
            *args,**kws
    ):
        super().__init__(*args,**kws)

        self.prompted_layers=prompted_layers

        self.clas_rep_type=clas_rep_type
        self.out_prompt_len=out_prompt_len
        self.n_clusters=n_clusters
        self.prompt_momentum=prompt_momentum
        self.reg_factor=reg_factor

        self.ca_lr=ca_lr
        self.crct_epochs=crct_epochs

        self.register_buffer("cls_mean",torch.zeros(sum(self.episode_n_classes),self.n_clusters,self.vit.embed_dim))
        self.register_buffer("cls_var",torch.zeros(sum(self.episode_n_classes),self.n_clusters,self.vit.embed_dim))

        # NOTE load tii layer
        model_path=os.path.join(self.cfg.MODEL.PROMPT.HIDE.WTP.TII_DIR,f"episode{self.cur_episode}","model_final.pth")
        assert os.path.exists(model_path), f"TII model {model_path} dosn't exist !"
        model_weights=torch.load(model_path, map_location=self.device,weights_only=False)["model"]
        tii_params=OrderedDict()
        for k,v in model_weights.items():
            if k.startswith("tii_layer"):
                tii_params[k[len("tii_layer."):]]=v
        self.tii_layer.load_state_dict(tii_params)
        lgr.info(f"Loaded TII layer from {model_path}.")

        self.tii_cls_mean.copy_(model_weights["tii_cls_mean"])
        self.tii_cls_var.copy_(model_weights["tii_cls_var"])

        for param in self.tii_layer.parameters():
            param.requires_grad = False
    
    def load_state_dict(self, *args,**kws):
        ret= super().load_state_dict(*args,**kws)
        if self.cur_episode >0:
            prev_start=self.cur_episode-1
            prev_end=self.cur_episode
            with torch.no_grad():
                # NOTE transfer prompts
                for li in self.prompted_layers:
                    self.peft[li].data[prev_end:self.cur_episode+1]=self.peft[li].data[prev_start:prev_end].clone()
        return ret

    @classmethod
    def from_config(cls, cfg):
        ret=super(HiDeWTP_TAP,cls).from_config(cfg)
        ret["prompted_layers"]=[f"layer{i}" for i in cfg.MODEL.PROMPT.HIDE.WTP.PROMPTED_LAYERS]
        ret["clas_rep_type"]=cfg.MODEL.PROMPT.HIDE.WTP.REPRESENTATION_TYPE
        ret["out_prompt_len"]=0
        ret["n_clusters"]=cfg.MODEL.PROMPT.HIDE.WTP.N_CLUSTERS_PER_CLS
        ret["prompt_momentum"]=cfg.MODEL.PROMPT.HIDE.WTP.MOMENTUM
        ret["reg_factor"]=cfg.MODEL.PROMPT.HIDE.WTP.REGULARIZE_FACTOR
        ret["ca_lr"]=cfg.MODEL.PROMPT.HIDE.TAP.CA_LR
        ret["crct_epochs"]=cfg.MODEL.PROMPT.HIDE.TAP.CRCT_EPOCHS
        return ret

    @classmethod
    def _build_peft(cls,vit_model,cfg):
        feat_dim=vit_model.num_features
        component_len=cfg.MODEL.PROMPT.HIDE.WTP.PROMPT_LENTH
        n_tasks=len(cfg.MODEL.HEADS.EPISODE_NUM_CLASSES)

        peft_dict={}

        for li in cfg.MODEL.PROMPT.HIDE.WTP.PROMPTED_LAYERS:
            li_prompts=nn.Parameter(torch.randn((n_tasks,component_len,feat_dim)))
            nn.init.uniform_(li_prompts, -1, 1)
            peft_dict[f"layer{li}"]=li_prompts
        
        return nn.ParameterDict(peft_dict)
    
    def select_peft(self,images):
        selected_prompts={}
        if self.training:
            for li in self.prompted_layers:
                i_prompts=self.peft[li][self.cur_episode]
                if self.prompt_momentum>0 and self.cur_episode>0:
                    i_prompts=(1-self.prompt_momentum)*i_prompts+self.prompt_momentum*self.peft[li][:self.cur_episode].detach().mean(dim=0)
                selected_prompts[li]=i_prompts.unsqueeze(0).expand(images.shape[0],-1,-1)
            episode_infer=torch.zeros(images.shape[0],device=images.device)+self.cur_episode
        else:
            img_embeds=self.vit.forward_features(images)[:,0]
            tii_logits=self.tii_layer(img_embeds)
            logits_learned=tii_logits[:,:sum(self.episode_n_classes[:self.cur_episode+1])]
            max_idx=torch.argmax(logits_learned,dim=-1)
            task_ids=[]
            for i in range(self.cur_episode+1):
                task_ids.extend([i]*self.episode_n_classes[i])
            task_ids=torch.tensor(task_ids,dtype=torch.long,device=max_idx.device)
            episode_infer=task_ids[max_idx]

            for li in self.prompted_layers:
                selected_prompts[li]=self.peft[li][episode_infer]
        
        return selected_prompts,torch.tensor(0,device=images.device),episode_infer

    def losses(self,vit_features,select_metric,gt_labels):
        cls_logits=self.predict(vit_features)
        # class mask
        if len(self.episode_n_classes)>1:
            start=0 if self.cur_episode==0 else sum(self.episode_n_classes[:self.cur_episode])
            end=sum(self.episode_n_classes[:self.cur_episode+1])
            cls_logits=cls_logits[:,start:end]
            gt_labels-=start
        losses={}
        ce_kws=self.loss_kwargs.get('ce')
        losses["loss_cls"]=tF.cross_entropy(cls_logits,gt_labels,label_smoothing=ce_kws.get('eps'))*ce_kws.get('scale')
        if self.cur_episode>0:
            features=vit_features[:,0]
            sample_mean =self.cls_mean[:sum(self.episode_n_classes[:self.cur_episode])].flatten(0,1)
            M = torch.cat([features,sample_mean], dim=0)
            sim = torch.matmul(M, M.t()) / 0.8
            loss = tF.cross_entropy(sim, torch.arange(0, sim.shape[0]).long().to(self.device))
            losses["loss_prompt"]=loss*self.reg_factor
        else:
            features=vit_features[:,0]
            sim = torch.matmul(features, features.t()) / 0.8
            loss = tF.cross_entropy(sim, torch.arange(0, sim.shape[0]).long().to(self.device))
            losses["loss_prompt"]=loss*self.reg_factor
        return losses
        
    def predict(self,vit_features):
        x = vit_features
        if self.vit.has_class_token and self.clas_rep_type == 'token':
            x = x[:, 0]
        elif self.clas_rep_type == 'gap' and self.vit.global_pool == 'avg':
            x = x.mean(dim=1)
        elif self.clas_rep_type == 'prompt':
            x = x[:, 1:(1 + self.out_prompt_len)] if self.vit.has_class_token else x[:, 0:self.total_prompt_len]
            x = x.mean(dim=1)
        elif self.clas_rep_type == 'token+prompt' and self.vit.has_class_token:
            x = x[:, 0:self.out_prompt_len + 1]
            x = x.mean(dim=1)
        else:
            raise ValueError(f'Invalid rerpesentation type {self.clas_rep_type} !')

        x = self.vit.fc_norm(x)
        
        res = self.vit.head(x)

        return res
    def forward(self, batched_inputs):
        if self.training:
            return super().forward(batched_inputs)
        images = self.preprocess_image(batched_inputs)
        peft_dict,_,infer_episode=self.select_peft(images)
        vit_features=self.vit.forward_features(images,peft_dict)
        all_logits=self.predict(vit_features)
        logits_learned=all_logits[:,:sum(self.episode_n_classes[:self.cur_episode+1])]
        ret=(infer_episode,logits_learned)
        return ret
    
    def _compute_data_statistics(self):
        start_mode=self.training
         # compute class statistics
        # build dataset, NOTE not dataloader for compatibility with distributed training
        # use test transform
        lgr.info("Computing data statistics.")
        data = DATASET_REGISTRY.get(self.cfg.DATASETS.NAMES[0])(root=_root)
        if comm.is_main_process():
            data.show_test()
        transforms = build_transforms(self.cfg, is_train=False)

        label_offset=sum(self.episode_n_classes[:self.cur_episode]) if self.cur_episode>0 else 0

        clustering_set = OffsetClasDataset(label_offset,data.train, transforms) # , cls.idx2class)

        features_per_cls={}
        with torch.no_grad():
            self.train()
            self.vit.eval()
            for datadict in clustering_set:
                batched_input=fast_batch_collator([datadict])
                images = self.preprocess_image(batched_input)
                peft_dict,select_metric,infer_episode=self.select_peft(images)
                img_embed=self.vit.forward_features(images,peft_dict)[:,0]
                img_cls=batched_input["targets"][0].item()
                if img_cls in features_per_cls:
                    features_per_cls[img_cls].append(img_embed)
                else:
                    features_per_cls[img_cls]=[img_embed]
            self.vit.train()
        for cls_i,cls_embeds in features_per_cls.items():
            embed_array=torch.cat(cls_embeds,dim=0).cpu().numpy()
            kmeans = KMeans(n_clusters=self.n_clusters)
            kmeans.fit(embed_array)
            cluster_lables = kmeans.labels_
            cluster_means = []
            cluster_vars = []
            for i in range(self.n_clusters):
               cluster_data = embed_array[cluster_lables == i]
               cluster_mean = torch.tensor(np.mean(cluster_data, axis=0), dtype=torch.float64).to(self.device)
               cluster_var = torch.tensor(np.var(cluster_data, axis=0), dtype=torch.float64).to(self.device)
               cluster_means.append(cluster_mean)
               cluster_vars.append(cluster_var)
            
            self.cls_mean[cls_i] = torch.stack(cluster_means)
            self.cls_var[cls_i] = torch.stack(cluster_vars)
        self.train(start_mode)
    def _tap_learn(self):
        start_mode=self.training
        assert comm.get_world_size()==1, "Currently only supports single GPU training!"
        param_list = [p for n,p in self.named_parameters() if p.requires_grad and not n.startswith("peft")]
        lgr.info("Running TAP:")
        self.train()
        network_params = [{'params': param_list, 'lr': self.ca_lr, 'weight_decay': self.cfg.SOLVER.WEIGHT_DECAY}]
        if "mae" in self.cfg.MODEL.VIT.NAME or "beit" in self.cfg.MODEL.VIT.NAME:
            optimizer = optim.AdamW(network_params, lr=self.ca_lr / 10, weight_decay=self.cfg.SOLVER.WEIGHT_DECAY)
        else:
            optimizer = optim.SGD(network_params, lr=self.ca_lr, momentum=0.9, weight_decay=5.0e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=self.crct_epochs)
        criterion = torch.nn.CrossEntropyLoss().to(self.device)
        crct_num=sum(self.episode_n_classes[:self.cur_episode+1])
        for epoch in range(self.tii_crct_epochs):
            sampled_data = []
            sampled_label = []
            num_sampled_pcls = self.cfg.SOLVER.IMS_PER_BATCH*5
            for ci in range(sum(self.episode_n_classes[:self.cur_episode+1])):
                for ci_mean_j,ci_var_j in zip(self.cls_mean[ci],self.cls_var[ci]):
                    # if ci_var_j.mean()==0:
                    #     continue
                    m = MultivariateNormal(ci_mean_j.float(), (torch.diag(ci_var_j) + 1e-4 * torch.eye(ci_mean_j.shape[0]).to(ci_mean_j.device)).float())
                    sampled_data_single = m.sample(sample_shape=(num_sampled_pcls,))
                    sampled_data.append(sampled_data_single)
                    sampled_label.extend([ci] * num_sampled_pcls)
            sampled_data = torch.cat(sampled_data, dim=0).float().to(self.device)
            sampled_label = torch.tensor(sampled_label).long().to(self.device)

            inputs = sampled_data
            targets = sampled_label

            sf_indexes = torch.randperm(inputs.size(0))
            inputs = inputs[sf_indexes]
            targets = targets[sf_indexes]

            for _iter in range(crct_num):
                inp = inputs[_iter * num_sampled_pcls:(_iter + 1) * num_sampled_pcls]
                tgt = targets[_iter * num_sampled_pcls:(_iter + 1) * num_sampled_pcls]
                x = self.vit.fc_norm(inp)
                logits = self.vit.head(x)
                
                start=0
                end=sum(self.episode_n_classes[:self.cur_episode+1+1])
                logits=logits[:,start:end]
                tgt-=start

                loss = criterion(logits, tgt)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                batch_size = tgt.size(0)
                _, pred = logits.topk(1, 1, True, True)
                pred = pred.t()
                correct = pred.eq(tgt.reshape(1, -1).expand_as(pred))
                acc=correct[:1].reshape(-1).float().sum(0) / batch_size

                if _iter%20==0:
                    lgr.info("Epoch {}/{}: iter {}, cls_loss = {:.4f}, cls_acc = {:.4f}, lr = {:.4f}".format(epoch+1,self.tii_crct_epochs,_iter,loss.item(),acc.item(),optimizer.param_groups[0]["lr"]))
            scheduler.step()
        self.train(start_mode)
    def after_epoch(self):
        if (self.cur_epoch+1)%self.cfg.SOLVER.MAX_EPOCH==0:
            self._compute_data_statistics()
            # NOTE prompt fusion
            if self.prompt_momentum>0 and self.cur_episode>0:
                with torch.no_grad():
                    for li in self.prompted_layers:
                        self.peft[li][self.cur_episode].copy_((1-self.prompt_momentum)*self.peft[li][self.cur_episode].detach().clone()+self.prompt_momentum*self.peft[li][:self.cur_episode].detach().clone().mean(dim=0))
            if self.cur_episode>0:
                self._tap_learn()


class MlpMapping(nn.Module):
    def __init__(self, dim=384, hidden=None, drop=0.0, act_layer=nn.GELU, norm_layer=nn.LayerNorm, fc_with_norm=False):
        super().__init__()
        if hidden is None:
            self.hidden = []
        else:
            self.hidden = hidden
        assert isinstance(self.hidden, list)
        layers = []
        for i in range(len(self.hidden)+1):
            if i == 0:
                mlp = nn.Linear(dim, dim*self.hidden[0])
                norm = norm_layer(dim*self.hidden[0])
            elif i == len(self.hidden):
                mlp = nn.Linear(dim*self.hidden[-1], dim)
                norm = norm_layer(dim)
            else:
                mlp = nn.Linear(dim*self.hidden[i-1], dim*self.hidden[i])
                norm = norm_layer(dim*self.hidden[i])
            # for name, p in mlp.named_parameters():
            #     if 'weights' in name:
            #         dim = p.data.shape[0]
            #         p.data.normal_(0.0, 1 / np.sqrt(dim))
            #     if 'bias' in name:
            #         p.data.fill_(0)
            activation = act_layer()
            dropout = nn.Dropout(drop)

            if i == len(self.hidden) // 2 and i != len(self.hidden) and i != 0:
                single_layer = [mlp, dropout, norm]
            elif i == len(self.hidden):
                single_layer = [mlp, dropout]
            else:
                single_layer = [mlp, activation, dropout]
            layers.append(nn.Sequential(*single_layer))
        if fc_with_norm:
            self.norm = nn.Identity()
        else:
            self.norm = norm_layer(dim)
        self.net = nn.ModuleList(layers)

    def forward(self, x):
        out = x
        for layer in self.net:
            out = layer(out)
        out += x
        out = self.norm(out)
        return out

