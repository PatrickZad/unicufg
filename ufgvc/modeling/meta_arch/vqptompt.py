# encoding: utf-8
import os
from sklearn.cluster import KMeans
import copy
import numpy as np
import logging

import torch
from torch import nn
import torch.nn.functional as tF
from torch import optim
from torch.distributions.multivariate_normal import MultivariateNormal

from fastreid.config import configurable
from fastreid.modeling.meta_arch.build import META_ARCH_REGISTRY
from fastreid.data.datasets import DATASET_REGISTRY

from fastreid.utils import comm
from fastreid.data.build import fast_batch_collator

from .base import BaseLearner
from ufgvc.data.transforms import build_transforms
from ufgvc.data import OffsetClasDataset
import copy

lgr=logging.getLogger(f"fastreid.{__name__}")
_root = os.getenv("UFGVC_DATASETS", "Data")

@META_ARCH_REGISTRY.register()
class VQPrompt(BaseLearner):
    @configurable
    def __init__(
            self,
            prompted_layers,
            clas_rep_type,
            out_prompt_len,
            sim_temp,
            vq_factor,
            commit_factor,
            *args,**kws
    ):
        super().__init__(*args,**kws)
        self.prompted_layers=prompted_layers

        self.clas_rep_type=clas_rep_type
        self.out_prompt_len=out_prompt_len
        self.vq_factor=vq_factor
        self.commit_factor=commit_factor
        self.sim_temp=sim_temp

        # NOTE classification head is created and initialized in ViT
        # freeze parameters
        kwords=['blocks', 'patch_embed', 'cls_token', 'norm', 'pos_embed']
        for n,p in self.vit.named_parameters():
            if n.startswith(tuple(kwords)):
                p.requires_grad = False
    @classmethod
    def from_config(cls, cfg):
        ret=super(VQPrompt,cls).from_config(cfg)
        ret["prompted_layers"]=[f"layer{i}" for i in cfg.MODEL.PROMPT.VQ_PROMPT.PROMPTED_LAYERS]
        ret["clas_rep_type"]=cfg.MODEL.PROMPT.VQ_PROMPT.REPRESENTATION_TYPE
        ret["out_prompt_len"]=cfg.MODEL.PROMPT.VQ_PROMPT.COMPONENT_LENTH
        ret["vq_factor"]=cfg.MODEL.PROMPT.VQ_PROMPT.VQ_FACTOR
        ret["commit_factor"]=cfg.MODEL.PROMPT.VQ_PROMPT.COMMIT_FACTOR
        ret["sim_temp"]=cfg.MODEL.PROMPT.VQ_PROMPT.SIM_TEMP
        return ret

    @classmethod
    def _build_peft(cls,vit_model,cfg):
        feat_dim=vit_model.num_features
        n_components=cfg.MODEL.PROMPT.VQ_PROMPT.N_COMPONENTS
        component_len=cfg.MODEL.PROMPT.VQ_PROMPT.COMPONENT_LENTH

        peft_dict={}
        
        prompt_keys=nn.Parameter(torch.randn((n_components,feat_dim)))

        for li in cfg.MODEL.PROMPT.VQ_PROMPT.PROMPTED_LAYERS:
            li_prompts=nn.Parameter(torch.randn((n_components,component_len,feat_dim)))
            nn.init.uniform_(li_prompts, -1, 1)
            peft_dict[f"layer{li}"]=li_prompts
            li_prompt_keys=copy.deepcopy(prompt_keys)
            nn.init.uniform_(li_prompt_keys, -1, 1)
            peft_dict[f"prompt_keys_layer{li}"]=li_prompt_keys

        
        return nn.ParameterDict(peft_dict)

    def select_peft(self,images):
        with torch.no_grad():
            self.vit.eval()
            img_embeds=self.vit.forward_features(images)
        self.vit.train(self.training)
        img_embeds=img_embeds[:,0]
        selected_prompts={}
        vq_dist=torch.tensor(0.,device=self.device)
        commit_dist=torch.tensor(0.,device=self.device)
        for li in self.prompted_layers:
            prompt_keys=self.peft[f"prompt_keys_{li}"]
            prompts=self.peft[li]

            keys_norm = tF.normalize(prompt_keys,dim=-1,eps=1e-12)
            # img_embeds_norm = tF.normalize(img_embeds,dim=-1,eps=1e-12)
            similarity = torch.matmul(img_embeds, keys_norm.t()) # B x K
            similarity=tF.softmax(similarity/self.sim_temp,dim=1)

            prompts_c = torch.einsum('bk,kld->bld', similarity, prompts)
            
            dist = torch.pow(prompts_c.unsqueeze(1) - prompts, 2)
            _, idxmin = dist.sum(-1).sum(-1).min(1)
            prompts_q  = prompts.index_select(0, idxmin.view(-1))

            selected_prompts[li]=prompts_c+(prompts_q-prompts_c).detach()
            if self.training:
                vq_dist += tF.mse_loss(prompts_c, prompts_q.detach())
                commit_dist += tF.mse_loss(prompts_q, prompts_c.detach())
        return selected_prompts,(vq_dist,commit_dist),torch.zeros(images.shape[0],device=images.device)

    def losses(self,vit_features,select_dists,gt_labels):
        cls_logits=self.predict(vit_features)
        # class mask
        if len(self.episode_n_classes)>1:
            start=0 if self.cur_episode==0 else sum(self.episode_n_classes[:self.cur_episode])
            end=sum(self.episode_n_classes[:self.cur_episode+1])
            # mask = list(range(start,end))
            # not_mask = np.setdiff1d(np.arange(sum(self.episode_n_classes)), mask)
            # not_mask = torch.tensor(not_mask, dtype=torch.int64).to(cls_logits.device)
            # cls_logits = cls_logits.index_fill(dim=1, index=not_mask, value=float("-inf"))
            cls_logits=cls_logits[:,start:end]
            gt_labels-=start
        losses={}
        ce_kws=self.loss_kwargs.get('ce')
        # losses["loss_cls"]=cross_entropy_loss(cls_logits,gt_labels,ce_kws.get('eps'),ce_kws.get('alpha'))* ce_kws.get('scale') # 
        losses["loss_cls"]=tF.cross_entropy(cls_logits,gt_labels,label_smoothing=ce_kws.get('eps'))*ce_kws.get('scale')
        vq_dist,commit_dist=select_dists
        losses["loss_vq"]=vq_dist*self.vq_factor
        losses["loss_commit"]=commit_dist*self.commit_factor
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
        elif self.clas_rep_type == 'prompt_max':
            x = x[:, 1:(1 + self.out_prompt_len)] if self.vit.has_class_token else x[:, 0:self.total_prompt_len]
            x = torch.amax(x,dim=1)
        elif self.clas_rep_type == 'token+prompt' and self.vit.has_class_token:
            x = x[:, 0:self.out_prompt_len + 1]
            x = x.mean(dim=1)
        else:
            raise ValueError(f'Invalid rerpesentation type {self.clas_rep_type} !')

        x = self.vit.fc_norm(x)
        
        res = self.vit.head(x)

        return res


@META_ARCH_REGISTRY.register()
class DomainVQPrompt(VQPrompt):
    def losses(self,vit_features,select_dists,gt_labels):
        cls_logits=self.predict(vit_features)
        losses={}
        ce_kws=self.loss_kwargs.get('ce')
        # losses["loss_cls"]=cross_entropy_loss(cls_logits,gt_labels,ce_kws.get('eps'),ce_kws.get('alpha'))* ce_kws.get('scale') # 
        losses["loss_cls"]=tF.cross_entropy(cls_logits,gt_labels,label_smoothing=ce_kws.get('eps'))*ce_kws.get('scale')
        vq_dist,commit_dist=select_dists
        losses["loss_vq"]=vq_dist*self.vq_factor
        losses["loss_commit"]=commit_dist*self.commit_factor
        return losses


@META_ARCH_REGISTRY.register()
class VQPromptMixI(VQPrompt):
    @configurable
    def __init__(
            self,
            ci_episodes,
            di_episodes,
            *args,**kws
    ):
        super().__init__(*args,**kws)
        self.ci_episodes=ci_episodes
        self.di_episodes=di_episodes
        if self.cur_episode in self.di_episodes:
            self.cur_episode_idx=self.di_episodes.index(self.cur_episode)
            self.running_di=True
        else:
            self.cur_episode_idx=self.ci_episodes.index(self.cur_episode)
            self.running_di=False
    @classmethod
    def from_config(cls, cfg):
        ret=super(VQPromptMixI,cls).from_config(cfg)
        ret["ci_episodes"]=cfg.CI_EPISODES
        ret["di_episodes"]=cfg.DI_EPISODES
        return ret
    def get_logits(self,raw_logits):
        train=self.training
        prev_n_cls=0
        if self.cur_episode>0:
            prev_ci_episodes=[ei for ei in self.ci_episodes if ei < self.cur_episode]
            prev_di_episodes=[ei for ei in self.di_episodes if ei < self.cur_episode]
            for pci in prev_ci_episodes:
                prev_n_cls+=self.episode_n_classes[pci]
            if len(prev_di_episodes)>0:
                if self.cur_episode in self.di_episodes:
                    first_di_epi=self.di_episodes[0]
                    if first_di_epi==0:
                        prev_n_cls=0
                    else:
                        prev_n_cls=sum(self.episode_n_classes[:first_di_epi])
                else:
                    first_di_epi=self.di_episodes[0]
                    prev_n_cls+=self.episode_n_classes[first_di_epi]
        if train:
            #NOTE get current episode logits
            ret=raw_logits[:,prev_n_cls:prev_n_cls+self.episode_n_classes[self.cur_episode]]
        else:
            #NOTE get logits till current episode
            if self.cur_episode in self.ci_episodes or len(prev_di_episodes)==0:
                ret=raw_logits[:,:prev_n_cls+self.episode_n_classes[self.cur_episode]]
            else:
                prev_n_cls=0
                logits_end=sum(self.episode_n_classes[pci] for pci in prev_ci_episodes)+self.episode_n_classes[self.di_episodes[0]]
                ret=raw_logits[:,prev_n_cls:logits_end]

        return ret,prev_n_cls
    def losses(self,vit_features,select_dists,gt_labels):
        cls_logits=self.predict(vit_features)
        # class mask
        cls_logits,start=self.get_logits(cls_logits)
        gt_labels-=start
        losses={}
        ce_kws=self.loss_kwargs.get('ce')
        # losses["loss_cls"]=cross_entropy_loss(cls_logits,gt_labels,ce_kws.get('eps'),ce_kws.get('alpha'))* ce_kws.get('scale') # 
        losses["loss_cls"]=tF.cross_entropy(cls_logits,gt_labels,label_smoothing=ce_kws.get('eps'))*ce_kws.get('scale')
        vq_dist,commit_dist=select_dists
        losses["loss_vq"]=vq_dist*self.vq_factor
        losses["loss_commit"]=commit_dist*self.commit_factor
        return losses
    def forward(self, batched_inputs):
        images = self.preprocess_image(batched_inputs)
        peft_dict,select_metric,infer_episode=self.select_peft(images)
        vit_features=self.vit.forward_features(images,peft_dict)
        if self.training:
            targets = batched_inputs["targets"].to(self.device)
            ret=self.losses(vit_features,select_metric,targets)
        else:
            all_logits=self.predict(vit_features)
            logits_learned,_=self.get_logits(all_logits)
            ret=(infer_episode,logits_learned)
        return ret

@META_ARCH_REGISTRY.register()
class VQPromptRS(VQPrompt):
    @configurable
    def __init__(
            self,
            proto_n_clusters,
            proto_learn_lr,
            proto_learn_epochs,
            cfg_backup,
            *args,**kws
    ):
        super().__init__(*args,**kws)
        self.proto_n_clusters=proto_n_clusters

        self.proto_learn_lr=proto_learn_lr
        self.proto_learn_epochs=proto_learn_epochs

        self.cfg =cfg_backup
        self.register_buffer("proto_cls_mean",torch.zeros(sum(self.episode_n_classes),self.proto_n_clusters,self.vit.embed_dim))
        self.register_buffer("proto_cls_var",torch.zeros(sum(self.episode_n_classes),self.proto_n_clusters,self.vit.embed_dim))

        self.register_buffer("cur_epoch",torch.tensor(-1,dtype=torch.int32))
    @classmethod
    def from_config(cls, cfg):
        ret=super(VQPromptPost,cls).from_config(cfg)
        ret["proto_n_clusters"]=cfg.MODEL.PROMPT.VQ_PROMPT.N_CLUSTERS_PER_CLS
        ret["proto_learn_lr"]=cfg.MODEL.PROMPT.VQ_PROMPT.PROTO_LEARN_LR
        ret["proto_learn_epochs"]=cfg.MODEL.PROMPT.VQ_PROMPT.PROTO_LEARN_EPOCHS
        ret["cfg_backup"]=cfg
        return ret
    def before_epoch(self):
        self.cur_epoch=self.cur_epoch+1
    def _compute_data_statistics(self):
        start_mode=self.training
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
            self.train()
            self.vit.eval()
            batch_size=self.cfg.TEST.IMS_PER_BATCH
            def _data_collect():
                ret=[]
                for datadict in clustering_set:
                    ret.append(datadict)
                    if len(ret)==batch_size:
                        yield ret
                        ret=[]
                return ret
            for datadicts in _data_collect():
                batched_input=fast_batch_collator(datadicts)
                images = self.preprocess_image(batched_input)
                img_cls=batched_input["targets"].cpu().numpy().tolist()
                peft_dict,select_metric,infer_episode=self.select_peft(images)
                img_embed=self.vit.forward_features(images,peft_dict)

                if self.vit.has_class_token and self.clas_rep_type == 'token':
                    img_embed = img_embed[:, 0]
                elif self.clas_rep_type == 'gap' and self.vit.global_pool == 'avg':
                    img_embed = img_embed.mean(dim=1)
                elif self.clas_rep_type == 'prompt':
                    img_embed = img_embed[:, 1:(1 + self.out_prompt_len)] if self.vit.has_class_token else img_embed[:, 0:self.total_prompt_len]
                    img_embed = img_embed.mean(dim=1)
                elif self.clas_rep_type == 'token+prompt' and self.vit.has_class_token:
                    img_embed = img_embed[:, 0:self.out_prompt_len + 1]
                    img_embed = img_embed.mean(dim=1)
                else:
                    raise ValueError(f'Invalid rerpesentation type {self.clas_rep_type} !')
                for icls in img_cls:
                    if icls in features_per_cls:
                        features_per_cls[icls].append(img_embed)
                    else:
                        features_per_cls[icls]=[img_embed]
            self.vit.train()
        for cls_i,cls_embeds in features_per_cls.items():
            embed_array=torch.cat(cls_embeds,dim=0).cpu().numpy()
            kmeans = KMeans(n_clusters=self.proto_n_clusters)
            kmeans.fit(embed_array)
            cluster_lables = kmeans.labels_
            cluster_means = []
            cluster_vars = []
            for i in range(self.proto_n_clusters):
               cluster_data = embed_array[cluster_lables == i]
               cluster_mean = torch.tensor(np.mean(cluster_data, axis=0), dtype=torch.float64).to(self.device)
               cluster_var = torch.tensor(np.var(cluster_data, axis=0), dtype=torch.float64).to(self.device)
               cluster_means.append(cluster_mean)
               cluster_vars.append(cluster_var)
            
            self.proto_cls_mean[cls_i] = torch.stack(cluster_means)
            self.proto_cls_var[cls_i] = torch.stack(cluster_vars)
        self.train(start_mode)
    def _proto_learn(self):
        start_mode=self.training
        assert comm.get_world_size()==1, "Currently only supports single GPU training!"
        param_list = [p for n,p in self.named_parameters() if p.requires_grad and (n.startswith("vit.head") or n.startswith("vit.fc_norm"))]
        lgr.info("Running Proto Learning:")
        self.train()
        network_params = [{'params': param_list, 'lr': self.proto_learn_lr, 'weight_decay': 5.0e-4}]
        optimizer = optim.AdamW(network_params, lr=self.proto_learn_lr / 10, weight_decay=5.0e-4)
        
        criterion = torch.nn.CrossEntropyLoss().to(self.device)
        crct_num=sum(self.episode_n_classes[:self.cur_episode+1])

        #NOTE iter-based scheduler
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=self.proto_learn_epochs*crct_num,eta_min=1e-6)

        for epoch in range(self.proto_learn_epochs):
            sampled_data = []
            sampled_label = []
            num_sampled_pcls = self.cfg.SOLVER.IMS_PER_BATCH*4
            for ci in range(sum(self.episode_n_classes[:self.cur_episode+1])):
                for ci_mean_j,ci_var_j in zip(self.proto_cls_mean[ci],self.proto_cls_var[ci]):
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
                logits = self.vit.head(self.vit.fc_norm(inp))
                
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
                    lgr.info("Epoch {}/{}: iter {}, cls_loss = {:.4f}, cls_acc = {:.4f}, lr = {:.4f}".format(epoch+1,self.proto_learn_epochs,_iter,loss.item(),acc.item(),optimizer.param_groups[0]["lr"]))
                scheduler.step()
        self.train(start_mode)
    def after_epoch(self):
        if self.cur_epoch>0 and (self.cur_epoch+1)%self.cfg.SOLVER.MAX_EPOCH==0: # NOTE every epoch or after the first task 
            self._compute_data_statistics()
            if self.cur_episode>0:
                self._proto_learn()