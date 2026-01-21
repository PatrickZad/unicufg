# encoding: utf-8
import os
from sklearn.cluster import KMeans

import torch
from torch import nn
import torch.nn.functional as tF

from fastreid.config import configurable
from fastreid.modeling.meta_arch.build import META_ARCH_REGISTRY
from fastreid.data.datasets import DATASET_REGISTRY
from fastreid.utils import comm
from fastreid.data.build import fast_batch_collator

from .base import BaseLearner
from ufgvc.data.transforms import build_transforms
from ufgvc.data import OffsetClasDataset


_root = os.getenv("UFGVC_DATASETS", "Data")

@META_ARCH_REGISTRY.register()
class SPrompts(BaseLearner):
    @configurable
    def __init__(
            self,
            prompted_layers,
            clas_rep_type,
            out_prompt_len,
            n_clusters,
            cfg_backup,
            *args,**kws
    ):
        super().__init__(*args,**kws)
        self.prompted_layers=prompted_layers

        self.clas_rep_type=clas_rep_type
        self.out_prompt_len=out_prompt_len
        self.n_clusters=n_clusters
        self.cfg=cfg_backup

        # NOTE classification head is created and initialized in ViT
        # freeze parameters
        kwords=['blocks', 'patch_embed', 'cls_token', 'norm', 'pos_embed']
        for n,p in self.vit.named_parameters():
            if n.startswith(tuple(kwords)):
                p.requires_grad = False
    @classmethod
    def from_config(cls, cfg):
        ret=super(SPrompts,cls).from_config(cfg)
        ret["prompted_layers"]=[f"layer{i}" for i in cfg.MODEL.PROMPT.SPROMPTS.PROMPTED_LAYERS]
        ret["clas_rep_type"]=cfg.MODEL.PROMPT.SPROMPTS.REPRESENTATION_TYPE
        ret["out_prompt_len"]=cfg.MODEL.PROMPT.SPROMPTS.PROMPT_LENTH
        ret["n_clusters"]=cfg.MODEL.PROMPT.SPROMPTS.N_CLUSTERS
        ret["cfg_backup"]=cfg
        return ret

    @classmethod
    def _build_peft(cls,vit_model,cfg):
        feat_dim=vit_model.num_features
        component_len=cfg.MODEL.PROMPT.SPROMPTS.PROMPT_LENTH
        n_tasks=cfg.N_EPISODE

        peft_dict={}

        for li in cfg.MODEL.PROMPT.SPROMPTS.PROMPTED_LAYERS:
            li_prompts=nn.Parameter(torch.randn((n_tasks,component_len,feat_dim)))
            nn.init.uniform_(li_prompts, -1, 1)
            peft_dict[f"layer{li}"]=li_prompts
        
        clusters=nn.Parameter(torch.zeros((n_tasks,cfg.MODEL.PROMPT.SPROMPTS.N_CLUSTERS,feat_dim)))
        clusters.requires_grad=False
        peft_dict["episode_clusters"]=clusters
        
        return nn.ParameterDict(peft_dict)
    
    def before_train(self):
        # build dataset, NOTE not dataloader for compatibility with distributed training
        # use test transform
        data = DATASET_REGISTRY.get(self.cfg.DATASETS.NAMES[0])(root=_root)
        if comm.is_main_process():
            data.show_test()
        transforms = build_transforms(self.cfg, is_train=False)

        label_offset=0

        clustering_set = OffsetClasDataset(label_offset,data.query, transforms) # , cls.idx2class)

        all_embes=[]
        with torch.no_grad():
            self.vit.eval()
            for datadict in clustering_set:
                batched_input=fast_batch_collator([datadict])
                images = self.preprocess_image(batched_input)
                img_embeds=self.vit.forward_features(images)
                img_embeds=tF.normalize(img_embeds[:,0],dim=-1)
                all_embes.append(img_embeds)
        all_embes=torch.cat(all_embes,dim=0).cpu().detach().numpy()
        clustering = KMeans(n_clusters=self.n_clusters, random_state=0).fit(all_embes)
        clustering=torch.tensor(clustering.cluster_centers_).to(self.device)
        self.peft["episode_clusters"][self.cur_episode].copy_(clustering)

        self.vit.train()

    def select_peft(self,images):
        selected_prompts={}
        if self.training:
            for li in self.prompted_layers:
                selected_prompts[li]=self.peft[li][self.cur_episode].unsqueeze(0).expand(images.shape[0],-1,-1)
            episode_infer=torch.zeros(images.shape[0],device=images.device)+self.cur_episode
        else:
            img_embeds=self.vit.forward_features(images)
            img_embeds=tF.normalize(img_embeds[:,0],dim=-1)

            episode_ids=torch.zeros(self.peft["episode_clusters"].shape[:2],dtype=torch.long,device=img_embeds.device)
            for ei in range(self.peft["episode_clusters"].shape[0]):
                episode_ids[ei]=ei
            episode_ids=episode_ids.flatten()
            clusters_fl=self.peft["episode_clusters"][:self.cur_episode+1].flatten(0,1)
            img_cluster_dist=torch.cdist(img_embeds[None],clusters_fl[None],p=2.0)[0]
            min_dist_idxs=torch.argmin(img_cluster_dist,dim=1)
            episode_infer=episode_ids[min_dist_idxs]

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
        losses["loss_prompt"]=torch.tensor(0,dtype=cls_logits.dtype,device=cls_logits.device)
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
        if self.cur_episode>0:
            # NOTE equivalent to adaptive classifier select 
            logits_learned=tF.softmax(logits_learned,dim=-1)
            for bi,epi in enumerate(infer_episode):
                logit_mask=torch.ones_like(logits_learned[bi],dtype=torch.bool)
                start=0 if epi==0 else sum(self.episode_n_classes[:epi])
                end=sum(self.episode_n_classes[:epi+1])
                logit_mask[start:end]=0
                logits_learned[bi][logit_mask]=0.
        ret=(infer_episode,logits_learned)
        return ret

@META_ARCH_REGISTRY.register()
class DomainSPrompts(SPrompts):
    def losses(self,vit_features,select_metric,gt_labels):
        cls_logits=self.predict(vit_features)
        losses={}
        ce_kws=self.loss_kwargs.get('ce')
        losses["loss_cls"]=tF.cross_entropy(cls_logits,gt_labels,label_smoothing=ce_kws.get('eps'))*ce_kws.get('scale')
        losses["loss_prompt"]=torch.tensor(0,dtype=cls_logits.dtype,device=cls_logits.device)
        return losses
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

@META_ARCH_REGISTRY.register()
class SPromptsMixI(SPrompts):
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
        ret=super(SPromptsMixI,cls).from_config(cfg)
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
    def losses(self,vit_features,select_metric,gt_labels):
        cls_logits=self.predict(vit_features)
        # class mask
        cls_logits,start=self.get_logits(cls_logits)
        gt_labels-=start
        losses={}
        ce_kws=self.loss_kwargs.get('ce')
        # losses["loss_cls"]=cross_entropy_loss(cls_logits,gt_labels,ce_kws.get('eps'),ce_kws.get('alpha'))* ce_kws.get('scale') # 
        losses["loss_cls"]=tF.cross_entropy(cls_logits,gt_labels,label_smoothing=ce_kws.get('eps'))*ce_kws.get('scale')
        losses["loss_prompt"]=torch.tensor(0,dtype=cls_logits.dtype,device=cls_logits.device)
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