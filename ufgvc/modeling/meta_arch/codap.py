# encoding: utf-8

import torch
from torch import nn
import torch.nn.functional as tF
import copy

from fastreid.config import configurable
from fastreid.modeling.meta_arch.build import META_ARCH_REGISTRY
from .base import BaseLearner


@META_ARCH_REGISTRY.register()
class CodaPromptBase(BaseLearner):
    @configurable
    def __init__(
            self,
            prompted_layers,
            select_topk,
            clas_rep_type,
            out_prompt_len,
            reg_factor,
            *args,**kws
    ):
        super().__init__(*args,**kws)
        self.prompted_layers=prompted_layers
        self.select_topk=select_topk

        self.clas_rep_type=clas_rep_type
        self.out_prompt_len=out_prompt_len
        self.reg_factor=reg_factor

        # NOTE classification head is created and initialized in ViT
        # freeze parameters
        kwords=['blocks', 'patch_embed', 'cls_token', 'norm', 'pos_embed']
        for n,p in self.vit.named_parameters():
            if n.startswith(tuple(kwords)):
                p.requires_grad = False
    @classmethod
    def from_config(cls, cfg):
        ret=super(CodaPrompt,cls).from_config(cfg)
        ret["select_topk"]=cfg.MODEL.PROMPT.CODA_PROMPT.TOP_K
        ret["prompted_layers"]=[f"layer{i}" for i in cfg.MODEL.PROMPT.CODA_PROMPT.PROMPTED_LAYERS]
        ret["clas_rep_type"]=cfg.MODEL.PROMPT.CODA_PROMPT.REPRESENTATION_TYPE
        ret["out_prompt_len"]=cfg.MODEL.PROMPT.CODA_PROMPT.COMPONENT_LENTH
        ret["reg_factor"]=cfg.MODEL.PROMPT.CODA_PROMPT.REGULARIZE_FACTOR
        return ret

    @classmethod
    def _build_peft(cls,vit_model,cfg):
        feat_dim=vit_model.num_features
        n_components=cfg.MODEL.PROMPT.CODA_PROMPT.N_COMPONENTS
        component_len=cfg.MODEL.PROMPT.CODA_PROMPT.COMPONENT_LENTH

        peft_dict={}
        
        prompt_keys=nn.Parameter(torch.randn((n_components,feat_dim)))
        prompt_atts=nn.Parameter(torch.randn((n_components,feat_dim)))

        for li in cfg.MODEL.PROMPT.CODA_PROMPT.PROMPTED_LAYERS:
            li_prompts=nn.Parameter(torch.randn((n_components,component_len,feat_dim)))
            nn.init.orthogonal_(li_prompts)
            peft_dict[f"layer{li}"]=li_prompts

            li_prompt_keys=copy.deepcopy(prompt_keys)
            nn.init.orthogonal_(li_prompt_keys)
            peft_dict[f"prompt_keys_layer{li}"]=li_prompt_keys

            li_prompt_atts=copy.deepcopy(prompt_atts)
            nn.init.orthogonal_(li_prompt_atts)
            peft_dict[f"prompt_atts_layer{li}"]=li_prompt_atts

        return nn.ParameterDict(peft_dict)

    def select_peft(self,images):
        with torch.no_grad():
            self.vit.eval()
            img_embeds=self.vit.forward_features(images)
        self.vit.train()
        img_embeds=img_embeds[:,0]

        selected_prompts={}
        orth_reg=[]
        prompt_start = self.cur_episode * self.select_topk
        prompt_end = (self.cur_episode + 1) * self.select_topk

        for li in self.prompted_layers:
            if self.training:
                if self.cur_episode>0:
                    K = torch.cat((self.peft[f"prompt_keys_{li}"][:prompt_start].detach().clone(), self.peft[f"prompt_keys_{li}"][prompt_start:prompt_end]), dim=0)
                    A = torch.cat((self.peft[f"prompt_atts_{li}"][:prompt_start].detach().clone(), self.peft[f"prompt_atts_{li}"][prompt_start:prompt_end]), dim=0)
                    p = torch.cat((self.peft[li][:prompt_start].detach().clone(), self.peft[li][prompt_start:prompt_end]), dim=0)
                else:
                    K = self.peft[f"prompt_keys_{li}"][prompt_start:prompt_end]
                    A = self.peft[f"prompt_atts_{li}"][prompt_start:prompt_end]
                    p = self.peft[li][prompt_start:prompt_end]
            else:
                K = self.peft[f"prompt_keys_{li}"][:prompt_end]
                A = self.peft[f"prompt_atts_{li}"][:prompt_end]
                p = self.peft[li][:prompt_end]
            
            #NOTE calculate also during inference for compatibility
            orth_loss = ortho_penalty(K)
            orth_loss += ortho_penalty(A)
            orth_loss += ortho_penalty(p.flatten(start_dim=1, end_dim=2))
            orth_reg.append(orth_loss)
            
            a_query = torch.einsum("bd,kd->bkd", img_embeds, A)
            n_K = tF.normalize(K, dim=1)
            q = tF.normalize(a_query, dim=2)
            aq_k = torch.einsum("bkd,kd->bk", q, n_K)
            P_ = torch.einsum("bk,kld->bld", aq_k, p)
            selected_prompts[li]=P_
        

        
        return selected_prompts,torch.stack(orth_reg),torch.zeros(images.shape[0],device=images.device)

    def losses(self,vit_features,select_metric,gt_labels):
        cls_logits=self.predict(vit_features)
        # class mask
        if len(self.episode_n_classes)>1:
            end=sum(self.episode_n_classes[:self.cur_episode+1])
            cls_logits=cls_logits[:,:end]
        losses={}
        ce_kws=self.loss_kwargs.get('ce')
        losses["loss_cls"]=tF.cross_entropy(cls_logits,gt_labels,label_smoothing=ce_kws.get('eps'))*ce_kws.get('scale')
        if select_metric.dim()>0:
            select_metric=select_metric.sum()
        losses["loss_prompt"]=select_metric*self.reg_factor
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

def ortho_penalty(t):
    return ((t @ t.T - torch.eye(t.shape[0]).cuda()) ** 2).mean()

@META_ARCH_REGISTRY.register()
class CodaPrompt(CodaPromptBase):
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
        if select_metric.dim()>0:
            select_metric=select_metric.sum()
        losses["loss_prompt"]=select_metric*self.reg_factor
        return losses

@META_ARCH_REGISTRY.register()
class DomainCodaPrompt(CodaPromptBase):
    def losses(self,vit_features,select_metric,gt_labels):
        cls_logits=self.predict(vit_features)
        losses={}
        ce_kws=self.loss_kwargs.get('ce')
        losses["loss_cls"]=tF.cross_entropy(cls_logits,gt_labels,label_smoothing=ce_kws.get('eps'))*ce_kws.get('scale')
        if select_metric.dim()>0:
            select_metric=select_metric.sum()
        losses["loss_prompt"]=select_metric*self.reg_factor
        return losses

@META_ARCH_REGISTRY.register()
class CodaPromptMixI(CodaPromptBase):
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
        ret=super(CodaPromptMixI,cls).from_config(cfg)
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
        losses["loss_cls"]=tF.cross_entropy(cls_logits,gt_labels,label_smoothing=ce_kws.get('eps'))*ce_kws.get('scale')
        if select_metric.dim()>0:
            select_metric=select_metric.sum()
        losses["loss_prompt"]=select_metric*self.reg_factor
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