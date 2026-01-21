# encoding: utf-8
import os
import copy
import numpy as np
import logging

import torch
from torch import nn
import torch.nn.functional as tF


from fastreid.config import configurable
from fastreid.modeling.meta_arch.build import META_ARCH_REGISTRY
from ufgvc.modeling.meta_arch import MaskL2P

import copy
from fastreid.utils.events import get_event_storage


lgr=logging.getLogger(f"fastreid.{__name__}")

@META_ARCH_REGISTRY.register()
class UnicV(MaskL2P):
    @configurable
    def __init__(
            self,
            ada_reg_factor,
            *args,**kws
    ):
        super().__init__(*args,**kws)
        self.ada_reg_factor=ada_reg_factor
    @classmethod
    def from_config(cls, cfg):
        ret=super(UnicV,cls).from_config(cfg)
        ret["ada_reg_factor"]=cfg.MODEL.PROMPT.L2P.ADA_REG_FACTOR
        return ret
    @torch.no_grad()
    def select_ada_peft(self,images):
        self.vit.eval()
        img_embeds=self.vit.forward_features(images)
        self.vit.train(self.training)
        img_embeds=img_embeds[:,0]
        prompt_end = (self.cur_episode + 1) * self.select_topk
        if self.deep_prompt_key:
            similarity_layers={}
            for li in self.prompted_layers:
                prompt_keys=self.peft[f"prompt_keys_{li}"]

                keys_norm = tF.normalize(prompt_keys,dim=-1,eps=1e-12)
                img_embeds_norm = tF.normalize(img_embeds,dim=-1,eps=1e-12)
                similarity = torch.matmul(img_embeds_norm, keys_norm.t()) # B x K
                similarity_layers[li]=similarity
        else:
            prompt_keys=self.peft["prompt_keys"]

            keys_norm = tF.normalize(prompt_keys,dim=-1,eps=1e-12)
            img_embeds_norm = tF.normalize(img_embeds,dim=-1,eps=1e-12)
            similarity = torch.matmul(img_embeds_norm, keys_norm.t()) # B x K

        if self.deep_prompt_key:
            batch_select_idx_layers={}
            similarity_select_layers=[]
            for li in self.prompted_layers:
                _, batch_select_idx = torch.topk(similarity_layers[li], k=self.select_topk, dim=1) # B, top_k
                batch_select_idx_layers[li]=batch_select_idx
                similarity=torch.stack([similarity_layers[li][i][batch_select_idx[i]] for i in range(images.shape[0])])
                similarity_select_layers.append(similarity)
            similarity=sum(similarity_select_layers)/len(similarity_layers)
        else:
            _, batch_select_idx = torch.topk(similarity, k=self.select_topk, dim=1) # B, top_k
            similarity=torch.stack([similarity[i][batch_select_idx[i]] for i in range(images.shape[0])])
        selected_prompts={}
        for li in self.prompted_layers:
            if self.deep_prompt_key:
                raw_prompts=torch.stack( [self.peft[li][bi_select_idx] for bi_select_idx in batch_select_idx_layers[li]])
            else:
                raw_prompts=torch.stack( [self.peft[li][bi_select_idx] for bi_select_idx in batch_select_idx])
            selected_prompts[li]=raw_prompts.flatten(1,2)
        
        return selected_prompts,similarity
    def forward(self, batched_inputs):
        if not self.training:
            return super().forward(batched_inputs)
        images = self.preprocess_image(batched_inputs)
        peft_dict,select_metric,infer_episode=self.select_peft(images)
        vit_features=self.vit.forward_features(images,peft_dict)
        targets = batched_inputs["targets"].to(self.device)
        ret=self.losses(vit_features,select_metric,targets)
        # ada reg
        if self.cur_episode>0:
            peft_dict,_=self.select_ada_peft(images)
            vit_features=self.vit.forward_features(images,peft_dict)
            targets = batched_inputs["targets"].to(self.device)
            reg_cls=self.losses(vit_features,select_metric,targets)["loss_cls"]
            ret["loss_ada_cls"]=reg_cls*self.ada_reg_factor
        with torch.no_grad():
            acc=infer_episode.eq(self.cur_episode).sum()/infer_episode.shape[0]
            storage = get_event_storage()
            storage.put_scalar("episode_acc", acc.item())

        return ret


from ufgvc.modeling.meta_arch import DomainFixP


@META_ARCH_REGISTRY.register()
class UnicH(DomainFixP):
    @configurable
    def __init__(
            self,
            ema_factor,
            ema_cls_factor,
            *args,**kws
    ):
        super().__init__(*args,**kws)
        self.ema_factor=ema_factor
        self.ema_cls_factor=ema_cls_factor
        if self.cur_episode>0:
            self.peft_ema=copy.deepcopy(self.peft)
    @classmethod
    def from_config(cls, cfg):
        ret=super(UnicH,cls).from_config(cfg)
        ret["ema_factor"]=cfg.MODEL.PROMPT.FIX.EMA_FACTOR
        ret["ema_cls_factor"]=cfg.MODEL.PROMPT.FIX.EMA_CLS_FACTOR
        return ret
    def before_train(self):
        if self.cur_episode==1:
            self.peft_ema=copy.deepcopy(self.peft)
    def select_peft(self,images):

        single_select_idx = torch.arange(0, 1).to(images.device)
        batch_select_idx = single_select_idx.unsqueeze(0).expand(images.shape[0], -1)

        selected_prompts={}
        for li in self.prompted_layers:
            if self.training or self.cur_episode==0:
                raw_prompts=self.peft[li][batch_select_idx]
                selected_prompts[li]=raw_prompts.flatten(1,2)
            else:
                raw_prompts=self.peft_ema[li][batch_select_idx]
                selected_prompts[li]=raw_prompts.flatten(1,2)
        
        return selected_prompts,torch.zeros(images.shape[0],device=images.device),torch.zeros(images.shape[0],device=images.device)
    def select_peft_ema(self,images):

        single_select_idx = torch.arange(0, 1).to(images.device)
        batch_select_idx = single_select_idx.unsqueeze(0).expand(images.shape[0], -1)

        selected_prompts={}
        for li in self.prompted_layers:
            raw_prompts=self.peft_ema[li][batch_select_idx]
            selected_prompts[li]=raw_prompts.flatten(1,2).detach()
        
        return selected_prompts,torch.zeros(images.shape[0],device=images.device),torch.zeros(images.shape[0],device=images.device)
    @torch.no_grad()
    def after_step(self):
        if self.cur_episode>0:
            for param_q, param_k in zip(
                self.peft.parameters(), self.peft_ema.parameters()
            ):
                param_k.data = param_k.data * self.ema_factor + param_q.data * (1.0 - self.ema_factor)
    def forward(self, batched_inputs):
        if not self.training:
            return super().forward(batched_inputs)
        images = self.preprocess_image(batched_inputs)
        peft_dict,select_metric,infer_episode=self.select_peft(images)
        vit_features=self.vit.forward_features(images,peft_dict)
        targets = batched_inputs["targets"].to(self.device)
        ret=self.losses(vit_features,select_metric,targets)

        if self.cur_episode>0:
            peft_dict,select_metric,infer_episode=self.select_peft_ema(images)
            vit_features=self.vit.forward_features(images,peft_dict)
            targets = batched_inputs["targets"].to(self.device)
            l=self.losses(vit_features,select_metric,targets)["loss_cls"]
            ret["loss_ema_cls"]=l*self.ema_cls_factor
        return ret

@META_ARCH_REGISTRY.register()
class UnicBase(MaskL2P):
    @configurable
    def __init__(
            self,
            ci_episodes,
            di_episodes,
            ema_factor,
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
        self.ema_factor=ema_factor
        if len(self.di_episodes)>1 and self.cur_episode>=self.di_episodes[1]:
            di_prompts={}
            for li in self.prompted_layers:
                di_prompts[f"di_{li}"]=copy.deepcopy(self.peft[f"di_{li}"])
            self.peft_ema=nn.ParameterDict(di_prompts)
        self.copy_ema=False
    @classmethod
    def from_config(cls, cfg):
        ret=super(UnicBase,cls).from_config(cfg)
        ret["ci_episodes"]=cfg.CI_EPISODES
        ret["di_episodes"]=cfg.DI_EPISODES
        ret["ema_factor"]=cfg.MODEL.PROMPT.L2P.EMA_FACTOR
        return ret
    def load_state_dict(self, *args,**kws):
        ret= super(MaskL2P,self).load_state_dict(*args,**kws)
        if self.cur_episode_idx >0:
            prev_start=(self.cur_episode_idx-1)*self.select_topk
            prev_end=self.cur_episode_idx*self.select_topk
            if self.transfer_prompt_keys:
                with torch.no_grad():
                    if self.running_di:
                        self.peft["di_prompt_keys"].data[prev_end:(self.cur_episode_idx+1)*self.select_topk]=self.peft["di_prompt_keys"].data[prev_start:prev_end].clone()
                    else:
                        self.peft["prompt_keys"].data[prev_end:(self.cur_episode_idx+1)*self.select_topk]=self.peft["prompt_keys"].data[prev_start:prev_end].clone()
            if self.transfer_prompts:
                with torch.no_grad():
                    for li in self.prompted_layers:
                        if not self.running_di:
                            self.peft[li].data[prev_end:(self.cur_episode_idx+1)*self.select_topk]=self.peft[li].data[prev_start:prev_end].clone()
            if self.cur_episode_idx==1 and self.running_di:
                if f"peft_ema.di_{self.prompted_layers[0]}" not in args[0]:
                    # NOTE resume
                    self.copy_ema=True
        return ret
    def before_train(self):
        if self.copy_ema:
            di_prompts={}
            for li in self.prompted_layers:
                di_prompts[f"di_{li}"]=copy.deepcopy(self.peft[f"di_{li}"])
            self.peft_ema=nn.ParameterDict(di_prompts)
    @torch.no_grad()
    def after_step(self):
        if self.cur_episode_idx>0 and self.running_di:
            for pk in self.peft_ema:
                param_q=self.peft[pk]
                param_k=self.peft_ema[pk]
                param_k.data = param_k.data * self.ema_factor + param_q.data * (1.0 - self.ema_factor)
    def get_logits(self,raw_logits,set_train=None):
        if set_train is None:
            train=self.training
        else:
            train=set_train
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
    
    @classmethod
    def _build_peft(cls,vit_model,cfg):
        mixi_peft=super(UnicBase,cls)._build_peft(vit_model,cfg)
        feat_dim=vit_model.num_features
        n_components=len(cfg.DI_EPISODES)*cfg.MODEL.PROMPT.L2P.TOP_K
        component_len=cfg.MODEL.PROMPT.L2P.COMPONENT_LENTH
        deep_keys=cfg.MODEL.PROMPT.L2P.DEEP_PROMPT_KEY

        peft_dict={}
        
        prompt_keys=nn.Parameter(torch.randn((n_components,feat_dim)))
        if not deep_keys:
            nn.init.uniform_(prompt_keys, -1, 1)
            peft_dict["di_prompt_keys"]=prompt_keys

        for li in cfg.MODEL.PROMPT.L2P.PROMPTED_LAYERS:
            li_prompts=nn.Parameter(torch.randn(cfg.MODEL.PROMPT.L2P.TOP_K,component_len,feat_dim))
            nn.init.uniform_(li_prompts, -1, 1)
            peft_dict[f"di_layer{li}"]=li_prompts
            if deep_keys:
                li_prompt_keys=copy.deepcopy(prompt_keys)
                nn.init.uniform_(li_prompt_keys, -1, 1)
                peft_dict[f"di_prompt_keys_layer{li}"]=li_prompt_keys
        mixi_peft.update(peft_dict)
        
        return mixi_peft
    
    def select_peft(self,images):
        with torch.no_grad():
            self.vit.eval()
            img_embeds=self.vit.forward_features(images)
        self.vit.train(self.training)
        img_embeds=img_embeds[:,0]
        if self.deep_prompt_key:
            similarity_layers={}
            similarity_layers_di={}
            for li in self.prompted_layers:
                prompt_keys=self.peft[f"prompt_keys_{li}"]
                keys_norm = tF.normalize(prompt_keys,dim=-1,eps=1e-12)
                img_embeds_norm = tF.normalize(img_embeds,dim=-1,eps=1e-12)
                similarity = torch.matmul(img_embeds_norm, keys_norm.t()) # B x K
                similarity_layers[li]=similarity

                prompt_keys_di=self.peft[f"di_prompt_keys_{li}"]
                keys_norm = tF.normalize(prompt_keys_di,dim=-1,eps=1e-12)
                similarity = torch.matmul(img_embeds_norm, keys_norm.t()) # B x K
                similarity_layers_di[li]=similarity
        else:
            prompt_keys=self.peft["prompt_keys"]

            keys_norm = tF.normalize(prompt_keys,dim=-1,eps=1e-12)
            img_embeds_norm = tF.normalize(img_embeds,dim=-1,eps=1e-12)
            similarity = torch.matmul(img_embeds_norm, keys_norm.t()) # B x K

            prompt_keys=self.peft["di_prompt_keys"]
            keys_norm = tF.normalize(prompt_keys,dim=-1,eps=1e-12)
            similarity_di = torch.matmul(img_embeds_norm, keys_norm.t()) # B x K

        if self.training:
            prompt_start = self.cur_episode_idx*self.select_topk
            prompt_end = (self.cur_episode_idx+1)*self.select_topk
            single_select_idx = torch.arange(prompt_start, prompt_end).to(img_embeds.device)
            batch_select_idx = single_select_idx.unsqueeze(0).expand(img_embeds.shape[0], -1)

            if self.deep_prompt_key:
                if self.running_di:
                    similarity=sum([sim[:,prompt_start:prompt_end] for sim in similarity_layers_di.values()])/len(similarity_layers_di)
                else:
                    similarity=sum([sim[:,prompt_start:prompt_end] for sim in similarity_layers.values()])/len(similarity_layers)
            else:
                if self.running_di:
                    similarity=similarity_di[:,prompt_start:prompt_end]
                else:
                    similarity=similarity[:,prompt_start:prompt_end]
            selected_prompts={}
            for li in self.prompted_layers:
                if self.running_di:
                    raw_prompts=self.peft[f"di_{li}"].unsqueeze(0).expand(img_embeds.shape[0], -1,-1,-1)
                else:
                    raw_prompts=torch.stack( [self.peft[li][bi_select_idx] for bi_select_idx in batch_select_idx])
                selected_prompts[li]=raw_prompts.flatten(1,2)
        else:
            if self.cur_episode>=self.ci_episodes[0]:
                n_seen_ci_episodes=(np.array(self.ci_episodes)<=self.cur_episode).sum()
                # NOTE ci prompts involved
                if self.deep_prompt_key:
                    similarity_layers_ci={}
                    for li in self.prompted_layers:
                        similarity_ci = similarity_layers[li][:,:n_seen_ci_episodes*self.select_topk]
                        similarity_layers_ci[li]=similarity_ci
                else:
                    similarity_ci = similarity[:,:n_seen_ci_episodes*self.select_topk]
            if self.cur_episode>=self.di_episodes[0]:
                n_seen_di_episodes=(np.array(self.di_episodes)<=self.cur_episode).sum()
                # NOTE di prompts involved
                if self.deep_prompt_key:
                    for li in self.prompted_layers:
                        similarity_di = similarity_layers_di[li][:,:n_seen_di_episodes*self.select_topk].view(similarity_layers_di[li].shape[0],-1,self.select_topk)
                        similarity_di=torch.max(similarity_di,dim=1)[0]
                        similarity_layers_di[li]=similarity_di
                else:
                    similarity_di = similarity_di[:,:n_seen_di_episodes*self.select_topk].view(similarity_di.shape[0],-1,self.select_topk)
                    similarity_di=torch.max(similarity_di,dim=1)[0]
            if self.cur_episode>=self.ci_episodes[0] and self.cur_episode>=self.di_episodes[0]:
                #NOTE merge for selection
                if self.deep_prompt_key:
                    similarity_layers={}
                    for li in self.prompted_layers:
                        similarity_layers[li]=torch.cat([similarity_layers_ci[li],similarity_layers_di[li]],dim=-1)
                else:
                    similarity=torch.cat([similarity_ci,similarity_di],dim=-1)
                all_prompts={}
                for li in self.prompted_layers:
                    if hasattr(self,"peft_ema"):
                        all_prompts[li]=torch.cat([self.peft[li][:n_seen_ci_episodes*self.select_topk],self.peft_ema[f"di_{li}"]],dim=0)
                    else:
                        all_prompts[li]=torch.cat([self.peft[li][:n_seen_ci_episodes*self.select_topk],self.peft[f"di_{li}"]],dim=0)
            elif self.running_di:
                # NOTE di only
                if self.deep_prompt_key:
                    similarity_layers=similarity_layers_di
                else:
                    similarity=similarity_di
                all_prompts={}
                for li in self.prompted_layers:
                    if hasattr(self,"peft_ema"):
                        all_prompts[li]=self.peft_ema[f"di_{li}"]
                    else:
                        all_prompts[li]=self.peft[f"di_{li}"]
            else:
                # NOTE ci only
                if self.deep_prompt_key:
                    similarity_layers=similarity_layers_ci
                else:
                    similarity=similarity_ci
                all_prompts={}
                for li in self.prompted_layers:
                    all_prompts[li]=self.peft[li][:n_seen_ci_episodes*self.select_topk]
            if self.deep_prompt_key:
                batch_select_idx_layers={}
                for li in self.prompted_layers:
                    _, batch_select_idx = torch.topk(similarity_layers[li], k=self.select_topk, dim=1) # B, top_k
                    batch_select_idx_layers[li]=batch_select_idx
            else:
                _, batch_select_idx = torch.topk(similarity, k=self.select_topk, dim=1) # B, top_k
            selected_prompts={}
            for li in self.prompted_layers:
                if self.deep_prompt_key and (not self.training):
                    raw_prompts=torch.stack( [all_prompts[li][bi_select_idx] for bi_select_idx in batch_select_idx_layers[li]])
                else:
                    raw_prompts=torch.stack( [all_prompts[li][bi_select_idx] for bi_select_idx in batch_select_idx])
                selected_prompts[li]=raw_prompts.flatten(1,2)
        
        return selected_prompts,similarity,torch.zeros(images.shape[0],device=images.device)

    def losses(self,vit_features,select_metric,gt_labels):
        cls_logits=self.predict(vit_features)
        # class mask
        cls_logits,start=self.get_logits(cls_logits,set_train=True)
        gt_labels-=start
        losses={}
        ce_kws=self.loss_kwargs.get('ce')
        # losses["loss_cls"]=cross_entropy_loss(cls_logits,gt_labels,ce_kws.get('eps'),ce_kws.get('alpha'))* ce_kws.get('scale') # 
        losses["loss_cls"]=tF.cross_entropy(cls_logits,gt_labels,label_smoothing=ce_kws.get('eps'))*ce_kws.get('scale')
        select_metric=1-select_metric
        if select_metric.dim()>0:
            select_metric=select_metric.sum()/select_metric.shape[0]
        losses["loss_prompt"]=select_metric*self.reg_factor #NOTE change to cos dist
        return losses
    def forward(self, batched_inputs):
        images = self.preprocess_image(batched_inputs)
        peft_dict,select_metric,infer_episode=self.select_peft(images)
        vit_features=self.vit.forward_features(images,peft_dict)
        if self.training:
            targets = batched_inputs["targets"].to(self.device)
            ret=self.losses(vit_features,select_metric,targets)
            with torch.no_grad():
                acc=infer_episode.eq(self.cur_episode).sum()/infer_episode.shape[0]
                storage = get_event_storage()
                storage.put_scalar("episode_acc", acc.item())
        else:
            all_logits=self.predict(vit_features)
            logits_learned,_=self.get_logits(all_logits,False)
            ret=(infer_episode,logits_learned)
        return ret



@META_ARCH_REGISTRY.register()
class Unic(UnicBase):
    @configurable
    def __init__(
            self,
            ada_reg_factor,
            *args,**kws
    ):
        super().__init__(*args,**kws)
        self.ada_reg_factor=ada_reg_factor
    @classmethod
    def from_config(cls, cfg):
        ret=super(Unic,cls).from_config(cfg)
        ret["ada_reg_factor"]=cfg.MODEL.PROMPT.L2P.ADA_REG_FACTOR
        return ret

    def select_peft_ada(self,images):
            with torch.no_grad():
                self.vit.eval()
                img_embeds=self.vit.forward_features(images)
            self.vit.train(self.training)
            img_embeds=img_embeds[:,0]
            if self.deep_prompt_key:
                similarity_layers={}
                similarity_layers_di={}
                for li in self.prompted_layers:
                    prompt_keys=self.peft[f"prompt_keys_{li}"]
                    keys_norm = tF.normalize(prompt_keys,dim=-1,eps=1e-12)
                    img_embeds_norm = tF.normalize(img_embeds,dim=-1,eps=1e-12)
                    similarity = torch.matmul(img_embeds_norm, keys_norm.t()) # B x K
                    similarity_layers[li]=similarity

                    prompt_keys_di=self.peft[f"di_prompt_keys_{li}"]
                    keys_norm = tF.normalize(prompt_keys_di,dim=-1,eps=1e-12)
                    similarity = torch.matmul(img_embeds_norm, keys_norm.t()) # B x K
                    similarity_layers_di[li]=similarity
            else:
                prompt_keys=self.peft["prompt_keys"]

                keys_norm = tF.normalize(prompt_keys,dim=-1,eps=1e-12)
                img_embeds_norm = tF.normalize(img_embeds,dim=-1,eps=1e-12)
                similarity = torch.matmul(img_embeds_norm, keys_norm.t()) # B x K

                prompt_keys=self.peft["di_prompt_keys"]
                keys_norm = tF.normalize(prompt_keys,dim=-1,eps=1e-12)
                similarity_di = torch.matmul(img_embeds_norm, keys_norm.t()) # B x K

        
        
            if self.cur_episode>=self.ci_episodes[0]:
                n_seen_ci_episodes=(np.array(self.ci_episodes)<=self.cur_episode).sum()
                # NOTE ci prompts involved
                if self.deep_prompt_key:
                    similarity_layers_ci={}
                    for li in self.prompted_layers:
                        similarity_ci = similarity_layers[li][:,:n_seen_ci_episodes*self.select_topk]
                        similarity_layers_ci[li]=similarity_ci
                else:
                    similarity_ci = similarity[:,:n_seen_ci_episodes*self.select_topk]
            if self.cur_episode>=self.di_episodes[0]:
                n_seen_di_episodes=(np.array(self.di_episodes)<=self.cur_episode).sum()
                # NOTE di prompts involved
                if self.deep_prompt_key:
                    for li in self.prompted_layers:
                        similarity_di = similarity_layers_di[li][:,:n_seen_di_episodes*self.select_topk].view(similarity_layers_di[li].shape[0],-1,self.select_topk)
                        similarity_di=torch.max(similarity_di,dim=1)[0]
                        similarity_layers_di[li]=similarity_di
                else:
                    similarity_di = similarity_di[:,:n_seen_di_episodes*self.select_topk].view(similarity_di.shape[0],-1,self.select_topk)
                    similarity_di=torch.max(similarity_di,dim=1)[0]
            if self.cur_episode>=self.ci_episodes[0] and self.cur_episode>=self.di_episodes[0]:
                #NOTE merge for selection
                if self.deep_prompt_key:
                    similarity_layers={}
                    for li in self.prompted_layers:
                        similarity_layers[li]=torch.cat([similarity_layers_ci[li],similarity_layers_di[li]],dim=-1)
                else:
                    similarity=torch.cat([similarity_ci,similarity_di],dim=-1)
                all_prompts={}
                for li in self.prompted_layers:
                    if hasattr(self,"peft_ema"):
                        all_prompts[li]=torch.cat([self.peft[li][:n_seen_ci_episodes*self.select_topk],self.peft_ema[f"di_{li}"]],dim=0)
                    else:
                        all_prompts[li]=torch.cat([self.peft[li][:n_seen_ci_episodes*self.select_topk],self.peft[f"di_{li}"]],dim=0)
            elif self.running_di:
                # NOTE di only
                if self.deep_prompt_key:
                    similarity_layers=similarity_layers_di
                else:
                    similarity=similarity_di
                all_prompts={}
                for li in self.prompted_layers:
                    if hasattr(self,"peft_ema"):
                        all_prompts[li]=self.peft_ema[f"di_{li}"]
                    else:
                        all_prompts[li]=self.peft[f"di_{li}"]
            else:
                # NOTE ci only
                if self.deep_prompt_key:
                    similarity_layers=similarity_layers_ci
                else:
                    similarity=similarity_ci
                all_prompts={}
                for li in self.prompted_layers:
                    all_prompts[li]=self.peft[li][:n_seen_ci_episodes*self.select_topk]
            if self.deep_prompt_key:
                batch_select_idx_layers={}
                for li in self.prompted_layers:
                    _, batch_select_idx = torch.topk(similarity_layers[li], k=self.select_topk, dim=1) # B, top_k
                    batch_select_idx_layers[li]=batch_select_idx
            else:
                _, batch_select_idx = torch.topk(similarity, k=self.select_topk, dim=1) # B, top_k
            selected_prompts={}
            for li in self.prompted_layers:
                if self.deep_prompt_key and (not self.training):
                    raw_prompts=torch.stack( [all_prompts[li][bi_select_idx] for bi_select_idx in batch_select_idx_layers[li]])
                else:
                    raw_prompts=torch.stack( [all_prompts[li][bi_select_idx] for bi_select_idx in batch_select_idx])
                selected_prompts[li]=raw_prompts.flatten(1,2).detach()
        
            return selected_prompts,similarity,torch.zeros(images.shape[0],device=images.device)
    def forward(self, batched_inputs):
        images = self.preprocess_image(batched_inputs)
        peft_dict,select_metric,infer_episode=self.select_peft(images)
        vit_features=self.vit.forward_features(images,peft_dict)
        if self.training:
            targets = batched_inputs["targets"].to(self.device)
            ret=self.losses(vit_features,select_metric,targets)
            with torch.no_grad():
                acc=infer_episode.eq(self.cur_episode).sum()/infer_episode.shape[0]
                storage = get_event_storage()
                storage.put_scalar("episode_acc", acc.item())
            if self.cur_episode>0:
                peft_dict,select_metric,infer_episode=self.select_peft_ada(images)
                vit_features=self.vit.forward_features(images,peft_dict)
                targets = batched_inputs["targets"].to(self.device)
                l=self.losses(vit_features,select_metric,targets)["loss_cls"]
                ret["loss_ada_cls"]=l*self.ada_reg_factor
        else:
            all_logits=self.predict(vit_features)
            logits_learned,_=self.get_logits(all_logits,False)
            ret=(infer_episode,logits_learned)
        return ret

