# encoding: utf-8

import torch
from torch import nn
import torch.nn.functional as tF

from fastreid.config import configurable
from fastreid.modeling.meta_arch.build import META_ARCH_REGISTRY

import copy
from .l2p import MaskL2P
# NOTE make each component composed by k&v prompts
@META_ARCH_REGISTRY.register()
class DualPrompt(MaskL2P):
    @configurable
    def __init__(
            self,
            g_prompted_layers,
            *args,**kws
    ):
        super().__init__(*args,**kws)
        self.g_prompted_layers=g_prompted_layers
    @classmethod
    def from_config(cls, cfg):
        ret=super(MaskL2P,cls).from_config(cfg)
        ret["select_topk"]=cfg.MODEL.PROMPT.DUAL_PROMPT.TOP_K
        inter=set(cfg.MODEL.PROMPT.DUAL_PROMPT.PROMPTED_LAYERS) & set(cfg.MODEL.PROMPT.DUAL_PROMPT.G_PROMPTED_LAYERS)
        assert len(inter)==0, "Overlapped E and G layer(s) {} are not supported!".format(inter)
        ret["prompted_layers"]=[f"layer{i}" for i in cfg.MODEL.PROMPT.DUAL_PROMPT.PROMPTED_LAYERS]
        ret["g_prompted_layers"]=[f"layer{i}" for i in cfg.MODEL.PROMPT.DUAL_PROMPT.G_PROMPTED_LAYERS]
        ret["deep_prompt_key"]=cfg.MODEL.PROMPT.DUAL_PROMPT.DEEP_PROMPT_KEY
        ret["clas_rep_type"]=cfg.MODEL.PROMPT.DUAL_PROMPT.REPRESENTATION_TYPE
        ret["out_prompt_len"]=cfg.MODEL.PROMPT.DUAL_PROMPT.TOP_K*cfg.MODEL.PROMPT.DUAL_PROMPT.COMPONENT_LENTH
        ret["reg_factor"]=cfg.MODEL.PROMPT.DUAL_PROMPT.REGULARIZE_FACTOR
        ret["vote_select"]=cfg.MODEL.PROMPT.DUAL_PROMPT.VOTING and cfg.MODEL.PROMPT.DUAL_PROMPT.TOP_K > 1
        ret["transfer_prompt_keys"]=cfg.MODEL.PROMPT.DUAL_PROMPT.TRANSFER_PROMPT_KEYS
        ret["transfer_prompts"]=cfg.MODEL.PROMPT.DUAL_PROMPT.TRANSFER_PROMPTS
        return ret

    @classmethod
    def _build_peft(cls,vit_model,cfg):
        feat_dim=vit_model.num_features
        n_components=cfg.MODEL.PROMPT.DUAL_PROMPT.N_COMPONENTS
        component_len=cfg.MODEL.PROMPT.DUAL_PROMPT.COMPONENT_LENTH
        assert component_len%2==0, "a component must be able to be equally divided into k & v prompts to be compatible with PreT"
        deep_keys=cfg.MODEL.PROMPT.DUAL_PROMPT.DEEP_PROMPT_KEY

        peft_dict={}
        
        prompt_keys=nn.Parameter(torch.randn((n_components,feat_dim)))
        if not deep_keys:
            nn.init.uniform_(prompt_keys, -1, 1)
            peft_dict["prompt_keys"]=prompt_keys

        for li in cfg.MODEL.PROMPT.DUAL_PROMPT.PROMPTED_LAYERS:
            li_prompts=nn.Parameter(torch.randn((n_components,component_len,feat_dim)))
            nn.init.uniform_(li_prompts, -1, 1)
            peft_dict[f"layer{li}"]=li_prompts
            if deep_keys:
                li_prompt_keys=copy.deepcopy(prompt_keys)
                nn.init.uniform_(li_prompt_keys, -1, 1)
                peft_dict[f"prompt_keys_layer{li}"]=li_prompt_keys
        component_len=cfg.MODEL.PROMPT.DUAL_PROMPT.G_COMPONENT_LENTH
        for li in cfg.MODEL.PROMPT.DUAL_PROMPT.G_PROMPTED_LAYERS:
            li_prompts=nn.Parameter(torch.randn((component_len,feat_dim)))
            nn.init.uniform_(li_prompts, -1, 1)
            peft_dict[f"layer{li}"]=li_prompts
        
        return nn.ParameterDict(peft_dict)

    def select_peft(self,images):
        with torch.no_grad():
            self.vit.eval()
            img_embeds=self.vit.forward_features(images)
        self.vit.train()
        img_embeds=img_embeds[:,0]
        if self.deep_prompt_key:
            similarity_layers={}
            for li in self.prompted_layers:
                prompt_keys=self.peft[f"prompt_keys_{li}"]
                keys_norm = tF.normalize(prompt_keys,dim=-1,eps=1e-12)
                img_embeds_norm = tF.normalize(img_embeds,dim=-1,eps=1e-12)
                similarity = torch.matmul(img_embeds_norm, keys_norm.t()) # B x K
                similarity_layers[li]=similarity
        else:
            prompt_keys=self.peft["prompt_keys"][:(self.cur_episode+1)*self.select_topk]

            keys_norm = tF.normalize(prompt_keys,dim=-1,eps=1e-12)
            img_embeds_norm = tF.normalize(img_embeds,dim=-1,eps=1e-12)
            similarity = torch.matmul(img_embeds_norm, keys_norm.t()) # B x K

        if self.training:
            prompt_start = self.cur_episode * self.select_topk
            prompt_end = (self.cur_episode + 1) * self.select_topk
            single_select_idx = torch.arange(prompt_start, prompt_end).to(img_embeds.device)
            batch_select_idx = single_select_idx.unsqueeze(0).expand(img_embeds.shape[0], -1)
            with torch.no_grad():
                # for vis
                if self.deep_prompt_key:
                    similarity=sum(similarity_layers.values())/len(similarity_layers)
                _, sim_select_idx = torch.topk(similarity, k=self.select_topk, dim=1) # B, top_k
                episode_idxs=torch.arange(0,self.n_episode,device=sim_select_idx.device).view(-1,1).expand(-1,self.select_topk).flatten(0,1)
                sim_select_episode=episode_idxs[sim_select_idx]
                episode_infer,_=torch.mode(sim_select_episode,dim=1)
            if self.deep_prompt_key:
                similarity=sum([sim[:,prompt_start:prompt_end] for sim in similarity_layers.values()])/len(similarity_layers)
            else:
                similarity=similarity[:,prompt_start:prompt_end]
        else:
            if self.deep_prompt_key:
                batch_select_idx_layers={}
                episode_idxs=torch.arange(0,self.n_episode,device=images.device).view(-1,1).expand(-1,self.select_topk).flatten(0,1)
                for li in self.prompted_layers:
                    _, batch_select_idx = torch.topk(similarity_layers[li], k=self.select_topk, dim=1) # B, top_k
                    batch_select_episode=episode_idxs[batch_select_idx]
                    episode_infer,_=torch.mode(batch_select_episode,dim=1)
                    if self.vote_select:
                        batch_select_idx =torch.stack([torch.arange(ei*self.select_topk, (ei+1)*self.select_topk) for ei in episode_infer]).to(batch_select_idx.device)
                    batch_select_idx_layers[li]=batch_select_idx

            else:
                _, batch_select_idx = torch.topk(similarity, k=self.select_topk, dim=1) # B, top_k
                episode_idxs=torch.arange(0,self.n_episode,device=batch_select_idx.device).view(-1,1).expand(-1,self.select_topk).flatten(0,1)
                batch_select_episode=episode_idxs[batch_select_idx]
                episode_infer,_=torch.mode(batch_select_episode,dim=1)
                if self.vote_select:
                    batch_select_idx =torch.stack([torch.arange(ei*self.select_topk, (ei+1)*self.select_topk) for ei in episode_infer]).to(batch_select_idx.device)
        selected_prompts={}
        for li in self.prompted_layers:
            if self.deep_prompt_key and (not self.training):
                raw_prompts=torch.stack( [self.peft[li][bi_select_idx] for bi_select_idx in batch_select_idx_layers[li]])
            else:
                raw_prompts=torch.stack( [self.peft[li][bi_select_idx] for bi_select_idx in batch_select_idx])
            len_component=raw_prompts.shape[2]//2
            raw_prompts_1,raw_prompts_2=torch.split(raw_prompts,[len_component,len_component],dim=2)
            prompts_1,prompts_2=raw_prompts_1.flatten(1,2),raw_prompts_2.flatten(1,2)
            selected_prompts[li]=torch.cat([prompts_1,prompts_2],dim=1)
        for gli in self.g_prompted_layers:
            selected_prompts[gli]=self.peft[gli].unsqueeze(0).expand(images.shape[0],-1,-1)
        return selected_prompts,similarity,episode_infer

@META_ARCH_REGISTRY.register()
class DomainDualPrompt(DualPrompt):
    def losses(self,vit_features,select_metric,gt_labels):
        cls_logits=self.predict(vit_features)
        losses={}
        ce_kws=self.loss_kwargs.get('ce')
        losses["loss_cls"]=tF.cross_entropy(cls_logits,gt_labels,label_smoothing=ce_kws.get('eps'))*ce_kws.get('scale')
        select_metric=1-select_metric
        if select_metric.dim()>0:
            select_metric=select_metric.sum()/select_metric.shape[0]
        losses["loss_prompt"]=select_metric*self.reg_factor #NOTE change to cos dist
        return losses

@META_ARCH_REGISTRY.register()
class DualPromptMixI(DualPrompt):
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
        ret=super(DualPromptMixI,cls).from_config(cfg)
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
        else:
            all_logits=self.predict(vit_features)
            logits_learned,_=self.get_logits(all_logits)
            ret=(infer_episode,logits_learned)
        return ret