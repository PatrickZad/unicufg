import math
from typing import Optional, Type, Union, Tuple
import copy

import torch
import torch.nn as nn
import torch.nn.functional as tF

from fastreid.config import configurable
from fastreid.modeling.meta_arch.build import META_ARCH_REGISTRY
from .base import BaseLearner

@META_ARCH_REGISTRY.register()
class LaePrompt(BaseLearner):
    @configurable
    def __init__(
            self,
            prompted_layers,
            ema_decay,
            ema_num,
            clas_rep_type,
            out_prompt_len,
            *args,**kws
    ):
        super().__init__(*args,**kws)
        self.prompted_layers=prompted_layers

        self.clas_rep_type=clas_rep_type
        self.out_prompt_len=out_prompt_len

        self.ema_decay=ema_decay
        
        self.ema_peft_list=nn.ModuleList([copy.deepcopy(self.peft) for _ in range(ema_num)])

        # NOTE classification head is created and initialized in ViT
        # freeze parameters
        kwords=['blocks', 'patch_embed', 'cls_token', 'norm', 'pos_embed']
        for n,p in self.vit.named_parameters():
            if n.startswith(tuple(kwords)):
                p.requires_grad = False
    @classmethod
    def from_config(cls, cfg):
        ret=super(LaePrompt,cls).from_config(cfg)
        ret["prompted_layers"]=[f"layer{i}" for i in cfg.MODEL.PROMPT.LAE.PROMPTED_LAYERS]
        ret["clas_rep_type"]=cfg.MODEL.PROMPT.LAE.REPRESENTATION_TYPE
        ret["out_prompt_len"]=cfg.MODEL.PROMPT.LAE.PROMPT_LENTH
        ret["ema_decay"]=cfg.MODEL.PROMPT.LAE.EMA_DECAY
        ret["ema_num"]=cfg.MODEL.PROMPT.LAE.EMA_NUM
        return ret

    @classmethod
    def _build_peft(cls,vit_model,cfg):
        feat_dim=vit_model.num_features
        component_len=cfg.MODEL.PROMPT.LAE.PROMPT_LENTH

        peft_dict={}

        for li in cfg.MODEL.PROMPT.LAE.PROMPTED_LAYERS:
            li_prompts=nn.Parameter(torch.randn((component_len,feat_dim)))
            nn.init.uniform_(li_prompts, -1, 1)
            peft_dict[f"layer{li}"]=li_prompts
            peft_dict[f"layer{li}_scale"]=nn.Parameter(torch.tensor(1.0))
        return nn.ParameterDict(peft_dict)

    def before_train(self):
        if self.cur_episode>0 and self.cur_episode<=len(self.ema_peft_list):
            self.ema_peft_list[self.cur_episode-1]=copy.deepcopy(self.peft)
            self.ema_peft_list[self.cur_episode-1].eval()
    def after_step(self):
        if self.cur_episode>0:
            with torch.no_grad():
                for idx, ema in enumerate(reversed(self.ema_peft_list)):
                    if idx == 0:
                        # latest
                        for ema_v, model_v in zip(ema.state_dict().values(), self.peft.state_dict().values()):
                            ema_v.copy_(self.ema_decay*ema_v+(1-self.ema_decay)*model_v)
                    else:
                        ema.update(self.pets_emas[idx - 1])
                        # before
                        for ema_v, model_v in zip(ema.state_dict().values(), self.ema_peft_list[idx-1].state_dict().values()):
                                ema_v.copy_(self.ema_decay*ema_v+(1-self.ema_decay)*model_v)
                
    def select_peft(self,images):
        bs=images.shape[0]
        selected_prompts={}
        for pli in self.prompted_layers:
            selected_prompts[pli]=(self.peft[pli]*self.peft[f"{pli}_scale"].unsqueeze(-1)).unsqueeze(0).expand(bs,-1,-1)
        return selected_prompts,torch.tensor(0,device=images.device),torch.zeros(images.shape[0],device=images.device)
    def select_ema_peft(self,images,ema_i):
        bs=images.shape[0]
        selected_prompts={}
        for pli in self.prompted_layers:
            selected_prompts[pli]=(self.ema_peft_list[ema_i][pli]*self.ema_peft_list[ema_i][f"{pli}_scale"]).unsqueeze(0).expand(bs,-1,-1)
        return selected_prompts,torch.tensor(0,device=images.device),torch.zeros(images.shape[0],device=images.device)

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
            ret=super().forward(batched_inputs)
        else:
            images = self.preprocess_image(batched_inputs)
            # online peft
            peft_dict,_,infer_episode=self.select_peft(images)
            vit_features=self.vit.forward_features(images,peft_dict)
            all_logits=self.predict(vit_features)
            logits_learned=all_logits[:,:sum(self.episode_n_classes[:self.cur_episode+1])]
            # ema peft
            logits_learned=[tF.softmax(logits_learned,dim=-1)]
            for ei in range(self.cur_episode):
                if ei < len(self.ema_peft_list):
                    peft_dict,_,_=self.select_ema_peft(images,ei)
                    vit_features=self.vit.forward_features(images,peft_dict)
                    all_logits=self.predict(vit_features)
                    logits_ema=all_logits[:,:sum(self.episode_n_classes[:self.cur_episode+1])]
                    logits_learned.append(tF.softmax(logits_ema,dim=-1))
            logits_learned=torch.stack(logits_learned,dim=-1).max(dim=-1)[0]
            ret=(infer_episode,logits_learned)
        return ret

@META_ARCH_REGISTRY.register()
class LaePrefix(LaePrompt):
    @classmethod
    def from_config(cls, cfg):
        ret=super(LaePrefix,cls).from_config(cfg)
        ret["out_prompt_len"]=0
        return ret
    @classmethod
    def _build_peft(cls,vit_model,cfg):
        feat_dim=vit_model.num_features
        component_len=cfg.MODEL.PROMPT.LAE.PROMPT_LENTH

        peft_dict={}

        for li in cfg.MODEL.PROMPT.LAE.PROMPTED_LAYERS:
            li_prompts=nn.Parameter(torch.randn((component_len,feat_dim)))
            nn.init.uniform_(li_prompts, -1, 1)
            peft_dict[f"layer{li}"]=li_prompts
            peft_dict[f"layer{li}_scale"]=nn.Parameter(torch.ones((2,1)))
        return nn.ParameterDict(peft_dict)
    def select_peft(self,images):
        bs=images.shape[0]
        selected_prompts={}
        for pli in self.prompted_layers:
            prompts=self.peft[pli]
            n_prefix=prompts.shape[0]//2
            scale=self.peft[f"{pli}_scale"].expand(2,n_prefix).flatten().unsqueeze(-1)
            for _ in prompts.shape[:-2]:
                scale=scale.unsqueeze(0)
            selected_prompts[pli]=(prompts*scale).unsqueeze(0).expand(bs,-1,-1)
        return selected_prompts,torch.tensor(0,device=images.device),torch.zeros(images.shape[0],device=images.device)
    def select_ema_peft(self,images,ema_i):
        bs=images.shape[0]
        selected_prompts={}
        for pli in self.prompted_layers:
            prompts=self.ema_peft_list[ema_i][pli]
            n_prefix=prompts.shape[0]//2
            scale=self.ema_peft_list[ema_i][f"{pli}_scale"].expand(2,n_prefix).flatten().unsqueeze(-1)
            for _ in prompts.shape[:-2]:
                scale=scale.unsqueeze(0)
            selected_prompts[pli]=(prompts*scale).unsqueeze(0).expand(bs,-1,-1)
        return selected_prompts,torch.tensor(0,device=images.device),torch.zeros(images.shape[0],device=images.device)

@META_ARCH_REGISTRY.register()
class LaeAdapter(LaePrompt):
    @configurable
    def __init__(
            self,
            prompted_layers_mlp,
            *args,**kws
    ):
        super().__init__(*args,**kws)
        self.prompted_layers_mlp=prompted_layers_mlp
    @classmethod
    def from_config(cls, cfg):
        ret=super(LaePrompt,cls).from_config(cfg)
        ret["prompted_layers"]=[f"layer{i}" for i in cfg.MODEL.ADAPTER.LAE.ATTN_ADAPTED_LAYERS]
        ret["prompted_layers_mlp"]=[f"layer{i}" for i in cfg.MODEL.ADAPTER.LAE.MLP_ADAPTED_LAYERS]
        ret["clas_rep_type"]=cfg.MODEL.ADAPTER.LAE.REPRESENTATION_TYPE
        ret["out_prompt_len"]=0
        ret["ema_decay"]=cfg.MODEL.ADAPTER.LAE.EMA_DECAY
        ret["ema_num"]=cfg.MODEL.ADAPTER.LAE.EMA_NUM
        return ret
    @classmethod
    def _build_peft(cls,vit_model,cfg):
        feat_dim=vit_model.num_features
        peft_dict={}

        for li in cfg.MODEL.ADAPTER.LAE.ATTN_ADAPTED_LAYERS:
            li_adapter=Adapter(feat_dim,cfg.MODEL.ADAPTER.LAE.HIDDEN_DIM,cfg.MODEL.ADAPTER.LAE.ADAPT_MODE)
            peft_dict[f"layer{li}_attn"]=li_adapter
        for li in cfg.MODEL.ADAPTER.LAE.MLP_ADAPTED_LAYERS:
            li_adapter=Adapter(feat_dim,cfg.MODEL.ADAPTER.LAE.HIDDEN_DIM,cfg.MODEL.ADAPTER.LAE.ADAPT_MODE)
            peft_dict[f"layer{li}_mlp"]=li_adapter
        return nn.ParameterDict(peft_dict)
    def select_peft(self,images):
        selected_adapters={}
        for pli in self.prompted_layers:
            selected_adapters[f"{pli}_attn"]=self.peft[f"{pli}_attn"]
        for pli in self.prompted_layers_mlp:
            selected_adapters[f"{pli}_mlp"]=self.peft[f"{pli}_mlp"]
        return selected_adapters,torch.tensor(0,device=images.device),torch.zeros(images.shape[0],device=images.device)
    def select_ema_peft(self,images,ema_i):
        selected_adapters={}
        for pli in self.prompted_layers:
            selected_adapters[f"{pli}_attn"]=self.ema_peft_list[ema_i][f"{pli}_attn"]
        for pli in self.prompted_layers_mlp:
            selected_adapters[f"{pli}_mlp"]=self.ema_peft_list[ema_i][f"{pli}_mlp"]
        return selected_adapters,torch.tensor(0,device=images.device),torch.zeros(images.shape[0],device=images.device)

@META_ARCH_REGISTRY.register()
class LaeLora(LaePrompt):
    @configurable
    def __init__(
            self,
            kv_only,
            *args,**kws
    ):
        super().__init__(*args,**kws)
        self.kv_only=kv_only
    @classmethod
    def from_config(cls, cfg):
        ret=super(LaePrompt,cls).from_config(cfg)
        ret["prompted_layers"]=[f"layer{i}" for i in cfg.MODEL.LORA.LAE.ADAPTED_LAYERS]
        ret["clas_rep_type"]=cfg.MODEL.LORA.LAE.REPRESENTATION_TYPE
        ret["out_prompt_len"]=0
        ret["ema_decay"]=cfg.MODEL.LORA.LAE.EMA_DECAY
        ret["ema_num"]=cfg.MODEL.LORA.LAE.EMA_NUM
        ret["kv_only"]=cfg.MODEL.LORA.LAE.KV_ONLY
        return ret
    @classmethod
    def _build_peft(cls,vit_model,cfg):
        feat_dim=vit_model.num_features
        peft_dict={}

        for li in cfg.MODEL.LORA.LAE.ADAPTED_LAYERS:
            if cfg.MODEL.LORA.LAE.KV_ONLY:
                mat_A=nn.Parameter(torch.zeros((cfg.MODEL.LORA.LAE.RANK, feat_dim*2)))
                mat_B=nn.Parameter(torch.zeros((feat_dim*2,cfg.MODEL.LORA.LAE.RANK)))

                nn.init.kaiming_uniform_(mat_A, a=math.sqrt(5))
                nn.init.zeros_(mat_B)

                peft_dict[f"layer{li}_A"]=mat_A
                peft_dict[f"layer{li}_B"]=mat_B
                peft_dict[f"layer{li}_scale"]=nn.Parameter(torch.ones((2,1)))
            else:
                mat_A=nn.Parameter(torch.zeros((cfg.MODEL.LORA.LAE.RANK, feat_dim*3)))
                mat_B=nn.Parameter(torch.zeros((feat_dim*3,cfg.MODEL.LORA.LAE.RANK)))

                nn.init.kaiming_uniform_(mat_A, a=math.sqrt(5))
                nn.init.zeros_(mat_B)

                peft_dict[f"layer{li}_A"]=mat_A
                peft_dict[f"layer{li}_B"]=mat_B
                peft_dict[f"layer{li}_scale"]=nn.Parameter(torch.tensor(1.0))
        return nn.ParameterDict(peft_dict)
    def select_peft(self,images):
        selected_loras={}
        for pli in self.prompted_layers:
            mat_A=self.peft[f"{pli}_A"]
            mat_B=self.peft[f"{pli}_B"]
            scale=self.peft[f"{pli}_scale"]
            if self.kv_only:
                mat_A_K,mat_A_V=torch.split(mat_A,mat_A.shape[1]//2,dim=1)
                mat_B_K,mat_B_V=torch.split(mat_B,mat_B.shape[0]//2,dim=0)
                weight_K,weight_V=mat_B_K@mat_A_K,mat_B_V@mat_A_V
                weight_Q=torch.zeros_like(weight_K)
                weight_KV=torch.cat([weight_K,weight_V],dim=0)
                scale=self.peft[f"{pli}_scale"].expand(2,weight_K.shape[0]).flatten().unsqueeze(-1)
                weight_KV=weight_KV*scale
                weight=torch.cat([weight_Q,weight_KV],dim=0)
            else:
                weight=mat_B@mat_A*scale
            selected_loras[pli]=weight
        return selected_loras,torch.tensor(0,device=images.device),torch.zeros(images.shape[0],device=images.device)
    def select_ema_peft(self,images,ema_i):
        selected_loras={}
        for pli in self.prompted_layers:
            mat_A=self.ema_peft_list[ema_i][f"{pli}_A"]
            mat_B=self.ema_peft_list[ema_i][f"{pli}_B"]
            scale=self.ema_peft_list[ema_i][f"{pli}_scale"]
            if self.kv_only:
                mat_A_K,mat_A_V=torch.split(mat_A,mat_A.shape[1]//2,dim=1)
                mat_B_K,mat_B_V=torch.split(mat_B,mat_B.shape[0]//2,dim=0)
                weight_K,weight_V=mat_B_K@mat_A_K,mat_B_V@mat_A_V
                weight_Q=torch.zeros_like(weight_K)
                weight_KV=torch.cat([weight_K,weight_V],dim=0)
                scale=self.ema_peft_list[ema_i][f"{pli}_scale"].expand(2,weight_K.shape[0]).flatten().unsqueeze(-1)
                weight_KV=weight_KV*scale
                weight=torch.cat([weight_Q,weight_KV],dim=0)
            else:
                weight=mat_B@mat_A*scale
            selected_loras[pli]=weight
        return selected_loras,torch.tensor(0,device=images.device),torch.zeros(images.shape[0],device=images.device)

@META_ARCH_REGISTRY.register()
class DomainLaeLora(LaeLora):
    def losses(self,vit_features,select_metric,gt_labels):
        cls_logits=self.predict(vit_features)
        losses={}
        ce_kws=self.loss_kwargs.get('ce')
        losses["loss_cls"]=tF.cross_entropy(cls_logits,gt_labels,label_smoothing=ce_kws.get('eps'))*ce_kws.get('scale')
        losses["loss_prompt"]=torch.tensor(0,dtype=cls_logits.dtype,device=cls_logits.device)
        return losses


@META_ARCH_REGISTRY.register()
class LaeLoraMixI(LaeLora):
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
        ret=super(LaeLoraMixI,cls).from_config(cfg)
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
            # ema peft
            logits_learned=[tF.softmax(logits_learned,dim=-1)]
            for ei in range(self.cur_episode):
                if ei < len(self.ema_peft_list):
                    peft_dict,_,_=self.select_ema_peft(images,ei)
                    vit_features=self.vit.forward_features(images,peft_dict)
                    all_logits=self.predict(vit_features)
                    logits_ema,_=self.get_logits(all_logits)
                    logits_learned.append(tF.softmax(logits_ema,dim=-1))
            logits_learned=torch.stack(logits_learned,dim=-1).max(dim=-1)[0]
            ret=(infer_episode,logits_learned)
        return ret

class Scaler(nn.Module):
    def __init__(self, scale: Optional[float] = None):
        super().__init__()

        if scale is None:
            self.register_parameter("scale", nn.Parameter(torch.tensor(1.0)))
        else:
            self.scale = scale

    def forward(self, input):
        return input * self.scale

    def extra_repr(self):
        learnable = isinstance(self.scale, nn.Parameter)
        return f"scale={self.scale.item():.4f}, learnable={learnable}"

class Adapter(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        down_sample: Union[float, int] = 5,
        mode: str = "parallel",  # enum before, after, parallel
        scale: Optional[float] = None,
        act_layer: Type[nn.Module] = nn.GELU,
    ):
        super().__init__()

        assert mode in ["before", "after", "parallel"], f"Unknown mode {mode}"

        hidden_dim = down_sample
        if isinstance(down_sample, float):
            hidden_dim = int(embed_dim * down_sample)

        self.layer = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            act_layer(),
            nn.Linear(hidden_dim, embed_dim),
            Scaler(scale),
        )
        self.register_buffer("mode_n",torch.tensor({"parallel":0,"before":1,"after":2}[mode],dtype=torch.long))

        self.reset_parameters()
    
    @property
    def mode(self):
        return {0:"parallel",1:"before",2:"after"}[self.mode_n.item()]

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.layer[0].weight, a=math.sqrt(5))
        nn.init.zeros_(self.layer[0].bias)
        nn.init.zeros_(self.layer[2].weight)
        nn.init.zeros_(self.layer[2].bias)

    def forward(self, x):
        return self.layer(x)

class LinearLoRA(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        rank: int = 5,
        scale: Optional[float] = None,
    ):
        super().__init__()

        assert rank > 0

        self.lora_A = nn.Parameter(torch.zeros((rank, in_features)))
        self.lora_B = nn.Parameter(torch.zeros((out_features, rank)))
        self.scale = Scaler(scale)
        self.reset_parameters()

    def reset_parameters(self):
        # initialize A the same way as the default for nn.Linear and B to zero
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, module: nn.Linear, input: torch.Tensor):
        weight = self.lora_B @ self.lora_A
        output = tF.linear(input, module.weight + weight, module.bias)
        return output


class KVLoRA(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        rank: Union[int, Tuple[int]] = 5,
        scale: Union[None, float, Tuple[float, float]] = None,
    ):
        super().__init__()

        assert rank > 0

        self.lora_A = nn.ParameterList(
            [nn.Parameter(torch.zeros((rank, in_features))) for _ in range(2)]
        )
        self.lora_B = nn.ParameterList(
            [nn.Parameter(torch.zeros((out_features, rank))) for _ in range(2)]
        )

        if not isinstance(scale, tuple):
            scale = (scale, scale)
        self.scale = nn.ModuleList([Scaler(scale[0]), Scaler(scale[1])])

        self.reset_parameters()

    def reset_parameters(self):
        # initialize A the same way as the default for nn.Linear and B to zero
        for i in range(2):
            nn.init.kaiming_uniform_(self.lora_A[i], a=math.sqrt(5))
            nn.init.zeros_(self.lora_B[i])

    def forward(self, module: nn.Linear, input: torch.Tensor):
        items = zip(self.scale, self.lora_A, self.lora_B)
        weight = torch.cat([s(B @ A) for s, A, B in items], dim=0)
        zeros = torch.zeros_like(module.weight)[: -weight.shape[0]]
        weight = torch.cat([zeros, weight], dim=0)
        output = tF.linear(input, module.weight + weight, module.bias)
        return output
