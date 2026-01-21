# encoding: utf-8
import math
from typing import Optional, Type, Union, Tuple
import copy
import torch
from torch import nn
import torch.nn.functional as tF

from fastreid.config import configurable
from fastreid.modeling.meta_arch.build import META_ARCH_REGISTRY

from .base import BaseLearner

@META_ARCH_REGISTRY.register()
class FixP(BaseLearner):
    @configurable
    def __init__(
            self,
            prompted_layers,
            clas_rep_type,
            out_prompt_len,
            *args,**kws
    ):
        super().__init__(*args,**kws)
        self.prompted_layers=prompted_layers

        self.clas_rep_type=clas_rep_type
        self.out_prompt_len=out_prompt_len

        # NOTE classification head is created and initialized in ViT
        # freeze parameters
        kwords=['blocks', 'patch_embed', 'cls_token', 'norm', 'pos_embed']
        for n,p in self.vit.named_parameters():
            if n.startswith(tuple(kwords)):
                p.requires_grad = False
    @classmethod
    def from_config(cls, cfg):
        ret=super(FixP,cls).from_config(cfg)
        ret["prompted_layers"]=[f"layer{i}" for i in cfg.MODEL.PROMPT.FIX.PROMPTED_LAYERS]
        ret["clas_rep_type"]=cfg.MODEL.PROMPT.FIX.REPRESENTATION_TYPE
        ret["out_prompt_len"]=cfg.MODEL.PROMPT.FIX.COMPONENT_LENTH
        return ret

    @classmethod
    def _build_peft(cls,vit_model,cfg):
        feat_dim=vit_model.num_features
        n_components=1
        component_len=cfg.MODEL.PROMPT.FIX.COMPONENT_LENTH

        peft_dict={}

        for li in cfg.MODEL.PROMPT.FIX.PROMPTED_LAYERS:
            li_prompts=nn.Parameter(torch.randn((n_components,component_len,feat_dim)))
            nn.init.uniform_(li_prompts, -1, 1)
            peft_dict[f"layer{li}"]=li_prompts
        
        return nn.ParameterDict(peft_dict)

    def select_peft(self,images):

        single_select_idx = torch.arange(0, 1).to(images.device)
        batch_select_idx = single_select_idx.unsqueeze(0).expand(images.shape[0], -1)

        selected_prompts={}
        for li in self.prompted_layers:
            raw_prompts=self.peft[li][batch_select_idx]
            selected_prompts[li]=raw_prompts.flatten(1,2)
        
        return selected_prompts,torch.zeros(images.shape[0],device=images.device),torch.zeros(images.shape[0],device=images.device)

    def losses(self,vit_features,select_metric,gt_labels):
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

@META_ARCH_REGISTRY.register()
class DomainFixP(FixP):
    def losses(self,vit_features,select_metric,gt_labels):
        cls_logits=self.predict(vit_features)
        losses={}
        ce_kws=self.loss_kwargs.get('ce')
        losses["loss_cls"]=tF.cross_entropy(cls_logits,gt_labels,label_smoothing=ce_kws.get('eps'))*ce_kws.get('scale')
        losses["loss_prompt"]=torch.tensor(0,dtype=cls_logits.dtype,device=cls_logits.device)
        return losses

@META_ARCH_REGISTRY.register()
class FixAdapter(FixP):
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
        ret=super(FixP,cls).from_config(cfg)
        ret["prompted_layers"]=[f"layer{i}" for i in cfg.MODEL.ADAPTER.FIX.ATTN_ADAPTED_LAYERS]
        ret["prompted_layers_mlp"]=[f"layer{i}" for i in cfg.MODEL.ADAPTER.FIX.MLP_ADAPTED_LAYERS]
        ret["clas_rep_type"]=cfg.MODEL.ADAPTER.FIX.REPRESENTATION_TYPE
        ret["out_prompt_len"]=0
        return ret
    @classmethod
    def _build_peft(cls,vit_model,cfg):
        feat_dim=vit_model.num_features
        peft_dict={}

        for li in cfg.MODEL.ADAPTER.FIX.ATTN_ADAPTED_LAYERS:
            li_adapter=Adapter(feat_dim,cfg.MODEL.ADAPTER.LAE.HIDDEN_DIM,cfg.MODEL.ADAPTER.FIX.ADAPT_MODE)
            peft_dict[f"layer{li}_attn"]=li_adapter
        for li in cfg.MODEL.ADAPTER.FIX.MLP_ADAPTED_LAYERS:
            li_adapter=Adapter(feat_dim,cfg.MODEL.ADAPTER.FIX.HIDDEN_DIM,cfg.MODEL.ADAPTER.FIX.ADAPT_MODE)
            peft_dict[f"layer{li}_mlp"]=li_adapter
        return nn.ParameterDict(peft_dict)
    def select_peft(self,images):
        selected_adapters={}
        for pli in self.prompted_layers:
            selected_adapters[f"{pli}_attn"]=self.peft[f"{pli}_attn"]
        for pli in self.prompted_layers_mlp:
            selected_adapters[f"{pli}_mlp"]=self.peft[f"{pli}_mlp"]
        return selected_adapters,torch.tensor(0,device=images.device),torch.zeros(images.shape[0],device=images.device)

@META_ARCH_REGISTRY.register()
class FixLora(FixP):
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
        ret=super(FixP,cls).from_config(cfg)
        ret["prompted_layers"]=[f"layer{i}" for i in cfg.MODEL.LORA.FIX.ADAPTED_LAYERS]
        ret["clas_rep_type"]=cfg.MODEL.LORA.FIX.REPRESENTATION_TYPE
        ret["out_prompt_len"]=0
        ret["kv_only"]=cfg.MODEL.LORA.FIX.KV_ONLY
        return ret
    @classmethod
    def _build_peft(cls,vit_model,cfg):
        feat_dim=vit_model.num_features
        peft_dict={}

        for li in cfg.MODEL.LORA.FIX.ADAPTED_LAYERS:
            if cfg.MODEL.LORA.FIX.KV_ONLY:
                mat_A=nn.Parameter(torch.zeros((cfg.MODEL.LORA.FIX.RANK, feat_dim*2)))
                mat_B=nn.Parameter(torch.zeros((feat_dim*2,cfg.MODEL.LORA.FIX.RANK)))

                nn.init.kaiming_uniform_(mat_A, a=math.sqrt(5))
                nn.init.zeros_(mat_B)

                peft_dict[f"layer{li}_A"]=mat_A
                peft_dict[f"layer{li}_B"]=mat_B
                peft_dict[f"layer{li}_scale"]=nn.Parameter(torch.ones((2,1)))
            else:
                mat_A=nn.Parameter(torch.zeros((cfg.MODEL.LORA.FIX.RANK, feat_dim*3)))
                mat_B=nn.Parameter(torch.zeros((feat_dim*3,cfg.MODEL.LORA.FIX.RANK)))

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
