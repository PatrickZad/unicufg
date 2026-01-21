# encoding: utf-8

import torch
from torch import nn

from fastreid.config import configurable
from fastreid.utils.events import get_event_storage
from fastreid.modeling.meta_arch.build import META_ARCH_REGISTRY

from ufgvc.modeling.vits import build_vit

@META_ARCH_REGISTRY.register()
class BaseLearner(nn.Module):

    @configurable
    def __init__(
            self,
            *,
            vit: nn.Module,
            peft: nn.ModuleDict,
            n_episode: int,
            cur_episode: int,
            episode_n_classes,
            pixel_mean,
            pixel_std,
            vis_period,
            loss_kwargs=None
    ):
        """
        NOTE: this interface is experimental.

        Args:
            backbone:
            heads:
            pixel_mean:
            pixel_std:
        """
        super().__init__()
        # vit
        self.vit = vit

        # peft
        self.peft = peft

        self.n_episode=n_episode

        # self.cur_episode= cur_episode
        self.register_buffer("_cur_episode",torch.tensor(cur_episode,dtype=torch.long))

        self.episode_n_classes=episode_n_classes

        self.register_buffer('pixel_mean', torch.Tensor(pixel_mean).view(1, -1, 1, 1), False)
        self.register_buffer('pixel_std', torch.Tensor(pixel_std).view(1, -1, 1, 1), False)
        self.loss_kwargs = loss_kwargs

        self.vis_period=vis_period
    @property
    def cur_episode(self):
        return self._cur_episode.item()
    def load_state_dict(self, *args,**kws):
        param_dict=args[0]
        if "_cur_episode" in param_dict:
            ckpt_episode=param_dict["_cur_episode"]
            if self.cur_episode>ckpt_episode.item():
                param_dict["_cur_episode"]=torch.zeros_like(param_dict["_cur_episode"])+self.cur_episode
        return super().load_state_dict(*args,**kws)

    @classmethod
    def from_config(cls, cfg):
        vit = build_vit(cfg)
        # NOTE reset classifier done in vit build
        # n_cates=sum(cfg.MODEL.HEADS.EPISODE_NUM_CLASSES)
        # new_cls=nn.Linear(vit.embed_dim,n_cates,device=vit.pos_embed.device)
        # trunc_normal_(new_cls.weight, std=.02)
        # if new_cls.bias is not None:
        #     nn.init.zeros_(new_cls.bias)
        # vit.head=new_cls
        peft = cls._build_peft(vit,cfg)
        return {
            'vit': vit,
            'peft': peft,
            'n_episode': cfg.N_EPISODE, # added by training script
            'cur_episode': cfg.CURRENT_EPISODE, # added by training script
            'episode_n_classes': cfg.MODEL.HEADS.EPISODE_NUM_CLASSES,
            'pixel_mean': cfg.MODEL.PIXEL_MEAN,
            'pixel_std': cfg.MODEL.PIXEL_STD,
            'loss_kwargs':
                {
                    # loss name
                    'loss_names': cfg.MODEL.LOSSES.NAME,

                    # loss hyperparameters
                    'ce': {
                        'eps': cfg.MODEL.LOSSES.CE.EPSILON,
                        'alpha': cfg.MODEL.LOSSES.CE.ALPHA,
                        'scale': cfg.MODEL.LOSSES.CE.SCALE
                    },
                    'tri': {
                        'margin': cfg.MODEL.LOSSES.TRI.MARGIN,
                        'norm_feat': cfg.MODEL.LOSSES.TRI.NORM_FEAT,
                        'hard_mining': cfg.MODEL.LOSSES.TRI.HARD_MINING,
                        'scale': cfg.MODEL.LOSSES.TRI.SCALE
                    },
                    'circle': {
                        'margin': cfg.MODEL.LOSSES.CIRCLE.MARGIN,
                        'gamma': cfg.MODEL.LOSSES.CIRCLE.GAMMA,
                        'scale': cfg.MODEL.LOSSES.CIRCLE.SCALE
                    },
                    'cosface': {
                        'margin': cfg.MODEL.LOSSES.COSFACE.MARGIN,
                        'gamma': cfg.MODEL.LOSSES.COSFACE.GAMMA,
                        'scale': cfg.MODEL.LOSSES.COSFACE.SCALE
                    }
                },
            "vis_period":cfg.VIS_PERIOD
        }

    @property
    def device(self):
        return self.pixel_mean.device
    @classmethod
    def _build_peft(cls,vit_model,cfg):
        raise NotImplementedError
    def preprocess_image(self, batched_inputs):
        """
        Normalize and batch the input images.
        """
        if isinstance(batched_inputs, dict):
            images = batched_inputs['images'].to(self.device)
        elif isinstance(batched_inputs, torch.Tensor):
            images = batched_inputs.to(self.device)
        else:
            raise TypeError("batched_inputs must be dict or torch.Tensor, but get {}".format(type(batched_inputs)))

        images.sub_(self.pixel_mean).div_(self.pixel_std)
        return images
    def select_peft(self,images):
        raise NotImplementedError
    def losses(self,vit_features,select_metric,gt_labels):
        raise NotImplementedError
    def predict(self,vit_features):
        raise NotImplementedError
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
            logits_learned=all_logits[:,:sum(self.episode_n_classes[:self.cur_episode+1])]
            ret=(infer_episode,logits_learned)
        return ret
    def before_train(self):
        pass
    def after_train(self):
        pass
    def before_epoch(self):
        pass
    def after_epoch(self):
        pass
    def before_step(self):
        pass
    def after_step(self):
        pass