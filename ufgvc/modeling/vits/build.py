from fastreid.utils.registry import Registry
from typing import Tuple

VIT_REGISTRY = Registry("ViT")
VIT_REGISTRY.__doc__ = """
Registry for ViTs.
"""
def split_model_name_tag(model_name: str, no_tag: str = '') -> Tuple[str, str]:
    model_name, *tag_list = model_name.split('.', 1)
    tag = tag_list[0] if tag_list else no_tag
    return model_name, tag

def build_vit(cfg,img_size=None):
    vit_cfg=cfg.MODEL.VIT
    vit_name = vit_cfg.NAME
    if img_size is None:
        if cfg.INPUT.CROP.ENABLED:
            input_size=cfg.INPUT.CROP.SIZE
        else:
            input_size=cfg.INPUT.SIZE_TRAIN
    else:
        input_size=img_size
    if len(input_size)==1:
        input_size=input_size[0]
    n_classes=sum(cfg.MODEL.HEADS.EPISODE_NUM_CLASSES)
    vit_name, pretrained_tag = split_model_name_tag(vit_name)
    vit = VIT_REGISTRY.get(vit_name)(pretrained=vit_cfg.PRETRAIN,pretrained_cfg=pretrained_tag,img_size=input_size,num_classes=n_classes,global_pool=vit_cfg.GLOBAL_POOL,drop_rate=vit_cfg.DROP_RATE,attn_drop_rate=vit_cfg.ATTN_DROP_RATE,drop_path_rate=vit_cfg.DROP_PATH_RATE)
    if cfg.MODEL.VIT.GRAD_CHECKPOINT:
        vit.set_grad_checkpointing()
    return vit