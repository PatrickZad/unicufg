import fastreid.config as base_cfg

from .defaults import _C

def get_cfg() -> base_cfg.CfgNode:
    """
    Get a copy of the default config.
    Returns:
        a fastreid CfgNode instance.
    """
    return _C.clone()