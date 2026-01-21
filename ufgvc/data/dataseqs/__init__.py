from fastreid.utils.registry import Registry

DATASEQ_REGISTRY = Registry("DATASEQ")
DATASEQ_REGISTRY.__doc__ = """
Registry for data sequence
It must returns a list of :class:`ImageDataset`.
"""
from .dataseqs import *