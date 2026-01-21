from ufgvc.data.datasets.soy_ageing import *
from ufgvc.data.datasets.soy_gene import *
from ufgvc.data.datasets.soy_local import *
from ufgvc.data.datasets.soy_global import *
from ufgvc.data.datasets.cifar100 import *
from ufgvc.data.dataseqs import DATASEQ_REGISTRY

@DATASEQ_REGISTRY.register()
def soy_ageing_sequence():
    return ["SoyAgeingR1","SoyAgeingR3","SoyAgeingR4","SoyAgeingR5","SoyAgeingR6"]

@DATASEQ_REGISTRY.register()
def soy_ageing_joint():
    return ["SoyAgeingAll",]

@DATASEQ_REGISTRY.register()
def soy_gene_ageing_sequence():
    return ["SoyGeneT1","SoyGeneT2","SoyAgeingMix","SoyGeneT3","SoyGeneT4","SoyGeneT5"]

@DATASEQ_REGISTRY.register()
def soy_gene_ageing_intermix_sequence():
    return ["SoyGeneT1","SoyAgeingR1","SoyGeneT2","SoyAgeingR3","SoyGeneT3","SoyAgeingR4","SoyGeneT4","SoyAgeingR5","SoyGeneT5","SoyAgeingR6"]

@DATASEQ_REGISTRY.register()
def soy_gamixhalf_sequence():
    return ["SoyGeneT1","SoyAgeingR1","SoyGeneT2","SoyAgeingR3","SoyGeneT3","SoyAgeingR4"]

@DATASEQ_REGISTRY.register()
def soy_gene_joint():
    return ["SoyGeneAll",]

@DATASEQ_REGISTRY.register()
def soy_global_joint():
    return ["SoyGlobalAll",]

@DATASEQ_REGISTRY.register()
def soy_gene_sequence():
    return ["SoyGeneT1","SoyGeneT2","SoyGeneT3","SoyGeneT4","SoyGeneT5"]

@DATASEQ_REGISTRY.register()
def cifar100_sequence():
    return ["Cifar100T1","Cifar100T2","Cifar100T3","Cifar100T4","Cifar100T5"]

@DATASEQ_REGISTRY.register()
def soy_global_local_sequence():
    return ["SoyGlobalT1","SoyGlobalT2","SoyGlobalT3","SoyGlobalT4","SoyLocal","SoyGlobalT5","SoyGlobalT6","SoyGlobalT7","SoyGlobalT8","SoyGlobalT9"]

@DATASEQ_REGISTRY.register()
def soy_global_sequence():
    return ["SoyGlobalT1","SoyGlobalT2","SoyGlobalT3","SoyGlobalT4","SoyGlobalT5","SoyGlobalT6","SoyGlobalT7","SoyGlobalT8","SoyGlobalT9"]
