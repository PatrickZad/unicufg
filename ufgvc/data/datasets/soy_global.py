import glob
import os
import math

from fastreid.data.datasets import DATASET_REGISTRY
from fastreid.data.datasets.bases import ImageDataset

__all__ = ["SoyGlobalT1","SoyGlobalT2","SoyGlobalT3","SoyGlobalT4","SoyGlobalT5","SoyGlobalT6","SoyGlobalT7","SoyGlobalT8","SoyGlobalT9"]
class SoyGlobalBase(ImageDataset):
    dataset_dir = 'SoyGlobal/ImgFolder'
    dataset_name = "SoyGlobalBase"
    subset_id=0
    task_width=math.ceil(1938/9)

    def __init__(self, root='Data', **kwargs):
        self.root = root
        self.dataset_dir = os.path.join(self.root, self.dataset_dir)
        train_dir = os.path.join(self.dataset_dir, "train")
        val_dir = os.path.join(self.dataset_dir, "test")

        required_files = [
            self.dataset_dir,
            train_dir,
            val_dir,
        ]
        self.check_before_run(required_files)

        train = self.process_dir(train_dir)
        val = self.process_dir(val_dir)

        super().__init__(train, val, [], **kwargs)

    def process_dir(self, data_dir):
        data = []
        all_dirs = [d.name for d in os.scandir(data_dir) if d.is_dir()]
        task_dir_names=[str(i) for i in range(self.task_width*(self.subset_id-1)+1,self.task_width*self.subset_id+1)]
        for dir_name in all_dirs:
            if dir_name not in task_dir_names:
                continue
            all_imgs = glob.glob(os.path.join(data_dir, dir_name, "*.png"))
            for img_name in all_imgs:
                data.append([img_name, dir_name, '0'])
        return data

@DATASET_REGISTRY.register()
class SoyGlobalAll(ImageDataset):
    dataset_dir = 'SoyGlobal/ImgFolder'
    dataset_name = "SoyGlobalBase"
    subset_id=1
    task_width=1938
    def __init__(self, root='Data', **kwargs):
        self.root = root
        self.dataset_dir = os.path.join(self.root, self.dataset_dir)
        train_dir = os.path.join(self.dataset_dir, "train")
        val_dir = os.path.join(self.dataset_dir, "test")

        required_files = [
            self.dataset_dir,
            train_dir,
            val_dir,
        ]
        self.check_before_run(required_files)

        train = self.process_dir(train_dir)
        val = self.process_dir(val_dir)

        super().__init__(train, val, [], **kwargs)

    def process_dir(self, data_dir):
        data = []
        all_dirs = [d.name for d in os.scandir(data_dir) if d.is_dir()]
        task_dir_names=[str(i) for i in range(self.task_width*(self.subset_id-1)+1,self.task_width*self.subset_id+1)]
        for dir_name in all_dirs:
            if dir_name not in task_dir_names:
                continue
            all_imgs = glob.glob(os.path.join(data_dir, dir_name, "*.png"))
            for img_name in all_imgs:
                data.append([img_name, dir_name, '0'])
        return data

@DATASET_REGISTRY.register()
class SoyGlobalT1(SoyGlobalBase):
    dataset_name = "SoyGlobalT1"
    subset_id=1

@DATASET_REGISTRY.register()
class SoyGlobalT2(SoyGlobalBase):
    dataset_name = "SoyGlobalT2"
    subset_id=2

@DATASET_REGISTRY.register()
class SoyGlobalT3(SoyGlobalBase):
    dataset_name = "SoyGlobalT3"
    subset_id=3

@DATASET_REGISTRY.register()
class SoyGlobalT4(SoyGlobalBase):
    dataset_name = "SoyGlobalT4"
    subset_id=4

@DATASET_REGISTRY.register()
class SoyGlobalT5(SoyGlobalBase):
    dataset_name = "SoyGlobalT5"
    subset_id=5

@DATASET_REGISTRY.register()
class SoyGlobalT6(SoyGlobalBase):
    dataset_name = "SoyGlobalT6"
    subset_id=6

@DATASET_REGISTRY.register()
class SoyGlobalT7(SoyGlobalBase):
    dataset_name = "SoyGlobalT7"
    subset_id=7

@DATASET_REGISTRY.register()
class SoyGlobalT8(SoyGlobalBase):
    dataset_name = "SoyGlobalT8"
    subset_id=8

@DATASET_REGISTRY.register()
class SoyGlobalT9(SoyGlobalBase):
    dataset_name = "SoyGlobalT9"
    subset_id=9