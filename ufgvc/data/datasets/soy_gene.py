import glob
import os

from fastreid.data.datasets import DATASET_REGISTRY
from fastreid.data.datasets.bases import ImageDataset

__all__ = ["SoyGeneT1","SoyGeneT2","SoyGeneT3","SoyGeneT4","SoyGeneT5"]
class SoyGeneBase(ImageDataset):
    dataset_dir = 'SoyGene/ImgFolder'
    dataset_name = "SoyGeneBase"
    subset_id=0
    task_width=1110//5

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
class SoyGeneAll(ImageDataset):
    dataset_dir = 'SoyGene/ImgFolder'
    dataset_name = "SoyGeneJoint"
    subset_id=1
    task_width=1110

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
class SoyGeneT1(SoyGeneBase):
    dataset_name = "SoyGeneT1"
    subset_id=1

@DATASET_REGISTRY.register()
class SoyGeneT2(SoyGeneBase):
    dataset_name = "SoyGeneT2"
    subset_id=2

@DATASET_REGISTRY.register()
class SoyGeneT3(SoyGeneBase):
    dataset_name = "SoyGeneT3"
    subset_id=3

@DATASET_REGISTRY.register()
class SoyGeneT4(SoyGeneBase):
    dataset_name = "SoyGeneT4"
    subset_id=4

@DATASET_REGISTRY.register()
class SoyGeneT5(SoyGeneBase):
    dataset_name = "SoyGeneT5"
    subset_id=5