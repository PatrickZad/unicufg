import glob
import os

from fastreid.data.datasets import DATASET_REGISTRY
from fastreid.data.datasets.bases import ImageDataset

__all__ = ["SoyAgeingR1","SoyAgeingR3","SoyAgeingR4","SoyAgeingR5","SoyAgeingR6","SoyAgeingMix"]

class SoyAgeingBase(ImageDataset):
    dataset_dir = 'SoyAgeing'
    dataset_name = "SoyAgeingBase"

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
        for dir_name in all_dirs:
            all_imgs = glob.glob(os.path.join(data_dir, dir_name, "*.png"))
            for img_name in all_imgs:
                data.append([img_name, dir_name, '0'])
        return data

@DATASET_REGISTRY.register()
class SoyAgeingAll(SoyAgeingBase):
    dataset_dir = 'SoyAgeing'
    dataset_name = "SoyAgeingJoint"
    def process_dir(self, data_dir):
        data_split=os.path.basename(data_dir)
        data_root=os.path.dirname(data_dir)
        data = []
        for stage in ["R1","R3","R4","R5","R6"]:
            data_dir=os.path.join(data_root,stage,"ImgFolder",data_split)
            all_dirs = [d.name for d in os.scandir(data_dir) if d.is_dir()]
            for dir_name in all_dirs:
                all_imgs = glob.glob(os.path.join(data_dir, dir_name, "*.png"))
                for img_name in all_imgs:
                    data.append([img_name, dir_name, '0'])
        return data
    def check_before_run(self, required_files):
        pass

@DATASET_REGISTRY.register()
class SoyAgeingR1(SoyAgeingBase):
    dataset_dir = 'SoyAgeing/R1/ImgFolder'
    dataset_name = "SoyAgeingR1"

@DATASET_REGISTRY.register()
class SoyAgeingR3(SoyAgeingBase):
    dataset_dir = 'SoyAgeing/R3/ImgFolder'
    dataset_name = "SoyAgeingR3"

@DATASET_REGISTRY.register()
class SoyAgeingR4(SoyAgeingBase):
    dataset_dir = 'SoyAgeing/R4/ImgFolder'
    dataset_name = "SoyAgeingR4"

@DATASET_REGISTRY.register()
class SoyAgeingR5(SoyAgeingBase):
    dataset_dir = 'SoyAgeing/R5/ImgFolder'
    dataset_name = "SoyAgeingR5"

@DATASET_REGISTRY.register()
class SoyAgeingR6(SoyAgeingBase):
    dataset_dir = 'SoyAgeing/R6/ImgFolder'
    dataset_name = "SoyAgeingR6"

@DATASET_REGISTRY.register()
class SoyAgeingMix(SoyAgeingBase):
    dataset_dir = 'SoyAgeing/Mix/ImgFolder'
    dataset_name = "SoyAgeingMix"