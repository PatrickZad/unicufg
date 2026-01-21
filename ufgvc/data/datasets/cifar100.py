import glob
import os

from fastreid.data.datasets import DATASET_REGISTRY
from fastreid.data.datasets.bases import ImageDataset

__all__ = ["Cifar100T1","Cifar100T2","Cifar100T3","Cifar100T4","Cifar100T5"]

CIFAR100_LABELS_LIST = [
    'apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle',
    'bicycle', 'bottle', 'bowl', 'boy', 'bridge', 'bus', 'butterfly', 'camel',
    'can', 'castle', 'caterpillar', 'cattle', 'chair', 'chimpanzee', 'clock',
    'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 'dinosaur',
    'dolphin', 'elephant', 'flatfish', 'forest', 'fox', 'girl', 'hamster',
    'house', 'kangaroo', 'keyboard', 'lamp', 'lawn_mower', 'leopard', 'lion',
    'lizard', 'lobster', 'man', 'maple_tree', 'motorcycle', 'mountain', 'mouse',
    'mushroom', 'oak_tree', 'orange', 'orchid', 'otter', 'palm_tree', 'pear',
    'pickup_truck', 'pine_tree', 'plain', 'plate', 'poppy', 'porcupine',
    'possum', 'rabbit', 'raccoon', 'ray', 'road', 'rocket', 'rose', 'sea',
    'seal', 'shark', 'shrew', 'skunk', 'skyscraper', 'snail', 'snake', 'spider',
    'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 'table', 'tank',
    'telephone', 'television', 'tiger', 'tractor', 'train', 'trout', 'tulip',
    'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman', 'worm'
]

class Cifar100Base(ImageDataset):
    dataset_dir = 'cifar100'
    dataset_name = "Cifar100"
    subset_id=0
    task_width=100//5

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
        task_dir_names=[CIFAR100_LABELS_LIST[i] for i in range(self.task_width*(self.subset_id-1),self.task_width*self.subset_id)]
        for dir_name in all_dirs:
            if dir_name not in task_dir_names:
                continue
            all_imgs = glob.glob(os.path.join(data_dir, dir_name, "*.png"))
            for img_name in all_imgs:
                data.append([img_name, dir_name, '0'])
        return data

@DATASET_REGISTRY.register()
class Cifar100All(ImageDataset):
    dataset_dir = 'cifar100'
    dataset_name = "Cifar100Joint"
    subset_id=1
    task_width=100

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
        task_dir_names=[CIFAR100_LABELS_LIST[i] for i in range(self.task_width*(self.subset_id-1)+1,self.task_width*self.subset_id+1)]
        for dir_name in all_dirs:
            if dir_name not in task_dir_names:
                continue
            all_imgs = glob.glob(os.path.join(data_dir, dir_name, "*.png"))
            for img_name in all_imgs:
                data.append([img_name, dir_name, '0'])
        return data

@DATASET_REGISTRY.register()
class Cifar100T1(Cifar100Base):
    dataset_name = "Cifar100T1"
    subset_id=1

@DATASET_REGISTRY.register()
class Cifar100T2(Cifar100Base):
    dataset_name = "Cifar100T2"
    subset_id=2

@DATASET_REGISTRY.register()
class Cifar100T3(Cifar100Base):
    dataset_name = "Cifar100T3"
    subset_id=3

@DATASET_REGISTRY.register()
class Cifar100T4(Cifar100Base):
    dataset_name = "Cifar100T4"
    subset_id=4

@DATASET_REGISTRY.register()
class Cifar100T5(Cifar100Base):
    dataset_name = "Cifar100T5"
    subset_id=5