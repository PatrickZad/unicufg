from fire import Fire
import os
import shutil


def build_img_folder(dataset_root):
    sub_folders = os.listdir(dataset_root)
    if "anno" in sub_folders:
        train_ann = _get_img_label(os.path.join(dataset_root, "anno", "train.txt"))
        test_ann = _get_img_label(os.path.join(dataset_root, "anno", "test.txt"))
        img_dict = _get_img_path(dataset_root)
    else:
        train_ann, test_ann, img_dict = {}, {}, {}
        for subf in sub_folders:
            if os.path.isdir(os.path.join(dataset_root, subf)):
                train_ann.update(
                    _get_img_label(
                        os.path.join(dataset_root, subf, "anno", "train.txt")
                    )
                )
                test_ann.update(
                    _get_img_label(os.path.join(dataset_root, subf, "anno", "test.txt"))
                )
                img_dict.update(_get_img_path(os.path.join(dataset_root, subf)))
    img_folder_train = os.path.join(dataset_root, "ImgFolder", "train")
    img_folder_test = os.path.join(dataset_root, "ImgFolder", "test")
    os.makedirs(img_folder_train)
    os.makedirs(img_folder_test)
    # train
    for imgn, imgl in train_ann.items():
        img_dir = os.path.join(img_folder_train, imgl)
        if not os.path.exists(img_dir):
            os.makedirs(img_dir)
        shutil.copy(img_dict[imgn], os.path.join(img_dir, imgn))
    # test
    for imgn, imgl in test_ann.items():
        img_dir = os.path.join(img_folder_test, imgl)
        if not os.path.exists(img_dir):
            os.makedirs(img_dir)
        shutil.copy(img_dict[imgn], os.path.join(img_dir, imgn))


def _get_img_path(root):
    subfolders = os.listdir(root)
    img_subfolders = list(set(subfolders) - set(["anno"]))
    img_dict = {}
    for imgfolder in img_subfolders:
        if os.path.isdir(os.path.join(root, imgfolder)):
            img_names = os.listdir(os.path.join(root, imgfolder))
            for imgn in img_names:
                img_dict[imgn] = os.path.join(root, imgfolder, imgn)
    return img_dict


def _get_img_label(fname):
    img_label_dict = {}
    with open(fname) as annf:
        ann_lines = annf.readlines()
    for l in ann_lines:
        anns = l.strip().split(" ")
        img_label_dict[anns[0]] = anns[1]
    return img_label_dict


if __name__ == "__main__":
    Fire(build_img_folder)
