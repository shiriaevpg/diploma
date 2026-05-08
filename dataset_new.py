from torch.utils.data import Dataset
import os
import tifffile as tiff
import numpy as np
import torch


class Sen2_MTC(Dataset):
    def __init__(self, opt, mode='train'):
        self.root = opt.root
        self.mode = mode
        self.filepair = []
        self.image_name = []

        if mode == 'train':
            self.tile_list = np.loadtxt(os.path.join(
                self.root, 'train.txt'), dtype=str)
        elif mode == 'val':
            self.tile_list = np.loadtxt(
                os.path.join(self.root, 'val.txt'), dtype=str)
        elif mode == 'test':
            self.tile_list = np.loadtxt(
                os.path.join(self.root, 'test.txt'), dtype=str)

        for tile in self.tile_list:
            image_name_list = [image_name.split('.')[0] for image_name in os.listdir(
                os.path.join(self.root, 'Sen2_MTC', tile, 'cloudless'))]

            for image_name in image_name_list:
                image_cloud_path0 = os.path.join(
                    self.root, 'Sen2_MTC', tile, 'cloud', image_name + '_0.tif')
                image_cloud_path1 = os.path.join(
                    self.root, 'Sen2_MTC', tile, 'cloud', image_name + '_1.tif')
                image_cloud_path2 = os.path.join(
                    self.root, 'Sen2_MTC', tile, 'cloud', image_name + '_2.tif')
                image_cloudless_path = os.path.join(
                    self.root, 'Sen2_MTC', tile, 'cloudless', image_name + '.tif')

                self.filepair.append(
                    [image_cloud_path0, image_cloud_path1, image_cloud_path2, image_cloudless_path])
                self.image_name.append(image_name)

        # Pre-generate augmentation params per sample (not per image_read call)
        self.augment_rotation_param = np.random.randint(
            0, 4, len(self.filepair))
        self.augment_flip_param = np.random.randint(0, 3, len(self.filepair))

        # Pre-compute normalization constants
        self._mean = torch.tensor([0.5, 0.5, 0.5, 0.5]).view(-1, 1, 1)
        self._std = torch.tensor([0.5, 0.5, 0.5, 0.5]).view(-1, 1, 1)

    def __getitem__(self, index):
        cloud_image_path0, cloud_image_path1, cloud_image_path2 = self.filepair[
            index][0], self.filepair[index][1], self.filepair[index][2]
        cloudless_image_path = self.filepair[index][3]

        # Use per-sample augmentation params (thread-safe, no shared mutable index)
        flip_param = self.augment_flip_param[index] if self.mode == 'train' else 0
        rot_param = self.augment_rotation_param[index] if self.mode == 'train' else 0

        image_cloud0 = self._image_read(cloud_image_path0, flip_param, rot_param)
        image_cloud1 = self._image_read(cloud_image_path1, flip_param, rot_param)
        image_cloud2 = self._image_read(cloud_image_path2, flip_param, rot_param)
        image_cloudless = self._image_read(cloudless_image_path, flip_param, rot_param)

        return [image_cloud0, image_cloud1, image_cloud2], image_cloudless, self.image_name[index]

    def __len__(self):
        return len(self.filepair)

    def _image_read(self, image_path, flip_param=0, rot_param=0):
        img = tiff.imread(image_path)
        img = img.astype(np.float32).transpose((2, 0, 1))

        if self.mode == 'train':
            if flip_param != 0:
                img = np.flip(img, flip_param)
            if rot_param != 0:
                img = np.rot90(img, rot_param, (1, 2))

        image = torch.from_numpy(img.copy())
        # Fused normalize: (x / 10000 - 0.5) / 0.5 = x / 5000 - 1
        image.mul_(1.0 / 5000.0).sub_(1.0)

        return image
