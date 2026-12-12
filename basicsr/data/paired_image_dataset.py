"""Paired PAM images on disk, with aligned crops and paired augmentation."""
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import Dataset

from basicsr.data.transforms import augment, paired_random_crop
from basicsr.utils import img2tensor
from basicsr.utils.registry import DATASET_REGISTRY


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot decode {path}')
    return image.astype(np.float32) / 255.


@DATASET_REGISTRY.register()
class PairedImageDataset(Dataset):
    def __init__(self, opt):
        self.opt = opt
        self.pairs = []
        template = opt.get('filename_tmpl', '{}')
        root = Path(opt['dataroot_gt'])
        for gt in sorted(root.iterdir()):
            if gt.name.startswith('.') or gt.suffix.lower() not in {'.png', '.tif', '.tiff', '.jpg', '.jpeg', '.bmp'}:
                continue
            lq = Path(opt['dataroot_lq']) / (template.format(gt.stem) + gt.suffix)
            if not lq.is_file():
                raise FileNotFoundError(f'Missing LR partner for {gt}: {lq}')
            self.pairs.append((gt, lq))
        if not self.pairs:
            raise ValueError(f'No paired images in {root}')
        if opt['phase'] == 'train' and opt['gt_size'] % opt['scale']:
            raise ValueError('gt_size must be divisible by scale')

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        gt_path, lq_path = self.pairs[index]
        gt, lq = read_image(gt_path), read_image(lq_path)
        scale = self.opt['scale']
        if gt.shape[:2] != tuple(scale * n for n in lq.shape[:2]):
            raise ValueError(f'Inconsistent shapes for {gt_path} and {lq_path} at scale {scale}')
        if self.opt['phase'] == 'train':
            gt, lq = paired_random_crop(gt, lq, self.opt['gt_size'], scale, str(gt_path))
            gt, lq = augment([gt, lq], self.opt['use_hflip'], self.opt['use_rot'])
        gt, lq = img2tensor([gt, lq], bgr2rgb=True, float32=True)
        return dict(gt=gt, lq=lq, gt_path=str(gt_path), lq_path=str(lq_path))
