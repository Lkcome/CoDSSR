"""Normalized luminance errors and binary structure metrics for PAM."""
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize

from basicsr.metrics.metric_util import to_y_channel
from basicsr.utils.registry import METRIC_REGISTRY


@METRIC_REGISTRY.register()
def pam_metric(img, img2, crop_border, metric, gt_path=None, mask_root=None, **kwargs):
    region = np.s_[crop_border:-crop_border, crop_border:-crop_border] if crop_border else np.s_[:, :]
    sr, hr = img[region], img2[region]
    if metric in ('mae', 'rmse'):
        diff = (to_y_channel(hr).astype(np.float64) - to_y_channel(sr).astype(np.float64)) / 255.
        return float(np.abs(diff).mean() if metric == 'mae' else np.sqrt((diff**2).mean()))

    gray = cv2.cvtColor(hr, cv2.COLOR_BGR2GRAY)
    threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    pred = cv2.cvtColor(sr, cv2.COLOR_BGR2GRAY) > threshold
    if mask_root:
        path = Path(mask_root) / (Path(gt_path).stem + '.png')
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != img2.shape[:2]:
            raise ValueError(f'Missing mask or incorrect dimensions: {path}')
        ref = mask[region] > 0
    else:
        ref = gray > threshold
    p, r = int(pred.sum()), int(ref.sum())
    if not p or not r:
        return float(p == r)
    if metric == 'dice':
        return 2. * np.count_nonzero(pred & ref) / (p + r)
    if metric != 'cldice':
        raise ValueError(metric)
    sp, sr = skeletonize(pred), skeletonize(ref)
    precision = np.count_nonzero(sp & ref) / max(int(sp.sum()), 1)
    recall = np.count_nonzero(sr & pred) / max(int(sr.sum()), 1)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.
