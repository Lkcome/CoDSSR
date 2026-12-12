"""Self-contained checks using synthetic images and randomly initialized networks."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from basicsr.archs import build_network
from basicsr.data import build_dataset
from basicsr.metrics import calculate_metric
from basicsr.models.codssr_model import tiled_forward
from scripts.prepare_pairs import prepare


class PipelineTests(unittest.TestCase):
    def config(self, phase, scale):
        return yaml.safe_load(Path(f'options/{phase}/CoDSSR_x{scale}.yml').read_text())

    def test_network_configs(self):
        for scale in (2, 4, 8):
            train = self.config('train', scale)
            test = self.config('test', scale)
            self.assertEqual(train['network_g'], test['network_g'])
            with torch.no_grad():
                net = build_network(train['network_g']).eval()
                out = net(torch.rand(1, 3, 16, 17))
            self.assertEqual(out.shape, (1, 3, 16 * scale, 17 * scale))
            self.assertTrue(torch.isfinite(out).all())

    def test_tile_stitching(self):
        image = torch.rand(1, 3, 205, 403)
        up = torch.nn.Upsample(scale_factor=2, mode='nearest')
        self.assertTrue(torch.equal(tiled_forward(up, image, 2), up(image)))

    def test_pairs_and_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gray = np.random.default_rng(1).integers(0, 256, (87, 99), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(root / 'sample.png'), gray))
            for scale in (2, 4, 8):
                prepare(root, root / 'valid', scale)
                config = self.config('test', scale)
                opts = config['datasets']['test']
                for key in ('dataroot_gt', 'dataroot_lq'):
                    opts[key] = str(root / 'valid' / Path(opts[key]).name)
                sample = build_dataset(dict(opts, scale=scale, phase='test'))[0]
                self.assertTrue(torch.equal(sample['gt'][:, ::scale, ::scale], sample['lq']))
                gt = cv2.imread(sample['gt_path'])
                for name, metric in config['val']['metrics'].items():
                    score = calculate_metric(dict(img=gt, img2=gt), metric)
                    target = {'psnr': float('inf'), 'mae': 0, 'rmse': 0}.get(name, 1)
                    self.assertAlmostEqual(score, target)
                mask_dir = root / 'masks'
                mask_dir.mkdir(exist_ok=True)
                cv2.imwrite(str(mask_dir / 'sample.png'), np.zeros(gt.shape[:2], np.uint8))
                manual = dict(img=gt, img2=gt, gt_path=sample['gt_path'], mask_root=mask_dir)
                self.assertEqual(calculate_metric(manual, config['val']['metrics']['cldice']), 0)


if __name__ == '__main__':
    unittest.main()
