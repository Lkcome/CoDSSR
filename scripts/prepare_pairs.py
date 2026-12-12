"""Create matched 8-bit HR and strided LR PNGs from a folder of PAM projections."""
import argparse
from pathlib import Path

import cv2
import numpy as np


def prepare(source, dest, scale):
    files = sorted(p for p in source.iterdir() if p.suffix.lower() in {'.png', '.bmp', '.tif', '.tiff'})
    if not files:
        raise ValueError(f'No images in {source}')
    high, low = dest / f'HR_x{scale}', dest / f'LR_S{scale}'
    high.mkdir(exist_ok=True, parents=True)
    low.mkdir(exist_ok=True, parents=True)
    for path in files:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None or image.dtype != np.uint8 or (image.ndim == 3 and image.shape[2] != 3):
            raise ValueError(f'Expected an 8-bit grayscale or RGB projection: {path}')
        h, w = image.shape[:2]
        if min(h, w) < 8 * scale:
            raise ValueError(f'Each LR dimension must be at least 8 pixels: {path}')
        hr = image[:h - h % scale, :w - w % scale]
        for target, data in [(high / f'{path.stem}.png', hr),
                             (low / f'{path.stem}_pam{scale}{scale}.png', hr[::scale, ::scale])]:
            encoded, png = cv2.imencode('.png', data)
            if not encoded:
                raise OSError(f'Cannot encode {path}')
            with target.open('xb') as output:
                output.write(png.tobytes())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--scale', type=int, choices=(2, 4, 8), required=True)
    args = parser.parse_args()
    prepare(args.source, args.destination, args.scale)
