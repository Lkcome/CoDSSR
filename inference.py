"""Run a trained CoDSSR model on a single 8-bit LR image without a reference."""
import argparse
from pathlib import Path

import cv2
import torch

from basicsr.data.paired_image_dataset import read_image
from basicsr.models.codssr_model import tiled_forward
from basicsr.utils import img2tensor, tensor2img
from codssr import CoDSSR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--scale', type=int, choices=(2, 4, 8), required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.output.suffix.lower() != '.png':
        parser.error('Specify a PNG output file')
    image = img2tensor(read_image(args.input)).unsqueeze(0)
    if min(image.shape[-2:]) < 8:
        parser.error('Input height and width must each be at least 8 pixels')
    net = CoDSSR(upscale=args.scale)
    state = torch.load(args.weights, map_location='cpu', weights_only=True)
    net.load_state_dict(state.get('params', state), strict=True)
    prediction = tiled_forward(net.to(args.device).eval(), image.to(args.device), args.scale)
    ok, png = cv2.imencode('.png', tensor2img(prediction))
    if not ok:
        raise OSError('Cannot encode the output image')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as f:
        f.write(png.tobytes())


if __name__ == '__main__':
    main()
