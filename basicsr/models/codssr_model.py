"""CoDSSR wrapper with the original MambaIRv2 overlapping tile boundaries."""
import torch
import torch.nn.functional as F

from basicsr.models.sr_model import SRModel
from basicsr.utils.registry import MODEL_REGISTRY


@torch.inference_mode()
def tiled_forward(net, image, scale):
    """Keep only each tile's core and assemble the output on the CPU."""
    batch, channels, height, width = image.shape
    rows, cols = height // 200 + 1, width // 200 + 1
    image = F.pad(image, (0, -width % cols, 0, -height % rows), 'reflect')
    h, w = image.shape[-2:]
    th, tw = h // rows, w // cols
    pad_h, pad_w = th // 10, tw // 10
    result = torch.empty(batch, channels, h * scale, w * scale, device='cpu')
    for y in range(0, h, th):
        for x in range(0, w, tw):
            top, left = max(0, y - pad_h), max(0, x - pad_w)
            patch = net(image[..., top:y + th + pad_h, left:x + tw + pad_w])
            dy, dx = (y - top) * scale, (x - left) * scale
            result[..., y * scale:(y + th) * scale, x * scale:(x + tw) * scale] = (
                patch[..., dy:dy + th * scale, dx:dx + tw * scale])
    return result[..., :height * scale, :width * scale]


@MODEL_REGISTRY.register()
class CoDSSRModel(SRModel):
    def test(self):
        net = getattr(self, 'net_g_ema', self.net_g)
        was_training = net.training
        try:
            self.output = tiled_forward(net.eval(), self.lq, self.opt['scale'])
        finally:
            net.train(was_training)
