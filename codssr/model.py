"""CoDSSR for photoacoustic microscopy image super-resolution.

Adapted from MambaIRv2. This version uses dynamic cluster dual scanning,
connection-conditioned state modulation and lightweight wavelet refinement.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_
from einops import repeat
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref

from .paths import ScanWeightHead, build_csh_indices, build_racs_indices
from .scan import csh_gpu, fused_paths, racs_gpu


def to_2tuple(value):
    return (value, value) if isinstance(value, int) else tuple(value)


def semantic_neighbor(x, index):
    dim = index.dim()
    assert x.shape[:dim] == index.shape, "x ({:}) and index ({:}) shape incompatible".format(
        x.shape, index.shape)

    for _ in range(x.dim() - index.dim()):
        index = index.unsqueeze(-1)
    index = index.expand(x.shape)

    shuffled_x = torch.gather(x, dim=dim - 1, index=index)
    return shuffled_x


class dwconv(nn.Module):

    def __init__(self, hidden_features, kernel_size=5):
        super(dwconv, self).__init__()
        self.depthwise_conv = nn.Sequential(
            nn.Conv2d(hidden_features,
                      hidden_features,
                      kernel_size=kernel_size,
                      stride=1,
                      padding=(kernel_size - 1) // 2,
                      dilation=1,
                      groups=hidden_features), nn.GELU())
        self.hidden_features = hidden_features

    def forward(self, x, x_size):
        x = x.transpose(1, 2).view(x.shape[0], self.hidden_features, x_size[0],
                                   x_size[1]).contiguous()  # b Ph*Pw c
        x = self.depthwise_conv(x)
        x = x.flatten(2).transpose(1, 2).contiguous()
        return x


class ConvFFN(nn.Module):

    def __init__(self,
                 in_features,
                 hidden_features=None,
                 out_features=None,
                 kernel_size=5,
                 act_layer=nn.GELU):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.dwconv = dwconv(hidden_features=hidden_features, kernel_size=kernel_size)
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x, x_size):
        x = self.fc1(x)
        x = self.act(x)
        x = x + self.dwconv(x, x_size)
        x = self.fc2(x)
        return x


class HaarDWT(nn.Module):
    """1-level Haar DWT for feature maps."""

    def __init__(self):
        super().__init__()

    def forward(self, x):
        # The caller pads both spatial dimensions to even sizes.
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]

        ll = (x00 + x01 + x10 + x11) * 0.5
        lh = (x00 - x01 + x10 - x11) * 0.5
        hl = (x00 + x01 - x10 - x11) * 0.5
        hh = (x00 - x01 - x10 + x11) * 0.5
        return ll, lh, hl, hh


class HaarIDWT(nn.Module):
    """Inverse 1-level Haar DWT for feature maps."""

    def __init__(self):
        super().__init__()

    def forward(self, ll, lh, hl, hh):
        B, C, H, W = ll.shape
        out = torch.zeros(B, C, H * 2, W * 2, device=ll.device, dtype=ll.dtype)

        out[:, :, 0::2, 0::2] = (ll + lh + hl + hh) * 0.5
        out[:, :, 0::2, 1::2] = (ll - lh + hl - hh) * 0.5
        out[:, :, 1::2, 0::2] = (ll + lh - hl - hh) * 0.5
        out[:, :, 1::2, 1::2] = (ll - lh - hl + hh) * 0.5
        return out


class LiteWaveletEnhanceBlock(nn.Module):
    """
    轻量小波细化：
    - 1-level Haar WT
    - 主要增强高频 LH/HL/HH
    - LL 仅做轻投影
    - iDWT 后残差加回输入
    """

    def __init__(self, dim, hf_ratio=0.5):
        super().__init__()
        hidden_dim = int(dim * hf_ratio)

        self.dwt = HaarDWT()
        self.idwt = HaarIDWT()

        # 低频轻投影，尽量不破坏主体结构
        self.ll_proj = nn.Conv2d(dim, dim, 1, 1, 0)

        # 高频增强：concat(LH, HL, HH) -> enhance -> split
        self.hf_enhance = nn.Sequential(
            nn.Conv2d(dim * 3, hidden_dim, 1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1, groups=hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, dim * 3, 1, 1, 0),
        )

        # 重建后再做一次局部融合
        self.fuse = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
            nn.Conv2d(dim, dim, 1),
        )

    def forward(self, x):
        identity = x
        B, C, H, W = x.shape

        # 保证 DWT 时高宽为偶数
        pad_h = H % 2
        pad_w = W % 2
        if pad_h != 0 or pad_w != 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')

        ll, lh, hl, hh = self.dwt(x)

        # 低频轻处理
        ll = self.ll_proj(ll)

        # 高频增强
        hf = torch.cat([lh, hl, hh], dim=1)
        hf = self.hf_enhance(hf)
        lh, hl, hh = torch.chunk(hf, 3, dim=1)

        # 小波重建
        out = self.idwt(ll, lh, hl, hh)
        out = self.fuse(out)

        # 去掉 pad
        if pad_h != 0 or pad_w != 0:
            out = out[:, :, :H, :W]

        return identity + out


def window_partition(x, window_size):
    """
    Args:
        x: (b, h, w, c)
        window_size (int): window size

    Returns:
        windows: (num_windows*b, window_size, window_size, c)
    """
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c)
    return windows


def window_reverse(windows, window_size, h, w):
    """
    Args:
        windows: (num_windows*b, window_size, window_size, c)
        window_size (int): Window size
        h (int): Height of image
        w (int): Width of image

    Returns:
        x: (b, h, w, c)
    """
    b = int(windows.shape[0] / (h * w / window_size / window_size))
    x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)
    return x


class WindowAttention(nn.Module):
    r"""
    Shifted Window-based Multi-head Self-Attention

    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        self.qkv_bias = qkv_bias
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1),
                        num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        self.proj = nn.Linear(dim, dim)

        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, qkv, rpi, mask=None):
        r"""
        Args:
            qkv: Input query, key, and value tokens with shape of (num_windows*b, n, c*3)
            rpi: Relative position index
            mask (0/-inf):  Mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        b_, n, c3 = qkv.shape
        c = c3 // 3
        qkv = qkv.reshape(b_, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1,
                                                                                 4).contiguous()
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[rpi.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1],
            -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b_ // nw, nw, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        x = (attn @ v).transpose(1, 2).reshape(b_, n, c)
        x = self.proj(x)
        return x

    def extra_repr(self) -> str:
        return f'dim={self.dim}, window_size={self.window_size}, num_heads={self.num_heads}, qkv_bias={self.qkv_bias}'


def pool_clusters(x, weights, size):
    b, c, h, w = x.shape
    patches = F.pixel_unshuffle(x, size).reshape(b, c, size * size, h // size, w // size)
    return (patches * weights[:, None]).sum(2)


class ClusterContext(nn.Module):
    """Aggregate 2x2 clusters and share their two scan variants within a group."""

    def __init__(self, dim, structure_dim=16, scan_opts=None, **kwargs):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(dim, structure_dim, 1), nn.GELU(),
            nn.Conv2d(structure_dim, structure_dim, 3, padding=1, groups=structure_dim), nn.GELU())
        self.maps = nn.Conv2d(structure_dim, 2, 1)
        self.opts = dict(stripe=8,
                         kappa=1.0,
                         block_base=8,
                         ds=2,
                         interleave=(3, 1),
                         steps=3,
                         fuse=(3, 1))
        self.opts.update(scan_opts or {})

        self.cluster_size = kwargs.get('cluster_size', 2)
        self.aggregation = kwargs.get('aggregation', 'adaptive')
        self.scan_mode = kwargs.get('scan_mode', 'dynamic_dual')

    def paths(self, theta, importance):
        if self.scan_mode == 'dynamic_dual':
            return fused_paths(theta, importance, self.opts)
        if self.scan_mode == 'fixed_dual':
            return fused_paths(torch.zeros_like(theta), torch.full_like(importance, 0.5), self.opts)
        b, h, w = theta.shape
        variants = []
        for shift in (0, self.opts['stripe'] // 2):
            csh = self.scan_mode == 'csh_only'
            keys = ('stripe', 'kappa', 'block_base') if csh else ('ds', 'steps')
            args = {key: self.opts[key] for key in keys}
            if csh:
                args['shift'] = shift
            if theta.is_cuda:
                fn = csh_gpu if csh else racs_gpu
                index = fn(theta, importance, **args)
            else:
                fn = build_csh_indices if csh else build_racs_indices
                index = torch.stack([fn(h, w, theta[i:i+1], importance[i:i+1], **args) for i in range(b)])
            source = torch.zeros_like(index) if csh else torch.ones_like(index)
            variants.append((index, index.argsort(1), source))
        return variants

    def forward(self, x, x_size):
        b, _, c = x.shape
        h, w = x_size
        s = self.cluster_size
        features = self.encoder(x.transpose(1, 2).reshape(b, c, h, w))
        # Local soft assignments retain the grid needed by CSH and RACS.
        if s == 1:
            centers, weights = features, None
        else:
            patches = F.pixel_unshuffle(features, s).reshape(b, features.shape[1], s * s, h // s, w // s)
            similarity = F.cosine_similarity(patches, patches.mean(2, keepdim=True), dim=1)
            salience = F.pixel_unshuffle(self.maps(features)[:, 1:2], s)
            weights = (similarity + salience).softmax(1)
            if self.aggregation == 'uniform':
                weights = torch.full_like(weights, 1 / (s * s))
            centers = (patches * weights[:, None]).sum(2)
        maps = self.maps(centers)
        theta, importance = maps[:, 0].tanh() * math.pi, maps[:, 1].sigmoid()
        variants = []
        ch, cw = h // s, w // s
        for index, inverse, origin in self.paths(theta, importance):
            coords = torch.stack((index // cw / max(ch - 1, 1), index % cw / max(cw - 1, 1)), -1)
            displacement = coords - torch.cat((coords[:, :1], coords[:, :-1]), 1)
            flags = F.one_hot(origin, 2).to(x.dtype)
            previous = torch.cat((torch.zeros_like(flags[:, :1]), flags[:, :-1]), 1)
            start = torch.zeros(b, ch * cw, 1, device=x.device, dtype=x.dtype)
            start[:, 0] = 1
            geometry = torch.cat((displacement.to(x.dtype), flags, previous, start), -1)
            variants.append((index, inverse, origin, geometry))
        return centers.flatten(2).transpose(1, 2), theta, importance, variants, weights, s


class ASSM(nn.Module):
    """One SSM with connection-conditioned C and pre-softplus delta residuals."""

    def __init__(self,
                 dim,
                 d_state,
                 input_resolution,
                 num_tokens=64,
                 inner_rank=128,
                 mlp_ratio=2.,
                 structure_dim=16,
                 modulation_rank=16,
                 modulate_c=True,
                 modulate_delta=True,
                 c_scale=0.1,
                 delta_scale=0.1,
                 scan_layer_idx=0,
                 **kwargs):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.variant = scan_layer_idx % 2
        self.pixel_bypass = kwargs.get('pixel_bypass', True)
        self.conditioning = kwargs.get('conditioning', 'connection')
        self.modulate_c, self.modulate_delta = modulate_c, modulate_delta
        self.c_scale, self.delta_scale = c_scale, delta_scale
        self.selectiveScan = Selective_Scan(d_model=hidden, d_state=d_state, expand=1)
        self.in_proj = nn.Sequential(nn.Conv2d(dim, hidden, 1))
        self.CPE = nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden))
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, dim)
        self.current_structure = nn.Linear(dim, structure_dim)
        self.connection = nn.Sequential(nn.Linear(3 * structure_dim + 7, modulation_rank), nn.GELU())
        self.c_out = nn.Linear(modulation_rank, d_state)
        self.delta_out = nn.Linear(modulation_rank, hidden)
        self.csh_weight = ScanWeightHead()
        self.racs_weight = ScanWeightHead()

    def forward(self, x, x_size, context):
        b, _, c = x.shape
        h, w = x_size
        group_features, theta, importance, variants, assignments, s = context
        index, inverse, source, geometry = variants[self.variant]
        image = x.transpose(1, 2).reshape(b, c, h, w)
        centers = x if s == 1 else pool_clusters(image, assignments, s).flatten(2).transpose(1, 2)
        structure = semantic_neighbor(group_features + self.current_structure(centers), index)
        previous = torch.cat((structure[:, :1], structure[:, :-1]), 1)
        descriptor = torch.cat((structure, previous, structure - previous, geometry), -1)
        if self.conditioning == 'current':
            descriptor = torch.cat((structure, torch.zeros_like(descriptor[..., structure.shape[-1]:])), -1)
        connection = self.connection(descriptor)
        prompt = self.c_scale * self.c_out(connection).tanh() if self.modulate_c else None
        delta = self.delta_scale * self.delta_out(connection).tanh() if self.modulate_delta else None
        weights = 2 * torch.stack((self.csh_weight(
            theta, importance).flatten(1), self.racs_weight(theta, importance).flatten(1)), -1)
        weights = semantic_neighbor(weights, index).gather(2, source.unsqueeze(-1))
        projected = self.in_proj(image)
        projected = projected * self.CPE(projected).sigmoid()
        pooled = projected if s == 1 else pool_clusters(projected, assignments, s)
        sequence = semantic_neighbor(pooled.flatten(2).transpose(1, 2), index) * weights
        scanned = self.selectiveScan(sequence, prompt=prompt, delta_offset=delta)
        scanned = semantic_neighbor(scanned, inverse).transpose(1, 2).reshape_as(pooled)
        # Carry unpooled details unchanged; diffuse only the cluster context correction.
        if s == 1:
            output = scanned
        elif self.pixel_bypass:
            output = projected + F.interpolate(scanned - pooled, size=(h, w), mode='nearest')
        else:
            output = F.interpolate(scanned, size=(h, w), mode='nearest')
        return self.out_proj(self.out_norm(output.flatten(2).transpose(1, 2)))


class Selective_Scan(nn.Module):

    def __init__(
        self,
        d_model,
        d_state=16,
        expand=2.,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        device=None,
        dtype=None,
        **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.x_proj = (nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2),
                                 bias=False,
                                 **factory_kwargs), )
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj],
                                                      dim=0))  # (K=1, N, inner)
        del self.x_proj

        self.dt_projs = (self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max,
                                      dt_init_floor, **factory_kwargs), )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs],
                                                        dim=0))  # (K=1, inner, rank)
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs],
                                                      dim=0))  # (K=1, inner)
        del self.dt_projs
        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=1, merge=True)  # (K=1, D, N)
        self.Ds = self.D_init(self.d_inner, copies=1, merge=True)  # (K=1, D, N)

    @staticmethod
    def dt_init(dt_rank,
                d_inner,
                dt_scale=1.0,
                dt_init="random",
                dt_min=0.001,
                dt_max=0.1,
                dt_init_floor=1e-4,
                **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) +
            math.log(dt_min)).clamp(min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
        dt_proj.bias._no_reinit = True

        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        # S4D real initialization
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        # D "skip" parameter
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)  # Keep in fp32
        D._no_weight_decay = True
        return D

    def forward_core(self, x: torch.Tensor, prompt=None, delta_offset=None):
        B, L, C = x.shape
        K = 1  # One interleaved sequence per layer
        xs = x.permute(0, 2, 1).view(B, 1, C, L).contiguous()  # B, 1, C ,L

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)  # (b, k * d, l)
        if delta_offset is not None:
            dts = dts + delta_offset.transpose(1, 2).float()
        Bs = Bs.float().view(B, K, -1, L)
        # Connection-conditioned state readout.
        Cs = Cs.float().view(B, K, -1, L)  # (b, k, d_state, l)

        if prompt is not None:
            Cs = Cs + prompt

        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)  # (k * d)
        scan = selective_scan_fn if xs.is_cuda else selective_scan_ref
        out_y = scan(
            xs,
            dts,
            As,
            Bs,
            Cs,
            Ds,
            z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        return out_y[:, 0]

    def forward(self, x: torch.Tensor, prompt=None, delta_offset=None):
        # 只有当 prompt 有值时才进行 reshape
        if prompt is not None:
            b, l, c = prompt.shape
            prompt = prompt.permute(0, 2, 1).contiguous().view(b, 1, c, l)
        y = self.forward_core(x, prompt, delta_offset)  # [B, C, L]
        y = y.permute(0, 2, 1).contiguous()
        return y


class AttentiveLayer(nn.Module):

    def __init__(
        self,
        dim,
        d_state,
        input_resolution,
        num_heads,
        window_size,
        shift_size,
        inner_rank,
        num_tokens,
        convffn_kernel_size,
        mlp_ratio,
        qkv_bias=True,
        norm_layer=nn.LayerNorm,
        is_last=False,
        scan_layer_idx=0,
        **kwargs,
    ):
        super().__init__()

        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.convffn_kernel_size = convffn_kernel_size
        self.num_tokens = num_tokens
        self.softmax = nn.Softmax(dim=-1)
        self.lrelu = nn.LeakyReLU()
        self.sigmoid = nn.Sigmoid()
        self.is_last = is_last
        self.inner_rank = inner_rank

        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        self.norm3 = norm_layer(dim)
        self.norm4 = norm_layer(dim)

        layer_scale = 1e-4
        self.scale1 = nn.Parameter(layer_scale * torch.ones(dim), requires_grad=True)
        self.scale2 = nn.Parameter(layer_scale * torch.ones(dim), requires_grad=True)

        self.wqkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)

        self.win_mhsa = WindowAttention(
            self.dim,
            window_size=to_2tuple(self.window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
        )

        self.assm = ASSM(self.dim,
                         d_state,
                         input_resolution=input_resolution,
                         num_tokens=num_tokens,
                         inner_rank=inner_rank,
                         mlp_ratio=mlp_ratio,
                         scan_layer_idx=scan_layer_idx,
                         **kwargs)

        mlp_hidden_dim = int(dim * self.mlp_ratio)

        self.convffn1 = ConvFFN(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            kernel_size=convffn_kernel_size,
        )
        self.convffn2 = ConvFFN(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            kernel_size=convffn_kernel_size,
        )

    def forward(self, x, x_size, params, scan_context):
        h, w = x_size
        b, n, c = x.shape
        c3 = 3 * c

        # part1: Window-MHSA
        shortcut = x
        x = self.norm1(x)
        qkv = self.wqkv(x)
        qkv = qkv.reshape(b, h, w, c3)
        if self.shift_size > 0:
            shifted_qkv = torch.roll(qkv, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = params['attn_mask']
        else:
            shifted_qkv = qkv
            attn_mask = None
        x_windows = window_partition(shifted_qkv, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, c3)
        attn_windows = self.win_mhsa(x_windows, rpi=params['rpi_sa'], mask=attn_mask)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, c)
        shifted_x = window_reverse(attn_windows, self.window_size, h, w)  # b h' w' c
        if self.shift_size > 0:
            attn_x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            attn_x = shifted_x
        x_win = attn_x.view(b, n, c) + shortcut
        x_win = self.convffn1(self.norm2(x_win), x_size) + x_win
        x = shortcut * self.scale1 + x_win

        # part2: Attentive State Space
        shortcut = x
        x_aca = self.assm(self.norm3(x), x_size, scan_context) + x
        x = x_aca + self.convffn2(self.norm4(x_aca), x_size)
        x = shortcut * self.scale2 + x

        return x


class BasicBlock(nn.Module):
    """ A basic ASSB for one stage.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        idx (int): Block index.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        window_size (int): Local window size.
        num_tokens (int): Token number for each token dictionary.
        convffn_kernel_size (int): Convolutional kernel size for ConvFFN.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
    """

    def __init__(
        self,
        dim,
        d_state,
        input_resolution,
        idx,
        depth,
        num_heads,
        window_size,
        inner_rank,
        num_tokens,
        convffn_kernel_size,
        mlp_ratio=4.,
        qkv_bias=True,
        norm_layer=nn.LayerNorm,
        downsample=None,
        use_checkpoint=False,
        **kwargs,
    ):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.idx = idx

        self.layers = nn.ModuleList()
        for i in range(depth):
            self.layers.append(
                AttentiveLayer(
                    dim=dim,
                    d_state=d_state,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    inner_rank=inner_rank,
                    num_tokens=num_tokens,
                    convffn_kernel_size=convffn_kernel_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    norm_layer=norm_layer,
                    is_last=i == depth - 1,
                    scan_layer_idx=i,
                    **kwargs,
                ))

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x, x_size, params, scan_context):
        b, n, c = x.shape
        for layer in self.layers:
            x = layer(x, x_size, params, scan_context)
        if self.downsample is not None:
            x = self.downsample(x)
        return x

    def extra_repr(self) -> str:
        return f'dim={self.dim}, input_resolution={self.input_resolution}, depth={self.depth}'


class ASSB(nn.Module):

    def __init__(
        self,
        dim,
        d_state,
        idx,
        input_resolution,
        depth,
        num_heads,
        window_size,
        inner_rank,
        num_tokens,
        convffn_kernel_size,
        mlp_ratio,
        qkv_bias=True,
        norm_layer=nn.LayerNorm,
        downsample=None,
        use_checkpoint=False,
        img_size=224,
        patch_size=4,
        resi_connection='1conv',
        wre_hf_ratio=0.5,
        **kwargs,
    ):
        super(ASSB, self).__init__()

        self.dim = dim
        self.input_resolution = input_resolution

        self.patch_embed = PatchEmbed(img_size=img_size,
                                      patch_size=patch_size,
                                      in_chans=0,
                                      embed_dim=dim,
                                      norm_layer=None)

        self.patch_unembed = PatchUnEmbed(img_size=img_size,
                                          patch_size=patch_size,
                                          in_chans=0,
                                          embed_dim=dim,
                                          norm_layer=None)

        self.residual_group = BasicBlock(
            dim=dim,
            d_state=d_state,
            input_resolution=input_resolution,
            idx=idx,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            num_tokens=num_tokens,
            inner_rank=inner_rank,
            convffn_kernel_size=convffn_kernel_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            norm_layer=norm_layer,
            downsample=downsample,
            use_checkpoint=use_checkpoint,
            **kwargs,
        )

        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == '3conv':
            # to save parameters and memory
            self.conv = nn.Sequential(nn.Conv2d(dim, dim // 4, 3, 1, 1),
                                      nn.LeakyReLU(negative_slope=0.2, inplace=True),
                                      nn.Conv2d(dim // 4, dim // 4, 1, 1, 0),
                                      nn.LeakyReLU(negative_slope=0.2, inplace=True),
                                      nn.Conv2d(dim // 4, dim, 3, 1, 1))

        self.wavelet_enhance = LiteWaveletEnhanceBlock(dim=dim, hf_ratio=wre_hf_ratio)
        self.scan_context = ClusterContext(dim, **kwargs)

    #     return self.patch_embed(self.conv(self.patch_unembed(self.residual_group(x, x_size, params), x_size))) + x
    def forward(self, x, x_size, params):
        context = self.scan_context(x, x_size)
        feat = self.residual_group(x, x_size, params, context)  # [B, HW, C]
        feat = self.patch_unembed(feat, x_size)  # [B, C, H, W]

        feat = self.wavelet_enhance(feat)

        # 原有卷积分支保留
        feat = self.conv(feat)

        feat = self.patch_embed(feat)  # [B, HW, C]
        return feat + x


class PatchEmbed(nn.Module):
    r""" Image to Patch Embedding

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)  # b Ph*Pw c
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchUnEmbed(nn.Module):
    r""" Image to Patch Unembedding

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        x = x.transpose(1, 2).view(x.shape[0], self.embed_dim, x_size[0], x_size[1])  # b Ph*Pw c
        return x


class Upsample(nn.Sequential):
    """Upsample module.

    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.
    """

    def __init__(self, scale, num_feat):
        m = []
        self.scale = scale
        self.num_feat = num_feat
        if (scale & (scale - 1)) == 0:  # scale = 2^n
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported. Supported scales: 2^n and 3.')
        super(Upsample, self).__init__(*m)


class CoDSSR(nn.Module):
    """Full CoDSSR with a scale-specific PixelShuffle reconstruction head."""

    def __init__(self, upscale=4, *, aggregation='adaptive', scan_mode='dynamic_dual',
                 modulate_c=True, modulate_delta=True, conditioning='connection',
                 pixel_bypass=True, wavelet_refinement=True, cluster_size=2):
        super().__init__()
        if type(upscale) is not int or upscale not in (2, 4, 8):
            raise ValueError("upscale must be 2, 4 or 8")
        if aggregation not in ('adaptive', 'uniform') or conditioning not in ('connection', 'current'):
            raise ValueError('Invalid aggregation or conditioning')
        if scan_mode not in ('dynamic_dual', 'fixed_dual', 'csh_only', 'racs_only'):
            raise ValueError('Invalid scan_mode')
        if type(cluster_size) is not int or cluster_size not in (1, 2, 4):
            raise ValueError('cluster_size must be 1, 2 or 4')
        if not all(type(x) is bool for x in (modulate_c, modulate_delta, pixel_bypass, wavelet_refinement)):
            raise TypeError('Modulation, pixel bypass and wavelet options must be boolean')
        img_size, patch_size, in_chans = 64, 1, 3
        embed_dim, d_state = 174, 16
        depths, num_heads = (6, ) * 6, (6, ) * 6
        window_size, inner_rank, num_tokens = 16, 64, 128
        convffn_kernel_size, mlp_ratio = 5, 2.0
        norm_layer = nn.LayerNorm
        qkv_bias, ape, patch_norm = True, False, True
        img_range, wre_hf_ratio = 1.0, 0.5
        resi_connection = '1conv'
        kwargs = dict(
            cluster_size=cluster_size, scan_mode=scan_mode, aggregation=aggregation,
            conditioning=conditioning, pixel_bypass=pixel_bypass,
            modulate_c=modulate_c, modulate_delta=modulate_delta,
            structure_dim=16,
            modulation_rank=16,
            c_scale=0.1,
            delta_scale=0.1,
            scan_opts=dict(fuse=(3, 1), stripe=8, kappa=1., block_base=8, ds=2, steps=3),
        )
        num_in_ch = num_out_ch = in_chans
        num_feat = 64
        self.img_range = img_range
        self.mean = torch.tensor([0.4488, 0.4371, 0.4040]).view(1, 3, 1, 1)
        self.upscale = upscale
        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)

        # ------------------------- Deep feature extraction ------------------------- #
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = embed_dim
        self.mlp_ratio = mlp_ratio
        self.window_size = window_size

        # split image into non-overlapping patches
        self.patch_embed = PatchEmbed(img_size=img_size,
                                      patch_size=patch_size,
                                      in_chans=embed_dim,
                                      embed_dim=embed_dim,
                                      norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        # merge non-overlapping patches into image
        self.patch_unembed = PatchUnEmbed(img_size=img_size,
                                          patch_size=patch_size,
                                          in_chans=embed_dim,
                                          embed_dim=embed_dim,
                                          norm_layer=norm_layer if self.patch_norm else None)

        # absolute position embedding
        if self.ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)

        # relative position index
        relative_position_index_SA = self.calculate_rpi_sa()
        self.register_buffer('relative_position_index_SA', relative_position_index_SA)

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = ASSB(
                dim=embed_dim,
                d_state=d_state,
                idx=i_layer,
                input_resolution=(patches_resolution[0], patches_resolution[1]),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                inner_rank=inner_rank,
                num_tokens=num_tokens,
                convffn_kernel_size=convffn_kernel_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                norm_layer=norm_layer,
                downsample=None,
                use_checkpoint=False,
                img_size=img_size,
                patch_size=patch_size,
                resi_connection=resi_connection,
                wre_hf_ratio=wre_hf_ratio,
                **kwargs,
            )
            self.layers.append(layer)
        self.norm = norm_layer(self.num_features)

        self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        self.conv_before_upsample = nn.Sequential(nn.Conv2d(embed_dim, num_feat, 3, 1, 1),
                                                  nn.LeakyReLU(inplace=True))
        self.upsample = Upsample(upscale, num_feat)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)

        self.apply(self._init_weights)
        for group in self.layers:
            for layer in group.residual_group.layers:
                module = layer.assm
                for head in (module.c_out, module.delta_out, module.csh_weight.conv,
                             module.racs_weight.conv):
                    nn.init.zeros_(head.weight)
                    nn.init.zeros_(head.bias)
            nn.init.zeros_(group.wavelet_enhance.fuse[-1].weight)
            nn.init.zeros_(group.wavelet_enhance.fuse[-1].bias)
            if not wavelet_refinement:
                group.wavelet_enhance = nn.Identity()

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x, params):
        x_size = (x.shape[2], x.shape[3])
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed

        for layer in self.layers:
            x = layer(x, x_size, params)

        x = self.norm(x)  # b seq_len c
        x = self.patch_unembed(x, x_size)

        return x

    def calculate_rpi_sa(self):
        coords_h = torch.arange(self.window_size)
        coords_w = torch.arange(self.window_size)

        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing='ij'))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size - 1
        relative_coords[:, :, 0] *= 2 * self.window_size - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        return relative_position_index

    def calculate_mask(self, x_size):
        h, w = x_size
        img_mask = torch.zeros((1, h, w, 1))  # 1 h w 1
        h_slices = (slice(0, -self.window_size), slice(-self.window_size, -(self.window_size // 2)),
                    slice(-(self.window_size // 2), None))
        w_slices = (slice(0, -self.window_size), slice(-self.window_size, -(self.window_size // 2)),
                    slice(-(self.window_size // 2), None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.window_size)  # nw, window_size, window_size, 1
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0,
                                          float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

        return attn_mask

    def forward(self, x):
        # padding
        h_ori, w_ori = x.size()[-2], x.size()[-1]
        mod = self.window_size
        h_pad = ((h_ori + mod - 1) // mod) * mod - h_ori
        w_pad = ((w_ori + mod - 1) // mod) * mod - w_ori
        h, w = h_ori + h_pad, w_ori + w_pad
        x = torch.cat([x, torch.flip(x, [2])], 2)[:, :, :h, :]
        x = torch.cat([x, torch.flip(x, [3])], 3)[:, :, :, :w]

        mean = self.mean.type_as(x)
        x = (x - mean) * self.img_range

        attn_mask = self.calculate_mask([h, w]).to(x.device)
        params = {'attn_mask': attn_mask, 'rpi_sa': self.relative_position_index_SA}

        x = self.conv_first(x)
        x = self.conv_after_body(self.forward_features(x, params)) + x
        x = self.conv_before_upsample(x)
        x = self.conv_last(self.upsample(x))
        x = x / self.img_range + mean
        return x[..., :h_ori * self.upscale, :w_ori * self.upscale]
