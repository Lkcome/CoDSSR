"""Device-resident CSH/RACS paths. Only shape-dependent Hilbert templates use Python.
The discrete path semantics follow paths, including CSH fill order.
"""
from functools import lru_cache
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from .paths import _hilbert_curve_coords, build_csh_indices, build_racs_indices


@triton.jit
def _walk(Anchors, Next, Seen, Order, M: tl.constexpr, STEPS: tl.constexpr):
    b = tl.program_id(0)
    written = 0
    for i in range(M):
        current = tl.load(Anchors + b * M + i).to(tl.int32)
        visited = tl.load(Seen + b * M + current)
        if visited == 0:
            active = True
            for _ in range(STEPS):
                if active:
                    visited = tl.load(Seen + b * M + current)
                    if visited == 0:
                        tl.store(Seen + b * M + current, 1)
                        tl.store(Order + b * M + written, current)
                        written += 1
                    nxt = tl.load(Next + b * M + current).to(tl.int32)
                    active = nxt != current
                    current = nxt


@triton.jit
def _fuse(CSH, RACS, Seen, Order, Inverse, Source, N: tl.constexpr, CQUOTA: tl.constexpr,
          RQUOTA: tl.constexpr):
    b = tl.program_id(0)
    i = 0
    j = 0
    count = 0
    while count < N:
        taken = 0
        while (i < N) & (taken < CQUOTA):
            pixel = tl.load(CSH + b * N + i).to(tl.int32)
            i += 1
            if tl.load(Seen + b * N + pixel) == 0:
                tl.store(Seen + b * N + pixel, 1)
                tl.store(Order + b * N + count, pixel)
                tl.store(Inverse + b * N + pixel, count)
                tl.store(Source + b * N + count, 0)
                count += 1
                taken += 1
        taken = 0
        while (j < N) & (taken < RQUOTA):
            pixel = tl.load(RACS + b * N + j).to(tl.int32)
            j += 1
            if tl.load(Seen + b * N + pixel) == 0:
                tl.store(Seen + b * N + pixel, 1)
                tl.store(Order + b * N + count, pixel)
                tl.store(Inverse + b * N + pixel, count)
                tl.store(Source + b * N + count, 1)
                count += 1
                taken += 1


@lru_cache(maxsize=32)
def _csh_template(h, w, stripe, block_base, shift, device):
    ys, xs, stripes, branches, row_weights = [], [], [], [], []
    for si, sy in enumerate(range(-shift, h, stripe)):
        lo, hi = max(0, sy), min(h, sy + stripe)
        row_weights.append([1 / (hi - lo) if lo <= y < hi else 0 for y in range(h)])
        for branch, block in enumerate((block_base, max(4, block_base // 2))):
            power = 1 << (block - 1).bit_length()
            coords = _hilbert_curve_coords(power)
            if power != block:
                coords = [(int(y * (block - 1) / (power - 1)), int(x * (block - 1) / (power - 1)))
                          for y, x in coords]
            for bx in range(0, w, block):
                for y, x in coords:
                    y, x = sy + y, bx + x
                    if 0 <= y < h and x < w:
                        ys.append(y)
                        xs.append(x)
                        stripes.append(si)
                        branches.append(branch)
    return (torch.tensor(ys, device=device), torch.tensor(xs, device=device),
            torch.tensor(stripes, device=device), torch.tensor(branches, device=device),
            torch.tensor(row_weights, device=device, dtype=torch.float32))


@torch.no_grad()
def csh_gpu(theta, importance, stripe=8, kappa=1., block_base=8, shift=0):
    b, h, w = theta.shape
    y, x, si, branch, row_weights = _csh_template(h, w, stripe, block_base, shift, str(theta.device))
    offsets = (theta.cos() * kappa).clamp(-stripe // 2, stripe // 2).mean(-1).round().long()
    use_small = (importance.mean(-1) @ row_weights.T) >= .5
    active = use_small[:, si] == branch.bool()[None]
    pixel = y[None] * w + (x[None] + offsets[:, y]) % w
    length = y.numel()
    rank = torch.arange(length, device=theta.device).expand(b, -1)
    rank = rank.masked_fill(~active, length + h * w)
    first = (length + torch.arange(h * w, device=theta.device)).expand(b, -1).clone()
    first.scatter_reduce_(1, pixel, rank, reduce='amin', include_self=True)
    return first.argsort(1)


@torch.no_grad()
def racs_gpu(theta, importance, ds=2, steps=3):
    b, h, w = theta.shape
    pool = lambda v: F.avg_pool2d(v.unsqueeze(1), ds, ds, ceil_mode=True, count_include_pad=False
                                  ).squeeze(1)
    d = pool(importance)
    ux = pool(theta.cos())
    uy = pool(theta.sin())
    norm = (ux.square() + uy.square()).sqrt() + 1e-8
    ux = ux / norm
    uy = uy / norm
    hs, ws = d.shape[-2:]
    m = hs * ws
    cell = torch.arange(m, device=theta.device)
    yy, xx = cell // ws, cell % ws
    dirs = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1], [-1, -1], [-1, 1], [1, -1], [1, 1]],
                        device=theta.device)
    ny = yy[:, None] + dirs[:, 0]
    nx = xx[:, None] + dirs[:, 1]
    valid = (ny >= 0) & (ny < hs) & (nx >= 0) & (nx < ws)
    neighbors = (ny * ws + nx).clamp(0, m - 1)
    score = ux.flatten(1)[:, :, None] * dirs[:, 1] + uy.flatten(
        1)[:, :, None] * dirs[:, 0] + .15 * d.flatten(1)[:, neighbors]
    score = score.masked_fill(~valid[None], -torch.inf)
    next_cell = neighbors[None].expand(b, -1, -1).gather(2, score.argmax(-1, keepdim=True)).squeeze(-1)
    next_cell = torch.where(valid.any(-1)[None], next_cell, cell[None]).contiguous()
    anchors = d.flatten(1).argsort(dim=1, descending=True, stable=True)
    order = torch.empty_like(anchors)
    _walk[(b, )](anchors,
                 next_cell,
                 torch.zeros_like(anchors, dtype=torch.int32),
                 order,
                 m,
                 steps,
                 num_warps=1)
    local = torch.arange(ds * ds, device=theta.device)
    ly = local // ds
    lx = torch.where(ly % 2 == 0, local % ds, ds - 1 - local % ds)
    py = (order // ws)[:, :, None] * ds + ly
    px = (order % ws)[:, :, None] * ds + lx
    valid = ((py < h) & (px < w)).flatten(1)
    pixels = (py * w + px).flatten(1)
    positions = torch.arange(m * ds * ds, device=theta.device).expand(b, -1)
    positions = positions.masked_fill(~valid, m * ds * ds)
    return pixels.gather(1, positions.argsort(dim=1, stable=True)[:, :h * w]).contiguous()


@torch.no_grad()
def fused_paths(theta, importance, opts):
    b, h, w = theta.shape
    n = h * w
    variants = []
    if theta.is_cuda:
        racs = racs_gpu(theta, importance, opts['ds'], opts['steps'])
        for shift in (0, opts['stripe'] // 2):
            csh = csh_gpu(theta, importance, opts['stripe'], opts['kappa'], opts['block_base'], shift)
            index = torch.empty_like(csh)
            inverse = torch.empty_like(csh)
            source = torch.empty_like(csh)
            _fuse[(b, )](csh,
                         racs,
                         torch.zeros_like(csh, dtype=torch.int32),
                         index,
                         inverse,
                         source,
                         n,
                         *opts['fuse'],
                         num_warps=1)
            variants.append((index, inverse, source))
    else:
        # CPU reference is for correctness tests; CUDA never transfers image-dependent data here.
        for shift in (0, opts['stripe'] // 2):
            indices = []
            sources = []
            for sample in range(b):
                args = (h, w, theta[sample:sample + 1], importance[sample:sample + 1])
                orders = [
                    build_csh_indices(*args,
                                      stripe=opts['stripe'],
                                      kappa=opts['kappa'],
                                      block_base=opts['block_base'],
                                      shift=shift).tolist(),
                    build_racs_indices(*args, ds=opts['ds'], steps=opts['steps']).tolist()
                ]
                positions = [0, 0]
                seen = set()
                index = []
                source = []
                while len(index) < n:
                    for origin, quota in enumerate(opts['fuse']):
                        taken = 0
                        while positions[origin] < n and taken < quota:
                            pixel = orders[origin][positions[origin]]
                            positions[origin] += 1
                            if pixel not in seen:
                                seen.add(pixel)
                                index.append(pixel)
                                source.append(origin)
                                taken += 1
                indices.append(index)
                sources.append(source)
            index = torch.tensor(indices, device=theta.device)
            variants.append((index, index.argsort(1), torch.tensor(sources, device=theta.device)))
    return variants
