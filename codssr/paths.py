"""Reference CSH and RACS path construction and trainable scan weights."""
import torch
import torch.nn as nn


def _linear_index(y, x, W):
    return y * W + x


class ScanWeightHead(nn.Module):
    """
    利用 (theta, D) 生成一张 soft 权重图 w(y,x) ∈ (0,1)
    可用于 CSH 或 RACS
    """

    def __init__(self, in_ch=2):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, 1, 1)

    def forward(self, theta, D):
        """
        theta, D: (B,H,W)
        return:  w: (B,H,W)
        """
        # 示例特征: [D, cos(theta)]，也可以换成 sin 等别的组合
        feat = torch.stack([D, torch.cos(theta)], dim=1)  # (B,2,H,W)
        w = torch.sigmoid(self.conv(feat))  # (B,1,H,W)
        return w.squeeze(1)


def _hilbert_curve_coords(n):
    """返回 2^k × 2^k 网格的 Hilbert 次序 (y,x) 列表。n 必须是 2 的幂。"""
    assert (n & (n - 1)) == 0 and n > 0, "n must be power-of-two"

    def rot(n_, x, y, rx, ry):
        if ry == 0:
            if rx == 1:
                x = n_ - 1 - x
                y = n_ - 1 - y
            x, y = y, x
        return x, y

    coords = []
    for d in range(n * n):
        t = d
        x = y = 0
        s = 1
        while s < n:
            rx = 1 & (t // 2)
            ry = 1 & (t ^ rx)
            x, y = rot(s, x, y, rx, ry)
            x += s * rx
            y += s * ry
            t //= 4
            s *= 2
        coords.append((y, x))
    return coords


# ----------------------------
# 1) CSH：曲线条带 + Hilbert 子块 + 坏处加密
# ----------------------------
@torch.no_grad()
def build_csh_indices(H, W, theta, D, stripe=8, kappa=1.0, block_base=8, shift=0, device="cpu"):
    """
    theta: (B,H,W), D: (B,H,W)；输出 idx (H*W,)
    条带内 S 形，行偏移随 θ 微调；子块采用 Hilbert；坏处区域使用更小子块（加密）。
    新增参数: shift (int): 条带起始位置的垂直偏移量 (通常为 stripe//2)
    """
    theta = theta.mean(dim=0)  # (H,W)
    D = D.mean(dim=0)  # (H,W)

    # 行偏移（沿 θ 的 cos 分量，限制幅度）
    offsets = (torch.cos(theta) * kappa).clamp(-stripe // 2, stripe // 2)
    offsets = offsets.mean(dim=1)  # (H,)
    offsets = offsets.round().to(torch.long)

    def hilbert_block_coords(n):
        pow2 = 1 << (n - 1).bit_length()
        hb = _hilbert_curve_coords(pow2)
        if pow2 == n:
            return hb
        out = []
        for (iy, ix) in hb:
            ix = int(ix * (n - 1) / (pow2 - 1))
            iy = int(iy * (n - 1) / (pow2 - 1))
            out.append((iy, ix))
        return out

    def local_block(y0, y1):
        # 简单的自适应：如果区域平均 D 很小（质量好），用大块；否则用小块
        d_local = D[y0:y1].mean()
        return block_base if d_local < 0.5 else max(4, block_base // 2)

    order = []

    # 如果 shift>0，起始点从负数开始 (例如 -4)，这样第一个条带就是 [-4, 4)，
    # 裁剪到图像内变成 [0, 4)，从而实现交错。
    start_sy = -shift

    for sy in range(start_sy, H, stripe):
        # 确定当前条带在图像内的有效行范围
        y_min = max(0, sy)
        y_max = min(H, sy + stripe)

        # 如果条带完全在图像外，跳过
        if y_min >= y_max:
            continue

        blk = local_block(y_min, y_max)
        hb = hilbert_block_coords(blk)

        # 遍历水平方向的块
        for bx in range(0, W, blk):
            # 直接遍历 Hilbert 坐标序列，保证 2D 局部性
            for (iy, ix) in hb:
                y = sy + iy
                x_canonical = bx + ix

                # 边界检查 (Shift 导致 y 可能小于 0，Hilbert 导致 x 可能越界)
                if 0 <= y < H and 0 <= x_canonical < W:
                    # 应用曲线偏移：将 "直线" 的 Hilbert 映射到 "弯曲" 的图像区域
                    # 逻辑：我们在直的 Hilbert 空间游走，读取的是偏移后的图像像素
                    off = int(offsets[y].item())
                    x_img = (x_canonical + off) % W

                    order.append(_linear_index(y, x_img, W))
    # 去重并补齐 (鲁棒性兜底)
    seen = set()
    out = []
    for v in order:
        if v not in seen:
            seen.add(v)
            out.append(v)
    if len(out) < H * W:
        rest = [i for i in range(H * W) if i not in seen]
        out.extend(rest)

    return torch.tensor(out[:H * W], device=device, dtype=torch.long)


# ----------------------------
# 2) RACS：修复感知的跨尺度交错
# ----------------------------
@torch.no_grad()
def build_racs_indices(H, W, theta, D, ds=2, interleave=(3, 1), steps=3, device="cpu"):
    """
    RACS（低分辨率 cross-scale）：
      1) 在低分辨率网格 (Hs, Ws) 上构建路径：按低分 D 优先选起点，并沿低分 θ 的方向做平滑游走；
      2) 将每个低分网格 cell 映射回高分辨率 ds×ds patch，并在 patch 内做局部蛇形扫描；
      3) 输出长度恰为 H*W 的排列索引（每个像素出现一次），可直接用于重排/neighbor。
    注：interleave 保留为兼容参数，此版本不再做“高分蛇形 hi 与 lo 交错”，因为 RACS 本身就是辅助路径。
    """

    # ------- 0) 准备高分 D / θ -------
    dmap = D.mean(dim=0)  # (H, W)
    tmap = theta.mean(dim=0)  # (H, W)

    # ------- 1) 构建低分网格 (Hs, Ws) 并做低分聚合 -------
    Hs = (H + ds - 1) // ds
    Ws = (W + ds - 1) // ds

    d_low = torch.zeros((Hs, Ws), device=dmap.device, dtype=dmap.dtype)
    ux_low = torch.zeros((Hs, Ws), device=dmap.device, dtype=dmap.dtype)
    uy_low = torch.zeros((Hs, Ws), device=dmap.device, dtype=dmap.dtype)

    for gy in range(Hs):
        y0 = gy * ds
        y1 = min(y0 + ds, H)
        for gx in range(Ws):
            x0 = gx * ds
            x1 = min(x0 + ds, W)

            patch_d = dmap[y0:y1, x0:x1]
            d_low[gy, gx] = patch_d.mean()

            # 方向场用 unit-vector 平均，避免角度 wrap-around
            patch_t = tmap[y0:y1, x0:x1]
            ux = torch.cos(patch_t).mean()
            uy = torch.sin(patch_t).mean()
            n = torch.sqrt(ux * ux + uy * uy) + 1e-8
            ux_low[gy, gx] = ux / n
            uy_low[gy, gx] = uy / n

    # ------- 2) 低分锚点（退化优先） -------
    anchors = [(gy, gx) for gy in range(Hs) for gx in range(Ws)]
    anchors.sort(key=lambda p: float(d_low[p[0], p[1]]), reverse=True)

    # ------- 3) 在低分网格上沿方向游走（cross-scale path） -------
    # 8 邻域方向
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

    def best_step(gy, gx):
        vx = float(ux_low[gy, gx])
        vy = float(uy_low[gy, gx])
        best = (gy, gx)
        best_score = -1e9
        for dy, dx in dirs:
            ny, nx = gy + dy, gx + dx
            if 0 <= ny < Hs and 0 <= nx < Ws:
                # 与方向一致性（dot） + 轻微偏向更坏区域（可选）
                dot = vx * dx + vy * dy
                score = dot + 0.15 * float(d_low[ny, nx])
                if score > best_score:
                    best_score = score
                    best = (ny, nx)
        return best

    cell_path = []
    used_cell = set()

    # 先从坏处优先的 anchors 出发，每个起点走 steps 步
    for (gy0, gx0) in anchors:
        if (gy0, gx0) in used_cell:
            continue
        gy, gx = gy0, gx0
        for _ in range(max(1, int(steps))):
            if (gy, gx) not in used_cell:
                used_cell.add((gy, gx))
                cell_path.append((gy, gx))

            ny, nx = best_step(gy, gx)
            # 如果原地不动或下一步已访问过太多，就停止这条游走
            if (ny, nx) == (gy, gx):
                break
            gy, gx = ny, nx

    # 把没覆盖到的低分 cell 按退化优先补齐，保证最终覆盖所有像素
    for (gy, gx) in anchors:
        if (gy, gx) not in used_cell:
            used_cell.add((gy, gx))
            cell_path.append((gy, gx))

    # ------- 4) 低分 cell → 高分 patch 展开（patch 内蛇形扫描） -------
    out = []
    used_pix = set()

    for (gy, gx) in cell_path:
        y0 = gy * ds
        x0 = gx * ds
        y1 = min(y0 + ds, H)
        x1 = min(x0 + ds, W)

        for yy in range(y0, y1):
            xs = list(range(x0, x1))
            if ((yy - y0) % 2) == 1:
                xs = list(reversed(xs))
            for xx in xs:
                idx = _linear_index(yy, xx, W)
                if idx not in used_pix:
                    used_pix.add(idx)
                    out.append(idx)

    # ------- 5) 兜底补齐（理论上不会缺，但保证鲁棒） -------
    if len(out) < H * W:
        for yy in range(H):
            for xx in range(W):
                idx = _linear_index(yy, xx, W)
                if idx not in used_pix:
                    out.append(idx)
                    used_pix.add(idx)

    assert len(out) == H * W, f"RACS produced {len(out)} != {H*W}"
    return torch.tensor(out, device=device, dtype=torch.long)
