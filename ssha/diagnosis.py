"""阶段1：结构诊断——谱、曲率、模体、脉冲指标。"""
import torch


@torch.no_grad()
def hypergraph_laplacian(H):
    """L = I - Dv^{-1/2} H De^{-1} H^T Dv^{-1/2}"""
    H = H.float()
    dv = H.sum(dim=1) + 1e-9
    de = H.sum(dim=0) + 1e-9
    Dv_inv_sqrt = dv.pow(-0.5).diag()
    De_inv = de.pow(-1.0).diag()
    L = torch.eye(H.size(0), device=H.device) \
        - Dv_inv_sqrt @ H @ De_inv @ H.T @ Dv_inv_sqrt
    return L


@torch.no_grad()
def spectral_metrics(H):
    L = hypergraph_laplacian(H)
    ev = torch.linalg.eigvalsh(L).clamp(min=0)
    lam2 = float(ev[1]) if ev.numel() > 1 else 0.0
    gap = float(ev[1] - ev[0]) if ev.numel() > 1 else 0.0
    rho = float(ev[-1])
    return {"lambda_2": lam2, "spectral_gap": gap, "rho": rho}


@torch.no_grad()
def ollivier_ricci_approx(H):
    """简化曲率：负值集中 = 信息瓶颈的粗代理。"""
    H = (H > 0.5).float()
    dv = H.sum(dim=1) + 1e-9
    deg = dv / dv.max().clamp(min=1e-9)
    return deg.mean().item() - deg.std().item()


@torch.no_grad()
def motif_abundance(H, threshold=None, top_k_per_row=2):
    """三阶模体丰度：三条超边两两共享顶点。

    二值化策略必须显式选择，因为 H_base = softmax(H_logit/temp, dim=1) 是
    **行随机**矩阵（每行和为 1）：任何一行里至多只有一个元素能超过 0.5，
    用 0.5 阈值二值化会得到"每行至多 1 个非零"的关联矩阵，各列互不共享顶点，
    模体丰度恒等于 0（对所有 M >= 2 都成立），指标完全失效。

    两种策略互斥，threshold 优先：
    - 默认（top_k_per_row=2）：每行取 top-k 作为隶属，适用于行随机的软关联矩阵；
    - threshold 给定（如 0.5）：H > threshold，适用于二值关联矩阵；
    - 显式传 top_k_per_row=None 且不给 threshold：退回 threshold=0.5。
    """
    if threshold is not None:
        top_k_per_row = None          # 两者互斥；threshold 优先
    if H.dim() != 2:
        # 高维输入会让 mask.T @ mask 广播失败或给出 >1 的"丰度"（实测 3-D 输入
        # 返回 7.17，而该指标定义域是 [0, 1]），必须显式拒绝。
        raise ValueError(
            "motif_abundance expects a 2-D incidence/association matrix, "
            f"got shape {tuple(H.shape)}")
    M = H.size(1)
    if top_k_per_row is not None:
        k = min(int(top_k_per_row), M)
        if k <= 0:
            return 0.0
        idx = H.topk(k, dim=1).indices
        mask = torch.zeros_like(H, dtype=torch.bool).scatter_(1, idx, True)
    else:
        t = 0.5 if threshold is None else float(threshold)
        mask = H > t
    mask = mask.float()
    if M < 3:
        return 0.0                        # 分母为 0；不存在三阶模体
    # 三阶模体 = 二值"超边共享图"里的三角形个数。
    # 用 trace(A^3)/6 向量化计数（每个三角形被数 6 次），
    # 与三重 Python 循环等价，但 M=256 时从 ~2.8e6 次迭代降到一次矩阵乘。
    A = (mask.T @ mask)
    A = (A > 0).to(mask.dtype)
    A.fill_diagonal_(0)
    tri = float((A @ A * A).sum()) / 6.0
    denom = M * (M - 1) * (M - 2) / 6    # M>=3 时恒 >= 1，无需 epsilon
    return tri / denom


@torch.no_grad()
def spike_metrics(sw):
    """脉冲统计。

    默认用**跨时间步累计**的发放率（sw.s_acc / sw.n_steps），而不是最后一步的
    sw.s：LIF 有不应期，最后一步可能恰好全部静默，于是 rate/sync/entropy/fano
    全报 0，看起来像"网络没在发放"，即使整条时间链很活跃。只有当时序累计不可用
    （例如手工构造的 weight node 从未 forward 过）才退回瞬时 s。
    """
    s = sw.s
    s_acc = getattr(sw, "s_acc", None)
    n = int(getattr(sw, "n_steps", 0))
    if s_acc is not None and n > 0 and s_acc.shape == s.shape:
        s = s_acc / n
    a = sw.a
    rate = float(s.mean())
    sync = float(s.sum(dim=0).pow(2).mean())
    if s.numel() > 0 and s.mean() > 0 and s.mean() < 1:
        p = s.mean()
        entropy = float(-(p * (p + 1e-9).log() + (1 - p) * (1 - p + 1e-9).log()))
    else:
        entropy = 0.0
    fanof = float(s.var() / (s.mean() + 1e-9))
    return {"rate": rate, "sync": sync, "entropy": entropy,
            "fano": fanof, "trace_mean": float(a.mean())}


@torch.no_grad()
def diagnose_block(block):
    # 必须 refresh：缓存里的 H_base 属于上一次前向时的参数，
    # 直接取缓存会在参数更新后返回过期结构指标。
    H = block.sw.get_H_base(refresh=True)
    d = {}
    d.update(spectral_metrics(H))
    d["ricci"] = ollivier_ricci_approx(H)
    d["motif"] = motif_abundance(H)
    d.update(spike_metrics(block.sw))
    return d
