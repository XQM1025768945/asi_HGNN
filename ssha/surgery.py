"""阶段2/3：结构手术——prune / split / merge。"""
import torch
import torch.nn as nn


@torch.no_grad()
def _apply_prune(block, keep_mask):
    idx = keep_mask.nonzero(as_tuple=True)[0]
    sw = block.sw
    # 替换 Parameter 对象而非原地改形状：原地 .data= 改变形状会污染
    # autograd 引擎为该叶子缓存的形状元数据，导致后续 backward 形状校验失败
    sw.H_logit = nn.Parameter(sw.H_logit.data[:, idx].contiguous())
    sw.b = nn.Parameter(sw.b.data[:, idx].contiguous())
    sw.v_th_base = nn.Parameter(sw.v_th_base.data[:, idx].contiguous())
    sw.w_post = nn.Parameter(sw.w_post.data[idx].contiguous())
    if sw.u is not None:
        sw.u = sw.u[:, idx].contiguous()
        sw.s = sw.s[:, idx].contiguous()
        sw.a = sw.a[:, idx].contiguous()
        sw.ref = sw.ref[:, idx].contiguous()
        sw.rate_est = sw.rate_est[:, idx].contiguous()
        if sw.s_acc is not None:
            sw.s_acc = sw.s_acc[:, idx].contiguous()
    sw.M = int(idx.numel())
    sw._H_base_cache = None
    block.M = int(idx.numel())


@torch.no_grad()
def _apply_split(block, split_idx):
    sw = block.sw
    new_cols = split_idx.numel()
    if new_cols == 0:
        return 0
    src = sw.H_logit.data[:, split_idx]
    noise = 0.01 * torch.randn_like(src)
    new_H = torch.cat([sw.H_logit.data, src + noise], dim=1)
    new_b = torch.cat([sw.b.data, sw.b.data[:, split_idx]], dim=1)
    new_vth = torch.cat([sw.v_th_base.data, sw.v_th_base.data[:, split_idx]], dim=1)
    new_wpost = torch.cat([sw.w_post.data, sw.w_post.data[split_idx]], dim=0)
    sw.H_logit = nn.Parameter(new_H)
    sw.b = nn.Parameter(new_b)
    sw.v_th_base = nn.Parameter(new_vth)
    sw.w_post = nn.Parameter(new_wpost)
    if sw.u is not None:
        zeros = torch.zeros(sw.u.size(0), new_cols, device=sw.u.device, dtype=sw.u.dtype)
        sw.u = torch.cat([sw.u, zeros], dim=1)
        sw.s = torch.cat([sw.s, zeros], dim=1)
        sw.a = torch.cat([sw.a, zeros], dim=1)
        sw.ref = torch.cat([sw.ref, zeros], dim=1)
        sw.rate_est = torch.cat([sw.rate_est, sw.rate_est[:, split_idx]], dim=1)
        if sw.s_acc is not None:
            sw.s_acc = torch.cat([sw.s_acc, zeros], dim=1)
    sw.M = sw.H_logit.size(1)
    sw._H_base_cache = None
    block.M = sw.M
    return new_cols


@torch.no_grad()
def _apply_merge(block, merge_pairs):
    """合并高相似超边。返回 (合并数, keep_mask)，keep_mask 供调用方对齐梯度/优化状态。"""
    sw = block.sw
    if not merge_pairs:
        return 0, torch.ones(sw.M, dtype=torch.bool, device=sw.H_logit.device)
    H = sw.H_logit.data
    remove = set()
    for i, j in merge_pairs:
        if i in remove or j in remove:
            continue
        H[:, i] = 0.5 * (H[:, i] + H[:, j])
        remove.add(j)
    keep = torch.ones(sw.M, dtype=torch.bool, device=H.device)
    for j in remove:
        keep[j] = False
    _apply_prune(block, keep)
    return len(remove), keep


@torch.no_grad()
def structure_surgery(block, epoch, prune_thr=0.02, merge_cos=0.98,
                      split_grad_thr=None, min_edges=2, max_edges=None):
    sw = block.sw
    if sw.M < 1:
        return {"pruned": 0, "merged": 0, "split": 0}

    # 手术会替换 Parameter 对象（新参数 .grad 为 None），所以必须在进入手术前
    # 快照结构梯度，并让它跟着 prune/merge 的列掩码一起对齐；否则
    # `sw.H_logit.grad is not None` 在剪枝后恒为 False，split 分支永久失效。
    grad = sw.H_logit.grad
    grad = None if grad is None else grad.detach().clone()

    # ---- prune：移除长期沉默超边 ----
    sw.get_H_base(refresh=True)
    edge_activity = sw.a.mean(dim=0)
    dead = edge_activity < prune_thr
    n_alive = int((~dead).sum())
    if n_alive < min_edges:
        k = min(min_edges, sw.M)          # M < min_edges 时 topk 会越界
        _, top_idx = edge_activity.topk(k)
        new_dead = torch.ones_like(dead)
        new_dead[top_idx] = False
        dead = new_dead
    keep = ~dead
    n_pruned = int(dead.sum())
    if n_pruned > 0:
        _apply_prune(block, keep)
        if grad is not None:
            grad = grad[:, keep]
    H_base = sw.get_H_base(refresh=True)

    # ---- merge：合并高相似超边（合并后必须仍保留 min_edges 条）----
    n_merged = 0
    if sw.M >= 2:
        Hn = H_base / (H_base.norm(dim=0, keepdim=True) + 1e-9)
        cos = Hn.T @ Hn
        M = cos.size(0)
        max_merge = max(0, M - min_edges)
        merge_pairs, used = [], set()
        for i in range(M):
            if len(merge_pairs) >= max_merge:
                break
            if i in used:
                continue
            for j in range(i + 1, M):
                if len(merge_pairs) >= max_merge:
                    break
                if j in used:
                    continue
                if cos[i, j] > merge_cos:
                    merge_pairs.append((i, j))
                    used.add(j)
        if merge_pairs:
            n_merged, keep_merge = _apply_merge(block, merge_pairs)
            if grad is not None:
                grad = grad[:, keep_merge]

    # ---- split：高活跃 × 高梯度范数 ----
    n_split = 0
    if split_grad_thr is not None and grad is not None and sw.M >= 1:
        g_norm = grad.norm(dim=0)
        a_mean = sw.a.mean(dim=0)
        if g_norm.numel() == a_mean.numel():
            score = g_norm * a_mean
            cand = (score > split_grad_thr).nonzero(as_tuple=True)[0]
            # 预算上限。split 会复制**每一个**候选列，没有上限时 M 每次调用翻倍
            # （实测 12→24→48→96→192→384→768）。默认最多让 M 翻倍；
            # 传 max_edges 可设绝对上限。
            budget = sw.M if max_edges is None else max(0, int(max_edges) - sw.M)
            if cand.numel() > budget:
                if budget <= 0:
                    cand = cand[:0]
                else:
                    top = score[cand].topk(budget).indices
                    cand = cand[top]
            if cand.numel() > 0:
                n_split = _apply_split(block, cand)

    return {"pruned": n_pruned, "merged": n_merged, "split": n_split}
