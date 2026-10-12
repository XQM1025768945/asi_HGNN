"""前置检验：模体丰度 vs 随机超图。"""
import numpy as np
import torch


def motif_abundance(H):
    H = (H > 0.5).float()
    M = H.shape[1]
    share = H.T @ H
    tri = 0.0
    for i in range(M):
        for j in range(i + 1, M):
            for k in range(j + 1, M):
                if share[i, j] > 0 and share[j, k] > 0 and share[i, k] > 0:
                    tri += 1.0
    return tri / (M * (M - 1) * (M - 2) / 6 + 1e-9)


def motif_pretest(H, n_perm=200):
    obs = motif_abundance(H)
    N, M = H.shape
    k_per_col = (H > 0.5).sum(dim=0)
    null = []
    for _ in range(n_perm):
        H_rand = torch.zeros_like(H)
        for e in range(M):
            k = int(k_per_col[e].item())
            if k == 0:
                continue
            idx = torch.randperm(N)[:k]
            H_rand[idx, e] = 1.0
        null.append(motif_abundance(H_rand))
    null = np.array(null)
    return {"obs": obs, "null_mean": float(null.mean()),
            "p_value": float((null >= obs).mean())}
