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
    denom = M * (M - 1) * (M - 2) / 6 + 1e-9
    return tri / denom


def permutation_test(H, n_perm=200):
    obs = motif_abundance(H)
    N, M = H.shape
    nnz_per_col = (H > 0.5).sum(dim=0)
    null = []
    for _ in range(n_perm):
        H_rand = torch.zeros_like(H)
        for e in range(M):
            k = int(nnz_per_col[e].item())
            if k == 0:
                continue
            idx = torch.randperm(N)[:k]
            H_rand[idx, e] = 1.0
        null.append(motif_abundance(H_rand))
    null = np.array(null)
    p = float((null >= obs).mean())
    return {"obs": obs, "null_mean": float(null.mean()), "p_value": p}


def test_motif_test_runs():
    torch.manual_seed(0)
    H = torch.zeros(20, 6)
    H[:5, 0] = 1
    H[3:8, 1] = 1
    H[5:10, 2] = 1
    H[10:12, 3] = 1
    H[15:17, 4] = 1
    H[18:20, 5] = 1
    result = permutation_test(H, n_perm=100)
    assert 0.0 <= result["p_value"] <= 1.0


def test_motif_test_returns_finite():
    torch.manual_seed(0)
    H = (torch.rand(50, 10) > 0.9).float()
    result = permutation_test(H, n_perm=50)
    assert np.isfinite(result["obs"])
    assert 0.0 <= result["p_value"] <= 1.0
