"""退化一致性测试。"""
import torch

from ssha.block import SSHABlock


def test_degeneracy_pairwise_edges():
    """|e| ≡ 2：每列恰有 2 个非零。"""
    N, M, d = 8, 4, 6
    blk = SSHABlock(d, N, M)

    with torch.no_grad():
        H_pair = torch.zeros(N, M)
        for e, (i, j) in enumerate([(0, 1), (2, 3), (4, 5), (6, 7)]):
            H_pair[i, e] = 0.5
            H_pair[j, e] = 0.5
        blk.sw.H_logit.data = torch.log(H_pair + 1e-9)
        blk.sw.temp = 1e-3
        blk.sw.w_pre.data.fill_(1.0)
        blk.sw.get_H_base(refresh=True)

    with torch.no_grad():
        _, _, _, H_eff, _ = blk(torch.randn(N, d),
                                torch.ones(N),
                                torch.zeros(M, d), hard=True)

    nnz = (H_eff > 0).sum(dim=0)
    assert torch.all(nnz == 2), f"expected 2 nonzero per column, got {nnz}"


def test_degeneracy_one_hot_H():
    """H one-hot：每行 ≤ 1 个非零。"""
    N, M, d = 8, 8, 6
    blk = SSHABlock(d, N, M)

    with torch.no_grad():
        blk.sw.H_logit.data = torch.log(torch.eye(N, M) + 1e-9)
        blk.sw.temp = 1e-3
        blk.sw.w_pre.data.fill_(1.0)
        blk.sw.get_H_base(refresh=True)

    with torch.no_grad():
        _, _, _, H_eff, _ = blk(torch.randn(N, d),
                                torch.ones(N),
                                torch.zeros(M, d), hard=True)

    nnz = (H_eff > 0).sum(dim=1)
    assert torch.all(nnz <= 1)


def test_degeneracy_continuous_limit():
    """低阈值下软硬门 H_eff 应接近。"""
    N, M, d = 8, 4, 6
    blk = SSHABlock(d, N, M)

    with torch.no_grad():
        blk.sw.H_logit.data = torch.randn(N, M)
        blk.sw.v_th_base.fill_(-20.0)
        blk.sw.w_pre.data.fill_(1.0)

    x = torch.randn(N, d)
    s_v = torch.ones(N)
    y_e = torch.zeros(M, d)

    _, _, _, H_soft, _ = blk(x, s_v, y_e, hard=False)
    blk.reset_state()
    _, _, _, H_hard, _ = blk(x, s_v, y_e, hard=True)

    diff = (H_soft - H_hard).abs().mean().item()
    assert diff < 0.5, f"soft/hard mismatch: {diff}"
