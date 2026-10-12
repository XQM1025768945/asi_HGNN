"""baselines/ 回归测试。

覆盖两个已确认的 bug：

1. `baselines/hgnn.py`: `L = H @ (H.T / de)` 中 `de = H.sum(dim=0, keepdim=True)`
   形状为 [1, M]，无法与 [M, N] 的 `H.T` 广播（除非 N == M，且此时静默算错）。
   修复后为 `de.T`，形状 [M, 1]，语义是"每个超边度归一化"。

2. `baselines/spiking_gnn.py`: `lin1` (in_dim -> hid_dim) 被放在 T 循环里反复
   作用于自己的输出，t >= 1 时输入宽度已是 hid_dim，只有 hid_dim == in_dim
   或 T == 1 才不崩。修复后每个时间步都对聚合后的 **输入** 特征做一次
   in_dim -> hid_dim 投影，脉冲在 hid_dim 空间累加，最后按 T 求均值再读出。
"""
import torch

from baselines.hgnn import HGNN
from baselines.spiking_gnn import SpikingGNN


# --------------------------------------------------------------------------
# 手写参考实现：不依赖任何广播技巧，逐维显式表达
# --------------------------------------------------------------------------
def _hgnn_reference(model, X, H):
    N, M = H.shape
    # dv[i] = sum_j H[i, j]  (节点度)   -> [N, 1]
    # de[j] = sum_i H[i, j]  (超边度)   -> [1, M]
    dv = H.sum(dim=1, keepdim=True).clamp(min=1e-6)
    de = H.sum(dim=0, keepdim=True).clamp(min=1e-6)
    # 超边度归一化作用在 H.T 的每一 **行** 上；H.T 形状 [M, N]，
    # 所以必须用 [M, 1] 的 de.T（[1, M] 的 de 会广播错误）。
    Ht_norm = H.T / de.T
    L = torch.mm(H, Ht_norm)                      # [N, N]
    X1 = torch.relu(model.lin1(torch.mm(L, X) / dv))
    return model.lin2(torch.mm(L, X1) / dv)


def _spiking_gnn_reference(model, X, A, hard=False):
    """按"输入投影一次 + T 步 LIF 积分"显式复算。"""
    from ssha.surrogate import spike_fn, soft_gate

    deg = A.sum(dim=1, keepdim=True).clamp(min=1e-6)
    I = model.lin1((A / deg) @ X)                 # [N, hid_dim]，不随时间变化
    u = torch.zeros_like(I)
    acc = torch.zeros_like(I)
    for _ in range(model.T):
        u = model.beta * u + I
        s = spike_fn(u - model.v_th) if hard else soft_gate(u - model.v_th)
        u = u * (1 - s)
        acc = acc + s
    return model.lin2(acc / model.T)


# --------------------------------------------------------------------------
# Bug 1 — HGNN
# --------------------------------------------------------------------------
def test_hgnn_non_square_shapes():
    """N != M：原始代码直接 RuntimeError（tensor a (12) vs b (5)）。"""
    torch.manual_seed(0)
    N, M, in_dim, hid = 12, 5, 6, 8
    model = HGNN(in_dim, hid, 3)
    out = model(torch.randn(N, in_dim), torch.rand(N, M))
    assert out.shape == (N, 3)


def test_hgnn_in_dim_differs_from_n():
    """in_dim != N：题目给出的 N=16, M=8, in_dim=6 组合。"""
    torch.manual_seed(1)
    N, M, in_dim = 16, 8, 6
    model = HGNN(in_dim, 4, 3)
    out = model(torch.randn(N, in_dim), torch.rand(N, M))
    assert out.shape == (N, 3)


def test_hgnn_matches_handwritten_reference():
    """数值正确性：与手写参考一致（N != M，带 bias）。"""
    torch.manual_seed(2)
    N, M, in_dim, hid, C = 7, 4, 3, 5, 2
    model = HGNN(in_dim, hid, C)
    X = torch.randn(N, in_dim)
    H = torch.rand(N, M) + 0.1
    got = model(X, H)
    ref = _hgnn_reference(model, X, H)
    assert torch.allclose(got, ref, atol=1e-6), (got - ref).abs().max()
    # 参考实现必须真的含 L 的耦合，避免退化成恒等映射
    assert not torch.allclose(got, model.lin2(model.lin1(X)))


def test_hgnn_square_case_is_the_buggy_formula_not_silently_wrong():
    """N == M 时旧代码不崩但算错：旧公式结果必须与修复后不同。"""
    torch.manual_seed(3)
    N, in_dim, hid, C = 6, 4, 5, 2
    model = HGNN(in_dim, hid, C)
    X = torch.randn(N, in_dim)
    H = torch.rand(N, N) + 0.1

    dv = H.sum(dim=1, keepdim=True).clamp(min=1e-6)
    de = H.sum(dim=0, keepdim=True).clamp(min=1e-6)
    L_buggy = H @ (H.T / de)                      # 旧写法，N == M 时可广播
    X1 = torch.relu(model.lin1(L_buggy @ X / dv))
    buggy = model.lin2(L_buggy @ X1 / dv)

    fixed = model(X, H)
    assert not torch.allclose(buggy, fixed), "旧公式应当给出不同（错误）的数值"
    assert torch.allclose(fixed, _hgnn_reference(model, X, H), atol=1e-6)


def test_hgnn_gradients_finite():
    torch.manual_seed(4)
    model = HGNN(6, 8, 3)
    X = torch.randn(12, 6, requires_grad=True)
    H = torch.rand(12, 5)
    model(X, H).pow(2).sum().backward()
    for name, p in model.named_parameters():
        assert torch.isfinite(p.grad).all(), name
    assert torch.isfinite(X.grad).all()


# --------------------------------------------------------------------------
# Bug 2 — SpikingGNN
# --------------------------------------------------------------------------
def test_spiking_gnn_in_dim_ne_hid_dim_with_T_gt_1():
    """in_dim != hid_dim 且 T > 1：原始代码 RuntimeError (12x8 and 6x8)。"""
    torch.manual_seed(5)
    N, in_dim, hid, T = 12, 6, 8, 3
    model = SpikingGNN(in_dim, hid, 3, T=T)
    out = model(torch.randn(N, in_dim), torch.rand(N, N))
    assert out.shape == (N, 3)


def test_spiking_gnn_T_equals_1():
    torch.manual_seed(6)
    N, in_dim, hid = 12, 6, 8
    model = SpikingGNN(in_dim, hid, 3, T=1)
    out = model(torch.randn(N, in_dim), torch.rand(N, N))
    assert out.shape == (N, 3)


def test_spiking_gnn_matches_reference_for_several_T():
    """数值正确性（in_dim != hid_dim，T 变化）且输出必须真的依赖 T。

    LIF 膜电位跨时间步累积，所以 T 不同结果必然不同；如果某次改动把 T 变成
    无效参数（例如每步重复对同一输入投影再用 1/T 平均），这里会失败。
    """
    torch.manual_seed(7)
    N, in_dim, hid, C = 10, 4, 7, 3
    A = torch.rand(N, N) + 0.1
    X = torch.randn(N, in_dim)

    outs = {}
    for T in (1, 2, 3, 8):
        m = SpikingGNN(in_dim, hid, C, T=T)
        m.eval() if hasattr(m, "eval") else None
        if T == 1:
            base = m
        else:
            m.load_state_dict(base.state_dict())
        outs[T] = m(X, A)
        assert outs[T].shape == (N, C)
        assert torch.allclose(outs[T], _spiking_gnn_reference(m, X, A), atol=1e-6), T
        assert torch.isfinite(outs[T]).all()

    # T 必须真正起作用：至少有一个 T 与 T=1 的结果不同
    assert not torch.allclose(outs[8], outs[1], atol=1e-6), \
        "T 被时间均值抵消 —— T 成了无效参数"
    assert not torch.allclose(outs[3], outs[1], atol=1e-6)


def test_spiking_gnn_temporal_reduction_is_a_mean_not_a_sum():
    """时间归约必须是 1/T 均值：T 步累加后除以 T，而不是直接累加或只取最后一步。"""
    torch.manual_seed(11)
    N, in_dim, hid = 10, 4, 7
    model = SpikingGNN(in_dim, hid, 3, T=4)
    X = torch.randn(N, in_dim)
    A = torch.rand(N, N)

    got = model(X, A)
    assert torch.allclose(got, _spiking_gnn_reference(model, X, A), atol=1e-6)

    # 累加而**不**除以 T 的写法必须给出不同结果
    from ssha.surrogate import spike_fn
    deg = A.sum(dim=1, keepdim=True).clamp(min=1e-6)
    I = model.lin1((A / deg) @ X)
    u = torch.zeros_like(I)
    acc_sum = torch.zeros_like(I)
    for _ in range(model.T):
        u = model.beta * u + I
        s = spike_fn(u - model.v_th)
        u = u * (1 - s)
        acc_sum = acc_sum + s
    assert not torch.allclose(got, model.lin2(acc_sum), atol=1e-6)
    assert torch.isfinite(got).all()


def test_spiking_gnn_gradients_finite():
    torch.manual_seed(9)
    model = SpikingGNN(6, 8, 3, T=3)
    X = torch.randn(12, 6, requires_grad=True)
    model(X, torch.rand(12, 12)).pow(2).sum().backward()
    for name, p in model.named_parameters():
        assert torch.isfinite(p.grad).all(), name
    assert torch.isfinite(X.grad).all()


def test_spiking_gnn_hard_flag_is_a_real_switch():
    """`hard` 必须是真正的软/硬分支开关（与 SSHA 一致），而不是死参数。

    hard=True  -> 硬 0/1 脉冲（spike_fn：硬前向 + ATan 替代梯度）
    hard=False -> 可微软门 soft_gate
    两者数值必须不同，且梯度都有限。
    """
    torch.manual_seed(10)
    model = SpikingGNN(6, 8, 3, T=3)
    X = torch.randn(12, 6)
    A = torch.rand(12, 12)
    hard_out = model(X, A, hard=True)
    soft_out = model(X, A, hard=False)
    assert not torch.allclose(hard_out, soft_out), "hard 必须是真开关"
    assert torch.allclose(hard_out, _spiking_gnn_reference(model, X, A, hard=True), atol=1e-6)
    assert torch.allclose(soft_out, _spiking_gnn_reference(model, X, A, hard=False), atol=1e-6)

    for flag in (True, False):
        m = SpikingGNN(6, 8, 3, T=3)
        m(X, A, hard=flag).sum().backward()
        for name, p in m.named_parameters():
            assert torch.isfinite(p.grad).all(), (flag, name)
