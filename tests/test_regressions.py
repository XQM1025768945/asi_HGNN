"""核心修复的回归测试。

每个用例都对应一处已确认的缺陷，并且在修复前的代码上会失败。
"""
import math

import pytest
import torch
import torch.nn.functional as F

from ssha.block import SSHABlock
from ssha.diagnosis import diagnose_block, motif_abundance
from ssha.losses import loss_sparse
from ssha.model import SSHAModel
from ssha.surgery import structure_surgery
from ssha.weight_node import SpikingWeightNode


# --------------------------------------------------------------------------
# 1. soft 门必须用"复位前"膜电位
# --------------------------------------------------------------------------
def test_soft_gate_uses_pre_reset_potential():
    """发放的单元必须拿到**更大**的门值。

    旧代码在 `self.u = self.u * (1 - s_new)` 之后才取 u 做门，
    恰好把发放单元的膜电位清零，导致门与脉冲反相关。
    """
    torch.manual_seed(0)
    wn = SpikingWeightNode(N=1, M=2, beta=0.85)
    with torch.no_grad():
        wn.v_th_base.fill_(math.log(math.expm1(0.5)))   # softplus -> 0.5
        wn.w_pre.zero_()
        wn.w_post.zero_()
        wn.b.copy_(torch.tensor([[2.0, 0.3]]))          # 单元0 发放，单元1 静息
        wn.H_logit.zero_()                              # H_base = [0.5, 0.5]

    wn.reset_state()
    with torch.no_grad():
        H_hard = wn(torch.zeros(1), torch.zeros(2, 4), hard=True)
    wn.reset_state()
    with torch.no_grad():
        H_soft = wn(torch.zeros(1), torch.zeros(2, 4), hard=False)

    assert H_hard[0, 0] > H_hard[0, 1], "硬分支：发放单元应占全部权重"
    assert H_soft[0, 0] > H_soft[0, 1], "soft 门与脉冲反相关（bug 未修复）"

    # 门必须等于 sigmoid(3*(u_pre - v_th))
    expected_gate = torch.sigmoid(3.0 * (torch.tensor([2.0, 0.3]) - 0.5))
    actual_gate = H_soft[0] / 0.5
    assert torch.allclose(actual_gate, expected_gate, atol=1e-6), (actual_gate, expected_gate)


def test_soft_and_hard_agree_when_gate_is_open():
    """全开门时软/硬分支应高度一致（退化契约 #3 的严格化）。

    修复前该误差为 0.14 量级，修复后为 0.016 量级；阈值取 0.05
    足以分辨两者，又能容纳残差门控的固有差异。
    """
    torch.manual_seed(0)
    N, M, d = 8, 4, 6
    blk = SSHABlock(d, N, M)
    with torch.no_grad():
        blk.sw.H_logit.data = torch.randn(N, M)
        blk.sw.v_th_base.fill_(-20.0)      # 阈值极低 -> 全发放
        blk.sw.w_pre.data.fill_(1.0)
        blk.sw.w_post.zero_()
        blk.sw.b.zero_()
    x = torch.randn(N, d)
    with torch.no_grad():
        _, _, _, H_soft, _ = blk(x, torch.ones(N), torch.zeros(M, d), hard=False)
        blk.reset_state()
        _, _, _, H_hard, _ = blk(x, torch.ones(N), torch.zeros(M, d), hard=True)
    diff = (H_soft - H_hard).abs().mean().item()
    assert diff < 0.05, f"soft/hard mismatch = {diff:.4f}"


# --------------------------------------------------------------------------
# 2. W_v 必须参与前向
# --------------------------------------------------------------------------
def test_w_v_participates_in_forward():
    """旧代码构造了 W_v 却从不调用：梯度恒为 None，扰动不影响输出。"""
    torch.manual_seed(0)
    blk = SSHABlock(6, 8, 4)
    executed = []
    handles = []
    import torch.nn as nn
    for name, mod in blk.named_modules():
        if isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(
                lambda m, i, o, n=name: executed.append(n)))
    x = torch.randn(8, 6)
    blk.zero_grad()
    out = blk(x, torch.zeros(8), torch.zeros(4, 6))
    out[0].pow(2).mean().backward()
    for h in handles:
        h.remove()

    assert "W_v" in executed, f"W_v 未参与前向；已执行: {executed}"
    assert blk.W_v.weight.grad is not None, "W_v 梯度为 None"
    assert blk.W_v.weight.grad.abs().sum() > 0, "W_v 梯度恒为零"

    # 扰动必须改变输出
    torch.manual_seed(0)
    a = SSHABlock(6, 8, 4)
    torch.manual_seed(0)
    b = SSHABlock(6, 8, 4)
    b.load_state_dict(a.state_dict())
    with torch.no_grad():
        b.W_v.weight.add_(5.0)
    with torch.no_grad():
        ya = a(x, torch.zeros(8), torch.zeros(4, 6))[0]
        yb = b(x, torch.zeros(8), torch.zeros(4, 6))[0]
    assert not torch.allclose(ya, yb), "扰动 W_v 不影响输出 —— W_v 是死参数"


# --------------------------------------------------------------------------
# 3. 顶点 LIF 通路不能是梯度孤岛
# --------------------------------------------------------------------------
def test_vertex_readout_and_refractory_receive_gradient():
    """w_pre 零初始化会让 dI/ds_v_prev = 0，read_v / lam_ref 拿不到梯度。"""
    torch.manual_seed(0)
    model = SSHAModel(dim=32, N=64, M=16, num_classes=5, T=8)
    x_seq = torch.randn(8, 64, 32)
    model.zero_grad()
    logits, _ = model(x_seq, hard=False)
    F.cross_entropy(logits.unsqueeze(0), torch.tensor([1])).backward()

    for name in ("block.read_v.weight", "block.read_v.bias",
                 "block.sw.lam_ref", "block.sw.w_pre"):
        p = dict(model.named_parameters())[name]
        assert p.grad is not None, f"{name} 梯度为 None"
        assert p.grad.abs().sum() > 0, f"{name} 梯度恒为零（梯度孤岛）"


# --------------------------------------------------------------------------
# 4. 关系层必须真的发放（不能是死启动）
# --------------------------------------------------------------------------
def test_relation_layer_is_alive_in_soft_mode():
    torch.manual_seed(0)
    model = SSHAModel(dim=32, N=64, M=16, num_classes=5, T=8)
    x_seq = torch.randn(8, 64, 32)
    with torch.no_grad():
        _, aux = model(x_seq, hard=False)
    assert float(aux["spike_ve"]) > 0, "关系层从不发放（死启动）"
    assert float(aux["spike_v"]) > 0, "顶点 LIF 从不发放"
    assert float(aux["H_eff"].sum()) > 0


def test_hard_mode_is_not_identically_zero():
    """hard 模式下 H_eff 恒为 0 时，图项完全不参与，事件驱动推理名存实亡。

    注意 H_eff 只是**最后一步**的结构，硬模式下 LIF 有不应期，最后一步可能
    恰好全部处于静默；因此这里检查整条时间链累积的结构质量 struct_mass。
    """
    torch.manual_seed(0)
    model = SSHAModel(dim=32, N=64, M=16, num_classes=5, T=8)
    x_seq = torch.randn(8, 64, 32)
    with torch.no_grad():
        _, aux = model(x_seq, hard=True)
    assert float(aux["spike_ve"]) > 0, "hard 模式零脉冲：H_eff 恒为 0"
    assert float(aux["struct_mass"]) > 0, "hard 模式整条时间链的结构质量恒为 0"


def test_aux_exposes_vertex_spikes():
    """能耗计量需要真实顶点脉冲数（原先 eval.py 传的是 torch.ones(N)）。"""
    torch.manual_seed(0)
    model = SSHAModel(dim=8, N=16, M=8, num_classes=3, T=4)
    with torch.no_grad():
        _, aux = model(torch.randn(4, 16, 8))
    assert "spike_v" in aux
    assert float(aux["spike_v"]) > 0


def test_effective_threshold_matches_v_th_argument():
    """v_th 必须是**有效**阈值：softplus(v_th_base) == v_th。

    若把 v_th 直接填进 softplus 空间，`v_th=0.5` 实际会得到 0.974，
    小 N 配置下驱动普遍不足（见下一个用例）。
    """
    wn = SpikingWeightNode(4, 3, v_th=0.2)
    eff = F.softplus(wn.v_th_base)
    assert torch.allclose(eff, torch.full_like(eff, 0.2), atol=1e-5), eff[0, 0].item()
    wn2 = SpikingWeightNode(4, 3, v_th=0.5)
    eff2 = F.softplus(wn2.v_th_base)
    assert torch.allclose(eff2, torch.full_like(eff2, 0.5), atol=1e-5), eff2[0, 0].item()


def test_relation_layer_alive_across_configs_and_seeds():
    """关系层启动必须稳健，不能依赖某个规模或种子。

    阈值取 softplus(0.5)=0.974 时，N=16 的 8 个种子里有 4 个整条时间链零发放；
    修复后（有效阈值 0.2）实测 48 组 (config, seed) 组合零死启动。
    """
    configs = [(16, 8, 8, 4), (32, 12, 16, 4), (64, 16, 32, 8), (128, 32, 32, 8)]
    for (N, M, dim, T) in configs:
        for seed in range(6):
            torch.manual_seed(seed)
            model = SSHAModel(dim, N, M, 5, T=T)
            with torch.no_grad():
                _, aux = model(torch.randn(T, N, dim), hard=False)
            assert float(aux["spike_ve"]) > 0, f"死启动: N={N} M={M} seed={seed}"


# --------------------------------------------------------------------------
# 5. 结构手术：split 必须可达
# --------------------------------------------------------------------------
def test_split_is_reachable_after_prune():
    """_apply_prune 替换 Parameter 后 .grad 变 None，
    旧守卫 `sw.H_logit.grad is not None` 让 split 永久失效。"""
    torch.manual_seed(0)
    blk = SSHABlock(6, 8, 4)
    with torch.no_grad():
        blk.sw.a.fill_(1.0)
        blk.sw.a[:, 0] = 0.0                       # 强制剪掉一条
        blk.sw.H_logit.grad = torch.ones_like(blk.sw.H_logit)
    stats = structure_surgery(blk, 0, prune_thr=0.02, merge_cos=2.0,
                              split_grad_thr=0.0)
    assert stats["pruned"] == 1, stats
    assert stats["split"] > 0, f"split 在剪枝后不可达: {stats}"


def test_split_is_noop_without_grad():
    torch.manual_seed(0)
    blk = SSHABlock(6, 8, 4)
    with torch.no_grad():
        blk.sw.a.fill_(1.0)
    stats = structure_surgery(blk, 0, merge_cos=2.0, split_grad_thr=0.0)
    assert stats["split"] == 0


# --------------------------------------------------------------------------
# 6. 结构手术的边界条件
# --------------------------------------------------------------------------
def test_surgery_survives_M_below_min_edges():
    """M < min_edges 时 topk 越界（原先 RuntimeError: selected index k out of range）。"""
    torch.manual_seed(0)
    blk = SSHABlock(6, 8, 1)
    with torch.no_grad():
        blk.sw.a.zero_()
    stats = structure_surgery(blk, 0)              # 不得抛异常
    assert blk.M == 1
    assert stats["pruned"] == 0


def test_merge_never_drops_below_min_edges():
    """merge 曾可把 M 压到 1，使下一次手术调用崩溃。"""
    torch.manual_seed(0)
    blk = SSHABlock(6, 8, 4)
    with torch.no_grad():
        for c in (1, 2, 3):
            blk.sw.H_logit.data[:, c] = blk.sw.H_logit.data[:, 0]
        blk.sw.a.fill_(1.0)
    stats = structure_surgery(blk, 0, prune_thr=0.02, merge_cos=0.98, min_edges=2)
    assert stats["merged"] == 2, stats
    assert blk.M == 2, f"M 被压到 {blk.M}，低于 min_edges=2"
    # 第二次调用不得崩溃
    structure_surgery(blk, 1, prune_thr=0.02, merge_cos=0.98, min_edges=2)


def test_surgery_keeps_state_shapes_consistent():
    torch.manual_seed(0)
    blk = SSHABlock(6, 8, 4)
    with torch.no_grad():
        blk.sw.a.zero_()
    structure_surgery(blk, 0)
    sw = blk.sw
    assert sw.M == blk.M
    assert sw.H_logit.shape[1] == blk.M
    assert sw.b.shape[1] == blk.M
    assert sw.v_th_base.shape[1] == blk.M
    assert sw.u.shape[1] == blk.M
    assert sw.a.shape[1] == blk.M
    assert sw.rate_est.shape[1] == blk.M
    assert sw.w_post.shape[0] == blk.M
    # 术后必须仍可前向 + 反向（opt 重建后）
    out = blk(torch.randn(blk.N, blk.dim), torch.zeros(blk.N),
              torch.zeros(blk.M, blk.dim))
    out[0].pow(2).mean().backward()


# --------------------------------------------------------------------------
# 7. SSHAModel.M 必须跟随手术
# --------------------------------------------------------------------------
def test_model_M_tracks_block_M_after_surgery():
    torch.manual_seed(0)
    model = SSHAModel(dim=8, N=16, M=8, num_classes=3, T=2)
    with torch.no_grad():
        model.block.sw.a.zero_()
    structure_surgery(model.block, 0)
    assert model.M == model.block.M, f"model.M={model.M} 与 block.M={model.block.M} 不一致"
    assert model.block.sw.H_logit.shape[1] == model.M
    # 属性必须随属性访问实时反映
    assert model.M != 8


# --------------------------------------------------------------------------
# 8. 诊断指标不能结构性恒为零
# --------------------------------------------------------------------------
def test_motif_abundance_is_not_structurally_zero():
    """H_base 是行 softmax，0.5 阈值下每行至多 1 个非零 -> 模体恒为 0。"""
    torch.manual_seed(0)
    H = torch.softmax(torch.randn(64, 16) / 0.15, dim=1)
    assert motif_abundance(H, threshold=0.5) == 0.0, "该阈值下应当退化"
    # 默认的 top-k 隶属必须给出非零的模体丰度
    assert motif_abundance(H) > 0.0, "模体丰度仍结构性恒为 0"


def test_motif_abundance_backward_compatible_on_binary_incidence():
    """threshold 显式给定时必须走二值关联矩阵分支（向后兼容）。"""
    torch.manual_seed(0)
    H = torch.zeros(20, 6)
    # 三条两两相交的超边：{0..4} / {3..7} / {2..4}
    H[:5, 0] = 1
    H[3:8, 1] = 1
    H[2:5, 2] = 1
    # 三条互不相交的超边，不应贡献模体
    H[10:12, 3] = 1
    H[15:17, 4] = 1
    H[18:20, 5] = 1

    val = motif_abundance(H, threshold=0.5)
    assert 0.0 <= val <= 1.0
    # 6 条超边 -> C(6,3)=20 个三元组；只有 {0,1,2} 这一个两两相交
    assert val == pytest.approx(1.0 / 20, abs=1e-12), f"expected exactly one triad, got {val}"

    # 只保留那三条相交超边时，是唯一一个三元组 -> 丰度 1.0
    H3 = H[:, :3].clone()
    assert motif_abundance(H3, threshold=0.5) == 1.0


def test_diagnose_block_reflects_current_parameters():
    torch.manual_seed(0)
    blk = SSHABlock(8, 16, 8)
    blk(torch.randn(16, 8), torch.zeros(16), torch.zeros(8, 8))
    before = diagnose_block(blk)
    with torch.no_grad():
        blk.sw.H_logit[:, 0] += 5.0
    after = diagnose_block(blk)
    assert after["lambda_2"] != before["lambda_2"], "diagnose_block 返回了过期的 H_base"


def test_spike_metrics_use_time_averaged_rate():
    """诊断不能只取最后一步的脉冲。

    LIF 有不应期，`sw.s` 是**最后一步**的瞬时脉冲，可能恰好全零；
    实测 `diagnose.py` 曾在整条时间链活跃（trace_mean=0.21）时报出
    rate/sync/entropy/fano 全为 0。
    """
    torch.manual_seed(0)
    model = SSHAModel(dim=32, N=64, M=16, num_classes=5, T=8)
    with torch.no_grad():
        model(torch.randn(8, 64, 32), hard=False)
    sw = model.block.sw
    m = diagnose_block(model.block)
    assert sw.n_steps == 8, sw.n_steps
    assert float(sw.s_acc.sum()) > 0
    assert m["rate"] > 0, "时间平均发放率为 0"
    assert m["fano"] > 0
    # 逐元素时间平均必须等于总脉冲 / 步数
    assert abs(m["rate"] - float(sw.s_acc.mean()) / sw.n_steps) < 1e-6


def test_spike_metrics_after_surgery_stay_consistent():
    """手术裁剪 s_acc 后诊断不能因形状不匹配而崩溃或回退。"""
    torch.manual_seed(0)
    blk = SSHABlock(8, 16, 8)
    blk(torch.randn(16, 8), torch.zeros(16), torch.zeros(8, 8))
    with torch.no_grad():
        blk.sw.a.fill_(1.0)
    structure_surgery(blk, 0, prune_thr=100.0, min_edges=2)
    assert blk.sw.s_acc.shape[1] == blk.M
    with torch.no_grad():
        blk(torch.randn(16, 8), torch.zeros(16), torch.zeros(blk.M, 8))
    m = diagnose_block(blk)
    assert m["rate"] >= 0 and m["fano"] >= 0


# --------------------------------------------------------------------------
# 9. 记录稀疏正则为何不能用 H_base
# --------------------------------------------------------------------------
def test_loss_sparse_on_H_base_is_constant():
    """H_base 行和为 1 => 元素均值恒为 1/M => 梯度为零。
    稀疏正则必须作用在 H_eff 上（train.py 已如此）。"""
    torch.manual_seed(0)
    M = 8
    wn = SpikingWeightNode(16, M)
    H = wn.get_H_base(refresh=True)
    assert torch.allclose(loss_sparse(H), torch.tensor(1.0 / M), atol=1e-6)
