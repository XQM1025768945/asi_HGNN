import torch

from ssha.block import SSHABlock
from ssha.model import SSHAModel
from ssha.weight_node import SpikingWeightNode


def test_weight_node_output_shape():
    N, M, d = 16, 8, 12
    wn = SpikingWeightNode(N, M)
    H = wn(torch.zeros(N), torch.zeros(M, d))
    assert H.shape == (N, M)
    assert torch.all(H >= 0)


def test_block_io_shapes():
    N, M, d = 16, 8, 12
    blk = SSHABlock(d, N, M)
    x = torch.randn(N, d)
    out = blk(x, torch.zeros(N), torch.zeros(M, d))
    x_new, s_v, y_e, H_eff, s_e = out
    assert x_new.shape == (N, d)
    assert s_v.shape == (N,)
    assert y_e.shape == (M, d)
    assert H_eff.shape == (N, M)
    assert s_e.shape == (M,)


def test_model_forward_shapes(model, x_seq, small_cfg):
    logits, aux = model(x_seq)
    assert logits.shape == (small_cfg["num_classes"],)
    assert float(aux["spike_e"]) >= 0
    assert float(aux["spike_ve"]) >= 0


def test_state_reset_is_idempotent(model, x_seq):
    model.reset_state()
    u1 = model.block.sw.u.clone()
    model.reset_state()
    u2 = model.block.sw.u.clone()
    assert torch.allclose(u1, u2)
    assert torch.all(u1 == 0)


def test_dtype_consistency(model, x_seq):
    model = model.to(torch.float64)
    logits, _ = model(x_seq.to(torch.float64))
    assert logits.dtype == torch.float64
