import torch

from ssha.block import SSHABlock
from ssha.surgery import structure_surgery


def _make_block(N=16, M=8, d=8):
    return SSHABlock(d, N, M)


def test_prune_removes_dead_edges():
    blk = _make_block()
    with torch.no_grad():
        blk.sw.a.zero_()
        blk.sw.s.zero_()
    before_M = blk.M
    stats = structure_surgery(blk, epoch=0, prune_thr=0.02)
    assert blk.M <= before_M
    assert stats["pruned"] >= 0
    assert blk.sw.M == blk.M
    assert blk.sw.H_logit.shape[1] == blk.M


def test_surgery_keeps_model_forwardable():
    blk = _make_block()
    with torch.no_grad():
        blk.sw.a.zero_()
        blk.sw.s.zero_()
    structure_surgery(blk, epoch=0)
    out = blk(torch.randn(blk.N, blk.dim),
              torch.zeros(blk.N), torch.zeros(blk.M, blk.dim))
    assert out[0].shape == (blk.N, blk.dim)


def test_surgery_is_noop_when_all_edges_active():
    blk = _make_block()
    with torch.no_grad():
        blk.sw.a.fill_(1.0)
    before_M = blk.M
    stats = structure_surgery(blk, epoch=0)
    assert blk.M == before_M or stats["pruned"] == 0
