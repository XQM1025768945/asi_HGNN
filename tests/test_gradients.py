import torch

from ssha.block import SSHABlock
from ssha.surrogate import spike_fn


def test_H_logit_receives_gradient_train_mode():
    N, M, d = 8, 4, 6
    blk = SSHABlock(d, N, M)
    blk.zero_grad()
    x_out, *_ = blk(torch.randn(N, d),
                    torch.ones(N), torch.zeros(M, d), hard=False)
    x_out.pow(2).mean().backward()
    assert blk.sw.H_logit.grad is not None
    assert blk.sw.H_logit.grad.norm().item() > 1e-8


def test_H_logit_gradient_finite_hard_mode():
    N, M, d = 8, 4, 6
    blk = SSHABlock(d, N, M)
    blk.zero_grad()
    x_out, *_ = blk(torch.randn(N, d),
                    torch.ones(N), torch.zeros(M, d), hard=True)
    x_out.pow(2).mean().backward()
    if blk.sw.H_logit.grad is not None:
        g = blk.sw.H_logit.grad
        assert not torch.isnan(g).any()
        assert not torch.isinf(g).any()


def test_surrogate_gradient_flows_through_spike():
    u = torch.randn(32, requires_grad=True)
    spike_fn(u).sum().backward()
    assert u.grad is not None
    assert u.grad.abs().sum().item() > 0


def test_no_nan_in_backward():
    N, M, d = 8, 4, 6
    blk = SSHABlock(d, N, M)
    blk.zero_grad()
    x_out, *_ = blk(torch.randn(N, d),
                    torch.ones(N), torch.zeros(M, d), hard=False)
    x_out.pow(2).mean().backward()
    for name, p in blk.named_parameters():
        if p.grad is not None:
            assert not torch.isnan(p.grad).any(), f"NaN in {name}"
            assert not torch.isinf(p.grad).any(), f"Inf in {name}"
