"""替代梯度 + 软门 + 稀疏激活。"""
import math
import torch


class ATanSurrogate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha=2.0, clip=5.0):
        ctx.save_for_backward(x)
        ctx.alpha, ctx.clip = alpha, clip
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        a, c = ctx.alpha, ctx.clip
        inner = (math.pi * a * x / 2).clamp(-c, c)
        return g * (a / 2) / (1 + inner.pow(2)), None, None


def spike_fn(x, alpha=2.0):
    return ATanSurrogate.apply(x, alpha)


def soft_gate(x, alpha=3.0):
    return torch.sigmoid(alpha * x)


def sparsemax(z, dim=-1):
    z = z - z.max(dim=dim, keepdim=True).values
    z_sorted, _ = torch.sort(z, dim=dim, descending=True)
    cssv = z_sorted.cumsum(dim=dim)
    k = torch.arange(1, z.size(dim) + 1, device=z.device, dtype=z.dtype)
    shape = [1] * z.dim()
    shape[dim] = -1
    k = k.view(shape)
    cond = 1 + k * z_sorted > cssv
    k_z = (cond * k).max(dim=dim, keepdim=True).values
    tau = (cssv.gather(dim, (k_z - 1).long()) - 1) / k_z
    return torch.clamp(z - tau, min=0.0)


@torch.no_grad()
def hard_topk(X, k, dim=0):
    if k >= X.size(dim):
        return X
    _, idx = torch.topk(X, k=k, dim=dim)
    mask = torch.zeros_like(X).scatter_(dim, idx, 1.0)
    return X * mask
