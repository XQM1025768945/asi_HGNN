"""损失函数集合。"""
import torch
import torch.nn.functional as F


def loss_rate(s, target=0.1):
    tgt = torch.as_tensor(target, device=s.device, dtype=s.dtype)
    return F.mse_loss(s.mean(), tgt)


def loss_sync(s_e, cap=0.3):
    return F.relu(s_e.mean() - cap)


def loss_dual(x, x_rec):
    return F.mse_loss(x, x_rec)


def loss_sparse(H):
    return H.abs().mean()


def loss_energy(spike_ve, budget=0.1):
    tgt = torch.as_tensor(budget, device=spike_ve.device, dtype=spike_ve.dtype)
    return F.relu(spike_ve.mean() - tgt)
