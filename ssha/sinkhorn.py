"""阶段0：软超边构造的 Sinkhorn 双随机化。"""
import torch


@torch.no_grad()
def sinkhorn_init(H_logit, temp=0.15, n_iter=20):
    A = torch.exp(H_logit / temp)
    for _ in range(n_iter):
        A = A / (A.sum(dim=1, keepdim=True) + 1e-9)
        A = A / (A.sum(dim=0, keepdim=True) + 1e-9)
    return torch.log(A + 1e-9)


@torch.no_grad()
def apply_sinkhorn_to_node(wn, n_iter=20):
    wn.H_logit.data = sinkhorn_init(wn.H_logit.data, wn.temp, n_iter)
    wn._H_base_cache = None
