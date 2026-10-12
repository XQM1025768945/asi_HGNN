"""工具函数。"""
import random
import numpy as np
import torch


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def rate_encode(x, T, gain=1.0):
    """静态数据 → 泊松率编码。x: [N, d] → [T, N, d]"""
    p = torch.sigmoid(gain * x)
    out = (torch.rand(T, *x.shape, device=x.device) < p).to(x.dtype)
    return out
