"""HGNN 基线。"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class HGNN(nn.Module):
    def __init__(self, in_dim, hid_dim, num_classes):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hid_dim)
        self.lin2 = nn.Linear(hid_dim, num_classes)

    def forward(self, X, H):
        dv = H.sum(dim=1, keepdim=True).clamp(min=1e-6)
        de = H.sum(dim=0, keepdim=True).clamp(min=1e-6)
        L = H @ (H.T / de.T)
        X1 = F.relu(self.lin1(L @ X / dv))
        return self.lin2(L @ X1 / dv)
