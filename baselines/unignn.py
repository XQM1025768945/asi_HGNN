"""UniGNN 基线。"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class UniGNN(nn.Module):
    def __init__(self, in_dim, hid_dim, num_classes):
        super().__init__()
        self.lin_v = nn.Linear(in_dim, hid_dim)
        self.lin_e = nn.Linear(hid_dim, hid_dim)
        self.lin_out = nn.Linear(hid_dim, num_classes)

    def forward(self, X, H):
        de = H.sum(dim=0, keepdim=True).clamp(min=1e-6)
        dv = H.sum(dim=1, keepdim=True).clamp(min=1e-6)
        Xv = self.lin_v(X)
        Ye = F.relu(self.lin_e((H.T @ Xv) / de.T))
        X_out = F.relu((H @ Ye) / dv)
        return self.lin_out(X_out)
