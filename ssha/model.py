"""顶层模型：T 步展开 + 分类头。"""
import torch
import torch.nn as nn

from .block import SSHABlock


class SSHAModel(nn.Module):
    def __init__(self, dim, N, M, num_classes, T=8, beta=0.85):
        super().__init__()
        self.T = T
        self.dim = dim
        self.N = N
        self.block = SSHABlock(dim, N, M, beta=beta)
        self.classifier = nn.Linear(dim, num_classes)

    @property
    def M(self):
        """超边数。用属性而非快照：结构手术会改变 block.M，
        原先 `self.M = M` 只在 __init__ 赋值，手术后永远停在旧值。"""
        return self.block.M

    def reset_state(self):
        self.block.reset_state()

    def forward(self, x_seq, hard=False):
        self.reset_state()
        if x_seq.shape[0] < self.T:
            raise ValueError(
                f"x_seq has {x_seq.shape[0]} timesteps but model.T={self.T}")
        x = x_seq[0]
        N, d = x.shape
        s_v = torch.zeros(N, device=x.device, dtype=x.dtype)
        y_e = torch.zeros(self.block.M, d, device=x.device, dtype=x.dtype)

        spike_e = torch.zeros((), device=x.device, dtype=x.dtype)
        spike_ve = torch.zeros((), device=x.device, dtype=x.dtype)
        spike_v = torch.zeros((), device=x.device, dtype=x.dtype)
        H_eff = None
        struct_mass = torch.zeros((), device=x.device, dtype=x.dtype)
        for t in range(self.T):
            x, s_v, y_e, H_eff, s_e = self.block(x_seq[t], s_v, y_e, hard=hard)
            spike_e = spike_e + s_e.sum()
            spike_ve = spike_ve + self.block.sw.s.sum()
            spike_v = spike_v + s_v.sum()
            struct_mass = struct_mass + H_eff.sum()

        logits = self.classifier(x.mean(dim=0))
        return logits, dict(spike_e=spike_e, spike_ve=spike_ve, spike_v=spike_v,
                            H_eff=H_eff, struct_mass=struct_mass)
