"""SSHA 块：V→E→V 交错 + 顶点 LIF + 高阶同步事件。"""
import torch
import torch.nn as nn

from .surrogate import spike_fn
from .weight_node import SpikingWeightNode


class SSHABlock(nn.Module):
    def __init__(self, dim, N, M, beta=0.85, gamma=0.1,
                 beta_v=0.9, v_th_v=0.1):
        super().__init__()
        self.dim, self.N, self.M = dim, N, M
        self.gamma = gamma
        # 顶点 LIF 参数。原先 beta_v=0.9 与阈值 0.5 是硬编码常量：
        # read_v 的随机初始化使 I_v 的标准差约 0.577，阈值 0.5 时单步发放率
        # 仅 ~19%，小 N 下经常整条时间链没有任何顶点发放，于是关系层驱动恒为 0，
        # hard 模式 H_eff ≡ 0（实测 N=8/(M=4,T=2) 时 24 个种子里 16 个整链为零）。
        # v_th_v=0.1 把单步顶点发放率提到 ~40%，保证事件驱动链路能真正启动。
        self.beta_v = beta_v
        self.v_th_v = v_th_v

        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_e = nn.Linear(dim, dim, bias=False)
        self.phi = nn.GELU()
        self.gate = nn.Sequential(nn.Linear(dim, 1), nn.Sigmoid())
        self.read_v = nn.Linear(dim, 1)

        self.sw = SpikingWeightNode(N, M, beta=beta)

        self.register_buffer("u_v", None, persistent=False)
        self.register_buffer("ref_v", None, persistent=False)

    def reset_state(self):
        dev = self.W_v.weight.device
        dt = self.W_v.weight.dtype
        self.u_v = torch.zeros(self.N, device=dev, dtype=dt)
        self.ref_v = torch.zeros(self.N, device=dev, dtype=dt)
        self.sw.reset_state()

    def _ensure_state(self):
        if self.u_v is None or self.u_v.shape[0] != self.N:
            self.reset_state()

    def forward(self, x, s_v_prev, y_e_prev, hard=False):
        self._ensure_state()

        H_eff = self.sw(s_v_prev, y_e_prev, hard=hard)

        H_base = self.sw.get_H_base()
        de = H_base.sum(dim=0, keepdim=True) + 1e-9
        dv = H_base.sum(dim=1, keepdim=True) + 1e-9

        # 顶点侧线性变换：W_v 原先只被构造、从未参与前向（梯度恒为 None，
        # 而 README/TECHNICAL 的训练纪律要求前 30% epoch 学习 (W_v, W_e)）。
        x_v = self.W_v(x)
        y_e = self.phi(self.W_e((H_eff.T @ x_v) / de.T))

        x_agg = (H_eff @ y_e) / dv
        g = self.gate(x)
        Lx = x - x_agg
        x_new = x + g * (x_agg - self.gamma * Lx)

        self.ref_v = torch.clamp_min(self.ref_v - 1.0, 0.0)
        active_v = (self.ref_v <= 0).to(x.dtype)
        I_v = self.read_v(x_new).squeeze(-1)
        self.u_v = self.beta_v * self.u_v * active_v + I_v
        s_v = spike_fn(self.u_v - self.v_th_v) * active_v
        self.ref_v = self.ref_v + s_v * 2.0
        self.u_v = self.u_v * (1 - s_v)

        s_e = (self.sw.s.sum(dim=0) > 2.0).to(x.dtype)

        return x_new, s_v, y_e, H_eff, s_e
