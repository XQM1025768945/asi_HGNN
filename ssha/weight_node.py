"""脉冲权重节点：关联张量 H 的每个元素是一个脉冲节点。"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .surrogate import spike_fn, soft_gate, hard_topk


class SpikingWeightNode(nn.Module):
    def __init__(self, N, M, beta=0.85, rho=0.9, v_th=0.2,
                 tau_ref=3.0, topk=8, temp=0.15,
                 homeo_rate=0.01, target_rate=0.1, drive_init=1.0):
        super().__init__()
        self.N, self.M = N, M
        self.beta, self.rho = beta, rho
        self.tau_ref = tau_ref
        self.topk = topk
        self.temp = temp
        self.homeo_rate = homeo_rate
        self.target_rate = target_rate
        self.drive_init = drive_init

        self.H_logit = nn.Parameter(torch.randn(N, M) / math.sqrt(M))
        # 驱动权重必须非零初始化。s_v_prev 驱动项是乘法 I = w_pre * s_v_prev，
        # w_pre = 0 时 dI/ds_v_prev = 0，顶点 LIF 读出头 read_v 与 lam_ref
        # 在整个训练过程中拿不到任何梯度（实测梯度恰为 0），且 I ≡ 0 < v_th
        # 让关系层永不发放（死启动，hard 模式下 H_eff ≡ 0）。
        # 用**半正态**（|N(0, drive_init²)|）而非零均值高斯：驱动源 s_v_prev 与
        # ‖y_e_prev‖ 都非负，零均值高斯会让约一半的行永远压不过阈值，小 N 下
        # 整条时间链零发放（实测 N=8/(M=4,T=2) 时 24 个种子里 7 个 struct_mass==0）。
        # b 仍保持零初始化：留一条"无偏置"基线，且退化契约 |e|=2 依赖
        # 全开门时 H_base 的支撑不变（随机 b 会让部分节点不发放而破坏支撑）。
        self.w_pre = nn.Parameter(drive_init * torch.randn(N).abs())
        self.w_post = nn.Parameter(drive_init * torch.randn(M).abs())
        self.b = nn.Parameter(torch.zeros(N, M))
        # v_th 是**有效**静息阈值（默认 0.2）。v_th_base 取 softplus 的反函数，
        # 使 softplus(v_th_base) == v_th，参数名与语义一致。
        # 若直接把 0.5 填进 softplus 空间，实际阈值会是 softplus(0.5)=0.974，
        # 小 N 配置下顶点脉冲（~10% 发放率）乘 w_pre 后普遍低于该阈值 ——
        # 实测 N=16 时 8 个种子里有 4 个整条时间链零发放（死启动）。
        self.v_th_base = nn.Parameter(
            torch.full((N, M), math.log(math.expm1(max(v_th, 1e-6)))))
        self.lam_ref = nn.Parameter(torch.tensor(0.5))

        self.register_buffer("u", None, persistent=False)
        self.register_buffer("s", None, persistent=False)
        self.register_buffer("a", None, persistent=False)
        self.register_buffer("ref", None, persistent=False)
        self.register_buffer("rate_est", None, persistent=False)
        # 跨时间步累计的脉冲，供诊断使用。只取最后一步的 s 会在不应期
        # 恰好静默时给出全零指标（表现为"网络没在发放"，即使整条时间链很活跃）。
        self.register_buffer("s_acc", None, persistent=False)
        self.n_steps = 0

        self._H_base_cache = None
        self.reset_state()

    # ---------- 状态 ----------
    def reset_state(self):
        dev = self.H_logit.device
        dt = self.H_logit.dtype
        self.u = torch.zeros(self.N, self.M, device=dev, dtype=dt)
        self.s = torch.zeros(self.N, self.M, device=dev, dtype=dt)
        self.a = torch.zeros(self.N, self.M, device=dev, dtype=dt)
        self.ref = torch.zeros(self.N, self.M, device=dev, dtype=dt)
        self.rate_est = torch.full((self.N, self.M), self.target_rate,
                                   device=dev, dtype=dt)
        self.s_acc = torch.zeros(self.N, self.M, device=dev, dtype=dt)
        self.n_steps = 0
        self._H_base_cache = None

    def _ensure_state(self):
        if self.u is None or self.u.shape != (self.N, self.M) \
                or self.s_acc is None or self.s_acc.shape != (self.N, self.M):
            self.reset_state()

    # ---------- H_base ----------
    def get_H_base(self, refresh=False):
        if refresh or self._H_base_cache is None:
            self._H_base_cache = F.softmax(self.H_logit / self.temp, dim=1)
        return self._H_base_cache

    @torch.no_grad()
    def reinit_H_sinkhorn(self, n_iter=20):
        A = torch.exp(self.H_logit / self.temp)
        for _ in range(n_iter):
            A = A / (A.sum(dim=1, keepdim=True) + 1e-9)
            A = A / (A.sum(dim=0, keepdim=True) + 1e-9)
        self.H_logit.data = torch.log(A + 1e-9)
        self._H_base_cache = None

    # ---------- 前向 ----------
    def forward(self, s_v_prev, y_e_prev, hard=False):
        self._ensure_state()
        dt = self.H_logit.dtype
        dev = self.H_logit.device

        s_v_prev = s_v_prev.to(dev).to(dt)
        y_e_prev = y_e_prev.to(dev).to(dt)

        y_post = y_e_prev.norm(dim=-1) if y_e_prev.dim() > 1 else y_e_prev

        I = (self.w_pre * s_v_prev).unsqueeze(1) \
            + (self.w_post * y_post).unsqueeze(0) \
            + self.b \
            - self.lam_ref * self.ref

        self.ref = torch.clamp_min(self.ref - 1.0, 0.0)
        active = (self.ref <= 0).to(dt)

        self.u = self.beta * self.u * active + I
        # 复位前膜电位必须单独留存：下面 self.u = self.u * (1 - s_new) 会把
        # 恰好发放的条目清零，软门若用复位后的 u 就会与脉冲反相关
        # （发放处 gate→小、静息处 gate→大），训练信号与推理方向相反。
        u_pre = self.u

        v_th = F.softplus(self.v_th_base) + 0.2 * (self.rate_est - self.target_rate)
        v_th = torch.clamp(v_th, min=0.1)

        s_new = spike_fn(u_pre - v_th) * active
        self.s = s_new

        self.ref = self.ref + s_new * self.tau_ref
        self.u = u_pre * (1 - s_new)
        self.a = self.rho * self.a + self.s.detach()
        self.rate_est = (1 - self.homeo_rate) * self.rate_est \
                        + self.homeo_rate * self.s.detach()
        self.s_acc = self.s_acc + self.s.detach()
        self.n_steps += 1

        H_base = self.get_H_base()
        if hard:
            H_eff = H_base * self.s
            H_eff = hard_topk(H_eff, k=self.topk, dim=0)
        else:
            # 必须同样乘 active：硬分支是 s = spike_fn(...) * active，
            # 软门若不掩码，不应期内的条目仍会拿到 H_eff > 0，
            # 等于让 tau_ref 在训练（soft，默认）模式下完全失效，
            # 并系统性地把 H_eff 抬高到硬分支之上。
            gate = soft_gate(u_pre - v_th, alpha=3.0) * active
            H_eff = H_base * gate
        return H_eff
