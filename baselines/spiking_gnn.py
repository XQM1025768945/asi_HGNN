"""|e|=2 退化的 spiking GCN 基线。"""
import torch
import torch.nn as nn

from ssha.surrogate import spike_fn, soft_gate


class SpikingGNN(nn.Module):
    def __init__(self, in_dim, hid_dim, num_classes, T=8, beta=0.9, v_th=0.5):
        super().__init__()
        self.T = T
        self.beta = beta
        self.v_th = v_th
        self.lin1 = nn.Linear(in_dim, hid_dim)
        self.lin2 = nn.Linear(hid_dim, num_classes)

    def forward(self, X, A, hard=False):
        """X: [N, in_dim] 节点特征；A: [N, N] 邻接（行归一化在内部完成）。

        结构（修复点）：`lin1` 是 in_dim -> hid_dim 的前置投影，**只作用一次**于
        聚合后的输入 `A_norm @ X`（宽度全程为 in_dim），随后 T 步在 hid_dim 空间
        做真正的 LIF 膜电位积分：

            u <- beta * u + I ;  s <- spike(u - v_th) ;  u <- u * (1 - s)

        旧代码把 `lin1` 放在 T 循环里反复作用于自己的输出，从 t=1 起输入宽度已是
        hid_dim，故除 hid_dim == in_dim 或 T == 1 外必崩。

        注意：LIF 的膜电位跨时间步积累，因此输出**真的依赖 T**（这与"每步重复对
        同一输入做投影"的非递推写法不同，后者 T 会被时间均值完全抵消，等于 T 无效）。

        hard: True  -> s = spike_fn(u - v_th)，硬 0/1 前向 + ATan 替代梯度反向；
              False -> s = soft_gate(u - v_th)，可微软门（与 SSHA 的软/硬分支一致）。
        """
        deg = A.sum(dim=1, keepdim=True).clamp(min=1e-6)
        A_norm = A / deg
        I = self.lin1(A_norm @ X)                      # [N, hid_dim]，输入宽度恒为 in_dim

        u = torch.zeros_like(I)
        acc = torch.zeros_like(I)
        for _ in range(self.T):
            u = self.beta * u + I                      # 膜电位积分
            s = spike_fn(u - self.v_th) if hard else soft_gate(u - self.v_th)
            u = u * (1 - s)                            # 发放复位
            acc = acc + s

        return self.lin2(acc / self.T)
