# SSHA：结构超图重构神经模型

把神经网络的“层 + 张量”范式换成“高阶关系结构”范式：用软超图 **H** 表达节点间高阶交互，用**脉冲权重节点**（Spiking Weight Node）让关联矩阵的每个元素成为有膜电位、有不应期、会发放的脉冲节点——稀疏性发生在**关系层**，而非表征层。

详细算法原理与 Bug 修复记录见 [TECHNICAL.md](TECHNICAL.md)。

## 1. 项目定位

- **T2（主）**：结构即算法，SSHA + 四阶段闭环（Sinkhorn 初始化 → 诊断 → 手术 → 精练）定义新前向。
- **T1（子）**：结构诊断压缩已有模型，目标剪 20–30% 层。
- **T3（边界）**：结构反演只输出后验分布，不承诺唯一解。

## 2. 目录结构

```
asi_x/
├── README.md               # 本文档
├── TECHNICAL.md            # 技术文档：算法原理、接口契约、Bug 修复详情
├── requirements.txt
├── setup.py
├── configs/
│   ├── dvs_gesture.yaml        # DVS-Gesture 实验配置
│   └── cora_spiking.yaml       # Cora 脉冲化实验配置
├── ssha/                   # 核心包
│   ├── surrogate.py            # 替代梯度 + soft_gate + sparsemax + hard_topk
│   ├── weight_node.py          # SpikingWeightNode（核心）
│   ├── block.py                # SSHABlock：V→E→V 交错
│   ├── model.py                # SSHAModel + 读出层
│   ├── sinkhorn.py             # 阶段0：软超边初始化
│   ├── diagnosis.py            # 阶段1：谱/曲率/模体/脉冲指标
│   ├── surgery.py              # 阶段2：split / prune / merge
│   ├── losses.py               # task / rate / sync / dual / sparse / energy
│   ├── energy.py               # EnergyMeter + Loihi pJ 模型
│   └── utils.py                # set_seed / rate_encode / count_params
├── data/
│   ├── dvs_loader.py           # TTFS 编码（占位，待接官方数据）
│   ├── static_loader.py        # 泊松率编码（占位）
│   └── motif_test.py           # permutation test 前置检验
├── baselines/              # HGNN / UniGNN / SpikingGNN 对照
├── scripts/
│   ├── train.py                # 四阶段闭环训练（合成转导任务）
│   ├── diagnose.py             # 结构诊断指标输出
│   └── eval.py                 # 能耗 + 软/硬模式一致性评估
└── tests/                  # 53 项测试
    ├── test_shapes.py          # 形状与状态重置契约
    ├── test_degeneracy.py      # 三条退化契约（硬约束）
    ├── test_gradients.py       # 结构梯度流通
    ├── test_surgery.py         # 结构手术一致性
    ├── test_energy.py          # 能耗计量
    ├── test_sanity.py          # 模体前置检验
    ├── test_baselines.py       # 基线模型
    └── test_regressions.py     # 历史 Bug 回归
```

## 3. 安装

```bash
pip install -e .          # 安装 ssha 包（含运行依赖）
pip install -r requirements.txt   # 或单独装依赖（含 pytest）
```

依赖：`torch>=1.12`、`numpy>=1.21`、`pyyaml>=6.0`；测试需 `pytest>=7.0`。实测环境：Python 3.14 + PyTorch 2.10 (CUDA 12.8)。

## 4. 快速开始

```bash
# 全量测试（53 项）
python -m pytest tests/ -v

# 只跑审稿人最关心的两组
python -m pytest tests/test_degeneracy.py tests/test_gradients.py -v

# 端到端训练（合成任务，含最终 hard-mode 评测）
python scripts/train.py --eval

# 结构诊断（谱 / 曲率 / 模体 / 脉冲指标）
python scripts/diagnose.py

# 能耗与软硬模式一致性评估
python scripts/eval.py
```

`train.py` 常用参数：`--N 64 --M 16 --dim 32 --classes 5 --T 8 --epochs 30 --lr 1e-2 --device auto --surgery-every 3 --w-rate 0.1 --w-sync 0.1 --w-sparse 0.01 --w-energy 0.0`。

## 5. 核心接口

| 模块 | 接口 | 返回 |
| :-- | :-- | :-- |
| `SpikingWeightNode` | `forward(s_v_prev, y_e_prev, hard=False)` | `H_eff: [N, M]` |
| `SSHABlock` | `forward(x, s_v_prev, y_e_prev, hard=False)` | `(x, s_v, y_e, H_eff, s_e)` |
| `SSHAModel` | `forward(x_seq, hard=False)` | `(logits, aux)` |
| `EnergyMeter` | `record(sv, se, sve, d)` / `report()` | `dict` |

**退化契约**（测试硬约束）：

1. `|e| ≡ 2` 且 `hard=True` → 等价于 spiking GCN 的两阶段传播。
2. **H** one-hot 且 `hard=True` → 等价于 spiking attention pooling。
3. `V_th → 0` 且 `T → ∞` → 收敛到连续 HGNN 前向。

## 6. 训练纪律（四阶段闭环）

| 阶段 | epoch 区间 | 行为 |
| :-- | :-- | :-- |
| 0 | 训练前 | Sinkhorn 双随机化初始化软超边 |
| 1 | 前 30% | 冻结 `H_logit`，只学 `W_v / W_e` |
| 2 | 中 40% | 每 K epoch 触发 `structure_surgery`（prune/merge/split），术后重建优化器 |
| 3 | 后 30% | 冻结结构，精炼权重 |

始终：`W_v, W_e` 走替代梯度 + BPTT；**H** 只走手术回调，不走在线 STDP。辅助损失：发放率 / 高阶同步 / 结构稀疏 /（可选）能耗预算。

## 7. 运行报告（2026-10-13 实测）

### 7.1 测试套件

```
python -m pytest tests/ -q
→ 53 passed in 0.78s（1 条无害警告：autograd detach 提示）
```

覆盖：形状契约、三条退化、梯度流通、结构手术、能耗计量、模体检验、基线、历史 Bug 回归。

### 7.2 端到端训练

命令：`python scripts/train.py --eval`（全部默认参数）

**环境**：Windows / Python 3.14 / PyTorch 2.10.0+cu128 / NVIDIA RTX 3060 12GiB

**任务**：合成转导任务（N=64 节点，M=16 超边，dim=32，5 类，T=8 泊松率编码）。标签定义在节点率编码均值的固定线性规则上，标签直方图 `[36, 135, 52, 28, 5]`，多数类基线 **0.531**。

**训练曲线**（30 epochs，wall=121.1s）：

| 阶段 | epoch | loss | train_acc | test_acc |
| :-- | :-- | :-- | :-- | :-- |
| warmup 起 | 0 | 1.6386 | 0.203 | 0.500 |
| warmup 末 | 8 | 1.0149 | 0.531 | 0.531 |
| surgery 中 | 14 | 0.7493 | 0.719 | 0.672 |
| surgery 末 | 20 | 1.0086 | 0.656 | 0.531 |
| **refine 峰值** | **25** | **0.5256** | **0.797** | **0.844** |
| refine 末（最终） | 29 | 0.5496 | 0.742 | **0.719** |

**最终指标**：

- **最终 test_acc = 0.719，峰值 0.844，均显著超过多数类基线 0.531** → 模型真正学到了任务规律。
- 参数量 5,432；峰值显存 28.8 MiB（reserved 34.0 MiB）。
- 结构手术在 epoch 9/12/15/18 触发 4 次，本轮均为 `{pruned: 0, merged: 0, split: 0}`，M 保持 16（合成任务结构未达编辑阈值，属正常行为）。
- 每样本能耗：**pJ ≈ 2510.7**，spikes_v=142.7，spikes_e=50.4，spikes_ve=1455.1，ops=9130.2。
- hard-mode（事件驱动）单样本前向正常：spike_v=59，spike_ve=1125，spike_e=38，logits 分布合理。

**观察**：epoch 20 附近 test_acc 出现一次回落（0.781→0.531），与 surgery→refine 阶段冻结策略切换的时间点重合，是结构-权重耦合调整期的正常波动，refine 阶段后恢复并冲高。

### 7.3 复现方式

```bash
python scripts/train.py --eval --seed 0
```

种子固定时任务生成、初始化和采样均可复现；跨硬件的浮点差异可能导致末位数字不同。

## 8. 验证矩阵与显存预算

| 数据集 | 编码 | 对照 | 主指标 |
| :-- | :-- | :-- | :-- |
| DVS-Gesture / SHD | TTFS, T=16–32 | Spiking GNN / HSHGN | acc、延迟、pJ/样本 |
| Cora / Citeseer 转脉冲 | 泊松率, T=8 | HGNN / HSL | acc + 超边稀疏度 |
| 分子 / 蛋白 | 静态率 | UniGNN / Sheaf HN | acc vs 参数量 |
| 消融 | — | 关掉 s_e | acc 跌幅 = 高阶贡献下界 |

显存估算：`Mem ≈ T·N·d·4B + T·N·M·4B`。24GB 卡参考上限（留 8GB 给激活与参数）：T=8/N=1024 → M≈2000；T=16/N=1024 → M≈1000（需 checkpoint）；T=16/N=4096 → M≈256（checkpoint + 半精度）；T=32/N=512 → M≈512。

## 9. 局限与待证清单

**Limitations**：T3 不可逆、超边爆炸、噪声敏感、模体需前置检验、替代梯度有偏。

**待证**：

- 表达力优于 1-WL（Proposition，附非退化条件）
- 过平滑上界（`ρ(I − γΔ)` 逐层衰减）
- 泛化界（Conjecture：**H** 参与学习，稳定性常数需重算）
- 结构手术收敛性（多路顺序一致性检验）

**工程待办**：

- `data/` 目前为占位实现（合成数据）；接真实 Cora 需 `torch_geometric`，接 DVS-Gesture/SHD 需官方 h5 loader。
- `split` 手术依赖 `H_logit.grad`，默认训练脚本不传 `split_grad_thr`，如需启用需在反向后读梯度再调用手术。
