#!/usr/bin/env python3
"""Demo C：多步任务，区分"搜索有效"与"运气好"。

任务难度：编辑距离 1 / 2 / 4（从 arg0 arg1 add 出发）
  T1_mul     x*y                       [arg0,arg1,mul]
  T2_shift  (x+y)*y                    [arg0,arg1,add,arg1,mul]
  T3_deep   (x+y)*y+x                  [arg0,arg1,add,arg1,mul,arg0,add]

七条臂，同一 Anchor / 同一 Gate（α=0.05/30）/ 同一评估器，只换提议器：
  blind                随机变异，无条件接受
  greedy               随机变异，分数不降就接受（有选择、无显著性、无界中性游走）
  rsi                  随机变异 + 门控（严格单调）
  rsi_guided           反馈引导 + 门控
  rsi_guided_plateau5  反馈引导 + 门控 + 5 步中性步
  rsi_guided_plateau_inf 反馈引导 + 门控 + 无界中性游走
  rsi_two_phase        两阶段（预注册配置：ε=0.05, 链长 5, 冷却 2, 链条回 committed）
  rsi_two_phase_bestbase 两阶段消融（链条从 best 出发）——用来验证"T2 升但 T1 退"的失败模式
  enum_gate            宏枚举 BFS（深度分层，宏优先）+ 同一门控
  batch_macro          约束化宏（任务族先验 5 个 1 步宏 + 2 步组合 = 25 个/批，批量评估）
  bfs                  枚举（空间覆盖上界参照，无学习）

预算按**候选评估次数**计：轮式臂 1000 次（部署配置是 30 轮，这里是 33 倍），BFS 20000 次。
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.search_matrix import (  # noqa: E402
    BFSArm, BlindArm, GreedyArm, RSIArm, TARGETS, TwoPhaseArm, build_task, run_arm,
)
from experiments.macro_enum import EnumGateArm  # noqa: E402
from experiments.batch_macro import BatchMacroArm  # noqa: E402

ROUND_BUDGET = 1000
BFS_BUDGET = 20000
SEEDS = tuple(range(10))
BFS_SEEDS = tuple(range(5))


def make_arms(anchor, seed):
    return [
        ("blind", BlindArm(seed), ROUND_BUDGET, SEEDS),
        ("greedy", GreedyArm(seed), ROUND_BUDGET, SEEDS),
        ("rsi", RSIArm(anchor, seed, guided=False), ROUND_BUDGET, SEEDS),
        ("rsi_guided", RSIArm(anchor, seed, guided=True), ROUND_BUDGET, SEEDS),
        ("rsi_guided_plateau5", RSIArm(anchor, seed, guided=True, plateau=5), ROUND_BUDGET, SEEDS),
        ("rsi_guided_plateau_inf", RSIArm(anchor, seed, guided=True, plateau=-1), ROUND_BUDGET, SEEDS),
        ("rsi_two_phase", TwoPhaseArm(anchor, seed), ROUND_BUDGET, SEEDS),
        ("rsi_two_phase_bestbase",
         TwoPhaseArm(anchor, seed, reset_to_best=False, chain_base="best"), ROUND_BUDGET, SEEDS),
        ("enum_gate", EnumGateArm(anchor, seed), ROUND_BUDGET, SEEDS),
        ("batch_macro", BatchMacroArm(anchor, seed), ROUND_BUDGET, SEEDS),
        ("bfs", BFSArm(seed, max_depth=4), BFS_BUDGET, BFS_SEEDS),
    ]


def main():
    tasks = ["T1_mul", "T2_shift", "T3_deep"]
    print("=" * 104)
    print("Demo C：搜索有效性矩阵（预算 = 候选评估次数；α 固定 0.05/30）")
    print("=" * 104)
    print(f"初始程序: {' '.join(['arg0', 'arg1', 'add'])}")
    for t in tasks:
        print(f"  {t:9s} 目标: {' '.join(TARGETS[t])}")
    print()
    print("单元格 = 成功种子数/总种子数 · 平均首次成功评估次数 · 平均被认证的改进代数")
    print("-" * 104)

    rows = {}
    t0 = time.time()
    for task in tasks:
        anchor, _ = build_task(task)
        for arm_name, _, _, seeds in make_arms(anchor, 0):
            rows[(task, arm_name)] = []
            for seed in seeds:
                arm = dict((n, a) for n, a, _, _ in make_arms(anchor, seed))[arm_name]
                out = run_arm(arm, anchor, dict((n, b) for n, _, b, _ in make_arms(anchor, seed))[arm_name])
                out.seed = seed
                rows[(task, arm_name)].append(out)

    print(f"{'臂':<24}" + "".join(f"{t:>26}" for t in tasks))
    print("-" * 104)
    for arm_name in [a for a, _, _, _ in make_arms(build_task("T1_mul")[0], 0)]:
        cells = []
        for task in tasks:
            outs = rows[(task, arm_name)]
            wins = [o for o in outs if o.success]
            ev = sum(o.evals for o in wins) / len(wins) if wins else float("nan")
            acc = sum(o.accepts for o in outs) / len(outs)
            cells.append(f"{len(wins)}/{len(outs)} · {ev:6.0f} · {acc:4.2f}" if wins
                         else f"0/{len(outs)} ·      - · {acc:4.2f}")
        print(f"{arm_name:<24}" + "".join(f"{c:>26}" for c in cells))

    print("-" * 104)
    print(f"用时 {time.time() - t0:.1f}s。轮式臂预算 {ROUND_BUDGET} 次评估，BFS {BFS_BUDGET} 次。")
    print()
    print("读法：")
    print("  1) 门控（rsi）在 T1 上 8 次评估即达，但在 T2/T3 上 0 成功 —— 零梯度平坡过不去。")
    print("  2) greedy / plateau_inf 靠无界中性游走偶尔能跨过平坡，但没有任何'改进真实性'保证。")
    print("  3) bfs 在 T2 上确定可达（约 290 次评估），T3（距离 4）在本预算内不可达 —— 成本随距离上升。")
    print("  4) 两阶段：预注册配置 T1 不退化、T2 仅小幅提升；把链条出发点改成 best 能换来 T2，")
    print("     代价是 T1 掉到 8/10 —— 即\"T2 升但 T1 退\"，按预注册判据属于架构失败。")
    print("     结论：T2 的瓶颈不在门控/回滚，而在\"每步只改一个 token\"的提议粒度（见 experiments/macro_probe.py）。")
    print("  5) enum_gate（宏 BFS）T1/T2/T3 全达：距离 4 的任务从 bfs 的 0/5（20000 次）变成 151 次。")
    print("  6) batch_macro（任务族先验 + 全枚举 2 步宏）三项都是 25 次评估一批命中 —— 因为 T3 的解法")
    print("     就在那 25 个候选里。这是'先验够用'的成本，不是'搜索更强'的证据；先验是硬编码的任务族。")


if __name__ == "__main__":
    main()
