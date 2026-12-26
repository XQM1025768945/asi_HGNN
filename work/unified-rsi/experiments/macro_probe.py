#!/usr/bin/env python3
"""探针：T2 的瓶颈到底是"回滚策略"还是"提议粒度"？

背景：两阶段（rsi_two_phase）把 T1 保住 10/10，但 T2 只到 2/10；
把链条出发点换成 best 能到 5/10，代价是 T1 掉到 8/10。
两者都不满足预注册判据，按 EVIDENCE 的决策规则应转向**提议器**。

本探针只改提议器，不动门控/两阶段/ε/预算：
  macro 动作：以概率 p 在程序尾部追加一个 (操作数, 二元算子) 对。
  例：`arg0 arg1 add` + `arg1 mul` → `arg0 arg1 add arg1 mul` = T2 目标。
  合法性：从一个"栈剩 1 值"的合法程序末尾追加 (操作数, 算子)，栈数 1→2→1，全程合法。

这解释了为什么"类型导向枚举 / 只生成合法程序"剪枝在 T2 上无效：
T2 的任何 4-token 中间态都必然栈剩 2 值（非法），合法性剪枝会把唯一通路剪掉；
真正的结构化动作是**宏算子**（一次加两个 token），而不是"只做合法单步"。
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi.dsl import eval_program  # noqa: E402
from experiments.search_matrix import (  # noqa: E402
    TwoPhaseArm, build_task, run_arm,
)

BUDGET = 1000
SEEDS = tuple(range(10))

# (操作数, 算子)：追加后从 1 值栈回到 1 值栈
MACROS = [
    ("arg1", "mul"), ("arg0", "mul"), ("push2", "mul"),
    ("arg1", "add"), ("arg0", "add"), ("push2", "add"),
]
P_MACRO = 0.35


class MacroTwoPhaseArm(TwoPhaseArm):
    """两阶段 + 宏算子提议（其余参数与 rsi_two_phase 完全一致）。"""

    name = "rsi_two_phase_macro"

    def __init__(self, anchor, seed, p_macro=P_MACRO, **kwargs):
        super().__init__(anchor, seed, **kwargs)
        self.p_macro = p_macro
        import random
        self.rng = random.Random(seed ^ 0x5EED)

    def propose(self):
        cur = list(self.surface.state)
        if len(cur) + 2 <= 8 and self.rng.random() < self.p_macro:
            operand, op = self.rng.choice(MACROS)
            cand = cur + [operand, op]
            self.surface.apply(cand)
            return cand
        fb = self.anchor.feedback(eval_program, self.best_state)
        cand = self.surface.propose(feedback=fb)
        self.surface.apply(cand)
        return cand


def main():
    print("=" * 92)
    print("宏算子探针：只改提议粒度，其余（门控/两阶段/ε/预算）不变")
    print("=" * 92)
    print(f"预算 {BUDGET} 次评估 · {len(SEEDS)} 个种子 · 宏动作概率 p={P_MACRO}")
    print()
    print(f"{'方案':<26}{'T1_mul':>18}{'T2_shift':>18}{'T3_deep':>18}")
    print("-" * 92)
    rows = {}
    t0 = time.time()
    for task in ("T1_mul", "T2_shift", "T3_deep"):
        anchor, _ = build_task(task)
        for label, cls, kw in (("单步变异（对照）", TwoPhaseArm, {}),
                               ("+宏算子提议", MacroTwoPhaseArm, {}),
                               ("+宏算子 p=1.0", MacroTwoPhaseArm, {"p_macro": 1.0})):
            outs = [run_arm(cls(anchor, s, **kw), anchor, BUDGET) for s in SEEDS]
            wins = [o for o in outs if o.success]
            ev = sum(o.evals for o in wins) / len(wins) if wins else float("nan")
            rows[(task, label)] = (len(wins), ev)
    for label in ("单步变异（对照）", "+宏算子提议", "+宏算子 p=1.0"):
        cells = []
        for task in ("T1_mul", "T2_shift", "T3_deep"):
            n, ev = rows[(task, label)]
            cells.append(f"{n}/10 · {ev:6.0f}" if n else "0/10 ·      -")
        print(f"{label:<24}" + "".join(f"{c:>18}" for c in cells))
    print("-" * 92)
    print(f"用时 {time.time() - t0:.1f}s")
    print()
    print("读法：")
    print("  1) 若加宏算子后 T2 明显上升而 T1 不退化，则瓶颈是提议粒度，不是门控/回滚。")
    print("  2) p=1.0 用来区分'偶尔用宏'和'只用宏'：T2 目标正好是 init + (arg1,mul)，")
    print("     只用宏会立刻命中；T1（需要替换 add→mul）则可能退化——说明宏与单步是互补的。")
    print("  3) 这仍然是随机宏，不是类型导向搜索；真正的结构化提议器应先列可行宏集合再按约束展开。")


if __name__ == "__main__":
    main()
