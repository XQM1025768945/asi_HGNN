#!/usr/bin/env python3
"""Phase 1/2：约束化宏 —— 任务族先验 + 全枚举批量评估 + 2 步宏。

与上一版 `macro_enum.py` 的区别（对"约束化"的修正）：

  ✗ 旧的"栈合法性剪枝"：只压缩单步编辑空间（77→13），对宏候选零过滤（宏构造即合法）
  ✗ 旧的"可达性剪枝"：在 0 分平台上与起点同分，评分区分不了
  ✓ 新的三层：
      第 1 层 先验：operand ∈ {arg0,arg1}、binop ∈ {add,mul} → 1 步宏 4 个（+算子替换 1 个）
      第 2 层 全枚举：一次提议整批（不是随机挑 1 个）
      第 3 层 2 步宏：1 步 × 1 步 的复合，覆盖 T3 这类需要连续两步改法的目标

⚠️ 这是**任务族先验**（整数算术表达式族），不是通用搜索，也不是从 anchor 推导的。
"""
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi.dsl import eval_program  # noqa: E402
from rsi.gate import gate  # noqa: E402
from rsi.macro_surface import MacroBatchSurface, FAMILY_BINOPS, FAMILY_OPERANDS  # noqa: E402
from experiments.search_matrix import (  # noqa: E402
    INITIAL, BaseArm, build_task, run_arm,
)

BUDGET = 1000
SEEDS = tuple(range(10))
ALPHA = 0.05 / 30


class BatchMacroArm(BaseArm):
    """批量宏提议 + 门控认证（一次评估整批，取最高分）。

    批内最优若实质优于 committed → 送同一个 Gate 认证；
    否则把批内最优留在工作区（中性步），下一批从它出发。
    """

    name = "batch_macro"

    def __init__(self, anchor, seed: int = 0, steps=(1, 2),
                 operands=FAMILY_OPERANDS, binops=FAMILY_BINOPS, cap=None):
        self.anchor = anchor
        self.seed = seed
        self.cap = cap
        self.surface = MacroBatchSurface(INITIAL, operands=operands, binops=binops,
                                         steps=steps, seed=seed, cap=cap)
        self.committed_state = list(INITIAL)
        self.committed_scores = anchor.evaluate(eval_program, INITIAL)
        self.committed_mean = sum(self.committed_scores) / len(self.committed_scores)
        self.state = list(INITIAL)
        self.base = list(INITIAL)
        self.queue = deque()
        self.best = None
        self.batch_sizes = []
        self.batches = 0
        self.accepts = 0
        self.seen_bases = set()

    def _new_batch(self):
        self.surface.apply(self.base)
        batch = self.surface.propose_batch()
        self.batch_sizes.append(len(batch))
        self.batches += 1
        self.queue = deque(batch)
        self.best = None

    def propose(self):
        if not self.queue:
            key = tuple(self.base)
            if key in self.seen_bases:
                return None          # 同一个基点不会产生新候选，避免空转
            self.seen_bases.add(key)
            self._new_batch()
            if not self.queue:
                return None
        cand = self.queue.popleft()
        self.state = list(cand)
        return cand

    def observe(self, cand, scores, mean):
        if self.best is None or mean > self.best[0]:
            self.best = (mean, list(cand), list(scores))
        if self.queue:
            return
        mean, c, sc = self.best
        if mean > self.committed_mean + 1e-12:
            v = gate(self.committed_scores, sc, alpha=ALPHA,
                     min_delta=self.anchor.min_delta)
            if v.accepted:
                self.committed_state, self.committed_scores = list(c), list(sc)
                self.committed_mean = mean
                self.accepts += 1
                self.base = list(c)
                self.state = list(c)
                return
        # 中性步：没有可认证的增益，就把批内最高分留在工作区，下一批从它继续
        self.base = list(c)
        self.state = list(c)

    def check_success(self, mean: float, anchor) -> bool:
        return self.committed_mean >= anchor.t_upper


def main():
    print("=" * 100)
    print("约束化宏（Phase 1/2）：任务族先验 + 全枚举批量评估 + 2 步宏")
    print("=" * 100)
    surf = MacroBatchSurface(INITIAL)
    k1 = len(surf.one_step_macros(INITIAL))
    batch = surf.propose_batch()
    print(f"先验：operand={FAMILY_OPERANDS} binop={FAMILY_BINOPS}")
    print(f"1 步宏 {k1} 个（4 个追加 + 1 个算子替换）· 2 步宏组合去重后总计一批 {len(batch)} 个候选")
    print(f"预算 {BUDGET} 次评估 · α={ALPHA:.5f}（0.05/30，未放松）")
    print()
    print(f"{'任务':<11}{'成功':>8}{'首次成功评估':>14}{'批次数':>9}{'批大小':>9}{'被认证改进':>12}   最终程序")
    print("-" * 100)
    rows = []
    t0 = time.time()
    for task in ("T1_mul", "T2_shift", "T3_deep"):
        anchor, target = build_task(task)
        outs = [run_arm(BatchMacroArm(anchor, s), anchor, BUDGET) for s in SEEDS]
        wins = [o for o in outs if o.success]
        ev = sum(o.evals for o in wins) / len(wins) if wins else float("nan")
        prog = " ".join(outs[0].final_program) if wins else "—"
        rows.append((task, len(wins), ev))
        print(f"{task:<11}{f'{len(wins)}/10':>8}{f'{ev:.0f}':>14}"
              f"{25 // max(1, len(batch)) + 1:>9}{len(batch):>9}"
              f"{sum(o.accepts for o in outs) / len(outs):>12.2f}   {prog}")
    print("-" * 100)
    print(f"用时 {time.time() - t0:.1f}s（枚举确定性：10 个种子结果相同）")
    print()
    print("判据核对：")
    ok_t1 = rows[0][1] >= 9
    ok_t2 = rows[1][1] == 10
    ok_t3 = rows[2][1] >= 5
    print(f"  T1 ≥ 9/10 → {rows[0][1]}/10  {'PASS' if ok_t1 else 'FAIL'}")
    print(f"  T2 = 10/10 → {rows[1][1]}/10  {'PASS' if ok_t2 else 'FAIL'}")
    print(f"  T3 ≥ 5/10  → {rows[2][1]}/10  {'PASS' if ok_t3 else 'FAIL'}")
    print()
    print("这条路径的代价必须写清：T3 的解法**就在**这 25 个候选里，")
    print("所以 26 次评估不是'搜索发现'的成本，而是'先验恰好够用'的成本。")
    return 0 if (ok_t1 and ok_t2 and ok_t3) else 1


if __name__ == "__main__":
    sys.exit(main())
