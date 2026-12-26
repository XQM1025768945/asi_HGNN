#!/usr/bin/env python3
"""约束化宏枚举：把"随机挑宏"换成"按栈合法性剪枝的宏枚举 + 同一门控认证"。

上一轮（`macro_probe.py`）证明瓶颈是提议粒度；这里补完后半句：
**粒度改对之后，还需要枚举顺序**。随机挑 6 个宏在 T3（需要连续两个宏）上只有 2/10。

动作集（全部经栈合法性过滤：不 underflow，结束栈恰好 1 个值）：
  宏：在尾部追加 (操作数, 二元算子)   —— 例 `arg0 arg1 add` + `arg1 mul` = T2 目标
  单步：替换 / 插入 / 删除一个 token
顺序：先宏后单步（宏一次跨两步，深度 2 就能到 T3）。

搜索：按编辑深度分层的 BFS（同层内宏优先），状态去重；
      候选一律送同一个 Gate（α=0.05/30），只有认证通过才提交。
"""
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi.anchor import Anchor  # noqa: E402
from rsi.dsl import eval_program  # noqa: E402
from rsi.gate import gate  # noqa: E402
from experiments.search_matrix import (  # noqa: E402
    INITIAL, BaseArm, build_task, run_arm,
)

MAX_LEN = 8
OPERANDS = ("arg0", "arg1", "push0", "push1", "push2")
BINOPS = ("add", "sub", "mul")
TOKENS = ("arg0", "arg1", "push0", "push1", "push2", "add", "sub", "mul")
MACROS = tuple((o, op) for o in OPERANDS for op in BINOPS)   # 15 个


def legal(prog) -> bool:
    """栈合法性：不 underflow，且结束恰好剩 1 个值。"""
    depth = 0
    for tok in prog:
        if tok in ("arg0", "arg1", "push0", "push1", "push2"):
            depth += 1
        else:
            if depth < 2:
                return False
            depth -= 1
        if depth > 4:
            return False
    return depth == 1


def children(prog):
    """合法后继：先宏，后单步（替换 / 插入 / 删除）。"""
    prog = list(prog)
    out = []
    if len(prog) + 2 <= MAX_LEN:
        for operand, op in MACROS:
            cand = prog + [operand, op]
            if legal(cand):
                out.append(cand)
    for i in range(len(prog)):
        for tok in TOKENS:
            if tok == prog[i]:
                continue
            cand = prog[:i] + [tok] + prog[i + 1:]
            if len(cand) <= MAX_LEN and legal(cand):
                out.append(cand)
    for i in range(len(prog) + 1):
        if len(prog) + 1 > MAX_LEN:
            break
        for tok in TOKENS:
            cand = prog[:i] + [tok] + prog[i:]
            if legal(cand):
                out.append(cand)
    if len(prog) > 3:
        for i in range(len(prog)):
            cand = prog[:i] + prog[i + 1:]
            if legal(cand):
                out.append(cand)
    seen, uniq = set(), []
    for c in out:
        k = tuple(c)
        if k not in seen:
            seen.add(k)
            uniq.append(c)
    return uniq


class EnumGateArm(BaseArm):
    """BFS 枚举（按深度分层，宏优先）+ 门控认证。"""

    name = "enum_gate"

    def __init__(self, anchor: Anchor, seed: int = 0, max_depth: int = 3):
        self.anchor = anchor
        self.seed = seed
        self.alpha = 0.05 / 30
        self.max_depth = max_depth
        self.committed = list(INITIAL)
        self.committed_scores = anchor.evaluate(eval_program, self.committed)
        self.committed_mean = sum(self.committed_scores) / len(self.committed_scores)
        self.state = list(INITIAL)
        self.accepts = 0
        self.queue = deque((c, 1) for c in children(INITIAL))
        self.seen = {tuple(INITIAL)} | {tuple(c) for c in children(INITIAL)}

    def propose(self):
        while self.queue:
            cand, depth = self.queue.popleft()
            self._depth = depth
            self.state = list(cand)
            return cand
        return None

    def observe(self, cand, scores, mean):
        # 先把子节点入队（BFS：同层宏在前，因为 children() 先生成宏）
        if getattr(self, "_depth", 0) < self.max_depth:
            for c in children(cand):
                k = tuple(c)
                if k in self.seen:
                    continue
                self.seen.add(k)
                self.queue.append((c, self._depth + 1))
        if mean > self.committed_mean + 1e-12:
            v = gate(self.committed_scores, scores, alpha=self.alpha,
                     min_delta=self.anchor.min_delta)
            if v.accepted:
                self.committed = list(cand)
                self.committed_scores = list(scores)
                self.committed_mean = mean
                self.accepts += 1

    def check_success(self, mean: float, anchor: Anchor) -> bool:
        return self.committed_mean >= anchor.t_upper


def main():
    budget = 1000
    print("=" * 96)
    print("约束化宏枚举：合法性剪枝 + 深度分层 BFS（宏优先）+ 同一门控（α=0.05/30）")
    print("=" * 96)
    print(f"动作集：{len(MACROS)} 个宏 + 合法单步（替换/插入/删除）· 预算 {budget} 次评估 · 深度上限 3")
    print()
    print(f"{'任务':<12}{'成功':>10}{'评估次数':>12}{'被认证改进':>14}{'最终程序':>34}")
    print("-" * 96)
    total_ok = 0
    for task in ("T1_mul", "T2_shift", "T3_deep"):
        anchor, target = build_task(task)
        outs = [run_arm(EnumGateArm(anchor, s), anchor, budget) for s in range(10)]
        wins = [o for o in outs if o.success]
        ev = sum(o.evals for o in wins) / len(wins) if wins else float("nan")
        acc = sum(o.accepts for o in outs) / len(outs)
        prog = " ".join(outs[0].final_program) if wins else "—"
        total_ok += len(wins)
        print(f"{task:<12}{f'{len(wins)}/10':>10}{f'{ev:.0f}':>12}{acc:>14.2f}{prog:>34}")
        assert all(o.evals == outs[0].evals for o in outs), "枚举应是确定性的"
    print("-" * 96)
    print("说明：枚举是确定性的（10 个种子结果相同），所以 10/10 不代表 10 次独立成功；")
    print("      '评估次数'才是成本，且每一步提交都仍需通过同一个门控。")
    return 0 if total_ok >= 28 else 1


if __name__ == "__main__":
    sys.exit(main())
