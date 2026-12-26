"""任务族先验下的宏批量提议面（Phase 1：K 硬编码，Phase 3 才从 anchor 推导）。

设计来自对"约束化"的修正：栈合法性剪枝对宏候选无效（宏构造即合法），
评分可达性剪枝在 0 分平台上无效（T3 中间态与起点同分）。真正起作用的是三层：

  第 1 层 任务族先验 → operand / binop 候选集（本文件：{arg0,arg1} × {add,mul}）
  第 2 层 全枚举，不是随机挑（一次返回整批，批量评估取最高分）
  第 3 层 支持 2 步宏（1 步 × 1 步 的组合）

⚠️ 诚实边界：这里的 K 是**任务族先验**（整数算术表达式族），不是从 anchor 推导出来的，
也不是通用搜索。换到布尔逻辑族，宏集合必须换。Phase 3 才做"从 anchor 推导"。
"""
from itertools import product
from typing import Iterable, List, Optional, Sequence, Tuple

from .dsl import eval_program
from .program_surface import ProgramSurface

# 整数算术表达式族的先验：两个整数参数 + 加法/乘法
FAMILY_OPERANDS: Tuple[str, ...] = ("arg0", "arg1")
FAMILY_BINOPS: Tuple[str, ...] = ("add", "mul")


def stack_ok(prog: Sequence[str]) -> bool:
    depth = 0
    for tok in prog:
        if tok in ("arg0", "arg1", "push0", "push1", "push2"):
            depth += 1
        else:
            if depth < 2:
                return False
            depth -= 1
    return depth == 1


class MacroBatchSurface(ProgramSurface):
    """在 ProgramSurface 上加"批量宏提议"。

    单步宏两类：
      append(operand, binop)：尾部追加 (操作数, 二元算子)，栈 1→2→1
      replace_op(binop)     ：把最后一个二元算子换成另一个（覆盖"替换算子"的改法，
                              纯追加宏够不到 T1 = x*y 这种目标）
    多步宏：把单步宏做 steps 次复合。
    `propose_batch()` 一次返回全部候选（1 步 + 多步），供引擎批量评估。
    """

    def __init__(self, initial_state, operands: Iterable[str] = FAMILY_OPERANDS,
                 binops: Iterable[str] = FAMILY_BINOPS, steps: Sequence[int] = (1, 2),
                 max_len: int = 8, seed: int = 0, cap: int | None = None):
        super().__init__(initial_state, seed=seed, max_len=max_len,
                         p_replace=0.5, p_insert=0.35, p_delete=0.15)
        self.operands = tuple(operands)
        self.binops = tuple(binops)
        self.steps = tuple(steps)
        self.cap = cap          # 只取批次前 cap 个（用于"批大小消融"实验）
        self.last_batch: List[List[str]] = []

    # ---------- 宏动作 ----------
    def append_macros(self, base: Sequence[str]) -> List[List[str]]:
        out = []
        for operand, op in product(self.operands, self.binops):
            cand = list(base) + [operand, op]
            if len(cand) <= self.max_len and stack_ok(cand):
                out.append(cand)
        return out

    def replace_op_macros(self, base: Sequence[str]) -> List[List[str]]:
        out = []
        idx = [i for i, t in enumerate(base) if t in ("add", "sub", "mul")]
        if not idx:
            return out
        i = idx[-1]
        for op in self.binops:
            if op == base[i]:
                continue
            cand = list(base)
            cand[i] = op
            if stack_ok(cand):
                out.append(cand)
        return out

    def one_step_macros(self, base: Sequence[str]) -> List[List[str]]:
        return self.append_macros(base) + self.replace_op_macros(base)

    def multi_step_macros(self, base: Sequence[str], depth: int) -> List[List[str]]:
        frontier = [list(base)]
        for _ in range(depth):
            nxt = []
            for state in frontier:
                nxt.extend(self.one_step_macros(state))
            frontier = nxt
        return frontier

    # ---------- 批量接口 ----------
    def propose_batch(self, feedback=None) -> List[List[str]]:
        base = list(self._state)
        out: List[List[str]] = []
        for depth in self.steps:
            if depth == 1:
                out.extend(self.one_step_macros(base))
            else:
                out.extend(self.multi_step_macros(base, depth))
        seen, uniq = set(), []
        for cand in out:
            key = tuple(cand)
            if key in seen or key == tuple(base):
                continue
            seen.add(key)
            uniq.append(cand)
        if self.cap is not None:
            uniq = uniq[:self.cap]
        self.last_batch = uniq
        return uniq

    def propose(self, feedback=None):
        """兼容旧接口：批量模式下引擎不会走这里，返回批次第一个即可。"""
        batch = self.propose_batch(feedback)
        return batch[0] if batch else list(self._state)

    def batch_size_estimate(self) -> int:
        return len(self.propose_batch())


def anchor_prior_probe(anchor, run_fn=eval_program) -> dict:
    """Phase 3 的探针骨架：从 anchor 的 fixtures 反推候选集（**尚未接线到 Phase 1**）。

    只看 fixtures 的输入/输出形态，不看目标程序：
      - 每个 fixture 的输出是否等于某个输入 → 该输入位置可作为 operand
      - 输出值域是否闭合在 {+ , *} → 该算子可作为 binop
    返回推导结果，供 Phase 3 替换硬编码的 FAMILY_* 常量。
    """
    inputs = [inp for inp, _ in anchor.fixtures]
    outputs = [out for _, out in anchor.fixtures]
    n_args = len(inputs[0]) if inputs else 0
    operands = []
    for pos in range(n_args):
        if all(out == inp[pos] for inp, out in zip(inputs, outputs)):
            operands.append(f"arg{pos}")
    supported = []
    for op_name, fn in (("add", lambda a, b: a + b), ("mul", lambda a, b: a * b),
                        ("sub", lambda a, b: a - b)):
        if all(any(fn(inp[i], inp[j]) == out for i in range(n_args) for j in range(n_args))
               for inp, out in zip(inputs, outputs)):
            supported.append(op_name)
    return {"n_args": n_args, "operand_candidates": operands,
            "binop_candidates": supported, "outputs_sample": outputs[:5]}
