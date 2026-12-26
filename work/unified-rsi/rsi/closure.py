"""闭包含入检验：判断"给定宏集合 M，它的闭包是否覆盖 anchor 的全部 fixtures"。

Phase 3 的正确读法是**弱读法**：不从 anchor 反推 M（那是不可判定的逆问题），
而是从候选 M 出发，用 anchor 检验闭包覆盖性，不覆盖再扩集。

边界（必须写清）：
  - 闭包判定一般情形是 NP 难的，这里**只做 DSL 的有限枚举**（长度 ≤ max_len、深度 ≤ depth）。
  - 覆盖判据取 100% fixtures（anchor 是终极预期条件，不容忍不覆盖）。
"""
from dataclasses import dataclass, field
from itertools import product
from typing import Callable, List, Optional, Sequence, Tuple

from .dsl import eval_program
from .macro_surface import stack_ok  # noqa: F401  （保留给旧的整数族调用点）


@dataclass(frozen=True)
class MacroSet:
    operands: Tuple[str, ...]
    binops: Tuple[str, ...]
    depth: int = 1
    allow_replace: bool = True
    max_len: int = 8
    unops: Tuple[str, ...] = ()          # 一元算子（T4 的 not 走这一栏）

    def describe(self) -> str:
        rep = "+replace" if self.allow_replace and len(self.binops) > 1 else ""
        uni = f"+un{{{','.join(self.unops)}}}" if self.unops else ""
        return (f"{{{','.join(self.operands)}}}×{{{','.join(self.binops)}}}{rep}{uni}"
                f"·depth{self.depth}")

    def is_subset_of(self, other: "MacroSet") -> bool:
        return (set(self.operands) <= set(other.operands)
                and set(self.binops) <= set(other.binops)
                and set(self.unops) <= set(other.unops)
                and self.depth <= other.depth)


def legal(prog: Sequence[str], M: MacroSet) -> bool:
    """按 M 的 token 分类做栈合法性检查（二元降 2 升 1，一元升 1 降 1）。"""
    depth = 0
    for tok in prog:
        if tok in M.operands:
            depth += 1
        elif tok in M.unops:
            if depth < 1:
                return False
        elif tok in M.binops:
            if depth < 2:
                return False
            depth -= 1
        else:
            return False
        if depth > 4:
            return False
    return depth == 1


@dataclass
class Coverage:
    covered: bool
    best_score: float
    witness: Optional[List[str]]
    candidates: int
    fixture_evals: int


def one_step(state: Sequence[str], M: MacroSet) -> List[List[str]]:
    base = list(state)
    out: List[List[str]] = []
    if len(base) + 2 <= M.max_len:
        for operand, op in product(M.operands, M.binops):
            cand = base + [operand, op]
            if legal(cand, M):
                out.append(cand)
    if len(base) + 1 <= M.max_len:
        for unop in M.unops:                       # 一元：只作用于栈顶，深度 1→1
            cand = base + [unop]
            if legal(cand, M):
                out.append(cand)
    if M.allow_replace and len(M.binops) > 1:
        idx = [i for i, t in enumerate(base) if t in M.binops]
        if idx:
            i = idx[-1]
            for op in M.binops:
                if op == base[i]:
                    continue
                cand = list(base)
                cand[i] = op
                if legal(cand, M):
                    out.append(cand)
    return out


def closure(M: MacroSet, base: Sequence[str]) -> List[List[str]]:
    """base 在 M 下、深度 ≤ M.depth 的全部可达状态（含 base 本身，去重）。"""
    frontier = [list(base)]
    seen = {tuple(base)}
    order = [list(base)]
    for _ in range(M.depth):
        nxt = []
        for state in frontier:
            for cand in one_step(state, M):
                key = tuple(cand)
                if key in seen:
                    continue
                seen.add(key)
                nxt.append(cand)
                order.append(cand)
        frontier = nxt
    return order


def check_coverage(anchor, M: MacroSet, run_fn: Callable = eval_program,
                   base: Sequence[str] = ("arg0", "arg1", "add")) -> Coverage:
    cands = closure(M, base)
    n_fix = len(anchor.fixtures)
    evals = 0
    best, witness = -1.0, None
    for cand in cands:
        scores = anchor.evaluate(run_fn, cand)
        evals += n_fix
        mean = sum(scores) / len(scores)
        if mean > best:
            best, witness = mean, list(cand)
        if mean >= 1.0:
            return Coverage(True, 1.0, list(cand), len(cands), evals)
    return Coverage(False, best, witness, len(cands), evals)


# ---------------------------------------------------------------- 扩集阶梯
# ⚠️ 这些扩集规则是**人类定义**的：加一个 argK / 加一个算子 / 加深一步。
#    Phase 3 只是在规则内搜索，不是"系统自己发明宏"（那是 Phase 4）。
LADDER: Tuple[MacroSet, ...] = (
    MacroSet(("arg0",), ("add",), 1),
    MacroSet(("arg0", "arg1"), ("add",), 1),
    MacroSet(("arg0", "arg1"), ("add", "mul"), 1),
    MacroSet(("arg0", "arg1"), ("add", "mul"), 2),
)


@dataclass
class Convergence:
    converged: bool
    M: Optional[MacroSet]
    level: int
    fixture_evals: int
    trace: List[dict] = field(default_factory=list)


def converge(anchor, ladder: Sequence[MacroSet] = LADDER,
             run_fn: Callable = eval_program, budget: int = 5000,
             base: Sequence[str] = ("arg0", "arg1", "add")) -> Convergence:
    """检验 → 扩集 → 再检验，直到覆盖或预算耗尽。"""
    total = 0
    trace = []
    for i, M in enumerate(ladder):
        cov = check_coverage(anchor, M, run_fn, base=base)
        total += cov.fixture_evals
        trace.append({"level": i, "M": M.describe(), "covered": cov.covered,
                      "best": round(cov.best_score, 4),
                      "evals": cov.fixture_evals})
        if cov.covered:
            return Convergence(True, M, i, total, trace)
        if total >= budget:
            break
    return Convergence(False, None, len(trace) - 1, total, trace)
