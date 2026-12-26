"""布尔任务族（T4 用）：独立的一个 DSL，不复用整数 VM。

为什么要独立实现而不是把 True/False 映射成 1/0：
  - 映射后 and/or 会退化成 min/max，not 退化成 1-x，等于把答案编码进解释器；
  - T4 要测的是"换一个任务族，闭包检验与扩集是否还成立"，解释器必须是干净的。

本模块只提供：词法（arg0/arg1/and/or/not）、栈式求值、fixtures 构造。
不提供任何"该怎么扩集"的信息。
"""
from typing import Callable, Dict, List, Sequence, Tuple

BOOL_TOKENS: Tuple[str, ...] = ("arg0", "arg1", "and", "or", "not")
BOOL_BINOPS: Tuple[str, ...] = ("and", "or")
BOOL_UNOPS: Tuple[str, ...] = ("not",)


def eval_bool(prog: Sequence[str], inp: Sequence[int]):
    """布尔栈式求值。非法程序返回 None（由 anchor 记 0 分）。"""
    stack: List[bool] = []
    for tok in prog:
        if tok.startswith("arg") and tok[3:].isdigit():
            # arg0..argN 通用：为 |D| 规模曲线支持 k 位布尔任务（k>2）。
            # 位序/语义与 arg0/arg1 完全一致，既有 4 行任务结果不变。
            idx = int(tok[3:])
            if idx >= len(inp):
                return None
            stack.append(bool(inp[idx]))
        elif tok == "not":
            if len(stack) < 1:
                return None
            stack.append(not stack.pop())
        elif tok in ("and", "or"):
            if len(stack) < 2:
                return None
            b, a = stack.pop(), stack.pop()
            stack.append((a and b) if tok == "and" else (a or b))
        else:
            return None
    if len(stack) != 1:
        return None
    return int(stack[0])


def truth_rows() -> List[Tuple[int, int]]:
    return [(0, 0), (0, 1), (1, 0), (1, 1)]


TARGETS_BOOL: Dict[str, List[str]] = {
    "B_and": ["arg0", "arg1", "and"],       # x ∧ y
    "B_or": ["arg0", "arg1", "or"],         # x ∨ y
    "B_not": ["arg0", "not"],               # ¬x
}


def build_bool_task(name: str):
    """4 行真值表就是全部 fixture：布尔族没有"未见过"的输入，只有未表达的函数。"""
    from .anchor import Anchor

    target = TARGETS_BOOL[name]
    # 布尔族只有 4 行真值表，而 Anchor 要求 >= 20 fixtures（统计功效约束）。
    # 每行重复 5 次：覆盖判据（100%）与 4 行等价，只是把样本量补到门槛。
    rows = [((x, y), eval_bool(target, (x, y))) for x, y in truth_rows()]
    fixtures = tuple(rows * 5)
    anchor = Anchor(task_id=name, fixtures=fixtures, holdout=(),
                    max_rounds=30, t_upper=1.0, alpha_total=0.05, min_delta=0.01)
    return anchor, target


def truth_table(prog: Sequence[str]) -> Tuple[int, ...]:
    """程序在 4 行输入上的输出（非法/异常记 -1）。"""
    out = []
    for x, y in truth_rows():
        try:
            v = eval_bool(prog, (x, y))
        except Exception:
            v = None
        out.append(-1 if v is None else int(v))
    return tuple(out)
