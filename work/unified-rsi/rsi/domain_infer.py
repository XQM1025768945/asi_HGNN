"""从 fixtures 反推域（半自动）：把人写的"域声明"降级为"域候选"。

做法（保守）：逐位取 fixtures 输入里出现过的值，做笛卡尔积当**候选域**；
只有"乘积规模 <= T 且 fixtures 恰好铺满它"时才认。

这不是"系统自己判断域"——"这个任务有没有有限域"是不可判定的。
它做的是"fixtures 是否恰好铺满一个小笛卡尔积"，因此**无法区分**：
  (a) 任务真域就是这个小集合；
  (b) 任务域更大，但采样恰好只落在小集合里（截断）。
所以推断出的域一律标 provenance="inferred"，其证书默认不算证书
（`verify_certificate(..., require_declared=True)` 会拒绝）。
"""
from dataclasses import dataclass
from itertools import product
from typing import Any, Optional, Sequence, Tuple

from .analytic import PROVENANCE_INFERRED, Kind, Selection, select_criterion


@dataclass(frozen=True)
class Inference:
    points: Tuple[Any, ...]
    provenance: str = PROVENANCE_INFERRED
    note: str = ""
    shape: Tuple[int, Tuple[int, ...]] = (0, ())   # (arity, 每位取值数)：维度不能丢

    @property
    def size(self) -> int:
        return len(self.points)

    def describe(self) -> str:
        return f"|D|={self.size} shape={self.shape}"


def _sorted(vals):
    try:
        return tuple(sorted(vals))
    except TypeError:
        return tuple(sorted(vals, key=repr))


def infer_domain(fixtures: Sequence[Tuple[Any, Any]], max_size: int = 64,
                 ) -> Optional[Inference]:
    """返回候选域；不满足"小且铺满"就返回 None（由调用方退回统计门控）。"""
    inputs = [inp for inp, _ in fixtures]
    if not inputs:
        return None
    arity = len(inputs[0])
    if any(len(inp) != arity for inp in inputs):
        return None
    slots = [_sorted({inp[i] for inp in inputs}) for i in range(arity)]
    total = 1
    for s in slots:
        total *= len(s)
    if total > max_size:
        return None
    grid = set(product(*slots))
    if set(inputs) != grid:                 # 没铺满 → 不能断言域就是它
        return None
    return Inference(tuple(product(*slots)),
                     note=f"逐位取值范围 {[len(s) for s in slots]} 的笛卡尔积，"
                          f"|D|={total}，fixtures 已铺满",
                     shape=(arity, tuple(len(s) for s in slots)))


def route_task(task, max_size: int = 64):
    """判定路由：声明域优先 → 再试反推 → 最后统计门控。

    返回 (Selection, Optional[Inference])。反推出的域可以有效（走解析式），
    但 Selection 的 reason 会标 inferred，其证书默认不算证书。
    """
    declared = getattr(task, "domain", None)
    if declared:
        return select_criterion(task, enum_max=max_size), None
    inf = infer_domain(getattr(task, "fixtures", ()), max_size=max_size)
    if inf is not None:
        return Selection(Kind.ANALYTIC,
                         f"无声明域，但 fixtures 铺满候选域 |D|={inf.size}（inferred，"
                         f"证书默认不算证书）", inf.size), inf
    return select_criterion(task, enum_max=max_size), None
