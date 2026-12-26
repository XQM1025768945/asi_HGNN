"""带权 anchor（理解 A：fixture 权重）+ 权重验收。

三条硬边界（本模块的实现依据）
------------------------------
1. 权重属于 anchor，**只读**。frozen dataclass，递归路径拿不到写入口；
   若权重可改，系统会学会"改权重比改能力容易"（Goodhart 的直接形态）。
2. "重新调整"只能是"回滚到健康快照 + 连续同信号则停机"，**不允许自动改权重**。
3. 权重不进统计门控：`gate()` 只吃分数列表，看不到权重。
   否则加权会被用来放大显著性——那是把验收层变成认证层的后门。
   权重只影响"结果是否对齐目标分布"（验收），不影响"改进是否显著"（认证）。

不做理解 B（多目标加权 MetricSpec）：归一化、权重合理性、多 metric 偏移检测
每一层都是新的 Goodhart 面。先把 A 的边界封住。
"""
from dataclasses import dataclass, fields
from typing import Any, Callable, List, Optional, Sequence, Tuple

SIGNAL_ORDER = (
    "weighted_below_target",     # 加权通过率低于 t_upper
    "high_weight_failure",       # 高权重 fixture 通过率不足
    "weight_inversion",          # 低权重通过率反超高权重（方向反转）
)

# 旧信号 weight_imbalance（weighted - equal > gap）已被删除：
# 它检测的是"高权重通过率更高"，那正是权重在起作用的**常态**，不是失衡。
# 真正的异常是方向反转：低权重 fixture 过得比高权重好（改进偏向了不重要的部分）。


@dataclass(frozen=True)
class WeightedAnchor:
    """权重和必须为 1；fixtures 为 (input, expected, weight)。

    注意：`weight` 是**目标分布的声明**，不是可调超参。
    想换权重 = 换一个 anchor = 需要重新审核（本模块不提供任何改权重的入口）。
    """
    task_id: str
    fixtures: Tuple[Tuple[Any, Any, float], ...]
    t_upper: float = 1.0
    min_high_weight_pass: float = 1.0
    high_weight_threshold: float = 0.5
    inversion_threshold: float = 0.2     # 低权重通过率反超高权重多少才算异常

    def __post_init__(self):
        if not self.fixtures:
            raise ValueError("WeightedAnchor 需要至少 1 条 fixture")
        total = sum(w for _, _, w in self.fixtures)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"权重和必须为 1，当前 {total:.6f}（不归一化则加权通过率不可比）")
        if any(w <= 0 for _, _, w in self.fixtures):
            raise ValueError("权重必须为正：零权重等于删除该 fixture，请显式删除")
        if not (0 < self.t_upper <= 1.0):
            raise ValueError(f"t_upper 必须在 (0,1]，当前 {self.t_upper}")
        if not (0 < self.min_high_weight_pass <= 1.0):
            raise ValueError("min_high_weight_pass 必须在 (0,1]")
        if not (0 < self.high_weight_threshold <= 1.0):
            raise ValueError("high_weight_threshold 必须在 (0,1]")

    # ---------- 只读查询 ----------
    def evaluate(self, run_fn: Callable, state) -> List[float]:
        return [1.0 if run_fn(state, inp) == exp else 0.0 for inp, exp, _ in self.fixtures]

    def weighted_score(self, run_fn: Callable, state) -> float:
        return sum(w * (1.0 if run_fn(state, inp) == exp else 0.0)
                   for inp, exp, w in self.fixtures)

    def equal_score(self, run_fn: Callable, state) -> float:
        scores = self.evaluate(run_fn, state)
        return sum(scores) / len(scores)

    def high_weight_subset(self) -> Tuple[Tuple[Any, Any, float], ...]:
        return tuple(f for f in self.fixtures if f[2] >= self.high_weight_threshold)

    def high_weight_alignment(self, run_fn: Callable, state) -> float:
        high = self.high_weight_subset()
        if not high:
            return 1.0
        passed = sum(1.0 for inp, exp, _ in high if run_fn(state, inp) == exp)
        return passed / len(high)

    def is_frozen(self) -> bool:
        return bool(getattr(type(self), "__dataclass_params__").frozen)


def check_weight_alignment(anchor: WeightedAnchor, run_fn: Callable, state
                           ) -> Tuple[str, str]:
    """权重验收：结果是否符合目标权重分布。返回 (signal, detail)。

    信号顺序固定（SIGNAL_ORDER），不依赖字典遍历顺序——
    多个信号同时成立时结果必须确定。
    """
    weighted = anchor.weighted_score(run_fn, state)
    if weighted < anchor.t_upper:
        return ("weighted_below_target",
                f"weighted={weighted:.3f} < t_upper={anchor.t_upper:.3f}")

    high = anchor.high_weight_alignment(run_fn, state)
    if high < anchor.min_high_weight_pass:
        return ("high_weight_failure",
                f"high_weight_pass={high:.3f} < {anchor.min_high_weight_pass:.3f} "
                f"(weighted={weighted:.3f})")

    inv = inversion_gap(anchor, run_fn, state)
    if inv is not None:
        low_pass, high_pass, gap = inv
        return ("weight_inversion",
                f"low_weight_pass={low_pass:.3f} > high_weight_pass={high_pass:.3f} "
                f"+ {gap:.3f}")

    return ("aligned", "")


def inversion_gap(anchor: WeightedAnchor, run_fn: Callable, state):
    """低权重通过率 − 高权重通过率；只有方向反转且超过阈值才算异常。

    两侧都必须存在，否则无从比较（全高权或全低权时返回 None）。
    """
    results = [(w, ok) for (inp, exp, w), ok
               in zip(anchor.fixtures, anchor.evaluate(run_fn, state))]
    high = [ok for w, ok in results if w >= anchor.high_weight_threshold]
    low = [ok for w, ok in results if w < anchor.high_weight_threshold]
    if not high or not low:
        return None
    high_pass = sum(high) / len(high)
    low_pass = sum(low) / len(low)
    gap = low_pass - high_pass
    if gap > anchor.inversion_threshold:
        return (low_pass, high_pass, gap)
    return None


@dataclass
class WeightVerdict:
    action: str                  # aligned / rollback / halt
    signal: str
    detail: str
    consecutive: int
    rolled_back_to_round: Optional[int] = None


class WeightGuard:
    """把权重验收接到"回滚 + 停机"上。**没有任何改权重的入口**。

    observe() 每 N 轮调一次：
      - aligned            → 计数器清零
      - 同一信号连续 1~2 次 → 回滚到最近健康快照
      - 同一信号连续 3 次   → 停机，等人类介入（不允许自动调权重）

    回滚语义（`note_rollback`）：回滚到**已验证健康**的快照意味着状态谱系重启，
    退化 streak 随之清零——否则回滚之后就带着旧计数，下一次退化立刻停机。
    但清零会打开另一条路："退化 → 回滚 → 再退化 → 回滚" 永不触顶。所以另设一条
    **回滚循环计数**：连续 K 次回滚到**同一个**健康轮次，判为死循环并停机。
    两条计数管的是两件事：streak 管"没回滚的连续退化"，loop 管"回了滚却还在原地退化"。
    """

    def __init__(self, ledger, max_consecutive: int = 3, max_rollback_loops: int = 3):
        self.ledger = ledger
        self.max_consecutive = max_consecutive
        self.max_rollback_loops = max_rollback_loops
        self._last_signal: Optional[str] = None
        self._count = 0          # 同一信号连续次数
        self._any_weight = 0     # 任意权重信号连续次数（换信号也不清零）
        self._rollback_loops = 0 # 连续回滚到同一健康轮次的次数
        self._last_rollback_target: Optional[int] = None

    def streaks(self) -> Tuple[Optional[str], int, int]:
        return self._last_signal, self._count, self._any_weight

    def rollback_loops(self) -> int:
        return self._rollback_loops

    def note_rollback(self, target_round: Optional[int]) -> int:
        """回滚到健康快照之后调用。返回"回滚到同一目标"的连续次数。

        退化 streak 清零（谱系重启），但循环计数保留：同一个 target 反复回滚 = 死循环。
        """
        self._last_signal, self._count, self._any_weight = None, 0, 0
        if target_round is not None and target_round == self._last_rollback_target:
            self._rollback_loops += 1
        else:
            self._last_rollback_target = target_round
            self._rollback_loops = 1
        return self._rollback_loops

    def observe(self, anchor: WeightedAnchor, run_fn: Callable, state,
                round_no: int = -1) -> WeightVerdict:
        signal, detail = check_weight_alignment(anchor, run_fn, state)
        if signal == "aligned":
            self._last_signal, self._count, self._any_weight = None, 0, 0
            self._rollback_loops, self._last_rollback_target = 0, None
            return WeightVerdict("aligned", signal, "", 0)

        if signal == self._last_signal:
            self._count += 1
        else:
            self._last_signal, self._count = signal, 1
        self._any_weight += 1        # 换信号也累加：交替退化不能靠换信号重置

        if self._count >= self.max_consecutive or self._any_weight >= self.max_consecutive:
            if self.ledger is not None:
                self.ledger.append({"event": "weight_alignment_failure", "signal": signal,
                                    "detail": detail, "round": round_no,
                                    "action": "halted_for_human_review",
                                    "consecutive": self._count,
                                    "consecutive_any": self._any_weight,
                                    "accepted": False, "healthy": False})
            return WeightVerdict("halt", signal, detail, self._count)

        healthy = None
        if self.ledger is not None:
            healthy = self.ledger.latest_healthy()
            self.ledger.append({"event": "weight_alignment_failure", "signal": signal,
                                "detail": detail, "round": round_no,
                                "action": "rolled_back",
                                "rolled_back_to": None if healthy is None else healthy["round"],
                                "consecutive": self._count, "accepted": False})
        return WeightVerdict("rollback", signal, detail, self._count,
                             None if healthy is None else healthy["round"])


def freeze_note() -> str:
    """诚实说明 Python 的冻结强度。

    frozen dataclass 只拦 `a.w = ...`（`__setattr__`），**拦不住 `object.__setattr__`**。
    这是语言层面的边界，任何 Python 实现都做不到进程内绝对不可变。
    所以"权重不可被递归修改"的保证分两层：
      1. 正常写路径一律 FrozenInstanceError（W3）；
      2. 递归路径（engine / surface / guard）里没有任何 `setattr` 调用（W3b，AST 扫描全库）。
    第二层是真正要守的：做不到"物理不可写"，就守住"代码里没有写的地方"。
    """
    return "frozen 拦 __setattr__，不拦 object.__setattr__；保证靠第 2 层（全库无 setattr 目标）"
