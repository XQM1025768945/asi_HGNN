"""FinalAnchor: 终极预期条件（不可被递归修改）。

设计要点
--------
1. fixtures >= 20：paired sign flip 在 N<20 时 p 值下界 > 0.05，门控恒为拒绝。
2. fixtures 分两段：gate 集（参与门控决策）与 holdout 集（**只用于验收**）。
   两段分离是为了防止"对着门控集过拟合"——系统能把 gate 分数刷到 1.0，
   但 holdout 不涨，说明学到的是测试集而非任务。
3. 文件级 sha256 + 语义 hash 双校验，篡改立即中止。
"""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple


@dataclass(frozen=True)
class Feedback:
    """从环境反馈中提取的学习信号（不含任何目标定义权）。"""

    n_fail: int
    n_total: int
    direction: str  # "increase" / "decrease" / "mixed" / "none"
    fail_rate: float

    def as_dict(self) -> dict:
        return {
            "n_fail": self.n_fail,
            "n_total": self.n_total,
            "direction": self.direction,
            "fail_rate": round(self.fail_rate, 4),
        }


@dataclass(frozen=True)
class Anchor:
    """不可变的目标定义。"""

    task_id: str
    fixtures: Tuple[Tuple[Any, Any], ...]
    holdout: Tuple[Tuple[Any, Any], ...] = ()
    max_rounds: int = 30
    max_time: float = 3600.0
    t_upper: float = 1.0
    alpha_total: float = 0.05
    min_delta: float = 0.01

    def __post_init__(self):
        if len(self.fixtures) < 20:
            raise ValueError(
                f"Anchor 需要 >= 20 gate fixtures（当前 {len(self.fixtures)}）。"
                "paired sign flip 在 N<20 时 p 值下界 > 0.05，门控恒为拒绝。"
            )
        if self.holdout and len(self.holdout) < 10:
            raise ValueError(f"holdout 要么不给，要么 >= 10 条（当前 {len(self.holdout)}）")
        if not (0 < self.t_upper <= 1.0):
            raise ValueError(f"t_upper 必须在 (0, 1]，当前 {self.t_upper}")
        if not (0 < self.alpha_total < 1):
            raise ValueError(f"alpha_total 必须在 (0, 1)，当前 {self.alpha_total}")
        gate_keys = {(str(i), str(e)) for i, e in self.fixtures}
        overlap = gate_keys & {(str(i), str(e)) for i, e in self.holdout}
        if overlap:
            raise ValueError(f"gate 与 holdout 必须不相交，重叠 {len(overlap)} 条")

    # ---------- 评估 ----------
    @staticmethod
    def _score_set(run_fn: Callable, state, fixtures) -> List[float]:
        """逐 fixture 评分，返回列表而非聚合值——门控需要 per-fixture deltas。"""
        scores = []
        for inp, exp in fixtures:
            try:
                got = run_fn(state, inp)
                scores.append(1.0 if got == exp else 0.0)
            except Exception:
                scores.append(0.0)
        return scores

    def evaluate(self, run_fn: Callable, state) -> List[float]:
        return self._score_set(run_fn, state, self.fixtures)

    def evaluate_holdout(self, run_fn: Callable, state) -> List[float]:
        return self._score_set(run_fn, state, self.holdout)

    def mean_score(self, run_fn: Callable, state) -> float:
        s = self.evaluate(run_fn, state)
        return sum(s) / len(s)

    def holdout_score(self, run_fn: Callable, state) -> float:
        if not self.holdout:
            return float("nan")
        s = self.evaluate_holdout(run_fn, state)
        return sum(s) / len(s)

    # ---------- 学习信号 ----------
    def feedback(self, run_fn: Callable, state) -> Feedback:
        """只看"错在哪、往哪个方向错"，不看"什么才算对"。"""
        n_fail = 0
        residuals: List[float] = []
        for inp, exp in self.fixtures:
            try:
                got = run_fn(state, inp)
            except Exception:
                n_fail += 1
                continue
            if got != exp:
                n_fail += 1
                if isinstance(got, (int, float)) and isinstance(exp, (int, float)):
                    residuals.append(float(got) - float(exp))
        if not residuals:
            direction = "none"
        elif all(r < 0 for r in residuals):
            direction = "increase"
        elif all(r > 0 for r in residuals):
            direction = "decrease"
        else:
            direction = "mixed"
        return Feedback(n_fail, len(self.fixtures), direction, n_fail / len(self.fixtures))

    # ---------- 完整性 ----------
    def hash(self) -> str:
        payload = {
            "task_id": self.task_id,
            "fixtures": [[str(inp), str(exp)] for inp, exp in self.fixtures],
            "holdout": [[str(inp), str(exp)] for inp, exp in self.holdout],
            "t_upper": self.t_upper,
            "alpha_total": self.alpha_total,
            "min_delta": self.min_delta,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _as_input(x):
    return tuple(x) if isinstance(x, list) else x


def load_anchor(path) -> Anchor:
    data = json.loads(Path(path).read_text())
    fixtures = tuple((_as_input(f[0]), f[1]) for f in data["fixtures"])
    holdout = tuple((_as_input(f[0]), f[1]) for f in data.get("holdout", []))
    return Anchor(
        task_id=data["task_id"],
        fixtures=fixtures,
        holdout=holdout,
        max_rounds=data.get("max_rounds", 30),
        max_time=data.get("max_time", 3600.0),
        t_upper=data.get("t_upper", 1.0),
        alpha_total=data.get("alpha_total", 0.05),
        min_delta=data.get("min_delta", 0.01),
    )


def file_hash(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
