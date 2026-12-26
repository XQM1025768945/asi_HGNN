"""RuleSurface: 规则表改进面（第二个 Surface 实现）。

state = [[阈值, 取值], ...]，语义：
    x < 所有阈值 → 0；否则取 ≤ x 的最大阈值对应的取值（阶梯函数）。

它证明 Surface 是插件式的：只要实现
    state / propose / apply / commit / rollback / restore
就能挂到同一个 RSIEngine 上，Anchor / Gate / Ledger 一行都不用改。
"""
import random
from typing import Any, List


def run_rules(state, inp) -> Any:
    x = inp[0]
    out = 0
    for t, v in sorted((int(t), int(v)) for t, v in state):
        if x >= t:
            out = v
    return out


class RuleSurface:
    """阶梯函数规则表。

    propose() 用"失败区间"构造候选：
      找到最小的失败输入，取该点期望值所在的连续区间 [a, b]，
      提议加一条 (a, expected(a)) 的规则。
    这是 demo 专用的任务特化提议器——它证明的是流水线（提议→统计裁决→累积），
    不是通用搜索能力；换任务时替换 propose() 即可。
    """

    def __init__(self, fixtures, seed: int = 0):
        self._fixtures = list(fixtures)
        self._state: List[List[int]] = []
        self._history: List[List[List[int]]] = [[]]
        self.rng = random.Random(seed)

    @property
    def state(self) -> List[List[int]]:
        return [list(r) for r in sorted(self._state)]

    def propose(self, feedback=None) -> List[List[int]]:
        cand = [list(r) for r in self._state]
        thresholds = {int(t) for t, _ in cand}

        fails = [(x, e) for (x,), e in self._fixtures if run_rules(cand, (x,)) != e]
        if not fails:
            return cand

        # 最小失败输入，且期望值 > 0（阈值 0 的规则只会把整条曲线抬高，无信息量）
        fails.sort(key=lambda p: p[0])
        start, val = next(((x, e) for x, e in fails if e > 0), fails[0])
        if start in thresholds:
            # 该阈值已有规则但取值不对 → 直接改值（近邻修正）
            for r in cand:
                if int(r[0]) == start:
                    r[1] = val
                    return cand
            return cand
        cand.append([start, val])
        return cand

    def apply(self, candidate: Any) -> None:
        self._state = [list(r) for r in candidate]

    def rollback(self) -> None:
        self._state = [list(r) for r in self._history[-1]]

    def commit(self, candidate: Any) -> None:
        snap = [list(r) for r in candidate]
        self._history.append(snap)
        self._state = snap

    def restore(self, state: Any) -> None:
        snap = [list(r) for r in state]
        self._state = snap
        self._history.append(snap)
