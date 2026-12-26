"""能力账本：append-only，可审计。

账本只追加、不改写。它同时承担两个职责：
1. 审计：每轮的候选、判决、p 值、α、状态哈希全部留痕；
2. 回滚索引：Alignment 触发时按 round 找到最近一次"被门控接受"的健康状态。
"""
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional


def proposal_entropy(recent_proposals: List[List[str]], window: int = 20) -> float:
    """最近 W 轮提议的 token 分布熵（bit）。

    用途：诊断"盲变异也能到目标"是不是提议分布过窄的假象。
    熵低（有效 token 数 < 4）说明提议器在很小的子空间里打转，
    此时"能到目标"不说明任务简单，也不说明搜索有效。
    """
    flat = [tok for prog in list(recent_proposals)[-window:] for tok in prog]
    if not flat:
        return 0.0
    counts = Counter(flat)
    total = len(flat)
    return -sum((c / total) * math.log2(c / total) for c in counts.values() if c > 0)


class Ledger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.entries: List[Dict[str, Any]] = []
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    self.entries.append(json.loads(line))

    def append(self, entry: Dict[str, Any]) -> None:
        entry = dict(entry)
        entry.setdefault("ts", round(time.time(), 3))
        self.entries.append(entry)
        with self.path.open("a") as f:
            f.write(json.dumps(entry, default=str, ensure_ascii=False) + "\n")

    def latest_healthy(self, strict: bool = False) -> Optional[Dict[str, Any]]:
        """最近一条**健康**记录 —— 回滚目标。

        "健康"不等于"被门控接受"：一个候选可以过 Gate 但权重验收不过
        （例如高权重 fixture 退化、低权重 fixture 补偿）。回滚到这种状态等于无效回滚：
        下一轮权重验收会再次触发，一路回滚到原地。

        判定顺序：
          1. 显式 `healthy` 字段优先（True 才算健康）；
          2. 旧条目没有该字段时，退化到 `accepted`（旧账本没有权重概念，
             这是兼容，不是重新定义）；
          3. `strict=True` 只认显式 healthy=True，用于端到端检查。
        """
        for e in reversed(self.entries):
            if e.get("healthy") is True:
                return e
            if not strict and e.get("healthy") is None and e.get("accepted"):
                return e
        return None

    def count_accepted(self) -> int:
        return sum(1 for e in self.entries if e.get("accepted"))

    def count_rounds(self) -> int:
        return sum(1 for e in self.entries if "accepted" in e)

    def rounds(self) -> List[Dict[str, Any]]:
        return [e for e in self.entries if "accepted" in e]
