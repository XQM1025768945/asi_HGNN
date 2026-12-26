#!/usr/bin/env python3
"""生成预注册 anchor（确定性 seed）。

gate 集 25 条用于门控决策，holdout 集 10 条只用于验收 —— 两段互不相交。
排除 (2,2)：a+b == a*b，初始程序会"巧合正确"，污染诊断信号。
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    rng = random.Random(42)
    seen = set()
    gate, holdout = [], []

    def sample():
        while True:
            a, b = rng.randint(2, 9), rng.randint(2, 9)
            if (a, b) in seen or (a, b) == (2, 2):
                continue
            seen.add((a, b))
            return [a, b], a * b

    for _ in range(25):
        i, o = sample()
        gate.append([i, o])
    for _ in range(10):
        i, o = sample()
        holdout.append([i, o])

    anchor = {
        "task_id": "mul_basic",
        "fixtures": gate,
        "holdout": holdout,
        "max_rounds": 30,
        "max_time": 3600.0,
        "t_upper": 1.0,
        "alpha_total": 0.05,
        "min_delta": 0.01,
    }
    out = ROOT / "anchor" / "task_anchor.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(anchor, indent=2, ensure_ascii=False))
    print(f"wrote {out}  gate={len(gate)}  holdout={len(holdout)}")


if __name__ == "__main__":
    main()
