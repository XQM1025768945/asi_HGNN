#!/usr/bin/env python3
"""生成第二个 anchor：阶梯函数（需要 3 代累积才能达成）。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = lambda x: x // 25  # noqa: E731


def main():
    # 分层切分：每层（0-24 / 25-49 / 50-74 / 75-99）取前 20 点进 gate，
    # 末 5 点进 holdout。两段同分布、互不相交，且 gate 必须覆盖每层边界点
    # （25/50/75）—— 否则系统会把阈值放在 26/51/76，gate 满分而 holdout 只有 0.85。
    gate, holdout = [], []
    for tier in range(4):
        lo = tier * 25
        pts = list(range(lo, lo + 25))
        for x in pts[:20]:
            gate.append([[x], TARGET(x)])
        for x in pts[20:]:
            holdout.append([[x], TARGET(x)])
    anchor = {
        "task_id": "tiers_basic",
        "fixtures": gate,
        "holdout": holdout,
        "max_rounds": 30,
        "max_time": 600.0,
        "t_upper": 1.0,
        "alpha_total": 0.05,
        "min_delta": 0.01,
    }
    out = ROOT / "anchor" / "tiers_anchor.json"
    out.write_text(json.dumps(anchor, indent=2, ensure_ascii=False))
    print(f"wrote {out}  gate={len(gate)}  holdout={len(holdout)}")


if __name__ == "__main__":
    main()
