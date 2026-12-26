#!/usr/bin/env python3
"""第二个 demo：规则表 Surface，多代累积进化（同一套引擎）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi import Ledger, RSIEngine, load_anchor  # noqa: E402
from rsi.rule_surface import RuleSurface, run_rules  # noqa: E402


def main():
    ap = ROOT / "anchor" / "tiers_anchor.json"
    if not ap.exists():
        print("ERROR: 先跑 scripts/make_anchor_tiers.py")
        sys.exit(1)
    anchor = load_anchor(ap)

    p = ROOT / "logs" / "ledger_tiers.jsonl"
    p.unlink(missing_ok=True)
    ledger = Ledger(p)
    surface = RuleSurface(anchor.fixtures, seed=11)
    engine = RSIEngine(anchor, surface, run_rules, ledger, ap,
                       alignment_every=5, drift_window=10,
                       snapshot_dir=ROOT / "snapshots" / "tiers")

    print("=" * 78)
    print(f"Demo B：规则表 Surface（task={anchor.task_id}, "
          f"gate={len(anchor.fixtures)}, holdout={len(anchor.holdout)}）")
    print("=" * 78)
    print(f"初始规则   : {surface.state}   gate分="
          f"{anchor.mean_score(run_rules, surface.state):.4f}")
    print(f"{'轮':>3} {'判决':<7} {'gate':>12} {'delta':>9} {'p值':>10}  规则数")
    print("-" * 78)

    for _ in range(anchor.max_rounds + 1):
        r = engine.step()
        print(f"{r.round:>3} {'ACCEPT' if r.accepted else 'reject':<7} "
              f"{r.old_score:.3f}->{r.new_score:.3f} {r.delta:>+9.4f} "
              f"{r.p_value:>10.6f}  {len(surface.state)}")
        if r.stopped:
            print("-" * 78)
            print(f"STOPPED: {r.stopped}")
            break

    print("-" * 78)
    print(f"最终规则   : {surface.state}")
    print(f"gate分={anchor.mean_score(run_rules, surface.state):.4f}  "
          f"holdout分={anchor.holdout_score(run_rules, surface.state):.4f}  "
          f"接受={ledger.count_accepted()} 代")
    # 表达力边界（诚实说明，不是失败）：阶梯表在 75 以上没有规则，会停在 3
    probe = [(run_rules(surface.state, (x,)), x // 25) for x in (101, 158)]
    print(f"外推行为探针: x=101 -> {probe[0][0]}（阶梯规律值 {probe[0][1]}）、"
          f"x=158 -> {probe[1][0]}（阶梯规律值 {probe[1][1]}）")
    print("说明：规则表只能表达训练区间内的阶梯，超出 75 后停在 3 —— 这是 Surface 表达力上界，"
          "不是门控失效。")


if __name__ == "__main__":
    main()
