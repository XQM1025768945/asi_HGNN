#!/usr/bin/env python3
"""端到端演示：从 a+b 出发，靠环境反馈自己改写成 a*b。

跑法：
    cd unified-rsi && python scripts/make_anchor.py && python scripts/run_demo.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi import load_anchor, Ledger, RSIEngine, ProgramSurface, eval_program  # noqa: E402


def main():
    anchor_path = ROOT / "anchor" / "task_anchor.json"
    if not anchor_path.exists():
        print("ERROR: 先跑 scripts/make_anchor.py")
        sys.exit(1)

    anchor = load_anchor(anchor_path)
    print("=" * 78)
    print("Unified RSI 端到端演示")
    print("=" * 78)
    print(f"task_id      : {anchor.task_id}")
    print(f"gate fixtures: {len(anchor.fixtures)}   holdout: {len(anchor.holdout)}")
    print(f"t_upper      : {anchor.t_upper}   alpha_total: {anchor.alpha_total}")
    print(f"max_rounds   : {anchor.max_rounds}")
    print(f"anchor hash  : {anchor.hash()}")
    print()

    ledger_path = ROOT / "logs" / "ledger.jsonl"
    if ledger_path.exists():
        ledger_path.unlink()  # 演示前清空，保证输出可复现
    surface = ProgramSurface(["arg0", "arg1", "add"], seed=42)
    ledger = Ledger(ledger_path)
    engine = RSIEngine(
        anchor=anchor, surface=surface, run_fn=eval_program, ledger=ledger,
        anchor_file=anchor_path, alignment_every=5, drift_window=10,
        snapshot_dir=ROOT / "snapshots",
    )

    init_score = anchor.mean_score(eval_program, surface.state)
    print(f"初始程序   : {' '.join(surface.state)}")
    print(f"初始 gate分: {init_score:.4f}   "
          f"holdout分: {anchor.holdout_score(eval_program, surface.state):.4f}")
    print("-" * 78)
    print(f"{'轮':>3} {'判决':<7} {'gate':>12} {'delta':>9} {'p值':>10} "
          f"{'α轮':>8}  方向 / 理由")
    print("-" * 78)

    for _ in range(anchor.max_rounds + 1):
        r = engine.step()
        status = "ACCEPT" if r.accepted else "reject"
        print(f"{r.round:>3} {status:<7} "
              f"{r.old_score:.3f}->{r.new_score:.3f} "
              f"{r.delta:>+9.4f} {r.p_value:>10.6f} {r.p_alpha:>8.5f}  "
              f"{r.direction} / {r.reason}")
        if r.stopped:
            print("-" * 78)
            print(f"STOPPED: {r.stopped}")
            break

    final = surface.state
    print("-" * 78)
    print(f"最终程序   : {' '.join(final)}")
    print(f"最终 gate分: {anchor.mean_score(eval_program, final):.4f}   "
          f"holdout分: {anchor.holdout_score(eval_program, final):.4f}")
    print(f"接受次数   : {ledger.count_accepted()}   记账轮数: {ledger.count_rounds()}")
    print(f"快照数量   : {len(engine.snapshots)}   漂移处置: {len(engine.alignments)}")
    print(f"账本       : {ledger_path.relative_to(ROOT)}")
    print()

    # 交叉验证：把最终程序拿到 anchor 之外的一批新输入上验证（抗"背答案"）
    extra = [(i, j) for i in (11, 12, 13) for j in (11, 12, 13)]
    ok = sum(1 for i, j in extra if eval_program(final, (i, j)) == i * j)
    print(f"anchor 外泛化抽检: {ok}/{len(extra)} 正确")
    print("（这一步不是门控的一部分，只用来暴露'学到的是测试集'的情况）")


if __name__ == "__main__":
    main()
