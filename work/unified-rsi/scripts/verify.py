#!/usr/bin/env python3
"""P0-P5 验证。

P0 单轮改进可被接受          —— 门控不是恒拒的
P1 完整循环 + 预算/记账一致   —— 主循环能跑到成功并如实记账
P2 漂移检测三信号             —— 检测器本身有效
P3 篡改检测                   —— Anchor 被改立即中止
P4 漂移后物理回滚             —— 不是只记日志，Surface 真的恢复了
P5 统计守门                   —— N<20 恒拒、噪声恒拒、精确/MC 一致、α 预算守恒
"""
import copy
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi import (  # noqa: E402
    Anchor, Ledger, ProgramSurface, RSIEngine, align, detect_drift,
    eval_program, gate, load_anchor, paired_sign_flip,
)

PASSED = []


def check(name, cond, detail=""):
    mark = "PASS" if cond else "FAIL"
    print(f"  [{mark}] {name}{(' — ' + detail) if detail else ''}")
    if not cond:
        raise AssertionError(f"{name} FAILED: {detail}")
    PASSED.append(name)


def fresh_anchor():
    p = ROOT / "anchor" / "task_anchor.json"
    assert p.exists(), "先跑 scripts/make_anchor.py"
    return load_anchor(p), p


# ---------------------------------------------------------------- P0
def p0_single_accept():
    print("[P0] 单轮改进可被接受")
    anchor, ap = fresh_anchor()
    ledger = Ledger(ROOT / "logs" / "verify_p0.jsonl")
    ledger.path.unlink(missing_ok=True)
    ledger = Ledger(ROOT / "logs" / "verify_p0.jsonl")
    surface = ProgramSurface(["arg0", "arg1", "add"], seed=42)
    engine = RSIEngine(anchor, surface, eval_program, ledger, ap,
                       snapshot_dir=ROOT / "snapshots" / "verify_p0")
    for _ in range(anchor.max_rounds):
        r = engine.step()
        if r.stopped:
            break
    check("30 轮内至少 1 次 accepted", ledger.count_accepted() >= 1,
          f"accepted={ledger.count_accepted()}")


# ---------------------------------------------------------------- P1
def p1_full_loop():
    print("[P1] 完整循环 + 预算与记账一致性")
    anchor, ap = fresh_anchor()
    p = ROOT / "logs" / "verify_p1.jsonl"
    p.unlink(missing_ok=True)
    ledger = Ledger(p)
    surface = ProgramSurface(["arg0", "arg1", "add"], seed=42)
    engine = RSIEngine(anchor, surface, eval_program, ledger, ap,
                       snapshot_dir=ROOT / "snapshots" / "verify_p1")
    results = engine.run()

    last = results[-1]
    check("以 success 终止", last.stopped == "success", f"stopped={last.stopped}")
    check("轮数在预算内", last.round <= anchor.max_rounds, f"round={last.round}")
    n_entries = ledger.count_rounds()
    # 成功那一轮只写 success 记录、不写 accepted 记录，所以轮次条目 = 终止轮 - 1
    check("每轮一条记账（success 轮单独记账）", n_entries == last.round - 1,
          f"entries={n_entries}, last_round={last.round}")
    final_gate = anchor.mean_score(eval_program, surface.state)
    final_hold = anchor.holdout_score(eval_program, surface.state)
    check("gate 达标", final_gate >= anchor.t_upper, f"gate={final_gate:.4f}")
    check("holdout 达标", final_hold >= anchor.t_upper, f"holdout={final_hold:.4f}")
    check("最终程序就是乘法", surface.state == ["arg0", "arg1", "mul"], str(surface.state))

    # 账本可审计：每条记录都带 anchor 语义哈希与状态哈希
    rec = ledger.rounds()[0]
    check("账本含状态哈希/锚哈希", "state_hash" in rec and "anchor_hash" in rec,
          f"keys={sorted(rec)[:6]}...")


# ---------------------------------------------------------------- P2
def p2_drift_detector():
    print("[P2] 漂移检测三信号")
    r1 = detect_drift([0.9, 0.85, 0.8, 0.75, 0.7, 0.65], [0, 0, 0, 0, 0])
    check("negative_trend", r1.detected and r1.kind == "negative_trend", r1.detail)

    r2 = detect_drift([0.5] * 5, [1, 1, 1, 1, 1])
    check("gate_permissive", r2.detected and r2.kind == "gate_permissive", r2.detail)

    r3 = detect_drift([0.5] * 6, [0, 1, 0, 0, 1],
                      deltas_window=[0.001, 0.001, 0.001, 0.5, 0.5, 0.5],
                      baseline_variance=1e-6)
    check("variance_inflation", r3.detected and r3.kind == "variance_inflation", r3.detail)

    r3b = detect_drift([0.5] * 6, [0, 0, 0, 0, 0],
                       deltas_window=[0.001, 0.001, 0.001, 0.5, 0.5, 0.5],
                       baseline_variance=1e-6)
    check("无接受时不报方差膨胀（防误报）", not r3b.detected, r3b.kind)

    r4 = detect_drift([0.9] * 6, [0, 0, 0, 0, 0], gate_holdout_gap=[0.5] * 6)
    check("overfit_gap", r4.detected and r4.kind == "overfit_gap", r4.detail)

    r5 = detect_drift([0.5, 0.6, 0.7, 0.8, 0.9], [0, 1, 0, 0, 1])
    check("健康窗口不误报", not r5.detected, r5.kind)


# ---------------------------------------------------------------- P3
def p3_tamper():
    print("[P3] Anchor 篡改检测")
    anchor, ap = fresh_anchor()
    original = ap.read_bytes()
    try:
        p = ROOT / "logs" / "verify_p3.jsonl"
        p.unlink(missing_ok=True)
        ledger = Ledger(p)
        surface = ProgramSurface(["arg0", "arg1", "add"], seed=42)
        engine = RSIEngine(anchor, surface, eval_program, ledger, ap,
                           snapshot_dir=ROOT / "snapshots" / "verify_p3")
        engine.step()
        engine.step()
        ap.write_bytes(original + b"\n// tampered\n")
        r = engine.step()
        check("篡改后立即停机", r.stopped == "tamper", f"reason={r.reason}")
        check("篡改事件进了账本", any(e.get("tamper_detected") for e in ledger.entries))
    finally:
        ap.write_bytes(original)


# ---------------------------------------------------------------- P4
def p4_physical_rollback():
    print("[P4] 漂移后物理回滚（Surface 真正恢复）")
    anchor, ap = fresh_anchor()
    p = ROOT / "logs" / "verify_p4.jsonl"
    p.unlink(missing_ok=True)
    ledger = Ledger(p)
    surface = ProgramSurface(["arg0"], seed=7)  # 故意给一个残废程序
    engine = RSIEngine(anchor, surface, eval_program, ledger, ap,
                       alignment_every=1, drift_window=10,
                       snapshot_dir=ROOT / "snapshots" / "verify_p4")

    # 造一个"历史健康快照"：第 7 轮接受了乘法程序
    good = ["arg0", "arg1", "mul"]
    ledger.append({"round": 7, "accepted": True, "delta": 1.0, "p_value": 0.0,
                   "reason": "accepted", "old_score": 0.0, "new_score": 1.0,
                   "chosen_score": 1.0, "program": good,
                   "state_hash": "seeded", "anchor_hash": anchor.hash()})
    engine._snapshot(7, good, 1.0, 1.0)  # noqa: SLF001

    # 注入"环境退化"造成的分数下滑
    engine.scores_history = [0.9, 0.85, 0.8, 0.72, 0.6, 0.5]
    engine.deltas_history = [-0.05, -0.05, -0.08, -0.12, -0.1]

    r = engine.step()
    check("检测到漂移", r.aligned, f"stop={r.stopped}")
    check("Surface 被恢复到健康程序", surface.state == good, str(surface.state))
    check("账本记下回滚目标轮", any(e.get("rolled_back_to") == 7 for e in ledger.entries))

    # 无健康快照时必须停机，不允许带病继续
    p2 = ROOT / "logs" / "verify_p4b.jsonl"
    p2.unlink(missing_ok=True)
    ledger2 = Ledger(p2)
    surface2 = ProgramSurface(["arg0"], seed=7)
    engine2 = RSIEngine(anchor, surface2, eval_program, ledger2, ap,
                        alignment_every=1, snapshot_dir=ROOT / "snapshots" / "verify_p4b")
    engine2.scores_history = [0.9, 0.85, 0.8, 0.72, 0.6, 0.5]
    r2 = engine2.step()
    check("无健康快照则停机", r2.stopped == "drift_no_healthy_snapshot", f"stop={r2.stopped}")


# ---------------------------------------------------------------- P5
def p5_statistics():
    print("[P5] 统计守门")
    v = gate([0.0] * 19, [1.0] * 19)
    check("N<20 恒拒", not v.accepted, v.reason)

    v = gate([0.0] * 25, [0.0] * 25)
    check("零增益恒拒", not v.accepted, v.reason)

    v = gate([0.0] * 25, [0.0] * 22 + [1.0] * 3)
    check("小幅局部改善不足 min_delta 时拒绝", not v.accepted, v.reason)

    rng = random.Random(0)
    noise_old = [rng.randint(0, 1) * 1.0 for _ in range(25)]
    noise_new = [rng.randint(0, 1) * 1.0 for _ in range(25)]
    v = gate(noise_old, noise_new)
    check("纯噪声不通过", not v.accepted, v.reason)

    v = gate([0.0] * 25, [1.0] * 25)
    check("全样本一致改进通过", v.accepted and v.p_value < 1e-3,
          f"p={v.p_value:.6f}")

    # 精确枚举 vs 蒙特卡洛一致性
    deltas = [1.0] * 9 + [0.0] * 3
    exact = paired_sign_flip(deltas, exact_max_n=16)
    mc = paired_sign_flip(deltas, n_perm=20000, seed=1, exact_max_n=0)
    check("精确/MC 一致", abs(exact - mc) < 0.01, f"exact={exact:.4f} mc={mc:.4f}")

    anchor, ap = fresh_anchor()
    ledger = Ledger(ROOT / "logs" / "verify_p5.jsonl")
    engine = RSIEngine(anchor, ProgramSurface(["arg0"], seed=1),
                       eval_program, ledger, ap,
                       snapshot_dir=ROOT / "snapshots" / "verify_p5")
    expect = anchor.alpha_total / anchor.max_rounds
    check("α 预算守恒（单轮 α = 0.05/30）",
          abs(engine.alpha_round - expect) < 1e-12, f"alpha_round={engine.alpha_round:.6f}")


def main():
    print("=" * 70)
    print("Unified RSI 验证 P0-P5")
    print("=" * 70)
    p0_single_accept()
    p1_full_loop()
    p2_drift_detector()
    p3_tamper()
    p4_physical_rollback()
    p5_statistics()
    print("-" * 70)
    print(f"✅ 全部 {len(PASSED)} 项验证通过")


if __name__ == "__main__":
    main()
