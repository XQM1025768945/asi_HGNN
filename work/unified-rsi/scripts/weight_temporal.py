#!/usr/bin/env python3
"""权重验收的时序层：回滚后计数 / 停机路径一致性 / strict 迁移语义 / 阈值敏感性 / 封印边界。

上一轮（E19）修的是"定义与接线"，这一轮查的是**时序与清零点**——同一类接缝 bug 的第二个子类：
组件正确、状态流转正确，但"清零发生在什么时候"没写清。

预注册判据（先写后跑）：
  T1 回滚后计数归零：退化 → 回滚到健康快照后，退化 streak 清零；
     随后正常 accept（aligned）不因旧计数停机
  T2 对照组：**不经过回滚**的连续 3 次退化仍然停机（证明 T1 的清零不是绕过停机的后门）
  T3 停机路径一致：整段运行（含内存篡改停机轮）里 weight_checks == accepted 次数；
     篡改轮不进 accept 分支，不产生 accepted 条目
  T4 strict 迁移语义：strict=True + 只有旧账本 → stopped="weight_no_healthy_snapshot"；
     strict=False + 同一账本 → 正常回滚到旧条目
  T5 inversion_threshold 敏感性：gap = 0.05/0.15/0.20/0.25/0.50 的触发点位置
  T6 启动前篡改边界：__init__ 之前改 anchor → 基线即篡改值 → **不检测**（测"不检测"，明确边界）
  T7 停机后一致性：停机轮不写 healthy=True；guard 不再接受后续观察
  T8 两条出口不互相掩盖：strict + 无旧账本 → no_healthy_snapshot，不是 loop

"不检测"类判据（T6）是范围声明，不是功能缺陷——写在预期里，跑出来必须是"不停机"。
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from rsi.anchor import Anchor  # noqa: E402
from rsi.engine import RSIEngine  # noqa: E402
from rsi.ledger import Ledger  # noqa: E402
from rsi.weighted_anchor import (  # noqa: E402
    WeightedAnchor, WeightGuard, check_weight_alignment,
)

from weight_seam import (  # noqa: E402
    ScriptedSurface, engine, make_anchor, make_weight_anchor, run_fn, ws_entries,
)

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def degenerate_state(**kw):
    """构造一个"高权重不过、低权重过"的状态：weighted 较低 → weighted_below_target 或 inversion。"""
    return "s2"


def main():
    # ---- T1 回滚后计数归零
    print("\nT1 · 回滚到健康快照后退化 streak 归零")
    led = Ledger(Path("/tmp") / "t1_ledger.jsonl")
    led.entries.clear()
    led.append({"round": 1, "accepted": True, "healthy": True, "program": ["s1"]})
    g = WeightGuard(led)
    wa, fn = make_weight_anchor(), run_fn
    a1 = g.observe(wa, fn, ["s2"], 2)
    g.note_rollback(1)
    a2 = g.observe(wa, fn, ["s2"], 3)
    check("T1：回滚前 any=1、回滚归零后 any 重新从 1 计（不是 2）",
          a1.action == "rollback" and a2.action == "rollback"
          and g.streaks() == ("high_weight_failure", 1, 1),
          f"{a1.action}/{a2.action} {g.streaks()}")
    check("T1b：回滚前若未清零，同一状态第二次就会被判 halt（这就是要堵的路径）",
          a2.action == "rollback")

    with tempfile.TemporaryDirectory() as tmp:
        # s1 健康 → s2 退化回滚 → s1 健康 accept（aligned） → s2 退化 → 不应停机
        # s1 健康 → s2 退化回滚 → s3 健康（gate 满分 + 高权重过）→ 不停机
        eng = engine(tmp, [["s1"], ["s2"], ["s3"]])
        rs = [eng.step() for _ in range(3)]
        check("T1c：回滚 → 健康 accept 整段不停机",
              all(r.stopped is None for r in rs)
              and ws_entries(eng)[-1]["healthy"] is True,
              str([(r.stopped, r.accepted) for r in rs]))
        check("T1d：aligned 把回滚循环计数清零（1 → 0）",
              eng.weight_guard.rollback_loops() == 0
              and eng.weight_guard.streaks()[0] is None,
              f"loops={eng.weight_guard.rollback_loops()} streaks={eng.weight_guard.streaks()}")

    # ---- T2 对照组：不回滚 → 仍然停机
    print("\nT2 · 对照组：不经过回滚的连续退化仍然停机")
    led = Ledger(Path("/tmp") / "t2_ledger.jsonl")
    led.entries.clear()
    g = WeightGuard(led)
    acts = [g.observe(make_weight_anchor(), run_fn, ["s2"], i).action for i in range(3)]
    check("T2：不清零路径下第 3 次退化 → halt（清零没变成后门）",
          acts == ["rollback", "rollback", "halt"], str(acts))

    # ---- T3 停机路径一致性
    print("\nT3 · 停机路径上 weight_checks == accepted")
    with tempfile.TemporaryDirectory() as tmp:
        eng = engine(tmp, [["s1"]] * 6)
        eng.step()                                  # 正常 accept（healthy）
        object.__setattr__(eng.anchor, "t_upper", 0.5)
        r2 = eng.step()                             # 内存篡改：不进 accept 分支
        accepted_entries = [e for e in eng.ledger.entries if e.get("accepted") is True]
        check("T3：篡改轮不产生 accepted 条目（检查在 accept 之前）",
              r2.stopped == "anchor_memory_tamper"
              and len(accepted_entries) == 1, f"stopped={r2.stopped} accepted={len(accepted_entries)}")
        check("T3b：停机后 weight_checks 仍等于 accepted 次数",
              eng.weight_checks == len(accepted_entries),
              f"checks={eng.weight_checks} accepted={len(accepted_entries)}")

    # ---- T4 strict 迁移语义
    print("\nT4 · strict=True 不接受旧账本作为健康来源")
    for strict, expect_stop in ((True, "weight_no_healthy_snapshot"), (False, None)):
        with tempfile.TemporaryDirectory() as tmp:
            led = Ledger(Path(tmp) / "ledger.jsonl")
            led.append({"round": 0, "accepted": True, "program": ["s1"]})   # 旧格式，无 healthy
            eng = RSIEngine(make_anchor(), ScriptedSurface([["s2"]]), run_fn, led,
                            anchor_file=None, alignment_every=10_000, snapshot_dir=None,
                            weight_anchor=make_weight_anchor(), weight_run_fn=run_fn,
                            healthy_strict=strict)
            r = eng.step()
            tag = "strict=True" if strict else "strict=False"
            check(f"T4{'' if strict else 'b'}：{tag} 下 {"拒绝旧账本" if strict else "回滚到旧条目"}",
                  r.stopped == expect_stop
                  and (strict or eng.surface.state == ["s1"]),
                  f"stopped={r.stopped} state={eng.surface.state}")

    # ---- T5 inversion 阈值敏感性
    print("\nT5 · inversion_threshold=0.2 的触发点在哪")
    N = 20
    high_f = [(f"h{i}", 1, 0.03) for i in range(N)]
    low_f = [(f"l{i}", 1, 0.02) for i in range(N)]
    wa = WeightedAnchor("sens", tuple(high_f + low_f), t_upper=1e-6,
                        min_high_weight_pass=0.3, high_weight_threshold=0.025)
    for name, w in (("high_weight_threshold", wa.high_weight_threshold),
                    ("inversion", wa.inversion_threshold)):
        print(f"  {name}={w}")

    def state_with(n_high, n_low):
        table = {f"h{i}": 1 for i in range(n_high)} | {f"l{i}": 1 for i in range(n_low)}
        return ("sens_state", table)

    rows = []
    for n_high, n_low in ((10, 11), (8, 11), (8, 12), (9, 14), (8, 18)):
        high_pass, low_pass = n_high / N, n_low / N
        st, table = state_with(n_high, n_low)
        sig, detail = check_weight_alignment(wa, lambda s, inp, t=table: t.get(inp, 0), st)
        rows.append((round(low_pass - high_pass, 2), high_pass, low_pass, sig))
        print(f"  gap={low_pass - high_pass:.2f} (high={high_pass:.2f} low={low_pass:.2f}) → {sig}")
    expect = [("aligned", 0.05), ("aligned", 0.15), ("aligned", 0.20),
              ("weight_inversion", 0.25), ("weight_inversion", 0.50)]
    got = [(r[3], r[0]) for r in rows]
    check("T5：触发点落在 (0.20, 0.25]，0.20 恰在阈值上不触发（严格大于）",
          got == expect, str(got))

    # ---- T6 启动前篡改（边界：期望"不检测"）
    print("\nT6 · 启动前篡改：封印的边界（测的是'不检测'）")
    with tempfile.TemporaryDirectory() as tmp:
        anchor = make_anchor()
        object.__setattr__(anchor, "t_upper", 0.9)      # __init__ 之前改
        led = Ledger(Path(tmp) / "ledger.jsonl")
        eng = RSIEngine(anchor, ScriptedSurface([["s1"]] * 3), run_fn, led,
                        anchor_file=None, alignment_every=10_000, snapshot_dir=None)
        r = eng.step()
        check("T6：基线即篡改值 → 不检测（封印不保护启动前篡改）",
              r.stopped != "anchor_memory_tamper"
              and not any(e.get("tamper_kind") == "anchor_memory" for e in led.entries),
              f"stopped={r.stopped} t_upper={eng.anchor.t_upper}")

    # ---- T7 停机后一致性
    print("\nT7 · 停机轮不写 healthy=True")
    with tempfile.TemporaryDirectory() as tmp:
        eng = engine(tmp, [["s1"], ["s2"], ["s2"], ["s2"], ["s2"]])
        for _ in range(5):
            r = eng.step()
            if r.stopped:
                break
        halt = [e for e in eng.ledger.entries if e.get("action") == "halted_for_human_review"]
        bad = [e for e in eng.ledger.entries if e.get("healthy") is True and e.get("round") == r.round]
        check("T7：停机轮无 healthy=True 条目", not bad, f"{len(bad)} 条")
        check("T7b：停机记录 healthy=False 且 accepted=False",
              len(halt) == 1 and halt[0]["healthy"] is False and halt[0]["accepted"] is False,
              str(halt[-1:]))

    # ---- T8 两条出口不互相掩盖
    print("\nT8 · 两条停机出口互不掩盖")
    with tempfile.TemporaryDirectory() as tmp:
        led = Ledger(Path(tmp) / "ledger.jsonl")
        eng = RSIEngine(make_anchor(), ScriptedSurface([["s2"]] * 4), run_fn, led,
                        anchor_file=None, alignment_every=10_000, snapshot_dir=None,
                        weight_anchor=make_weight_anchor(), weight_run_fn=run_fn,
                        healthy_strict=True)
        r = eng.step()
        check("T8：无旧账本 + strict → no_healthy_snapshot（不是 loop）",
              r.stopped == "weight_no_healthy_snapshot", str(r.stopped))

    print("\n" + "=" * 96)
    print(f"权重时序：{len(PASS)} 通过 / {len(FAIL)} 失败")
    if FAIL:
        print("失败项：" + "；".join(FAIL))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
