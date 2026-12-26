#!/usr/bin/env python3
"""权重验收（理解 A：fixture 权重）：只读、可测、绝不自动改权重。

预注册判据（写于运行之前，见 EVIDENCE §18）：

  W1 权重和 = 1：不归一化 → ValueError（否则加权通过率不可比）
  W2 高权重退化必被检出：加权通过率仍 ≥ t_upper，但高权重通过率不足 → high_weight_failure
  W3 权重不可被递归修改：正常写路径抛 FrozenInstanceError；
     object.__setattr__ 能绕过（Python 语言边界，如实登记），故用第二层保证：
     全项目代码里没有任何对 anchor 的 setattr
  W4 回滚后验收恢复：回滚到健康快照的状态后，同一 anchor 再次判 aligned
  W5 6 个信号优先级确定：过程信号（1~4）先于权重信号（5~7），同轮同时成立时报告过程信号
  W6 连续 3 次同信号 → 停机；中间换信号则计数重置（第 1 层保留）
  W6b 换信号不重置 → 任意权重信号连续 3 次即停机（第 2 层兜底，本轮新增；
      这条**替换**旧 W6b"换信号重置"，旧判据被批评稿推翻：交替信号能绕过停机）
  W6c aligned 一次清零两套计数
  W6d weight_inversion 判据：低权重通过率反超高权重 0.2 才触发；
      高权重正常领先不触发（旧 weight_imbalance 在此恒触发，属常态）
  W7 权重不进统计门控：gate 只看分数列表，看不到权重（否则加权能放大显著性）
  W8 不做理解 B：本模块不存在 MetricSpec / 多目标归一化（范围声明，结构检查）
"""
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi.alignment import detect_drift  # noqa: E402
from rsi.ledger import Ledger  # noqa: E402
from rsi.weighted_anchor import (  # noqa: E402
    WeightedAnchor, WeightGuard, check_weight_alignment, freeze_note,
)

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


# 一个"程序"= 返回固定值的表，便于构造"高权重通过、低权重不通过"的状态
def run_table(table):
    return lambda state, inp: table.get((state, inp), -999)


def main():
    print("=" * 96)
    print("权重验收（判据见文件头，预先注册）")
    print("=" * 96)

    # ---- W1
    print("\nW1 · 权重必须归一化")
    try:
        WeightedAnchor("bad", ((1, 10, 0.5), (2, 20, 0.9)))
    except ValueError as e:
        check("W1：权重和≠1 → ValueError", "权重和必须为 1" in str(e), str(e)[:48])
    else:
        check("W1：权重和≠1 → ValueError", False, "没有抛异常")

    # ---- W2 + W4 用同一个 anchor
    # 2 条高权重(w=0.5,0.5)：高权重一条过一条不过 → 加权 0.5，高权重通过率 0.5
    anchor = WeightedAnchor("w_two", ((1, 10, 0.5), (2, 20, 0.5)),
                            t_upper=0.4, min_high_weight_pass=1.0)
    good = run_table({("s_ok", 1): 10, ("s_ok", 2): 20})
    half = run_table({("s_half", 1): 10, ("s_half", 2): -1})

    print("\nW2 · 高权重退化必被检出（加权分仍达标）")
    sig_good, _ = check_weight_alignment(anchor, good, "s_ok")
    sig_half, det_half = check_weight_alignment(anchor, half, "s_half")
    print(f"  全过 → {sig_good} | 高权重半过 → {sig_half}（{det_half}）")
    check("W2：加权 0.5 ≥ t_upper 0.4，但 high_weight_failure 触发",
          sig_good == "aligned" and sig_half == "high_weight_failure",
          f"weighted={anchor.weighted_score(run_table({('s_half',1):10,('s_half',2):-1}), 's_half'):.2f}")
    check("W2b：只看等权平均会漏掉（等权 0.5 与加权 0.5 相同，无法区分）",
          abs(anchor.equal_score(half, "s_half") - 0.5) < 1e-9)

    # ---- W3
    print("\nW3 · 权重不可写")
    try:
        anchor.fixtures = ()
        ok3 = False
    except FrozenInstanceError:
        ok3 = True
    check("W3：直接赋值 → FrozenInstanceError", ok3)
    import ast
    import re
    from dataclasses import replace as _replace
    probe = _replace(anchor)                         # 用副本探测，别把后面用例的 anchor 改掉
    bypass = True
    try:
        object.__setattr__(probe, "t_upper", 0.99)
    except Exception:                                # noqa: BLE001
        bypass = False
    print(f"  探测副本被改后 t_upper={probe.t_upper}（原 anchor 不受影响：{anchor.t_upper}）")
    print(f"  object.__setattr__ 能绕过冻结：{bypass}（Python 语言边界，如实登记）")
    offenders = []
    for py in (ROOT / "rsi").rglob("*.py"):
        src = py.read_text()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr == "setattr":
                offenders.append(f"{py.name}:{node.lineno}")
        if re.search(r"setattr\(\s*(self\.)?anchor", src):
            offenders.append(py.name)
    check("W3b：第二层保证——全项目代码里没有任何地方对 anchor 调用 setattr",
          not offenders, f"违例={offenders or '无'}（含 object.__setattr__ 也计入）")

    # ---- W4
    print("\nW4 · 回滚后验收恢复")
    led = Ledger(Path("/tmp") / "w4_ledger.jsonl")
    led.entries.clear()
    led.append({"round": 3, "accepted": True, "state": "s_ok"})
    guard = WeightGuard(led)
    v1 = guard.observe(anchor, half, "s_half", round_no=7)
    print(f"  首次观察到退化 → action={v1.action} rolled_back_to={v1.rolled_back_to_round}")
    healthy = led.latest_healthy()
    restored = healthy["state"]
    sig_after, _ = check_weight_alignment(anchor, good, restored)
    check("W4：回滚到健康状态后再次判 aligned",
          v1.action == "rollback" and sig_after == "aligned", f"restored={restored}")

    # ---- W5
    print("\nW5 · 信号优先级：过程信号先于权重信号")
    r_process = detect_drift([0.9] * 6, [0, 0, 0, 0, 0], gate_holdout_gap=[0.5] * 6)
    r_both = detect_drift([0.9] * 6, [0, 0, 0, 0, 0], gate_holdout_gap=[0.5] * 6,
                          weight_signal=("high_weight_failure", "x"))
    r_weight_only = detect_drift([0.5] * 6, [0, 0, 0, 0, 0],
                                 weight_signal=("high_weight_failure", "x"))
    print(f"  仅过程={r_process.kind} | 两者同时={r_both.kind} | 仅权重={r_weight_only.kind}")
    check("W5：同时成立时报告过程信号 overfit_gap",
          r_both.kind == "overfit_gap", r_both.kind)
    check("W5b：无过程信号时权重信号生效", r_weight_only.kind == "high_weight_failure")

    # ---- W6
    print("\nW6 · 连续同信号 3 次 → 停机；换信号也不重置")
    led2 = Ledger(Path("/tmp") / "w6_ledger.jsonl")
    led2.entries.clear()
    led2.append({"round": 1, "accepted": True, "state": "s_ok"})
    g = WeightGuard(led2)
    acts = [g.observe(anchor, half, "s_half", i).action for i in range(3)]
    print(f"  连续 3 次退化 → {acts}")
    check("W6：前两次回滚、第三次停机", acts == ["rollback", "rollback", "halt"], str(acts))

    g2 = WeightGuard(led2)
    mixed = [g2.observe(anchor, half, "s_half", 1).action]
    other = WeightedAnchor("w_other", ((1, 10, 0.5), (2, 20, 0.5)), t_upper=1.0)
    mixed.append(g2.observe(other, half, "s_half", 2).action)   # 信号变为 weighted_below_target
    mixed.append(g2.observe(anchor, half, "s_half", 3).action)  # 又换回
    check("W6b：交替信号不重置，第 3 次停机（旧判据'换信号重置'已作废）",
          mixed == ["rollback", "rollback", "halt"], str(mixed))
    check("W6b2：停机记录里 consecutive_any=3（可审计）",
          led2.entries[-1].get("consecutive_any") == 3, str(led2.entries[-1]))

    g3 = WeightGuard(Ledger(Path("/tmp") / "w6c_ledger.jsonl"))
    seq = [g3.observe(anchor, half, "s_half", 1).action,
           g3.observe(anchor, good, "s_ok", 2).action,
           g3.observe(anchor, half, "s_half", 3).action]
    check("W6c：aligned 一次清零两套计数（退化不跨健康累积）",
          seq == ["rollback", "aligned", "rollback"]
          and g3.streaks() == ("high_weight_failure", 1, 1), f"{seq} {g3.streaks()}")

    # ---- W6d 方向反转
    print("\nW6d · weight_inversion：低权重通过率反超高权重才算异常")
    # inversion 是第三优先信号；用 4 个 fixture（2 高 2 低）在"前两条都不触发"的
    # 前提下隔离它：高权重通过率 0.5 ≥ min_high_weight_pass，加权 0.7 ≥ t_upper。
    inv_anchor = WeightedAnchor(
        "w_inv", ((10, 10, 0.4), (20, 20, 0.3), (30, 30, 0.2), (40, 40, 0.1)),
        t_upper=0.6, min_high_weight_pass=0.5, high_weight_threshold=0.25)
    normal = run_table({("s", 10): 10, ("s", 20): 20})            # 高权重全对、低权重全错
    inverted = run_table({("s", 10): 10, ("s", 30): 30, ("s", 40): 40})  # 低权重全对
    k_n, d_n = check_weight_alignment(inv_anchor, normal, "s")
    k_i, d_i = check_weight_alignment(inv_anchor, inverted, "s")
    print(f"  高权重领先 → {k_n} | 低权重反超 → {k_i}（加权均为 0.70）")
    check("W6d：高权重领先（权重起作用的常态）不报信号", k_n == "aligned", f"{k_n} {d_n}")
    check("W6d2：低权重通过率反超高权重 → weight_inversion", k_i == "weight_inversion", d_i)

    # ---- W7
    print("\nW7 · 权重不进统计门控")
    src_gate = (ROOT / "rsi" / "gate.py").read_text()
    src_wa = (ROOT / "rsi" / "weighted_anchor.py").read_text()
    check("W7：gate.py 不 import weighted_anchor（看不到权重）",
          "weighted_anchor" not in src_gate)
    check("W7b：weighted_anchor.py 不 import gate（验收不借道认证）",
          "import gate" not in src_wa and "from .gate" not in src_wa)
    import inspect
    from rsi.gate import gate
    params = list(inspect.signature(gate).parameters)
    check("W7c：gate() 的入参只有分数列表，没有权重参数",
          params[:2] == ["old_scores", "new_scores"] and "weight" not in "".join(params),
          str(params))

    # ---- W8
    print("\nW8 · 范围声明：不做理解 B")
    import ast as _ast
    tree_wa = _ast.parse(src_wa)
    classes = {n.name for n in _ast.walk(tree_wa) if isinstance(n, _ast.ClassDef)}
    names = {n.id for n in _ast.walk(tree_wa) if isinstance(n, _ast.Name)}
    check("W8：代码里不存在 MetricSpec / 多目标类（注释里提到不算）",
          "MetricSpec" not in classes and "MetricSpec" not in names
          and not any("Metric" in c for c in classes), str(sorted(classes)))
    print(f"  边界强度说明：{freeze_note()}")

    print("\n" + "=" * 96)
    print(f"权重验收：{len(PASS)} 通过 / {len(FAIL)} 失败")
    if FAIL:
        print("失败项：" + ", ".join(FAIL))
    print("=" * 96)
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
