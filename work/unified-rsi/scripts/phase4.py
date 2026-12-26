#!/usr/bin/env python3
"""半 Phase 4：系统在人给的类型边界内自己挑算子，每个算子都要过 Gate ∧ 权重验收。

**先写判据，再跑。** 预注册的预测（跑之前写死，跑完对表，不许事后改）：

    | 任务 | append·D=1 | append·D=2 | append+replace·D=1 | append+replace·D=2 |
    |------|-----------|-----------|--------------------|--------------------|
    | T1   | ✗ 不可达（需替换） | ✗ | ✓（replace 解锁） | ✓ |
    | T2   | ✓ | ✓ | ✓ | ✓ |
    | T3   | ✗ 需 2 步视野 | ✓ | ✗ | ✓ |

判据：
  P4-1 只给 append 时，T1 不可达，且 stop="no_op_passes"（边界事实：替换型改动不在允许类型里）
  P4-2 append·D=1：T2 ✓ / T3 ✗（T3 的单个有用算子没有即时增益）
  P4-3 append·D=2：T2 ✓ / T3 ✓（视野是变量，不是随手调）
  P4-4 append+replace·D=1：T1 ✓（只扩一条类型边界就解锁 T1）
  P4-5 合取判据会咬：同一算子在 Gate 过、权重不过时必须被拒；关掉权重验收（负对照）则被接受
  P4-6 不偷看答案：`rsi/phase4.py` 里没有任务名 / TARGETS 引用（AST 字面量扫描）
  P4-7 边界外的算子不会被系统自己加：`allows()` 对 arg2 / sub / 未声明的 kind 返回 False
  P4-8 一次只加一个算子：accepted 尝试数 == 算子数 - 1（M₀ 除外），且每次尝试都入账
  P4-9 覆盖只看 gate fixtures：把 holdout 清空后结果逐字段不变（holdout 不参与验收）
"""
import ast
import copy
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi.anchor import Anchor  # noqa: E402
from rsi.dsl import eval_program  # noqa: E402
from rsi.ledger import Ledger  # noqa: E402
from rsi.phase4 import OpBoundary, Op, run_phase4  # noqa: E402
from rsi.weighted_anchor import WeightedAnchor  # noqa: E402
from experiments.search_matrix import build_task  # noqa: E402

PASS, FAIL = [], []
PREDICT = {
    ("T1_mul", "append", 1): False, ("T1_mul", "append", 2): False,
    ("T1_mul", "append+replace", 1): True, ("T1_mul", "append+replace", 2): True,
    ("T2_shift", "append", 1): True, ("T2_shift", "append", 2): True,
    ("T2_shift", "append+replace", 1): True, ("T2_shift", "append+replace", 2): True,
    ("T3_deep", "append", 1): False, ("T3_deep", "append", 2): True,
    ("T3_deep", "append+replace", 1): False, ("T3_deep", "append+replace", 2): True,
}


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def boundaries():
    return {"append": OpBoundary(("append",)),
            "append+replace": OpBoundary(("append", "replace"))}


def main():
    results = {}
    print("=" * 100)
    print("P4-1..P4-4：边界 × 视野 的 2×2 矩阵（预测写在脚本头，跑完对表）")
    print("=" * 100)
    for name in ("T1_mul", "T2_shift", "T3_deep"):
        anchor, _ = build_task(name)
        for bname, bd in boundaries().items():
            for depth in (1, 2):
                r = run_phase4(anchor, boundary=bd, lookahead=depth)
                results[(name, bname, depth)] = (r, anchor)
                print(f"  {name:9s} {bname:14s} D={depth} converged={str(r.converged):5s} "
                      f"score={r.final_score:.2f} ops={r.ops} evals={r.fixture_evals} "
                      f"stop={r.stopped}")

    print()
    for key, pred in PREDICT.items():
        r, _ = results[key]
        check(f"{key[0]} / {key[1]} / D={key[2]}：预测 {'收敛' if pred else '不收敛'}",
              r.converged is pred,
              f"实际 {'收敛' if r.converged else '不收敛'}"
              f"（stop={r.stopped}, score={r.final_score:.2f}）")

    t1a, _ = results[("T1_mul", "append", 1)]
    check("P4-1：只给 append 时 T1 stop='no_op_passes'（不是预算耗尽、不是崩溃）",
          t1a.stopped == "no_op_passes", str(t1a.stopped))

    # ---- P4-5 合取判据会咬
    print("\nP4-5 · 合取判据：Gate 过 + 权重不过 → 拒绝；去掉权重（负对照）→ 接受")
    GATE_F = [(f"a{i}", 1) for i in range(25)]
    HOLD = [(f"h{i}", 1) for i in range(10)]
    TABLE = {
        "s0": {},
        "good": {**{f"a{i}": 1 for i in range(25)}, "w2": 1, "w3": 1},   # gate 满分，但只有低权重过
        "bad": {**{f"a{i}": 1 for i in range(15)}},                     # gate 不满
    }
    # 起点必须是栈合法程序（phase4 只接受 legal 的状态）
    # M₀ 自己可达的状态（base+arg0,add）必须**不是**好解，否则一进门就收敛，判据空转
    NAMEMAP = {("arg0", "arg1", "add"): "s0",
               ("arg0", "arg1", "add", "arg1", "add"): "good",
               ("arg0", "arg1", "add", "arg0", "mul"): "bad"}

    def run_fn(state, inp):
        name = NAMEMAP.get(tuple(state))
        return TABLE.get(name, {}).get(inp, 0)

    anchor = Anchor("p4_weight", tuple(GATE_F), tuple(HOLD), max_rounds=30)
    wa = WeightedAnchor("p4_w", ((("w0", 1, 0.4), ("w1", 1, 0.3), ("w2", 1, 0.2), ("w3", 1, 0.1))),
                        t_upper=0.25, min_high_weight_pass=0.5, high_weight_threshold=0.25)
    base = ["arg0", "arg1", "add"]
    with_weight = run_phase4(anchor, run_fn=run_fn, base=base,
                             boundary=OpBoundary(("append",)), lookahead=1,
                             weight_anchor=wa, weight_run_fn=run_fn)
    no_weight = run_phase4(anchor, run_fn=run_fn, base=base,
                           boundary=OpBoundary(("append",)), lookahead=1)
    print(f"  带权重：converged={with_weight.converged} ops={with_weight.ops} "
          f"reason={[t.reason for t in with_weight.trace]}")
    print(f"  无权重：converged={no_weight.converged} ops={no_weight.ops}")
    check("P4-5a：Gate 过但权重不过 → 算子被拒（stop=no_op_passes）",
          with_weight.converged is False and with_weight.stopped == "no_op_passes"
          and any(t.reason.startswith("gate_ok_but_") for t in with_weight.trace),
          str([t.reason for t in with_weight.trace]))
    newly = [o for o in no_weight.ops if o != "append(arg0,add)"]
    check("P4-5b：负对照接受了被权重否决的算子（append(arg0,mul)）→ 合取真的咬住了",
          bool(newly) and no_weight.final_score > with_weight.final_score,
          f"new_ops={newly} score {with_weight.final_score:.2f} → {no_weight.final_score:.2f}")

    # ---- P4-6 不偷看答案
    print("\nP4-6 · 不偷看答案：模块里没有任务名 / TARGETS")
    src = (ROOT / "rsi" / "phase4.py").read_text()
    tree = ast.parse(src)
    lits = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    bad = [s for s in lits if s in ("T1_mul", "T2_shift", "T3_deep", "TARGETS")
           or s.startswith("T1") or "TARGET" in s]
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    check("P4-6：无任务名字面量、无 TARGETS 引用",
          not bad and "TARGETS" not in names, str(bad))

    # ---- P4-7 边界不会被系统自己扩大
    print("\nP4-7 · 边界外算子一律拒绝（系统不会自己加）")
    bd = OpBoundary(("append",))
    cases = {
        "arg2（边界外操作数）": Op("append", "arg2", "add"),
        "sub（边界外算子）": Op("append", "arg0", "sub"),
        "replace（未声明 kind）": Op("replace", "-", "add"),
    }
    for tag, op in cases.items():
        check(f"P4-7：allows({tag}) == False", bd.allows(op) is False)
    check("P4-7c：边界内算子仍被允许（不是全拒绝）",
          bd.allows(Op("append", "arg1", "mul")) is True)

    # ---- P4-8 一次只加一个 + 入账
    print("\nP4-8 · 一次只加一个算子，且每次尝试入账")
    with tempfile.TemporaryDirectory() as tmp:
        led = Ledger(Path(tmp) / "p4.jsonl")
        anchor, _ = build_task("T3_deep")
        r = run_phase4(anchor, boundary=OpBoundary(("append", "replace")), lookahead=2,
                       ledger=led)
        entries = [e for e in led.entries if e.get("event") == "phase4_op_attempt"]
        n_acc = sum(1 for t in r.trace if t.accepted)
        check("P4-8a：accepted 尝试数 == 算子数 − 1（M₀ 除外，一次加一个）",
              n_acc == len(r.ops) - 1, f"accepted={n_acc} ops={len(r.ops)}")
        check("P4-8b：入账条目数 == 尝试数", len(entries) == len(r.trace),
              f"entries={len(entries)} trace={len(r.trace)}")

    # ---- P4-9 覆盖只看 gate fixtures
    print("\nP4-9 · holdout 不参与验收（清空后结果不变）")
    anchor, _ = build_task("T3_deep")
    a2 = replace(anchor, holdout=())
    r1 = run_phase4(anchor, boundary=OpBoundary(("append",)), lookahead=2)
    r2 = run_phase4(a2, boundary=OpBoundary(("append",)), lookahead=2)
    check("P4-9：清空 holdout 后 converged / ops / evals 全部不变",
          (r1.converged, r1.ops, r1.fixture_evals) == (r2.converged, r2.ops, r2.fixture_evals),
          f"{r1.converged}/{r1.ops}/{r1.fixture_evals}")

    print("\n" + "=" * 100)
    print("收敛后的 holdout（只报告，不参与判据）")
    for key, (r, anchor) in results.items():
        if r.converged:
            hs = anchor.holdout_score(eval_program, r.final_state)
            print(f"  {key} → holdout={hs:.2f} state={' '.join(r.final_state)}")
    print("=" * 100)
    print(f"半 Phase 4：{len(PASS)} 通过 / {len(FAIL)} 失败")
    if FAIL:
        print("失败项：" + "；".join(FAIL))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
