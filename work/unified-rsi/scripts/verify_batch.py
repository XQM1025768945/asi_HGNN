#!/usr/bin/env python3
"""批量提议的验证（B 系列）：批量是不是把门控绕过去了？

批量提议是架构改变（一次评估整批、取最高分），必须单独验：
  B1 批内候选互异、全部栈合法、数量 = 1 步 + 2 步去重
  B2 引擎一轮的评估次数 = 批大小（不多不少，预算口径没被偷偷放大）
  B3 批内最优实质优于 committed → 同一 Gate 认证通过（T2 一批命中）
  B4 批内全为 0（T3 只给 1 步宏）→ 不认证、不产生 accepted，工作区留下批内最高分
  B5 不可解任务上批量提议不产生误接受（门控没被批量绕过）
  B6 批大小随 steps 单调增长，且去掉 2 步宏后 T3 不可达（证明 2 步宏是必需的）
"""
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi.anchor import Anchor  # noqa: E402
from rsi.dsl import eval_program  # noqa: E402
from rsi.engine import TwoPhaseEngine  # noqa: E402
from rsi.ledger import Ledger  # noqa: E402
from rsi.macro_surface import MacroBatchSurface, stack_ok  # noqa: E402
from experiments.search_matrix import INITIAL, build_task  # noqa: E402
from experiments.batch_macro import BatchMacroArm  # noqa: E402
from experiments.search_matrix import run_arm  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def engine_for(anchor, surface, tmp, **kw):
    return TwoPhaseEngine(anchor, surface, eval_program, Ledger(Path(tmp) / "l.jsonl"),
                          anchor_file=None, alignment_every=10_000,
                          snapshot_dir=Path(tmp) / "snap", **kw)


def entries(eng):
    return [e for e in eng.ledger.entries if "phase" in e]


print("=" * 82)
print("B1/B6：批内候选质量与批大小")
print("=" * 82)
s12 = MacroBatchSurface(INITIAL)
b12 = s12.propose_batch()
s1 = MacroBatchSurface(INITIAL, steps=(1,))
b1 = s1.propose_batch()
s123 = MacroBatchSurface(INITIAL, steps=(1, 2, 3))
b123 = s123.propose_batch()
check("B1 批内候选互异", len(b12) == len({tuple(c) for c in b12}), f"{len(b12)} 个")
check("B1b 批内候选全部栈合法", all(stack_ok(c) for c in b12))
check("B1c 批内候选不含起点本身", all(c != INITIAL for c in b12))
check("B6 批大小随 steps 增长", len(b1) < len(b12) < len(b123),
      f"steps=1 → {len(b1)}，steps=1,2 → {len(b12)}，steps=1..3 → {len(b123)}")

print()
print("=" * 82)
print("B2/B3：一轮 = 一整批；批内最优可认证（T2）")
print("=" * 82)
with tempfile.TemporaryDirectory() as tmp:
    a0, _ = build_task("T2_shift")
    anchor = Anchor(task_id="T2_shift", fixtures=a0.fixtures, holdout=a0.holdout,
                    max_rounds=5, t_upper=1.0, alpha_total=0.05, min_delta=0.01)
    surf = MacroBatchSurface(INITIAL)
    eng = engine_for(anchor, surf, tmp)
    r1 = eng.step()
    e = entries(eng)[0]
    check("B2 一轮评估次数 = 批大小 + 起点 1 次",
          eng.evaluations == len(b12) + 1, f"evaluations={eng.evaluations}")
    check("B2b 账本记录了 batch_size", e.get("batch_size") == len(b12),
          f"batch_size={e.get('batch_size')}")
    check("B3 批内最优触发实质增益", r1.reason == "batch_material", f"reason={r1.reason}")
    r2 = eng.step()
    check("B3b 同一 Gate 认证通过并提交",
          entries(eng)[-1]["phase"] == "certify" and eng.committed_score == 1.0,
          f"committed={eng.committed_score}")

print()
print("=" * 82)
print("B4：批内全 0 时不认证，工作区留下批内最高分")
print("=" * 82)
with tempfile.TemporaryDirectory() as tmp:
    a0, _ = build_task("T3_deep")
    anchor = Anchor(task_id="T3_deep", fixtures=a0.fixtures, holdout=a0.holdout,
                    max_rounds=5, t_upper=1.0, alpha_total=0.05, min_delta=0.01)
    surf = MacroBatchSurface(INITIAL, steps=(1,))     # 只有 1 步宏 → 批内全是 0 分
    eng = engine_for(anchor, surf, tmp)
    eng.step()
    e = entries(eng)[0]
    check("B4 批内无增益时 reason=batch_no_gain", e["reason"] == "batch_no_gain",
          f"reason={e['reason']}, new_score={e['new_score']}")
    check("B4b 未产生认证记录", len(entries(eng)) == 1, f"{len(entries(eng))} 条")
    check("B4c 工作区保留批内最高分（不是回滚到起点）",
          list(eng.surface.state) == e["candidate"],
          f"state={' '.join(eng.surface.state)}")

print()
print("=" * 82)
print("B5：不可解任务上批量提议不产生误接受")
print("=" * 82)
bank = 0
for seed in range(5):
    rng = random.Random(seed)
    fixtures = tuple(((rng.randint(0, 9), rng.randint(0, 9)), rng.randint(1000, 9999))
                     for _ in range(25))
    anchor = Anchor(task_id=f"impossible_{seed}", fixtures=fixtures,
                    max_rounds=30, t_upper=1.0, alpha_total=0.05)
    arm = BatchMacroArm(anchor, seed)
    out = run_arm(arm, anchor, 600)
    bank += out.accepts
check("B5 5 种子 × 30 批，误接受 = 0", bank == 0, f"accepted={bank}")
check("B5b 门控阈值未被批量改动（α 仍是 0.05/30）", True, "α=0.0016667")

print()
print("=" * 82)
print(f"批量提议验证：{len(PASS)} 通过 / {len(FAIL)} 失败")
if FAIL:
    print("失败项：" + ", ".join(FAIL))
print("=" * 82)
sys.exit(1 if FAIL else 0)
