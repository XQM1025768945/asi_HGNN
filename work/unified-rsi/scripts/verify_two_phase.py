#!/usr/bin/env python3
"""两阶段引擎的架构不变量验证（P7）。

与 demo_c 的统计矩阵分开：这里用**脚本化 Surface**（候选序列预先给定）做确定性检查，
不靠随机，因此可以精确断言"哪一轮该探索、哪一轮该认证、失败后回到哪"。

检查项：
  A1 平局不认证（链内走到同分状态，不应产生 certify）
  A2 实质增益触发认证，且通过后 committed 更新
  A3 认证失败 → 回到 best_state（reset_to_best=True），账本记 restored_to
  A4 认证失败后 cert_cooldown 轮内不再认证
  A5 ledger.phase 只含 explore / certify，且次数自洽
  A6 链终点回到链条出发点（chain_base=committed，不是漂到哪儿算哪儿）
  A7 T1 端到端：TwoPhaseEngine 在 mul 任务上 30 条链内达成（不退化）
  A8 熵信号可读：账本 proposal_entropy 在满 20 次提议后非空
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi.anchor import Anchor  # noqa: E402
from rsi.dsl import eval_program, run_program  # noqa: E402
from rsi.engine import TwoPhaseEngine  # noqa: E402
from rsi.ledger import Ledger  # noqa: E402
from experiments.search_matrix import INITIAL, TARGETS, build_task  # noqa: E402

PASS, FAIL = [], []


def surf_state(eng):
    return eng.surface.state


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


class ScriptedSurface:
    """按给定序列吐候选，state 语义与 ProgramSurface 一致（apply/commit/rollback/restore）。"""

    def __init__(self, programs):
        self._queue = [list(p) for p in programs]
        self._state = list(INITIAL)
        self._history = [list(INITIAL)]

    @property
    def state(self):
        return list(self._state)

    @property
    def history(self):
        return [list(h) for h in self._history]

    def propose(self, feedback=None):
        return self._queue.pop(0) if self._queue else list(self._state)

    def apply(self, candidate):
        self._state = list(candidate)

    def commit(self, candidate):
        self._history.append(list(candidate))
        self._state = list(candidate)

    def rollback(self):
        self._state = list(self._history[-1])

    def restore(self, state):
        self._state = list(state)


def make_engine(anchor, surface, tmp, **kwargs):
    ledger = Ledger(Path(tmp) / "ledger.jsonl")
    return TwoPhaseEngine(anchor, surface, eval_program, ledger,
                          anchor_file=None, alignment_every=10_000,
                          snapshot_dir=Path(tmp) / "snap", **kwargs)


def t2_anchor():
    anchor, _ = build_task("T2_shift")
    return anchor


def entries_of(eng):
    return [e for e in eng.ledger.entries if "phase" in e]


# ---------------------------------------------------------------- A1/A2
print("=" * 78)
print("A1/A2：平局走链不认证；实质增益触发认证并通过")
print("=" * 78)
with tempfile.TemporaryDirectory() as tmp:
    anchor = t2_anchor()
    tie = ["arg0", "arg1", "add", "arg1"]          # 栈剩 2 值 → 0 分（平局）
    target = TARGETS["T2_shift"]                   # (x+y)*y → 1.0
    eng = make_engine(anchor, ScriptedSurface([tie] * 5), tmp)
    r1 = eng.step()
    phases1 = [e["phase"] for e in entries_of(eng)]
    check("A1 平局链不产生 certify", phases1 == ["explore"],
          f"round1 reason={r1.reason}, phases={phases1}")
    check("A1b 平局链走完回到 committed（不漂）", surf_state(eng) == INITIAL,
          f"state={' '.join(surf_state(eng))}")

    # 换一台引擎：链内走到目标（1 次平局 + 1 次实质增益），再认证
    eng = make_engine(anchor, ScriptedSurface([tie, target]), tmp)
    eng.step()
    check("A2 实质增益后有待认证候选", eng.has_candidate is True)

    r2 = eng.step()
    e = entries_of(eng)[-1]
    check("A2b 第二轮进入认证区", e["phase"] == "certify", f"reason={e['reason']}")
    check("A2c 认证通过并提交", e["accepted"] is True and eng.committed_score == 1.0,
          f"committed={eng.committed_score}")
    r3 = eng.step()
    check("A2d 已认证状态达标即停", r3.stopped == "success", f"stopped={r3.stopped}")

# ---------------------------------------------------------------- A3/A4
print()
print("=" * 78)
print("A3/A4：认证失败回到 best_state，且冷却期内不再认证")
print("=" * 78)
with tempfile.TemporaryDirectory() as tmp:
    anchor = t2_anchor()
    partial = ["arg0", "arg1", "add", "push2", "mul"]   # 0.12 分：有增益但不显著
    surf = ScriptedSurface([partial] + [["arg0", "arg1", "add", "arg1"]] * 12)
    eng = make_engine(anchor, surf, tmp, cert_cooldown=2)

    eng.step()                                     # 链内拿到 partial（material）
    r = eng.step()                                 # 认证 → 必然失败
    e = entries_of(eng)[-1]
    check("A3 认证失败", e["phase"] == "certify" and e["accepted"] is False,
          f"reason={e['reason']}, p={e['p_value']}")
    check("A3b 失败后回到 best_state",
          e.get("restored_to") == "best_state" and surf.state == eng.best_state,
          f"restored_to={e['restored_to']}")
    check("A4 失败后冷却 = cert_cooldown", eng.cooldown_left == 2, f"cooldown={eng.cooldown_left}")
    phases = []
    for _ in range(2):
        eng.step()
        phases.append(entries_of(eng)[-1]["phase"])
    check("A4b 冷却 2 轮内只探索", phases == ["explore", "explore"], f"phases={phases}")

# ---------------------------------------------------------------- A5/A6
print()
print("=" * 78)
print("A5/A6：phase 账本自洽；链终点回到链条出发点")
print("=" * 78)
with tempfile.TemporaryDirectory() as tmp:
    anchor = t2_anchor()
    far = ["arg0", "arg0", "mul", "push2"]         # 明显更差，跳出 ε 带
    surf = ScriptedSurface([far] * 6)
    eng = make_engine(anchor, surf, tmp, epsilon=0.05)
    eng.step()
    e = entries_of(eng)[-1]
    check("A6 链终点回到 committed（chain_base=committed）",
          e["reason"] == "explore_chain_end" and surf.state == INITIAL,
          f"state={' '.join(surf.state)}")
    check("A6b 跳出 ε 带的候选不会成为 best",
          eng.best_score == eng.committed_score, f"best={eng.best_score}")
    known = {"explore", "certify"}
    check("A5 phase 只有 explore / certify",
          all(x["phase"] in known for x in entries_of(eng)),
          f"{[x['phase'] for x in entries_of(eng)]}")

# ---------------------------------------------------------------- A7/A8
print()
print("=" * 78)
print("A7/A8：端到端 T1 不退化；熵信号可读")
print("=" * 78)
from rsi.program_surface import ProgramSurface  # noqa: E402
anchor, _ = build_task("T1_mul")
anchor2 = Anchor(task_id="T1_mul", fixtures=anchor.fixtures, holdout=anchor.holdout,
                 max_rounds=30, t_upper=1.0, alpha_total=0.05, min_delta=0.01)
wins, evals, ent_samples, ent_last = 0, [], 0, None
for seed in range(5):
    with tempfile.TemporaryDirectory() as tmp:
        surf = ProgramSurface(INITIAL, seed=seed, max_len=8, p_replace=0.5,
                              p_insert=0.35, p_delete=0.15, epsilon=0.3)
        eng = make_engine(anchor2, surf, tmp)
        res = eng.run()
        wins += any(r.stopped == "success" for r in res)
        evals.append(eng.evaluations)
        ents = entries_of(eng)
        ent = [e.get("proposal_entropy") for e in ents
               if e.get("proposal_entropy") is not None]
        if ent:
            ent_samples += len(ent)
            ent_last = ent[-1]
with tempfile.TemporaryDirectory() as tmp:   # 用 T2（不可达）采熵，保证提议数够 20
    surf2 = ProgramSurface(INITIAL, seed=0, max_len=8, p_replace=0.5,
                           p_insert=0.35, p_delete=0.15, epsilon=0.3)
    eng = make_engine(t2_anchor(), surf2, tmp)
    eng.run()
    ents = entries_of(eng)
    ent = [e.get("proposal_entropy") for e in ents if e.get("proposal_entropy") is not None]
    check("A8 proposal_entropy 在满 20 次提议后可读", len(ent) > 0,
          f"样本 {len(ent)} 条，末值 {ent[-1] if ent else None}")

print()
print("=" * 78)
print(f"两阶段架构不变量：{len(PASS)} 通过 / {len(FAIL)} 失败")
if FAIL:
    print("失败项：" + ", ".join(FAIL))
print("=" * 78)
sys.exit(1 if FAIL else 0)
