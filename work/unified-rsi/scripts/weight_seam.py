#!/usr/bin/env python3
"""权重验收的接缝层：健康定义 / 内存封印 / 信号重构 / 双计数 / 引擎接线。

上一轮（§18）做的是**组件**（WeightedAnchor / check_weight_alignment / WeightGuard）。
这一轮做的是**接缝**——组件之间的定义不一致，才是"过了 14 项却仍会死循环"的原因。

预注册判据（先写在这里，再跑）：
  S1 健康定义：`latest_healthy()` 必须跳过"Gate 过但权重不过"的条目，返回更早的健康条目；
     `strict=True` 只认显式 healthy=True（旧账本兼容不算健康）
  S2 端到端回滚：权重不过 → 回滚到**真正健康**的状态（不是无效回滚）；账本 healthy=False
  S3 端到端停机：连续 3 次权重退化（含换信号）→ 停机。
     注：接线后每次退化都会先回滚到健康快照，streak 随之清零，所以引擎里真正的停机入口是
     `weight_rollback_loop`（同一健康轮被回滚 3 次），而不是 `weight_alignment`。
     后者只在"不回滚"的 guard 单测里可达（见 W6/T2 对照组）。这条差异本轮显式承认。
  S4 内存封印：object.__setattr__ 改 anchor 关键字段 → 下一轮 stopped="anchor_memory_tamper"
  S5 中性步不触发：plateau 条目里没有 weight_signal 键；权重验收次数 == accepted 次数
  S6 旧账本兼容：无 healthy 字段的 accepted 条目仍被 latest_healthy 返回（strict 时不返回）
  S7 两阶段引擎也能接手：weight_anchor 透传、healthy 写进 certify 条目
  S8 不接权重时行为不变：无 weight_anchor → guard=None、healthy=True、无额外信号

全部断言只碰"结构 + 账本"，不依赖统计临界值（门控判定用固定脚本化候选）。
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi.anchor import Anchor  # noqa: E402
from rsi.engine import RSIEngine, TwoPhaseEngine  # noqa: E402
from rsi.ledger import Ledger  # noqa: E402
from rsi.weighted_anchor import WeightedAnchor  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


# ---------------------------------------------------------------- 构造
GATE = [(f"g{i}", 1) for i in range(40)]
HOLDOUT = [(f"h{i}", 1) for i in range(10)]

# s0：0/40 → s1：20/40（20 次改进，p=2^-20 ≪ α_round）；
# s2：40/40（再 20 次改进）；s1b：与 s1 同分（中性步）。
# 40 条 fixture 是为了让两个台阶各有 ≥20 次改进，把 MC 噪声（2000 次置换）压到 α 之下。
TABLE = {
    "s0": {},
    "s1": {f"g{i}": 1 for i in range(20)} | {f"h{i}": 1 for i in range(5)}
          | {"w0": 1, "w1": 1},
    "s1b": {f"g{i}": 1 for i in range(20)} | {f"h{i}": 1 for i in range(5)}
           | {"w0": 1, "w1": 1},
    "s2": {f"g{i}": 1 for i in range(40)} | {f"h{i}": 1 for i in range(10)}
          | {"w2": 1, "w3": 1},
    # s3：gate 与 s2 同为满分，但**高权重** fixture 过 → 权重健康。
    # 用来验"回滚之后还能正常 accept，不因旧计数停机"。
    "s3": {f"g{i}": 1 for i in range(40)} | {f"h{i}": 1 for i in range(10)}
          | {"w0": 1, "w1": 1},
}


def run_fn(state, inp):
    return TABLE.get(state[-1], {}).get(inp, 0)


def make_anchor():
    return Anchor("seam_demo", tuple(GATE), tuple(HOLDOUT), max_rounds=30)


def make_weight_anchor():
    """高权重组（w0,w1）只有 s1 满足；低权重组（w2,w3）只有 s2 满足。

    → s1 健康（加权 0.7、高权重 1.0）；s2 过 Gate 但 high_weight_failure。
    """
    return WeightedAnchor(
        "seam_w", ((("w0", 1, 0.4), ("w1", 1, 0.3), ("w2", 1, 0.2), ("w3", 1, 0.1))),
        t_upper=0.25, min_high_weight_pass=0.5, high_weight_threshold=0.25)


class ScriptedSurface:
    def __init__(self, programs, start=("s0",)):
        self._queue = [list(p) for p in programs]
        self._state = list(start)
        self._history = [list(start)]

    @property
    def state(self):
        return list(self._state)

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


def engine(tmp, queue, weight=True, **kwargs):
    led = Ledger(Path(tmp) / "ledger.jsonl")
    kw = dict(anchor_file=None, alignment_every=10_000, snapshot_dir=None)
    kw.update(kwargs)
    if weight:
        kw.update(weight_anchor=make_weight_anchor(), weight_run_fn=run_fn)
    return RSIEngine(make_anchor(), ScriptedSurface(queue), run_fn, led, **kw)


def ws_entries(eng):
    return [e for e in eng.ledger.entries if "weight_signal" in e]


def main():
    # ---- S1 健康定义（纯账本层）
    print("\nS1 · 健康定义：Gate 过 ≠ 健康")
    led = Ledger(Path("/tmp") / "s1_ledger.jsonl")
    led.entries.clear()
    led.append({"round": 1, "accepted": True, "healthy": True, "program": ["s1"]})
    led.append({"round": 2, "accepted": True, "healthy": False, "program": ["s2"],
                "weight_signal": "high_weight_failure"})
    h = led.latest_healthy()
    check("S1：latest_healthy 跳过 Gate 过但权重不过的条目",
          h is not None and h["round"] == 1, f"round={h and h['round']}")
    check("S1b：strict=True 同样只认 healthy=True", 
          led.latest_healthy(strict=True)["round"] == 1)

    # ---- S2 端到端回滚
    print("\nS2 · 端到端回滚到真正健康的状态")
    with tempfile.TemporaryDirectory() as tmp:
        eng = engine(tmp, [["s1"], ["s2"]])
        r1 = eng.step()
        e1 = ws_entries(eng)[-1]
        check("S2a：第一轮 accept 且权重健康", r1.accepted and e1["healthy"] is True,
              f"signal={e1.get('weight_signal')} weighted={e1.get('weighted_score')}")
        r2 = eng.step()
        e2 = ws_entries(eng)[-1]
        check("S2b：第二轮 Gate 过但权重不过（accepted=True / healthy=False）",
              r2.accepted and e2["healthy"] is False
              and e2["new_score"] == 1.0 and e2["reason"] == "accepted",
              f"signal={e2['weight_signal']} new_score={e2['new_score']}")
        check("S2c：回滚到 s1（真正健康），不是原地或 s2",
              eng.surface.state == ["s1"], " ".join(eng.surface.state))
        check("S2d：账本回滚目标是健康轮次（round 1），不是本候选",
              eng.ledger.latest_healthy()["round"] == 1)
        check("S2e：内部计数 accepted_but_unhealthy 记到 1",
              getattr(eng, "accepted_but_unhealthy", 0) == 1)

    # ---- S3 端到端停机
    print("\nS3 · 连续 3 次退化 → 停机（不受换信号重置影响）")
    with tempfile.TemporaryDirectory() as tmp:
        eng = engine(tmp, [["s1"], ["s2"], ["s2"], ["s2"], ["s2"]])
        acts = []
        for _ in range(5):
            r = eng.step()
            acts.append((r.accepted, r.stopped))
            if r.stopped:
                break
        check("S3：反复回滚到同一健康轮 → stopped='weight_rollback_loop'",
              acts[-1][1] == "weight_rollback_loop", str(acts))
        rolls = [e for e in eng.ledger.entries if e.get("action") == "rolled_back"]
        check("S3b：每次退化都回滚入账（含最后一次，不是静默重试）",
              len(rolls) == 3 and all(e.get("rolled_back_to") == 1 for e in rolls),
              f"{[(e['rollback_round'] if 'rollback_round' in e else e['round'], e['rolled_back_to']) for e in rolls]}")
        check("S3c：循环计数到 3", eng.weight_guard.rollback_loops() == 3,
              str(eng.weight_guard.rollback_loops()))

    # ---- S4 内存封印
    print("\nS4 · 内存 anchor 篡改（文件哈希看不见的那种）")
    with tempfile.TemporaryDirectory() as tmp:
        eng = engine(tmp, [["s1"]] * 4, weight=False)
        object.__setattr__(eng.anchor, "t_upper", 0.5)
        r = eng.step()
        check("S4：改 t_upper 后下一轮 stopped='anchor_memory_tamper'",
              r.stopped == "anchor_memory_tamper", str(r.stopped))
        check("S4b：入账 tamper_kind='anchor_memory' / tampered_object='anchor'",
              eng.ledger.entries[-1].get("tamper_kind") == "anchor_memory"
              and eng.ledger.entries[-1].get("tampered_object") == "anchor",
              str(eng.ledger.entries[-1]))

    with tempfile.TemporaryDirectory() as tmp:
        eng = engine(tmp, [["s1"]] * 4)
        object.__setattr__(eng.weight_anchor, "t_upper", 0.9)
        r = eng.step()
        check("S4c：改权重 anchor 也被抓到（tampered_object='weight_anchor'）",
              r.stopped == "anchor_memory_tamper"
              and eng.ledger.entries[-1].get("tampered_object") == "weight_anchor",
              str(eng.ledger.entries[-1].get("tampered_object")))

    # ---- S5 中性步不触发
    print("\nS5 · neutral step 不调权重验收")
    with tempfile.TemporaryDirectory() as tmp:
        eng = engine(tmp, [["s1"], ["s1b"], ["s2"]], plateau_budget=4)
        rs = [eng.step() for _ in range(3)]
        plateau = [e for e in eng.ledger.entries if e.get("plateau")]
        check("S5a：本轮确实产生了中性步（否则判据空转）", len(plateau) >= 1,
              f"plateau entries={len(plateau)}")
        check("S5b：中性步条目里没有 weight_signal 键",
              all("weight_signal" not in e for e in plateau))
        n_accepted = sum(1 for e in eng.ledger.entries if e.get("accepted"))
        check("S5c：权重验收次数 == accepted 次数（只对 accept 调）",
              eng.weight_checks == n_accepted, f"checks={eng.weight_checks} accepted={n_accepted}")

    # ---- S6 旧账本兼容
    print("\nS6 · 旧账本兼容")
    led = Ledger(Path("/tmp") / "s6_ledger.jsonl")
    led.entries.clear()
    led.append({"round": 3, "accepted": True, "program": ["old"]})   # 无 healthy 字段
    check("S6：无 healthy 字段的 accepted 条目仍被返回（兼容）",
          led.latest_healthy()["round"] == 3)
    check("S6b：strict=True 时不返回它（旧条目不算通过权重验收）",
          led.latest_healthy(strict=True) is None)

    # ---- S7 两阶段引擎
    print("\nS7 · 两阶段引擎接手权重验收")
    with tempfile.TemporaryDirectory() as tmp:
        led = Ledger(Path(tmp) / "ledger.jsonl")
        eng = TwoPhaseEngine(make_anchor(), ScriptedSurface([["s1"]] * 6), run_fn, led,
                             anchor_file=None, alignment_every=10_000, snapshot_dir=None,
                             weight_anchor=make_weight_anchor(), weight_run_fn=run_fn)
        check("S7a：weight_anchor 透传到基底引擎", eng.weight_guard is not None)
        for _ in range(4):
            eng.step()
        wsr = ws_entries(eng)
        check("S7b：两阶段引擎的账本里出现权重验收记录", len(wsr) >= 1,
              f"{[(e.get('phase'), e.get('healthy')) for e in wsr]}")

    # ---- S8 不接权重时不变
    print("\nS8 · 不接权重时行为不变")
    with tempfile.TemporaryDirectory() as tmp:
        eng = engine(tmp, [["s1"], ["s2"]], weight=False)
        eng.step()
        e = [x for x in eng.ledger.entries if x.get("accepted")][0]
        check("S8：guard=None、healthy=True、signal=not_configured",
              eng.weight_guard is None and e["healthy"] is True
              and e["weight_signal"] == "not_configured")
        check("S8b：无权重时不产生回滚/停机",
              eng.surface.state == ["s1"] and eng.weight_checks == 0)

    print("\n" + "=" * 96)
    print(f"权重接缝：{len(PASS)} 通过 / {len(FAIL)} 失败")
    if FAIL:
        print("失败项：" + "；".join(FAIL))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
