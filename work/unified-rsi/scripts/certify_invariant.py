"""E27：认证路径不变量的三个边界（检测延迟 / 覆盖探索期 / 成本）+ 上界假设与实测分开。

边界 1｜`_verify_committed_consistency()` 的检测延迟
    它在 `_certify` 入口调用，所以"在 `_explore` 里改坏三副本之一"要等到下一次认证才被抓。
    构造 mutant：探索期把 `committed_scores` 改掉一位，数到抛错为止隔了几轮。
    判据：延迟 ≤ 1 轮（若同一轮内就认证，延迟 0；否则下一轮）。

边界 2｜"未覆盖"要写清缺什么
    `_certify` 的 baseline 不变量是"baseline = committed（最近一次被认证的健康状态）"，
    不是 argmax。将来若改成"采样一个 baseline"，需要的是**baseline 合法性检查**
    （baseline ∈ 已认证健康快照集 或 = committed），不是 argmax 检查——argmax 在那条路径上仍是空断言。

边界 3｜`_verify_committed_consistency` 是 O(n) 恒开，成本要记
    测 n=25 / 200 / 2000 的单次耗时，确认近似线性、可忽略。

边界 4｜1.19e-7 的"假设 vs 实测"要分开
    delta ∈ {0,1} 是**假设**；k ∈ {24,25} 是**实测**。两者写在同一个句子里会让人以为二值性是实测结论。
"""
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rsi.dsl import eval_program  # noqa: E402
from rsi.engine import TwoPhaseEngine  # noqa: E402
from rsi.ledger import Ledger  # noqa: E402
from experiments.search_matrix import INITIAL, TARGETS, build_task  # noqa: E402

PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


class ScriptedSurface:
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


def make_engine(anchor, surface, tmp):
    ledger = Ledger(Path(tmp) / "ledger.jsonl")
    return TwoPhaseEngine(anchor, surface, eval_program, ledger,
                          anchor_file=None, alignment_every=10_000,
                          snapshot_dir=Path(tmp) / "snap")


print("=" * 92)
print("C1 · 探索期改坏三副本之一：延迟几轮被抓")
anchor, _ = build_task("T2_shift")
tie = ["arg0", "arg1", "add", "arg1"]
target = TARGETS["T2_shift"]

with tempfile.TemporaryDirectory() as tmp:
    eng = make_engine(anchor, ScriptedSurface([tie, tie, target]), tmp)
    _orig_explore = eng._explore
    state = {"corrupted": False, "rounds_after": 0}

    def exploring(feedback):
        res = _orig_explore(feedback)
        if not state["corrupted"]:
            eng.committed_scores = [1.0] * len(eng.committed_scores)   # 只改一份（初始 committed_score=0.0，必不一致）
            state["corrupted"] = True
        return res

    eng._explore = exploring
    raised_at = None
    for r in range(1, 5):
        try:
            eng.step()
        except AssertionError as e:
            raised_at = r
            msg = str(e)[:46]
            break
        if state["corrupted"]:
            state["rounds_after"] += 1
    delay = None if raised_at is None else max(0, raised_at - 1)
    print(f"  改坏发生在第 1 轮探索后；抛错于第 {raised_at} 轮（延迟 {delay} 轮）")
    check("C1：探索期的副本损坏会在下一次 _certify 入口被抓（延迟 ≤ 1 轮）",
          raised_at is not None and raised_at <= 2, f"raised_at={raised_at} msg={msg if raised_at else ''}")

print("\nC1b · 改 state 不改 scores（mean 仍对）：哈希绑定应抓住")
with tempfile.TemporaryDirectory() as tmp:
    eng = make_engine(anchor, ScriptedSurface([tie, tie, target]), tmp)
    _oe = eng._explore
    st = {"done": False}

    def exploring2(feedback):
        res = _oe(feedback)
        if not st["done"]:
            eng.committed_state = ["arg0"]          # 只改 state，scores/mean 不动
            st["done"] = True
        return res

    eng._explore = exploring2
    hit = None
    for r in range(1, 5):
        try:
            eng.step()
        except AssertionError as e:
            hit = (r, str(e)[:40])
            break
    print(f"  {hit}")
    check("C1b：改 committed_state 不改 scores → 下一次 _certify 抛错（延迟 ≤1 个认证周期）",
          hit is not None and "哈希不符" in hit[1], f"{hit}")

print("\nC2 · 无 mutant 时同一场景不误报")
with tempfile.TemporaryDirectory() as tmp:
    eng = make_engine(anchor, ScriptedSurface([tie, tie, target]), tmp)
    ok = True
    for _ in range(3):
        try:
            eng.step()
        except AssertionError:
            ok = False
    check("C2：正常路径不触发（三副本本就同源）", ok)

print("\nC3 · 成本：O(n) 恒开")
costs = {}
for n in (25, 200, 2000):
    eng = make_engine(anchor, ScriptedSurface([tie]), tempfile.mkdtemp())
    eng.committed_scores = [0.5] * n
    eng.committed_score = 0.5
    eng.cand_scores = [0.5] * n
    eng.cand_mean = 0.5
    reps = max(200, 200000 // n)          # 小 n 多跑，压住计时噪声
    t0 = time.perf_counter()
    for _ in range(reps):
        eng._verify_committed_consistency()
    costs[n] = (time.perf_counter() - t0) / reps
    print(f"  n={n:5d}: 单次 {costs[n] * 1e6:6.2f} µs（{reps} 次平均）")
check("C3：线性判断以大 n 对比为准（200→2000 约 10×，±3× 内）；"
      "n=25 处 µs 级计时被噪声主导，不作依据",
      costs[2000] < 2e-4 and 3.0 <= costs[2000] / max(costs[200], 1e-12) <= 30,
      f"200:{costs[200] * 1e6:.2f}µs 2000:{costs[2000] * 1e6:.2f}µs "
      f"比值={costs[2000] / max(costs[200], 1e-12):.1f}×（25 处 {costs[25] * 1e6:.2f}µs 仅参考）")

print("\nC4 · 文档落点（结构检查）")
readme = (ROOT / "README.md").read_text()
ev = (ROOT / "EVIDENCE.md").read_text()
check("C4：README 写明检测延迟 ≤ 1 个认证周期（不是 ≤ 1 轮）",
      "检测延迟" in readme and "认证周期" in readme)
check("C4b：README 写明缺失的是 baseline 合法性检查，不是 argmax 检查",
      "baseline 合法性" in readme)
check("C4c：README 写明 O(n) 恒开与成本量级", "O(n)" in readme and "µs" in readme)
check("C4d：README/EVIDENCE 把 delta∈{0,1}（假设）与 k∈{24,25}（实测）分开写",
      "假设" in readme and "实测" in readme and "delta ∈ {0, 1}" in readme)
check("C4e：README 写 state↔scores 哈希绑定（改 state 不改 scores 的补法）",
      "哈希绑定" in readme)
check("C4f：README 写 O(n) 的线性外推（1e5≈1.5ms、1e6≈15ms/次）",
      "1e5" in readme and "线性外推" in readme)
check("C4g：README 把'检测延迟'写成'≤1 个认证周期'，并说明有候选轮是 0 延迟",
      "认证周期" in readme and "0 延迟" in readme)

print("\n" + "=" * 92)
print(f"E27：{len(PASS)} 通过 / {len(FAIL)} 失败")
if FAIL:
    print("失败项：", FAIL)
    sys.exit(1)
