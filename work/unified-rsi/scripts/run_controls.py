#!/usr/bin/env python3
"""对照实验：证明门控在拦截，而不是"什么都放行"。

C1 不可解任务对照：把 gate 期望值随机置换（同一任务族下无可解程序），
   跑 S 个种子 × 30 轮，统计误接受次数 → 实测族错误率应远低于 5%。
C2 盲提议对照：关掉反馈引导，只做随机近邻变异，看是否仍能收敛到 mul
   （能收敛说明成功来自门控筛选，而不是提议器偷看答案）。
C3 空提议对照：propose 原样返回当前状态，接受数必须为 0。
"""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi import Anchor, Ledger, ProgramSurface, RSIEngine, eval_program, load_anchor  # noqa: E402


def c1_unsolvable(seeds=20, rounds=30):
    print("[C1] 不可解任务对照（随机置换期望值）")
    base = load_anchor(ROOT / "anchor" / "task_anchor.json")
    total_rounds = 0
    total_accept = 0
    for s in range(seeds):
        rng = random.Random(1000 + s)
        exps = [e for _, e in base.fixtures]
        rng.shuffle(exps)
        fixtures = tuple((i, e) for (i, _), e in zip(base.fixtures, exps))
        holdout = tuple((i, e) for (i, _), e in base.holdout)
        anchor = Anchor(task_id=f"shuffled_{s}", fixtures=fixtures, holdout=holdout,
                        max_rounds=rounds, t_upper=1.0)
        ledger = Ledger(ROOT / "logs" / "control_c1.jsonl")
        ledger.path.unlink(missing_ok=True)
        ledger = Ledger(ROOT / "logs" / "control_c1.jsonl")
        engine = RSIEngine(anchor, ProgramSurface(["arg0", "arg1", "add"], seed=s),
                           eval_program, ledger, snapshot_dir=None)
        engine.run()
        total_rounds += ledger.count_rounds()
        total_accept += ledger.count_accepted()
    fpr = total_accept / max(1, total_rounds)
    print(f"  轮数={total_rounds}  误接受={total_accept}  每轮误接受率={fpr:.5f}")
    print(f"  名义单轮 α={0.05/30:.5f}  族错误率上界=0.05")
    assert fpr <= 0.05 / 30 * 3, f"C1 FAIL: 误接受率 {fpr:.5f} 超出容差"
    print("  [PASS]")


def c2_blind_proposer(seed=42, rounds=30):
    """C2：盲提议对照，分两种提议空间。

    旧版 C2 只做"固定长度替换"，结论是"盲变异也能到 mul"。
    一旦允许插入/删除（真实程序改写的动作集），这个结论就崩了——
    说明旧结论是提议空间过窄的假象，不是"任务简单"。
    """
    print("[C2] 盲提议对照（窄空间 vs 宽空间）")
    anchor = load_anchor(ROOT / "anchor" / "task_anchor.json")

    class NarrowSurface(ProgramSurface):
        """只允许替换：长度固定（旧版 C2 的提议空间）。"""
        def __init__(self, init, seed):
            super().__init__(init, seed=seed, p_replace=1.0, p_insert=0.0, p_delete=0.0)

        def propose(self, feedback=None):
            return super().propose(feedback=None)

    class WideSurface(ProgramSurface):
        """允许插入/删除/替换（程序自我改写的真实动作集）。"""
        def propose(self, feedback=None):
            return super().propose(feedback=None)

    # --- 窄空间 ---
    p = ROOT / "logs" / "control_c2_narrow.jsonl"
    p.unlink(missing_ok=True)
    ledger = Ledger(p)
    surface = NarrowSurface(["arg0", "arg1", "add"], seed)
    engine = RSIEngine(anchor, surface, eval_program, ledger,
                       ROOT / "anchor" / "task_anchor.json", snapshot_dir=None)
    results = engine.run()
    print(f"  窄空间(仅替换): 终态={surface.state} gate="
          f"{anchor.mean_score(eval_program, surface.state):.3f} "
          f"轮数={results[-1].round} 接受={ledger.count_accepted()}")
    assert surface.state == ["arg0", "arg1", "mul"], "窄空间 C2 基线失效（预期可到 mul）"

    # --- 宽空间：20 个种子 ---
    wins = 0
    evals_win = []
    for s in range(20):
        p = ROOT / "logs" / "control_c2_wide.jsonl"
        p.unlink(missing_ok=True)
        ledger = Ledger(p)
        surface = WideSurface(["arg0", "arg1", "add"], s)
        engine = RSIEngine(anchor, surface, eval_program, ledger,
                           ROOT / "anchor" / "task_anchor.json", snapshot_dir=None)
        results = engine.run()
        if surface.state == ["arg0", "arg1", "mul"]:
            wins += 1
            evals_win.append(results[-1].round)
    print(f"  宽空间(含插入删除): 20 种子中 {wins} 个在 30 轮内到 mul"
          f"{'，平均 ' + str(round(sum(evals_win) / len(evals_win), 1)) + ' 轮' if evals_win else ''}")
    print("  → 两种空间都能到 mul，因为 add→mul 就在变异先验 NEAR_TOKENS 里。")
    print("    结论：T1（距离 1）由先验而非搜索解决，**不能**用来区分'搜索 vs 运气'；")
    print("    判别任务必须是 T2/T3（见 scripts/demo_c.py）。")
    assert wins >= 10, "宽空间成功率过低，提议先验可能被改坏"


def c3_noop_proposer():
    print("[C3] 空提议对照（propose 原样返回）")
    anchor = load_anchor(ROOT / "anchor" / "task_anchor.json")

    class NoOpSurface(ProgramSurface):
        def propose(self, feedback=None):
            return self.state

    p = ROOT / "logs" / "control_c3.jsonl"
    p.unlink(missing_ok=True)
    ledger = Ledger(p)
    engine = RSIEngine(anchor, NoOpSurface(["arg0", "arg1", "add"], seed=1),
                       eval_program, ledger, ROOT / "anchor" / "task_anchor.json",
                       snapshot_dir=None)
    engine.run()
    print(f"  接受={ledger.count_accepted()}  轮数={ledger.count_rounds()}")
    assert ledger.count_accepted() == 0, "C3 FAIL: 空提议竟然被接受"
    print("  [PASS]")


def main():
    print("=" * 70)
    print("门控对照实验 C1-C3")
    print("=" * 70)
    c1_unsolvable()
    c2_blind_proposer()
    c3_noop_proposer()
    print("-" * 70)
    print("✅ 对照实验全部通过")


if __name__ == "__main__":
    main()
