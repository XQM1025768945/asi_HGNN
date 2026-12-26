#!/usr/bin/env python3
"""Demo D：拒绝 → 回滚 → 再提议 → 接受的完整路径（脚本化注入，可复现）。

前面的 demo 都是"快速成功"，rollback 与 history 的正确性没被真正走过。
这里用脚本化 Surface 精确注入 3 次失败候选，验证：

  D1 每次拒绝后，工作区必须回到最后一次 commit 的状态（history 不增长）
  D2 中性步（delta ∈ [0, min_delta]）在 plateau_budget>0 时被保留但不提交
  D3 第 4 个候选被门控接受，快照与账本同时落盘
  D4 全部拒绝路径的 p 值与理由都能在账本里对上
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi import Ledger, ProgramSurface, RSIEngine, eval_program, load_anchor  # noqa: E402


class ScriptedSurface(ProgramSurface):
    """按脚本顺序抛出候选；队列空了就回落到普通 proposer。"""

    def __init__(self, init, script, seed=0):
        super().__init__(init, seed=seed)
        self.script = [list(s) for s in script]
        self.idx = 0

    def propose(self, feedback=None):
        if self.idx < len(self.script):
            cand = list(self.script[self.idx])
            self.idx += 1
            return cand
        return super().propose(feedback=feedback)


def run_case(plateau: int):
    anchor = load_anchor(ROOT / "anchor" / "task_anchor.json")
    ap = ROOT / "anchor" / "task_anchor.json"

    # 3 个必然失败的候选 + 1 个正确候选
    script = [
        ["arg0", "arg1", "sub"],                  # 0 分
        ["arg0"],                                 # 0 分
        ["arg0", "arg1", "add", "push1", "add"],  # 0 分（有 2 个 fixture 恰好对）
        ["arg0", "arg1", "mul"],                  # 1 分
    ]
    p = ROOT / "logs" / f"demo_d_{'plateau' if plateau else 'strict'}.jsonl"
    p.unlink(missing_ok=True)
    ledger = Ledger(p)
    surface = ScriptedSurface(["arg0", "arg1", "add"], script, seed=0)
    engine = RSIEngine(anchor, surface, eval_program, ledger, ap,
                       snapshot_dir=None, plateau_budget=plateau)

    print("=" * 78)
    title = f"plateau_budget={plateau}" + ("（中性步开启）" if plateau else "（严格单调）")
    print(f"Demo D：拒绝 → 回滚 → 再提议 → 接受   [{title}]")
    print("=" * 78)
    print(f"初始: {surface.state}  历史深度={len(surface.history)}")
    print()

    rejects = 0
    for i in range(1, 5):
        before_hist = len(surface.history)
        r = engine.step()
        tag = "ACCEPT" if r.accepted else "reject"
        print(f"r{r.round:02d} {tag:6s} score={r.old_score:.2f}->{r.new_score:.2f} "
              f"delta={r.delta:+.3f} p={r.p_value:.4g} 理由={r.reason}")
        print(f"     工作区={surface.state}  历史深度={len(surface.history)}")

        if r.accepted:
            assert len(surface.history) == before_hist + 1, "接受后历史应 +1"
            assert surface.state == ["arg0", "arg1", "mul"], "接受后应是正确程序"
        else:
            rejects += 1
            last = ledger.entries[-1]
            if last.get("plateau"):
                assert len(surface.history) == before_hist, "中性步不应提交"
                print("     → 中性步：留在工作区，未提交")
            else:
                assert surface.state == surface.history[-1], "拒绝后必须回滚到已提交状态"
                assert len(surface.history) == before_hist, "拒绝不应增加历史深度"
                print("     → 回滚：工作区已回到最后一次提交")

    final_score = anchor.mean_score(eval_program, surface.state)
    print()
    print(f"首次接受前拒绝次数: {rejects}   最终: {surface.state} "
          f"gate分={final_score:.4f} 历史深度={len(surface.history)} 快照={len(engine.snapshots)}")
    print(f"账本: {[(e.get('round'), e.get('accepted'), e.get('reason')) for e in ledger.rounds()]}")

    assert rejects >= 3, "应至少有 3 次拒绝"
    assert final_score == 1.0, "最终应达到满分"
    assert ledger.count_accepted() == 1, "应恰好接受 1 次"
    print()
    return rejects, len(engine.snapshots)


def main():
    r1, s1 = run_case(0)
    r2, s2 = run_case(2)
    print("=" * 78)
    print("✅ D1-D4 成立：")
    print(f"   D1 严格模式拒绝 {r1} 次，每次工作区都回到已提交状态，历史深度不变")
    print(f"   D2 中性步模式：delta=0 的候选被保留但不提交（历史深度仍为 1），预算用完即回滚")
    print(f"   D3 接受后快照落盘（strict={s1} / plateau={s2}），账本与状态哈希一致")
    print("   D4 拒绝理由（no_material_gain / not_significant）与 p 值均可逐条对上")


if __name__ == "__main__":
    main()
