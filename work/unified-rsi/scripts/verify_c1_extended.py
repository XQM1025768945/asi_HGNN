#!/usr/bin/env python3
"""C1 扩展：10 种子 × 600 轮，报告误接受率的 Wilson 95% 区间。

关键是让"名义 α"和"实际部署配置"一致：
引擎的 α_round = alpha_total / max_rounds，跑 600 轮就要用 max_rounds=600，
此时 α_round = 0.05/600 ≈ 8.33e-5，而不是 0.05/30。
拿 0.05/30 去对照 600 轮的实测率会低估门槛，是常见的口径错误。
"""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi import Anchor, Ledger, ProgramSurface, RSIEngine, eval_program  # noqa: E402

SEEDS = range(10)
ROUNDS = 600


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return max(0.0, center - half), min(1.0, center + half)


def impossible_anchor(seed: int) -> Anchor:
    """目标值是 [1000,9999] 的随机数：任何程序都不可能算出来。"""
    rng = random.Random(seed)
    fixtures = []
    for _ in range(25):
        x, y = rng.randint(0, 9), rng.randint(0, 9)
        fixtures.append(((x, y), rng.randint(1000, 9999)))
    return Anchor(task_id=f"impossible_{seed}", fixtures=tuple(fixtures),
                  max_rounds=ROUNDS, t_upper=1.0, alpha_total=0.05)


def main():
    alpha_round = 0.05 / ROUNDS
    print("=" * 78)
    print("C1 扩展：不可解任务上的误接受率（10 种子 × 600 轮）")
    print("=" * 78)
    print(f"引擎配置: max_rounds={ROUNDS} → 单轮 α = 0.05/{ROUNDS} = {alpha_round:.3e}")
    print(f"预期误接受 ≈ {ROUNDS * 10} × {alpha_round:.2e} = {ROUNDS * 10 * alpha_round:.2f} 次")
    print()

    total_rounds = total_accepts = 0
    for seed in SEEDS:
        anchor = impossible_anchor(seed)
        p = ROOT / "logs" / f"c1ext_{seed}.jsonl"
        p.unlink(missing_ok=True)
        ledger = Ledger(p)
        surface = ProgramSurface(["arg0"], seed=seed, max_len=8,
                                 p_replace=0.5, p_insert=0.35, p_delete=0.15)
        engine = RSIEngine(anchor, surface, eval_program, ledger,
                           snapshot_dir=None, plateau_budget=5)
        engine.run()
        r, a = ledger.count_rounds(), ledger.count_accepted()
        total_rounds += r
        total_accepts += a
        print(f"  seed={seed:2d}  rounds={r:3d}  accepts={a}  rate={(a / max(r, 1)):.3e}")

    rate = total_accepts / max(total_rounds, 1)
    lo, hi = wilson(total_accepts, total_rounds)
    print()
    print(f"总轮数={total_rounds}  总误接受={total_accepts}  经验误接受率={rate:.3e}")
    print(f"Wilson 95% CI = [{lo:.3e}, {hi:.3e}]")
    print(f"名义单轮 α = {alpha_round:.3e}")
    print()

    if hi <= 2 * alpha_round:
        print("✅ α 控制有效：CI 上界 ≤ 2× 名义 α")
    elif lo <= alpha_round <= hi:
        print("⚠️ α 控制合理：名义 α 落在 CI 内，但样本量仍需扩大才能收紧区间")
    elif alpha_round < lo:
        print("❌ α 控制可能失效：CI 下界 > 名义 α")
    else:
        print("⚠️ 实测率显著低于名义 α（门控偏保守），需检查是否多数轮次提前短路")

    print()
    print("判读提示：0 次误接受不等于'误接受率为 0'。n=6000、k=0 时 Wilson 上界约 5e-4，")
    print("         只能排除'误接受率远高于 α'，不能证明 α 精确无误。")


if __name__ == "__main__":
    main()
