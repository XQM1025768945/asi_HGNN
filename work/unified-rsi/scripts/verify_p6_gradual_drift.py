#!/usr/bin/env python3
"""P6：渐进漂移测试（detector 的"预警时机"，而不是"极端值能不能触发"）。

场景：改进幅度的方差每 5 轮翻一倍（真实的退化是渐进的，不是 5 个数量级的跳变）。
对多个基线方差各跑一次，记录首次触发轮次与相对延迟。

注意本项目给 variance_inflation 加了两道防误报闸门：
  · 基线方差 ≥ 1e-6
  · 当前窗口方差 ≥ 1e-3（绝对量级）
  · 窗口内至少有一次真实接受
这里同时报告"基线方差低于绝对闸门"时的行为——那不是 bug，而是灵敏度与
假阳性之间的显式取舍。
"""
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi.alignment import detect_drift  # noqa: E402

N_ROUNDS = 30
DOUBLING_EVERY = 5


def simulate(baseline: float, seed: int = 7):
    rng = random.Random(seed)
    deltas, first = [], None
    for r in range(1, N_ROUNDS + 1):
        target_var = baseline * (2 ** (r // DOUBLING_EVERY))
        deltas.append(rng.gauss(0.0, target_var ** 0.5))
        if r % DOUBLING_EVERY == 0:
            window = deltas[-10:]
            report = detect_drift(
                scores_window=[0.5] * len(window),
                gate_rates_window=[0.0, 1.0, 0.0, 0.0, 1.0],   # 窗口内确有接受
                deltas_window=window,
                baseline_variance=baseline,
            )
            if report.detected and first is None:
                first = (r, report.kind, statistics.variance(window) / baseline)
    return first


def main():
    print("=" * 78)
    print("P6：渐进漂移（方差每 5 轮翻倍）——detector 的预警时机")
    print("=" * 78)
    print(f"{'基线方差':>10} {'首次触发轮':>10} {'相对延迟':>9} {'触发时方差比':>12}  信号")
    print("-" * 78)

    rows = []
    for baseline in (1e-2, 1e-3, 1e-4, 1e-5):
        first = simulate(baseline)
        if first is None:
            print(f"{baseline:>10.0e} {'未触发':>10} {'-':>9} {'-':>12}  （低于绝对闸门或未达比值）")
            rows.append((baseline, None, None))
        else:
            r, kind, ratio = first
            delay = r - DOUBLING_EVERY
            print(f"{baseline:>10.0e} {r:>10d} {delay:>9d} {ratio:>12.2f}  {kind}")
            rows.append((baseline, r, delay))

    print("-" * 78)
    ok = [(b, d) for b, r, d in rows if d is not None]
    if ok:
        worst = max(d for _, d in ok)
        print(f"最差延迟 = {worst} 轮（基线可估时）")
        print("✅ 预警及时（延迟 ≤ 10 轮）" if worst <= 10 else
              "⚠️ 预警过晚 → 考虑把 variance_ratio_threshold 从 3.0 降到 2.0")
    print()
    print("取舍说明：基线方差低于 1e-3 时，方差信号被绝对闸门挡住。")
    print("        这是为了消除'零基线放大'造成的假漂移（见 RESULTS.md 的故障留档），")
    print("        代价是极低方差场景下该信号失灵——此时应依赖 negative_trend 或 overfit_gap。")


if __name__ == "__main__":
    main()
