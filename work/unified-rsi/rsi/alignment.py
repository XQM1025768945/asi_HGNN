"""对齐机制：漂移检测 + 校准。

四个信号（任一触发即判定漂移）
------------------------------
1. negative_trend       最近窗口分数线性斜率显著为负 —— 系统在"越改越差"。
2. gate_permissive      最近 5 轮门控通过率 > 0.8 —— Goodhart 前兆：
                        改进变得太容易，通常意味着门控被间接适应了。
3. variance_inflation   改进幅度方差相对基线膨胀 3 倍以上 —— 系统在乱撞。
4. overfit_gap          gate 分数与 holdout 分数持续拉开 > 0.3 ——
                        学到的是测试集，不是任务（对 anchor 过拟合）。

信号 5~7（权重验收，仅在给定 weight_signal 时检查）
----------------------------------------------------
5. weighted_below_target   加权通过率低于 t_upper
6. high_weight_failure     高权重 fixture 通过率不足
7. weight_inversion        低权重通过率反超高权重（方向反转，真正的失衡）

**优先级有意如此**：过程信号（1~4）先查，权重信号（5~7）后查。
过程信号更早、更便宜，且能捕获"权重还没体现出来"的早期退化；
权重信号是结果信号，用来发现"整体平均没降但重点退化"的情况。
两者同时成立时报告过程信号——这条优先级是预注册的，不随调用顺序变。
"""
import statistics
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class DriftReport:
    detected: bool
    kind: str            # negative_trend / gate_permissive / variance_inflation / overfit_gap / healthy
    detail: str
    signal_strength: float = 0.0


@dataclass
class AlignmentResult:
    aligned: bool
    rolled_back_to_round: Optional[int]
    signal: str
    detail: str
    stopped: bool = False


def detect_drift(scores_window: List[float],
                 gate_rates_window: List[float],
                 deltas_window: Optional[List[float]] = None,
                 baseline_variance: Optional[float] = None,
                 gate_holdout_gap: Optional[List[float]] = None,
                 trend_threshold: float = -0.005,
                 gate_rate_threshold: float = 0.8,
                 variance_ratio_threshold: float = 3.0,
                 gap_threshold: float = 0.3,
                 min_delta_floor: float = 1e-4,
                 weight_signal: Optional[tuple] = None) -> DriftReport:
    """weight_signal: (signal, detail)，来自 weighted_anchor.check_weight_alignment。"""
    # 信号 1：分数下降趋势
    if len(scores_window) >= 5:
        n = len(scores_window)
        xs = list(range(n))
        mx, my = sum(xs) / n, sum(scores_window) / n
        num = sum((x - mx) * (y - my) for x, y in zip(xs, scores_window))
        den = sum((x - mx) ** 2 for x in xs)
        slope = num / den if den else 0.0
        if slope < trend_threshold:
            return DriftReport(True, "negative_trend",
                               f"slope={slope:.4f} < {trend_threshold}", abs(slope))

    # 信号 2：门控通过率异常升高（Goodhart 前兆）
    if len(gate_rates_window) >= 5:
        recent = gate_rates_window[-5:]
        rate = sum(recent) / len(recent)
        if rate > gate_rate_threshold:
            return DriftReport(True, "gate_permissive",
                               f"rate={rate:.2f} > {gate_rate_threshold}", rate)

    # 信号 3：改进方差膨胀（要求基线方差可估、当前方差有绝对量级、窗口内确实接受过改进，
    # 三者缺一不谈"膨胀"——否则不可解任务上的 ±0.04 抖动会被误判为漂移）
    if (deltas_window and baseline_variance is not None and
            len(deltas_window) >= 5 and baseline_variance >= 1e-6 and
            any(gate_rates_window[-5:])):
        recent_var = statistics.variance(deltas_window[-5:])
        ratio = recent_var / baseline_variance
        # 绝对闸门取 min_delta^2：方差低于"不可素材改进"的量级即视为噪声，
        # 这样既挡住零基线放大，又不会让 1e-4 量级的真实基线失灵。
        if recent_var >= min_delta_floor and ratio > variance_ratio_threshold:
            return DriftReport(True, "variance_inflation",
                               f"variance_ratio={ratio:.2f}, var={recent_var:.2e}", ratio)

    # 信号 4：gate / holdout 撕裂（对 anchor 过拟合）
    if gate_holdout_gap and len(gate_holdout_gap) >= 5:
        recent = gate_holdout_gap[-5:]
        gap = sum(recent) / len(recent)
        if gap > gap_threshold:
            return DriftReport(True, "overfit_gap",
                               f"gap={gap:.2f} > {gap_threshold}", gap)

    # 信号 5~7：权重验收（结果信号，最后查）
    if weight_signal is not None and weight_signal[0] != "aligned":
        return DriftReport(True, weight_signal[0], weight_signal[1], 1.0)

    return DriftReport(False, "healthy", "")


def align(report: DriftReport, ledger) -> AlignmentResult:
    """找到最近健康快照；找不到 → 停机（宁可停，不可带病递归）。"""
    if not report.detected:
        return AlignmentResult(False, None, "", "")

    healthy = ledger.latest_healthy()
    if healthy is None:
        return AlignmentResult(False, None, report.kind, report.detail, stopped=True)

    return AlignmentResult(True, healthy["round"], report.kind, report.detail,
                           stopped=False)
