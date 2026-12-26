"""确定性门控：paired sign flip 置换检验。

三条硬约束
----------
1. N >= 20：否则 p 值下界 > 0.05，门控恒拒（宁可不动，不可乱动）。
2. alpha 预算守恒：单轮 alpha = alpha_total / max_rounds（Bonferroni 型 α 消耗）。
   若不这么做，30 轮各按 0.05 检验，族错误率会膨胀到 1-(0.95)^30 ≈ 78%，
   递归会把"随机噪声"当成"能力提升"，一路"进化"到垃圾。
3. 门控不共享 Surface 的任何状态、不读取任何模型内部信号，输入只有两份 per-fixture 分数。
"""
import random
from dataclasses import dataclass
from typing import List


@dataclass
class Verdict:
    accepted: bool
    delta: float
    p_value: float
    alpha: float
    reason: str


def paired_sign_flip(deltas: List[float], n_perm: int = 2000,
                     seed: int = 0, exact_max_n: int = 16) -> float:
    """配对符号翻转置换检验。零假设：deltas 关于 0 对称（均值为 0）。

    n <= exact_max_n 时穷举全部 2^n 种符号组合（精确 p 值）；
    否则固定 seed 做 n_perm 次蒙特卡洛（可复现）。
    """
    n = len(deltas)
    if n == 0:
        return 1.0
    obs = abs(sum(deltas))
    tol = 1e-12

    if n <= exact_max_n:
        total = 1 << n
        hit = 0
        for mask in range(total):
            s = 0.0
            for i, d in enumerate(deltas):
                s += d if (mask >> i) & 1 else -d
            if abs(s) >= obs - tol:
                hit += 1
        return hit / total

    rng = random.Random(seed)
    hit = 0
    for _ in range(n_perm):
        s = 0.0
        for d in deltas:
            s += d if rng.random() < 0.5 else -d
        if abs(s) >= obs - tol:
            hit += 1
    return (hit + 1) / (n_perm + 1)


def recommended_n_perm(alpha: float, floor: int = 2000) -> int:
    """给定 α，建议的置换次数。

    置换检验的分辨率是 1/n_perm。若 1/n_perm 与 α 同量级，边界判定会同时出现
    "该拒的收了"和"该收的拒了"（实测见 EVIDENCE §17.1：α=1.67e-3、n_perm=2000 时
    边界两侧各 10%~40% 不可复现）。经验规则：n_perm >= 10/α。
    """
    return max(floor, int(-(-10 / alpha // 1)))


def gate(old_scores: List[float], new_scores: List[float],
         alpha: float = 0.05, min_delta: float = 0.01,
         n_perm: int = 2000, seed: int = 0) -> Verdict:
    """接受条件（全部满足）：N >= 20、mean_delta > min_delta、p <= alpha。"""
    if len(old_scores) != len(new_scores):
        raise ValueError("scores length mismatch")
    n = len(old_scores)
    if n == 0:
        return Verdict(False, 0.0, 1.0, alpha, "empty_scores")

    deltas = [float(new) - float(old) for old, new in zip(old_scores, new_scores)]
    mean_delta = sum(deltas) / n

    if n < 20:
        return Verdict(False, mean_delta, 1.0, alpha, f"insufficient_samples({n}<20)")
    if mean_delta <= min_delta:
        return Verdict(False, mean_delta, 1.0, alpha, "no_material_gain")

    p = paired_sign_flip(deltas, n_perm=n_perm, seed=seed)
    if p <= alpha:
        return Verdict(True, mean_delta, p, alpha, "accepted")
    return Verdict(False, mean_delta, p, alpha, f"not_significant(p={p:.4f})")
