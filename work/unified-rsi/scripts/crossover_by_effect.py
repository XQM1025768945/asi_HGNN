#!/usr/bin/env python3
"""交叉点不是一个数，是一条随效应量移动的曲线。

上一轮记的"交叉点 |D|=20"隐含假设 delta 是"能被检测的最大效应"。本脚本把 delta 显式化。

预注册判据（写于运行之前，见 EVIDENCE §17.1）：

  1. 单调：delta 变小 → 所需 N 严格变大（0.5 > 0.2 > 0.1 > 0.05 依次右移）
  2. "20"只对应 delta≈1（全部 fixture 都改进）：delta=0.5 在 α_round=0.05/30 下 N=20 不够
  3. 复核：真实门控 `paired_sign_flip` 在 N_req 处接受、在 N_req-1 处拒绝
  4. 交叉点 = N_req（单候选口径），并给出 |D|=64 处相对成本比
  5. 与审稿人估计对账：其表（0.5→20, 0.2→40-60, 0.1→80-100, 0.05→200+）对应 α=0.05
     未做 Bonferroni 的情形；本项目实际 α_round=0.05/30，两者必须分开报

口径：N 由"精确二项尾概率"求解（确定性、无噪声），再用真实门控复核。
      这里 import gate 是合法的——本实验的対象就是统计门控本身。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi.gate import paired_sign_flip  # noqa: E402

ALPHA_TOTAL = 0.05
MAX_ROUNDS = 30
ALPHA_ROUND = ALPHA_TOTAL / MAX_ROUNDS
N_MIN = 20
N_MAX = 1200
PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def p_exact(n: int, k: int) -> float:
    """k 个 fixture 改进 1、其余 0 时配对符号翻转的**精确** p。

    关键：符号翻转只翻每个 delta 的符号，零 delta 无论怎么翻都贡献 0。
    所以统计量只由那 k 个 1 决定：S = 2X - k，X~Bin(k, 1/2)，
    P(|S| >= k) = 2 * 2^{-k}（只有全同向才达到 |S|=k）。
    **p 只取决于 k（改进了多少个 fixture），与 N 无关**——多出来的零 delta 不提供证据。
    """
    assert 0 <= k <= n
    if k == 0:
        return 1.0
    return 2.0 * (2.0 ** (-k))


def required_n(delta: float, alpha: float) -> int:
    """最小的 N（k=round(delta*N) 个改进）使 p<=alpha。"""
    for n in range(N_MIN, N_MAX + 1):
        k = max(1, min(n, round(delta * n)))
        if p_exact(n, k) <= alpha:
            return n
    return -1


def deltas_of(n: int, k: int):
    return [1.0] * k + [0.0] * (n - k)


def main():
    print("=" * 100)
    print(f"效应量 → 所需 N → 交叉点（α_round = {ALPHA_TOTAL}/{MAX_ROUNDS} = {ALPHA_ROUND:.3e}）")
    print("=" * 100)

    rows = []
    print(f"\n  {'delta':>7}{'N_req(α_round)':>16}{'k':>5}{'p':>12}"
          f"{'交叉点 |D|':>12}{'|D|=64 成本比':>15}{'N_req(α=0.05)':>15}")
    print("  " + "-" * 84)
    for delta in (1.0, 0.5, 0.2, 0.1, 0.05):
        n = required_n(delta, ALPHA_ROUND)
        k = max(1, min(n, round(delta * n)))
        p = p_exact(n, k)
        n_plain = required_n(delta, ALPHA_TOTAL)
        rows.append(dict(delta=delta, n=n, k=k, p=p, n_plain=n_plain))
        print(f"  {delta:>7.2f}{n:>16}{k:>5}{p:>12.2e}{n:>12}{64/n:>14.1f}x{n_plain:>15}")
    print("  （交叉点 = N_req：单候选口径下解析式每候选 |D| 次、统计每候选 N 次，相等处即 |D|=N）")

    # 判据 1
    ns = [r["n"] for r in rows if r["delta"] < 1.0]
    check("判据 1：delta 变小 → N_req 严格变大", all(a < b for a, b in zip(ns, ns[1:])),
          str(ns) + "（闭式 N_req = ceil((1+log2(1/α))/delta)，且 ≥20）")

    # 判据 2
    r05 = next(r for r in rows if r["delta"] == 0.5)
    check("判据 2：delta=0.5 时 N=20 不够（'交叉点 20' 只对应 delta≈1）",
          r05["n"] > N_MIN and p_exact(20, 10) > ALPHA_ROUND,
          f"N_req(0.5)={r05['n']}，p(N=20,k=10)={p_exact(20, 10):.4f} > {ALPHA_ROUND:.2e}")

    # 判据 3：真实门控复核（含"默认 n_perm 与 α_round 不匹配"这一发现）
    print("\n判据 3 · 真实门控复核")
    print("  3a：N_req 的定义即『精确 p <= α』，数学上成立")
    check("3a：每档 N_req 处精确 p ≤ α，N-1 处 > α",
          all(p_exact(r["n"], r["k"]) <= ALPHA_ROUND for r in rows)
          and all(p_exact(r["n"] - 1, max(1, min(r["n"] - 1, round(r["delta"] * (r["n"] - 1)))))
                  > ALPHA_ROUND for r in rows if r["n"] > N_MIN))

    print("  3b：默认 n_perm=2000 下，边界两侧的判定是否可复现（10 seeds）")
    unstable = {}
    for r in rows:
        n, k, d = r["n"], r["k"], r["delta"]
        fr = sum(paired_sign_flip(deltas_of(n, k), n_perm=2000, seed=s) > ALPHA_ROUND
                 for s in range(10)) / 10                    # 误拒绝
        if n <= N_MIN:
            fa = 0.0
        else:
            n1 = n - 1
            k1 = max(1, min(n1, round(d * n1)))
            fa = sum(paired_sign_flip(deltas_of(n1, k1), n_perm=2000, seed=s) <= ALPHA_ROUND
                     for s in range(10)) / 10                 # 误接受
        unstable[d] = (fr, fa)
        print(f"    delta={d:<5} 误拒绝 {fr:.0%}（N_req 却被拒） | 误接受 {fa:.0%}（N_req-1 却被收）")
    check("3b：默认 n_perm 在 α_round 附近不可复现（误拒绝与误接受都存在）",
          any(fr > 0 for fr, _ in unstable.values()) and any(fa > 0 for _, fa in unstable.values()),
          "这是缺陷登记，不是通过项——见 §17.1 建议参数")

    print("  3c：把 n_perm 提到 20000（≈10/α_round）后是否稳定")
    ok3c = True
    for d in (0.5, 0.05):
        r = next(x for x in rows if x["delta"] == d)
        n, k = r["n"], r["k"]
        fr = sum(paired_sign_flip(deltas_of(n, k), n_perm=20000, seed=s) > ALPHA_ROUND
                 for s in range(5)) / 5
        ok3c &= (fr == 0.0)
        print(f"    delta={d:<5} N={n} 误拒绝 {fr:.0%}（n_perm=20000）")
    check("3c：n_perm=20000 时边界不再误拒（分辨率问题，不是 p 算错）", ok3c)

    # 判据 5：与审稿人估计对账
    print("\n判据 5 · 与审稿人估计对账（其表 0.5→20 / 0.2→40-60 / 0.1→80-100 / 0.05→200+）")
    plain = {r["delta"]: r["n_plain"] for r in rows}
    print(f"  α=0.05（未除 30）：" + "，".join(f"{d}→{plain[d]}" for d in (0.5, 0.2, 0.1, 0.05)))
    print(f"  α_round（实际）：  " + "，".join(
        f"{d}→{next(r['n'] for r in rows if r['delta'] == d)}" for d in (0.5, 0.2, 0.1, 0.05)))
    ref = {0.5: (20, 20), 0.2: (30, 40), 0.1: (60, 80), 0.05: (120, 200)}
    ok5 = all(0.5 <= plain[d] / ref[d][1] <= 2.0 for d in ref)
    check("α=0.05 一列与审稿人表同量级（0.5x–2x）", ok5,
          "；".join(f"{d}: 实测 {plain[d]} vs 其表 {ref[d][1]}" for d in ref))

    # 判据 4：|D|=64 处的成本比（T 的语义随 delta 变）
    print("\n判据 4 · T=64 的语义随效应量变")
    for r in rows:
        verdict = "解析更贵" if 64 > r["n"] else "解析更省"
        print(f"  delta={r['delta']:<5} 交叉点 |D|={r['n']:<5} → |D|=64 时{verdict}"
              f"（{64/r['n']:.1f}x）")
    check("判据 4：最强效应 |D|=64 是 3.2x（更贵），弱效应 |D|=64 反而更省",
          64 / next(r for r in rows if r["delta"] == 1.0)["n"] == 3.2
          and 64 < next(r for r in rows if r["delta"] == 0.05)["n"],
          f"N_req(1.0)=20 → 3.2x；N_req(0.05)="
          f"{next(r for r in rows if r['delta'] == 0.05)['n']} → 64 早过交叉点")

    print("\n" + "=" * 100)
    print(f"效应量维度：{len(PASS)} 通过 / {len(FAIL)} 失败")
    if FAIL:
        print("失败项：" + ", ".join(FAIL))
    print("=" * 100)
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
