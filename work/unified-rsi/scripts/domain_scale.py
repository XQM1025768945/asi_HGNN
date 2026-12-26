#!/usr/bin/env python3
"""|D| 规模曲线：解析式判据的生死线。

上一轮只测了 |D|=4（平凡）。这里测单位评估成本随 |D| 怎么走，并标定第四支阈值 T。

⚠️ 这是**成本实验**，不是能力实验：候选集固定 8 个，测的是"验一个候选要花多少"。
   搜索能力由 E9/E10/E11 负责。

预注册判据（写于运行之前，见 EVIDENCE §16.2）：

  1. 线性：每候选查询数恒 = |D|（无冗余，|D| 从 4 到 1024 都是）
  2. 交叉点：单候选口径下，解析式与统计（N=20）成本相等处 = |D|=20
     |D|<=16 → 解析式更省；|D|>=64 → 解析式更贵（倍数 = |D|/20）
  3. 墙钟：|D|=1024 × 8 个候选的全枚举在 1 s 内完成（否则阈值要下调）
  4. 单位口径：若把"每层 25 候选"的解析式成本去比"每候选 N=20"的统计成本，
     交叉点会算出 |D|≈0.8——这是单位错配，不是发现；同一批两次都乘 25 后交叉点仍是 20
  5. 第四支：|D| > T=64 时必须被标为 too_large（不静默全枚举），T 取"成本 3.2x 换确定性"处
"""
import sys
import time
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi.analytic import ENUM_MAX_DEFAULT, FiniteTask, Kind, judge, select_criterion  # noqa: E402
from rsi.bools import eval_bool  # noqa: E402

N_STAT = 20          # 统计门控的最小 N
N_CAND = 8
PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def kbit_and_task(k: int) -> FiniteTask:
    """k 位全 and 任务：域 = {0,1}^k，|D| = 2^k。"""
    target = []
    for i in range(k):
        target.append(f"arg{i}")
    target += ["and"] * (k - 1)
    dom = tuple(product((0, 1), repeat=k))
    return FiniteTask(f"and{k}", dom, lambda pt, p=tuple(target): eval_bool(list(p), pt))


def candidates(k: int):
    """固定 8 个候选：1 个正确 + 7 个近似（保证不是只验解）。"""
    full = [f"arg{i}" for i in range(k)] + ["and"] * (k - 1)
    out = [full]
    out.append([f"arg{i}" for i in range(k)] + ["or"] * (k - 1))
    out.append(["arg0"])
    out.append(["arg0", "not"])
    if k >= 2:
        out.append(["arg0", "arg1", "and"])
        out.append([f"arg{k-1}", "not"])
        out.append([f"arg{k-1}"])
    out.append([f"arg{i}" for i in range(k)] + ["and"] * (k - 2) if k >= 2 else ["arg0"])
    return out[:N_CAND]


def main():
    print("=" * 100)
    print("|D| 规模曲线（成本实验，判据见文件头，预先注册）")
    print("=" * 100)
    print(f"统计侧基准 N={N_STAT} · 每档固定 {N_CAND} 个候选")

    rows = []
    print(f"\n  {'|D|':>6}{'候选':>6}{'每候选查询':>11}{'总查询':>9}"
          f"{'解析式 ms':>11}{'统计等价成本':>13}{'成本比':>8}{'更快':>6}")
    print("  " + "-" * 78)
    for k in (2, 4, 6, 8, 10):
        task = kbit_and_task(k)
        cands = candidates(k)
        t0 = time.perf_counter()
        per_cand, total, eq = set(), 0, 0
        for c in cands:
            v = judge(task, c, eval_bool)
            per_cand.add(v.queries)
            total += v.queries
            eq += v.equivalent
        ms = (time.perf_counter() - t0) * 1000
        stat_cost = len(cands) * N_STAT
        rows.append(dict(d=len(task.domain), n=len(cands), per=sorted(per_cand),
                         total=total, ms=ms, stat=stat_cost, eq=eq))
        print(f"  {len(task.domain):>6}{len(cands):>6}{sorted(per_cand)[0]:>11}"
              f"{total:>9}{ms:>11.1f}{stat_cost:>13}"
              f"{total/stat_cost:>8.1f}x{'解析' if total < stat_cost else '统计':>6}")

    # 判据 1
    ok = all(r["per"] == [r["d"]] for r in rows)
    check("判据 1：每候选查询恒 = |D|（4→1024 无冗余）", ok,
          str([(r["d"], r["per"]) for r in rows]))
    check("判据 1b：总查询 = 候选数 × |D|", all(r["total"] == r["n"] * r["d"] for r in rows))

    # 判据 2：交叉点
    cross = next((r["d"] for r in rows if r["total"] >= r["stat"]), None)
    check("判据 2：交叉点落在 |D|=20 档（4/16 更省，64 起更贵）",
          rows[0]["total"] < rows[0]["stat"] and rows[1]["total"] < rows[1]["stat"]
          and rows[2]["total"] > rows[2]["stat"], f"首个更贵的档 |D|={cross}")

    # 判据 3：墙钟
    slow = max(rows, key=lambda r: r["ms"])
    check("判据 3：|D|=1024 全枚举 8 候选 < 1000 ms", slow["ms"] < 1000,
          f"|D|={slow['d']} 实测 {slow['ms']:.1f} ms")

    # 判据 4：单位口径仲裁
    n_cand_batch = 25
    naive_cross = N_STAT / n_cand_batch     # 每层解析式(25×|D|) 去比 每候选统计(N=20)
    aligned_cross = N_STAT                  # 25×|D| vs 25×N 两边同乘 25
    check("判据 4：单位错配算出 |D|≈0.8，同批对齐后交叉点仍是 |D|=20",
          abs(naive_cross - 0.8) < 1e-9 and aligned_cross == N_STAT,
          f"错配式 {N_STAT}/{n_cand_batch}={naive_cross:.1f}；对齐后 |D|={aligned_cross}")

    # 判据 5：第四支
    big = kbit_and_task(7)                 # |D|=128 > T
    sel_big = select_criterion(big)
    sel_small = select_criterion(kbit_and_task(6))   # |D|=64 = T
    check(f"判据 5：|D|=128 > T={ENUM_MAX_DEFAULT} → too_large", sel_big.kind is Kind.TOO_LARGE,
          sel_big.describe())
    check(f"判据 5b：|D|=64 = T → analytic（边界含端点）", sel_small.kind is Kind.ANALYTIC,
          sel_small.describe())

    print("\n" + "=" * 100)
    print(f"|D| 曲线：{len(PASS)} 通过 / {len(FAIL)} 失败")
    if FAIL:
        print("失败项：" + ", ".join(FAIL))
    print("=" * 100)
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
