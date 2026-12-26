#!/usr/bin/env python3
"""从 fixtures 反推域：把"域声明"从人写降到"域候选"，并钉死它的失败模式。

预注册判据（写于运行之前，见 EVIDENCE §16.3）：

  1. 5 个任务判对：3 个有限域（布尔 4 点 / 3 位 and 8 点 / 2×3 网格 6 点）反推出与真域
     **逐点相等**的候选域；2 个无限域（整数、实数）返回 None → 退回统计门控
  2. 逐点相等，不是"尺寸相同就算对"
  3. 假阳性探针（诚实项）：整数任务只给 {1,2}² 全覆盖时，推断会误判成 4 点有限域——
     但该误判不能签发可用的证书（provenance=inferred 被 verify 默认拒绝）
  4. 声明优先：显式声明 81 点域时走 too_large，不会被"反推出的小域"顶掉
  5. 边界登记：推断只回答"fixtures 是否铺满一个小笛卡尔积"，不回答"域是否有限"
  6. 维度：产物必须带 shape=(arity, 每位取值数)。1 维 4 点 与 2 维 2×2 的 |D| 都是 4，
     必须能区分；两者 domain_hash 必须不同
"""
import random
import sys
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi.analytic import (  # noqa: E402
    PROVENANCE_INFERRED, FiniteTask, Kind, certify, hash_domain, select_criterion,
    verify_certificate,
)
from rsi.bools import eval_bool, truth_rows  # noqa: E402
from rsi.domain_infer import infer_domain, route_task  # noqa: E402
from rsi.dsl import eval_program  # noqa: E402
from experiments.search_matrix import build_task  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def kbit_and_fixtures(k: int, reps: int = 3):
    target = [f"arg{i}" for i in range(k)] + ["and"] * (k - 1)
    rows = [(pt, eval_bool(target, pt)) for pt in product((0, 1), repeat=k)]
    return rows * reps, target


def main():
    print("=" * 96)
    print("从 fixtures 反推域（判据见文件头，预先注册）")
    print("=" * 96)

    # ---- 判据 1 / 2
    print("\n判据 1·2 · 5 个人工任务：3 有限（逐点相等）+ 2 无限（退回统计）")
    cases = []

    bool_fx = [(pt, eval_bool(["arg0", "arg1", "and"], pt)) for pt in truth_rows()] * 5
    cases.append(("布尔 4 点", bool_fx, set(truth_rows())))

    fx3, _ = kbit_and_fixtures(3)
    cases.append(("3 位 and 8 点", fx3, set(product((0, 1), repeat=3))))

    fx23 = [((i, j), i * j) for (i, j) in product(range(3), range(2))] * 4
    cases.append(("2×3 网格 6 点", fx23, set(product(range(3), range(2)))))

    ok_finite = True
    for name, fx, truth in cases:
        inf = infer_domain(fx)
        exact = inf is not None and set(inf.points) == truth
        ok_finite &= exact
        print(f"  {name:<14}→ {'None' if inf is None else f'|D|={inf.size} 逐点相等={exact}'}")
    check("3 个有限域都反推出与真域逐点相等的候选域", ok_finite)

    ok_inf = True
    for tname in ("T1_mul", "T2_shift", "T3_deep"):
        anchor, _ = build_task(tname)
        inf = infer_domain(anchor.fixtures)
        sel = select_criterion(anchor)
        ok_inf &= (inf is None) and (sel.kind is Kind.STATISTICAL)
        print(f"  {tname:<14}→ 推断={'None' if inf is None else inf.size} "
              f"路由={sel.kind.value}")
    # 实数域
    rng = random.Random(7)
    real_fx = [((round(rng.uniform(0, 1), 6), round(rng.uniform(0, 1), 6)), 0.0)
               for _ in range(20)]
    inf_real = infer_domain(real_fx)
    ok_inf &= inf_real is None
    print(f"  {'实数 20 点':<14}→ 推断={'None' if inf_real is None else inf_real.size}")
    check("2 个无限域都不反推（None）且整数族路由到 statistical", ok_inf)

    # ---- 判据 3：假阳性探针
    print("\n判据 3 · 假阳性探针：{1,2}² 全覆盖的整数任务会被误判")
    small = [((a, b), a + b) for a in (1, 2) for b in (1, 2)] * 5
    inf_small = infer_domain(small)
    print(f"  推断结果：|D|={inf_small.size} → {sorted(inf_small.points)}")
    check("确认这是误判（真域是 1..9 的 81 点，采样只落在 4 点）",
          inf_small.size == 4, "承认它，不掩饰")
    t_inf = FiniteTask("int_truncated", inf_small.points,
                       lambda pt: pt[0] + pt[1])
    cert, _ = certify(t_inf, ["arg0", "arg1", "add"], eval_program,
                      provenance=PROVENANCE_INFERRED)
    ok, why = verify_certificate(cert, t_inf, eval_program)
    check("误判域上签发的证书被默认拒绝（provenance_rejected）",
          (not ok) and why == "provenance_rejected", why)

    # ---- 判据 4：声明优先
    print("\n判据 4 · 声明域优先，不被反推结果顶掉")
    declared = FiniteTask("int_declared81", tuple(product(range(1, 10), repeat=2)),
                          lambda pt: pt[0] + pt[1])
    sel = select_criterion(declared)
    check("显式声明 81 点域 → too_large（不是被反推成 4 点）", sel.kind is Kind.TOO_LARGE,
          sel.describe())
    sel_r, inf_r = route_task(declared)
    check("route_task 对已声明域不做反推", inf_r is None and sel_r.kind is Kind.TOO_LARGE)

    # ---- 判据 5：路由在布尔族上真的走到解析式
    print("\n判据 5 · 反推域能接上解析式判据（inferred 路径）")
    thin = type("Thin", (), {"task_id": "bool_thin", "fixtures": tuple(bool_fx)})()
    sel_thin, inf_thin = route_task(thin)
    check("无声明域但 fixtures 铺满 4 点 → 路由到 analytic 且标 inferred",
          sel_thin.kind is Kind.ANALYTIC and inf_thin is not None
          and "inferred" in sel_thin.reason, sel_thin.describe())

    # ---- 判据 6：维度
    print("\n判据 6 · 维度（|D| 相同、shape 不同）")
    fx1d = [((i,), i) for i in range(4)] * 5
    fx2d = [((i, j), i * j) for (i, j) in product(range(2), range(2))] * 5
    i1, i2 = infer_domain(fx1d), infer_domain(fx2d)
    print(f"  1 维 4 点 → {i1.describe()}")
    print(f"  2 维 2×2  → {i2.describe()}")
    check("两域 |D| 相同但 shape 不同（(1,(4,)) vs (2,(2,2)))",
          i1.size == i2.size == 4 and i1.shape == (1, (4,)) and i2.shape == (2, (2, 2)),
          f"{i1.shape} vs {i2.shape}")
    t1 = FiniteTask("one_dim4", i1.points, lambda pt: pt[0])
    t2 = FiniteTask("two_dim4", i2.points, lambda pt: pt[0] * pt[1])
    check("domain_hash 因 shape 不同而不同", hash_domain(t1) != hash_domain(t2),
          f"{hash_domain(t1)} vs {hash_domain(t2)}")

    print("\n" + "=" * 96)
    print(f"反推域：{len(PASS)} 通过 / {len(FAIL)} 失败")
    if FAIL:
        print("失败项：" + ", ".join(FAIL))
    print("=" * 96)
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
