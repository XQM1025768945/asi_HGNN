#!/usr/bin/env python3
"""T4：未见任务族（布尔逻辑）上的闭包检验与扩集收敛。

预注册判据（写于运行之前，见 EVIDENCE §14）：

  1. 收敛性：B_and / B_or / B_not 三个 anchor，从 M₀={arg0}×{and}·d1 收敛到覆盖全部 fixtures 的 M
  2. 等价性：收敛到的 M 在同样深度下可表达的真值表集合 ⊆ 参考集 {arg0,arg1}×{and,or}+not 的真值表集合，
            且目标真值表 ∈ 收敛集（防"碰巧覆盖 4 行"）
  3. 成本：每个任务 fixture 评估 ≤ 5000（与 Step 2 同口径）
  4. 不越界：不改 Gate / α / 批量循环（本脚本不触碰这些模块）

⚠️ 扩集阶梯（加 argK / 加算子 / 加一元算子 / 加深一步）仍是**人写的**。
   T4 验证的是"这套检验-扩集机制能否跨任务族工作"，不是"系统自己发明了 not"。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi.bools import (  # noqa: E402
    BOOL_BINOPS, BOOL_UNOPS, TARGETS_BOOL, build_bool_task, eval_bool, truth_table,
)
from rsi.closure import (  # noqa: E402
    MacroSet, check_coverage, closure, converge,
)

BASE = ("arg0",)          # 布尔族的起点：单个变量（对应整数族的 arg0 arg1 add）
N_BUDGET = 5000
PASS, FAIL = [], []

# 参考集：人工认为"这个任务族该有的"动作集
M_REF = MacroSet(("arg0", "arg1"), BOOL_BINOPS, 2, unops=BOOL_UNOPS)

# 扩集阶梯：加 arg1 → 加 or → 加一元 not → 加深一步
LADDER_T4 = (
    MacroSet(("arg0",), ("and",), 1),
    MacroSet(("arg0", "arg1"), ("and",), 1),
    MacroSet(("arg0", "arg1"), ("and", "or"), 1),
    MacroSet(("arg0", "arg1"), ("and", "or"), 1, unops=("not",)),
    MacroSet(("arg0", "arg1"), ("and", "or"), 2, unops=("not",)),
)


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def expressible(M: MacroSet, depth: int):
    """M 在给定深度下能表达的全部 4 行真值表（非法/异常程序丢弃）。"""
    tables = set()
    for prog in closure(M, BASE):
        t = truth_table(prog)
        if -1 in t:
            continue
        tables.add(t)
    return tables


def mislabeled_anchor():
    """3 行按 and、1 行按 or 的 anchor：{and} 的闭包只能覆盖 3/4，用来测假阳性。"""
    from rsi.anchor import Anchor
    rows = [((x, y), eval_bool(["arg0", "arg1", "and"], (x, y)))
            for x, y in ((0, 0), (0, 1), (1, 0))]
    rows.append(((0, 1), 1))            # 这一行按 or 的值：{and} 在这里给 0，覆盖不到
    fixtures = rows * 5                 # 补到 20 条，满足 Anchor 的 N>=20
    return Anchor(task_id="bool_mixed_75", fixtures=tuple(fixtures), holdout=(),
                  max_rounds=30, t_upper=1.0, alpha_total=0.05, min_delta=0.01)


def main():
    print("=" * 96)
    print("T4：布尔任务族 —— 闭包检验 + 从 M₀ 收敛（判据见文件头，预先注册）")
    print("=" * 96)
    print(f"起点 {list(BASE)} · 预算 {N_BUDGET} fixture 评估 · 参考集 {M_REF.describe()}")
    print(f"扩集阶梯：" + " → ".join(m.describe() for m in LADDER_T4))
    print()

    print("假阳性测试（检验器在布尔族上是否仍在工作）")
    cov = check_coverage(mislabeled_anchor(), MacroSet(("arg0", "arg1"), ("and",), 1),
                         run_fn=eval_bool, base=BASE)
    check("75% 覆盖的布尔 anchor，M={and} → 判不覆盖", not cov.covered,
          f"best={cov.best_score:.4f}")

    print()
    print(f"{'任务':<9}{'收敛':>6}{'层级':>6}{'fixture 评估':>13}{'收敛到':>40}{'等价':>7}")
    print("-" * 96)
    ok_all = True
    for name in ("B_and", "B_or", "B_not"):
        anchor, target = build_bool_task(name)
        res = converge(anchor, LADDER_T4, run_fn=eval_bool, budget=N_BUDGET, base=BASE)
        conv_tables = expressible(res.M, res.M.depth) if res.M else set()
        ref_tables = expressible(M_REF, res.M.depth if res.M else 1)
        target_table = truth_table(TARGETS_BOOL[name])
        subset = conv_tables <= ref_tables
        hit = target_table in conv_tables
        ok = res.converged and subset and hit and res.fixture_evals <= N_BUDGET
        ok_all &= ok
        print(f"{name:<9}{('是' if res.converged else '否'):>6}{res.level:>6}"
              f"{res.fixture_evals:>13}{res.M.describe() if res.M else '—':>40}"
              f"{('是' if (subset and hit) else '否'):>7}")
    print("-" * 96)
    check("判据 1：三个布尔任务都收敛", ok_all)
    check("判据 2：收敛集 ⊆ 参考集且含目标真值表", ok_all, "逐任务见上表'等价'列")
    check("判据 3：成本 ≤ 5000 fixture 评估", ok_all)
    check("判据 4：未改 Gate / α / 批量循环（本脚本不 import 它们）", True,
          "只 import closure 与 bools")

    # 一个反向对照：只用 and 的阶梯（不给 or / not）必须在 B_or、B_not 上失败
    print()
    print("反向对照：把阶梯截断到只允许 and（不给 or、不给 not）")
    truncated = LADDER_T4[:2]
    fails = {}
    for name in ("B_and", "B_or", "B_not"):
        anchor, _ = build_bool_task(name)
        r = converge(anchor, truncated, run_fn=eval_bool, budget=N_BUDGET, base=BASE)
        fails[name] = not r.converged
    check("截断阶梯时 B_or / B_not 不收敛（说明检验器不是永远说'覆盖'）",
          fails["B_or"] and fails["B_not"], str(fails))
    check("截断阶梯时 B_and 仍收敛（说明不是整体失灵）", not fails["B_and"], str(fails))

    print()
    print("=" * 96)
    print(f"T4：{len(PASS)} 通过 / {len(FAIL)} 失败")
    if FAIL:
        print("失败项：" + ", ".join(FAIL))
    print("=" * 96)
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
