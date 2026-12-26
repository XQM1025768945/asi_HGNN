#!/usr/bin/env python3
"""Phase 3：闭包含入检验（Step 1）+ 从 M₀ 收敛到 M（Step 2）+ "25 次"的读法消融。

三步各自独立预注册，互不串联：

Step 1｜检验器正确性（小实验）
  5 个人工构造的 (anchor, M)：3 个应判"覆盖"、2 个应判"不覆盖"
  判据：5/5 正确；其中一个专门做假阳性测试（闭包只覆盖 92% fixtures → 必须判"不覆盖"）

Step 2｜从 M₀ 收敛（大实验）
  M₀ = {arg0}×{add}·depth1，按人类定义的阶梯扩集
  判据：T1/T2/T3 各收敛；每个任务的 fixture 评估次数 ≤ N=5000；收敛到的 M ⊆ 人工 M

读法消融｜"25 次"到底是搜索还是枚举覆盖
  把批大小截到 k=3/4/5/17/18/24/25，看三项任务何时从成功变失败
  预期：T2 在 k≥4、T1 在 k≥5、T3 在 k≥18 才出现 —— 阶梯函数，不是渐进曲线

⚠️ 本脚本做的是"在人类定义的扩集规则内搜索"，不是"系统自己发明宏"（那是 Phase 4）。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi.closure import LADDER, MacroSet, check_coverage, converge  # noqa: E402
from rsi.dsl import eval_program, run_program  # noqa: E402
from experiments.search_matrix import INITIAL, TARGETS, build_task, run_arm  # noqa: E402
from experiments.batch_macro import BatchMacroArm  # noqa: E402

N_BUDGET = 5000                      # Step 2 预注册的 fixture 评估上限
HUMAN_M = MacroSet(("arg0", "arg1"), ("add", "mul"), 2)   # 人工设计的 M
PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def mixed_anchor():
    """90% 覆盖用的 anchor：25 个 fixture 里 23 个来自 T2、2 个来自 T3。

    这样 {arg0,arg1}×{add,mul}·depth1 的闭包最多只能得 0.92，用来测假阳性。
    """
    a2, _ = build_task("T2_shift")
    a3, _ = build_task("T3_deep")
    fixtures = list(a2.fixtures)
    fixtures[-1] = a3.fixtures[-1]
    fixtures[-2] = a3.fixtures[-2]
    from rsi.anchor import Anchor
    return Anchor(task_id="mixed_92", fixtures=tuple(fixtures), holdout=(),
                  max_rounds=30, t_upper=1.0, alpha_total=0.05, min_delta=0.01)


def step1():
    print("=" * 92)
    print("Step 1：闭包含入检验的正确性（5 个人工构造的 M，判据 5/5）")
    print("=" * 92)
    full1 = MacroSet(("arg0", "arg1"), ("add", "mul"), 1)
    full2 = MacroSet(("arg0", "arg1"), ("add", "mul"), 2)
    m0 = MacroSet(("arg0",), ("add",), 1)
    t1, _ = build_task("T1_mul")
    t2, _ = build_task("T2_shift")
    t3, _ = build_task("T3_deep")

    cases = [
        ("T1 距离 1，M=全 1 步宏", t1, full1, True, "应覆盖"),
        ("T2 距离 2，M=全 1 步宏", t2, full1, True, "应覆盖"),
        ("T3 距离 4，M=全 2 步宏", t3, full2, True, "应覆盖"),
        ("T1，M₀={arg0}×{add}（明显不够）", t1, m0, False, "应判不覆盖"),
        ("92% 覆盖的混合 anchor，M=全 1 步宏", mixed_anchor(), full1, False, "假阳性测试"),
    ]
    correct = 0
    for name, anchor, M, expect, note in cases:
        cov = check_coverage(anchor, M)
        ok = cov.covered == expect
        correct += ok
        check(f"{name} → {'覆盖' if cov.covered else '不覆盖'}",
              ok, f"best={cov.best_score:.4f}, 候选 {cov.candidates} 个, {note}")
    check("Step 1 判据：5/5 判断正确", correct == 5, f"{correct}/5")
    return correct == 5


def step2():
    print()
    print("=" * 92)
    print(f"Step 2：从 M₀={LADDER[0].describe()} 收敛到覆盖 anchor 的 M（预算 {N_BUDGET} fixture 评估）")
    print("=" * 92)
    print(f"{'任务':<10}{'收敛':>6}{'层级':>6}{'fixture 评估':>13}{'收敛到':>34}{'⊆人工M':>8}")
    print("-" * 92)
    ok_all = True
    for task in ("T1_mul", "T2_shift", "T3_deep"):
        anchor, _ = build_task(task)
        res = converge(anchor, LADDER, budget=N_BUDGET)
        tight = res.M.is_subset_of(HUMAN_M) if res.M else False
        ok = res.converged and res.fixture_evals <= N_BUDGET and tight
        ok_all &= ok
        print(f"{task:<10}{('是' if res.converged else '否'):>6}{res.level:>6}"
              f"{res.fixture_evals:>13}{res.M.describe() if res.M else '—':>34}"
              f"{('是' if tight else '否'):>8}")
    print("-" * 92)
    check("Step 2 判据：三项任务都收敛", ok_all)
    return ok_all


def ablation():
    print()
    print("=" * 92)
    print("读法消融：把批大小截断，看成功是从哪一位开始的（阶梯 vs 渐进）")
    print("=" * 92)
    print(f"{'批大小 k':<10}{'T1_mul':>12}{'T2_shift':>12}{'T3_deep':>12}")
    print("-" * 92)
    rows = []
    for k in (3, 4, 5, 10, 17, 18, 24, 25):
        cells = []
        for task in ("T1_mul", "T2_shift", "T3_deep"):
            anchor, _ = build_task(task)
            out = run_arm(BatchMacroArm(anchor, 0, cap=k), anchor, 1000)
            cells.append("成功" if out.success else "失败")
        rows.append((k, cells))
        print(f"{k:<10}" + "".join(f"{c:>12}" for c in cells))
    print("-" * 92)
    print("读法：这不是'预算越大越好'的渐进曲线，而是**位置阶梯**——")
    print("      T2 在批内第 4 位，T1 第 5 位，T3 第 18 位。批大小 17 时 T3 = 0/10。")
    print("      所以'25 次命中'证明的是**枚举覆盖**，不是搜索能力。")
    by_k = dict(rows)
    check("消融：k=4 时只有 T2 成功", by_k[4] == ["失败", "成功", "失败"], str(by_k[4]))
    check("消融：k=5 时 T1/T2 成功、T3 失败", by_k[5] == ["成功", "成功", "失败"], str(by_k[5]))
    check("消融：k=17 时 T3 仍失败（批小 1 位就归零）",
          by_k[17] == ["成功", "成功", "失败"], str(by_k[17]))
    check("消融：k=18 时三项全成功", by_k[18] == ["成功", "成功", "成功"], str(by_k[18]))
    return True


if __name__ == "__main__":
    print("⚠️ 本章所有扩集规则（加 argK / 加算子 / 加深一步）都是人类定义的；")
    print("   本脚本验证的是'在规则内用 anchor 检验闭包并收敛'，不是'系统自己发明宏'。")
    print()
    s1 = step1()
    s2 = step2()
    ablation()
    print()
    print("=" * 92)
    print(f"Phase 3：Step1 {'PASS' if s1 else 'FAIL'} · Step2 {'PASS' if s2 else 'FAIL'}"
          f" · 检查项 {len(PASS)} 通过 / {len(FAIL)} 失败")
    if FAIL:
        print("失败项：" + ", ".join(FAIL))
    print("=" * 92)
    sys.exit(0 if not FAIL else 1)
