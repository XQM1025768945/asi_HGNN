#!/usr/bin/env python3
"""解析式判据（有限域门控）—— 补上 T4 欠的那一半：布尔族上做不了"认证"。

背景：T4 只验了"发现机制跨族"，因为统计门控在 4 行真值表上恒拒（N<20，p 下界>0.05，
重复 fixture 不增信息）。本脚本把判据换成"枚举全部输入、输出全等"，零抽样误差。

预注册判据（写于运行之前，见 EVIDENCE §15）：

  1. 布尔族上收敛：B_and / B_or / B_not 三项都用解析式判据收敛并出证书 → 3/3
     反面：任一不收敛 → 判据机制有 bug
  2. 零抽样误差：正确程序判等且 digest 两次完全一致；错 1 个点的程序必须判不等，
     且 mismatch 精确到行
     反面：任一"碰巧匹配"（错误程序被判等）→ 判据实现有漏
  3. 成本：单候选查询数恒 = |D| = 4（下界，无冗余）；每层查询 = 4 × 候选数
     口径说明：字面读法"每层 ≤ 4 次"在候选数 > 1 时不可能成立（4 个候选至少要 16 次
     才能各自证明全等），故按"单候选 = 下界且不早退"记
  4. 不混淆：`rsi/analytic.py` 与脚本都不 import gate.py（AST 检查 import 节点），
     保证"解析式判过了"与"统计门控过了"可区分
  5. 适用范围自动判定：三支各命中真实对象
     布尔族 → analytic；整数族 T1/T2/T3 → statistical；4 样本无域声明 → none
"""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi.analytic import (  # noqa: E402
    FiniteTask, Kind, certify, converge_analytic, judge, select_criterion,
)
from rsi.bools import TARGETS_BOOL, eval_bool, truth_rows  # noqa: E402
from rsi.closure import MacroSet, closure  # noqa: E402
from experiments.search_matrix import build_task  # noqa: E402

BASE = ("arg0",)
BOX_BINOPS, BOX_UNOPS = ("and", "or"), ("not",)
LADDER = (
    MacroSet(("arg0",), ("and",), 1),
    MacroSet(("arg0", "arg1"), ("and",), 1),
    MacroSet(("arg0", "arg1"), ("and", "or"), 1),
    MacroSet(("arg0", "arg1"), ("and", "or"), 1, unops=("not",)),
    MacroSet(("arg0", "arg1"), ("and", "or"), 2, unops=("not",)),
)

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def bool_task(name: str) -> FiniteTask:
    """有限域任务：域 = 全部 4 行，oracle = 目标程序的真值表（与 oracle 独立于被测程序）。"""
    target = TARGETS_BOOL[name]
    return FiniteTask(name, tuple(truth_rows()),
                      lambda pt, p=target: eval_bool(p, pt))


def dep_closure(rel_paths) -> set:
    """静态追踪项目内相对 import 的闭包（模块名集合）。"""
    seen, stack = set(), [Path(ROOT) / p for p in rel_paths]
    while stack:
        p = stack.pop()
        if not p.exists() or p.stem in seen:
            continue
        seen.add(p.stem)
        for node in ast.walk(ast.parse(p.read_text())):
            mod = None
            if isinstance(node, ast.ImportFrom):
                mod = node.module
                if node.level:
                    stack.append(Path(ROOT) / "rsi" / f"{mod.split('.')[0]}.py")
                    continue
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.startswith("rsi."):
                        stack.append(Path(ROOT) / "rsi" / f"{a.name.split('.')[1]}.py")
            if mod and mod.startswith("rsi."):
                stack.append(Path(ROOT) / "rsi" / f"{mod.split('.')[1]}.py")
    return seen


def imports_gate(path: Path) -> bool:
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any("gate" in a.name for a in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if node.module and "gate" in node.module:
                return True
    return False


def main():
    print("=" * 100)
    print("解析式判据：有限域全枚举（判据见文件头，预先注册）")
    print("=" * 100)

    # ---- 判据 5：三支域判定
    print("\n判据 5 · 适用范围自动判定")
    sel = {n: select_criterion(bool_task(n)) for n in ("B_and", "B_or", "B_not")}
    for n, s in sel.items():
        print(f"  {n:<8}→ {s.describe()}")
    ok_bool = all(s.kind is Kind.ANALYTIC for s in sel.values())
    int_sel = {}
    for t in ("T1_mul", "T2_shift", "T3_deep"):
        a, _ = build_task(t)
        int_sel[t] = select_criterion(a)
        print(f"  {t:<8}→ {int_sel[t].describe()}")
    ok_int = all(s.kind is Kind.STATISTICAL for s in int_sel.values())

    class _Thin:                     # 4 条样本、无域声明：Anchor 本身不允许构造，故造探针
        fixtures = tuple((i, 0) for i in range(4))

    thin = select_criterion(_Thin())
    print(f"  4 样本无域 → {thin.describe()}")
    check("判据 5：三支都被真实对象命中", ok_bool and ok_int and thin.kind is Kind.NONE,
          f"analytic={ok_bool} statistical={ok_int} none={thin.kind is Kind.NONE}")

    # ---- 判据 1：收敛 + 证书
    print("\n判据 1 · 布尔族上收敛并出证书")
    print(f"  {'任务':<8}{'收敛':>6}{'层级':>6}{'总查询':>8}{'证书 digest':>20}")
    print("  " + "-" * 48)
    certs = {}
    for n in ("B_and", "B_or", "B_not"):
        t = bool_task(n)
        res = converge_analytic(t, LADDER, eval_bool, closure, BASE)
        certs[n] = res.certificate
        dig = res.certificate.digest if res.certificate else "—"
        print(f"  {n:<8}{('是' if res.converged else '否'):>6}{res.level:>6}"
              f"{res.total_queries:>8}{dig:>20}")
    check("判据 1：三项都收敛并出证书", all(c is not None for c in certs.values()))

    # ---- 判据 2：零抽样误差
    print("\n判据 2 · 零抽样误差（确定性 + mismatch 精确）")
    t_or = bool_task("B_or")
    c1, v1 = certify(t_or, ["arg0", "arg1", "or"], eval_bool)
    c2, v2 = certify(t_or, ["arg0", "arg1", "or"], eval_bool)
    check("正确程序判等", c1 is not None and v1.equivalent)
    check("同一程序两次判定 bit-identical（无随机源）",
          c1 is not None and c2 is not None and c1.digest == c2.digest,
          f"{c1.digest if c1 else '—'}")

    # 错 1 个点：¬(x∧y) 在 B_and 上 4 个点全错；用 x∧y 在 B_or 上错 2 个点
    bad, vb = certify(t_or, ["arg0", "arg1", "and"], eval_bool)
    check("错误程序必须判不等（不允许'碰巧匹配'）", bad is None)
    check("mismatch 精确到行", vb.mismatches == ((0, 1), (1, 0)), f"{vb.mismatches}")
    # 只在 1 个点上错：x∧(y∨¬y) 恒等 x，在 B_or 上错 2 点；构造只错 1 点的：
    # (x∨y) 的 3/4 正确版：¬x∧y ... 直接用混合任务验证 1 点之差
    mixed = FiniteTask("B_or_mixed1", tuple(truth_rows()),
                       lambda pt: 1 if pt == (0, 0) else eval_bool(["arg0", "arg1", "or"], pt))
    one, vone = certify(mixed, ["arg0", "arg1", "or"], eval_bool)
    check("仅 1 个点不同也必须判不等", one is None and len(vone.mismatches) == 1,
          f"{vone.mismatches}")

    # ---- 判据 3：成本
    print("\n判据 3 · 成本（单候选 = 下界 4，不早退）")
    t_and = bool_task("B_and")
    cands = closure(LADDER[1], BASE)
    per = {len(judge(t_and, c, eval_bool).mismatches) for c in cands}
    qs = {judge(t_and, c, eval_bool).queries for c in cands}
    check("每个候选查询数恒 = |D| = 4", qs == {4}, f"candidates={len(cands)} queries={sorted(qs)}")
    res = converge_analytic(t_and, LADDER, eval_bool, closure, BASE)
    expect = sum(tr["queries"] for tr in res.trace)
    check("总查询 = 各层 4×候选数 之和", res.total_queries == expect,
          f"{res.total_queries} = {[tr['queries'] for tr in res.trace]}")

    # ---- 判据 4：不混淆
    print("\n判据 4 · 与统计门控不混淆")
    check("rsi/analytic.py 不 import gate",
          not imports_gate(ROOT / "rsi" / "analytic.py"))
    check("本脚本不 import gate", not imports_gate(Path(__file__)))
    # 主进程会加载 rsi.gate —— 那是整数族 build_task 经 experiments 带进来的，
    # 而 rsi/__init__.py 又 eager import 了 gate，所以"运行时 sys.modules"无法区分来源。
    # 正确的仪器是静态依赖闭包：判据路径只允许依赖 {analytic, bools, closure, dsl}，不含 gate。
    deps = dep_closure(["rsi/analytic.py", "rsi/bools.py", "rsi/closure.py"])
    check("判据路径的静态依赖闭包不含 gate", "gate" not in deps, f"{sorted(deps)}")
    check("判据路径不依赖 engine（不借道门控/两阶段）", "engine" not in deps)

    print("\n" + "=" * 100)
    print(f"解析式判据：{len(PASS)} 通过 / {len(FAIL)} 失败")
    if FAIL:
        print("失败项：" + ", ".join(FAIL))
    print("=" * 100)
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
