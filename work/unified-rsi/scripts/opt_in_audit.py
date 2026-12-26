#!/usr/bin/env python3
"""T=64 的约束力：大域 opt-in 必须可审计、默认关闭、且只对声明域开放。

预注册判据（写于运行之前，见 EVIDENCE §17.2）：

  1. 默认拒绝：allow 不显式为 True → not_allowed_by_default
  2. 必须写理由：allow=True 但 reason 为空 → missing_reason
  3. 反推域不许 opt-in：无声明域的 task → inferred_domain_rejected
  4. 必须可审计：不给 ledger → not_auditable（无审计的 opt-in 不算通过）
  5. 合规 opt-in → 返回 analytic，且 ledger 里有 opt_in 记录（重读文件仍在）
  6. |D| ≤ T 时不能 opt-in（not_too_large）—— opt-in 只对超阈有意义
  7. 约束力：|D| 从 65 到 4096 的声明域，select_criterion 一律 TOO_LARGE（不静默全枚举）
"""
import json
import sys
import tempfile
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi.analytic import (  # noqa: E402
    ENUM_MAX_DEFAULT, FiniteTask, Kind, OptInError, opt_in_large_domain, select_criterion,
)
from rsi.ledger import Ledger  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def big_task(k: int) -> FiniteTask:
    dom = tuple(product(range(k), range(k)))
    return FiniteTask(f"grid{k}x{k}", dom, lambda pt: pt[0] + pt[1])


def expect_code(fn, code):
    try:
        fn()
    except OptInError as e:
        return e.code == code, e.code
    return False, "no_error"


def main():
    print("=" * 96)
    print(f"大域 opt-in 审计（T={ENUM_MAX_DEFAULT}，判据见文件头）")
    print("=" * 96)
    sel = select_criterion(big_task(10))          # |D|=100 > 64
    print(f"  |D|=100 → {sel.describe()}")

    ok, code = expect_code(lambda: opt_in_large_domain(big_task(10), "因为要确定性",
                                                       ledger=None, allow=False),
                           "not_allowed_by_default")
    check("判据 1：默认拒绝", ok, code)

    ok, code = expect_code(lambda: opt_in_large_domain(big_task(10), "   ",
                                                       ledger=Ledger(tempfile.mktemp()),
                                                       allow=True),
                           "missing_reason")
    check("判据 2：空理由拒绝", ok, code)

    thin = type("Thin", (), {"task_id": "thin", "fixtures": tuple((i, 0) for i in range(80))})()
    ok, code = expect_code(lambda: opt_in_large_domain(thin, "想试",
                                                       ledger=Ledger(tempfile.mktemp()),
                                                       allow=True),
                           "inferred_domain_rejected")
    check("判据 3：无声明域（只能靠反推）拒绝", ok, code)

    ok, code = expect_code(lambda: opt_in_large_domain(big_task(10), "要确定性",
                                                       ledger=None, allow=True),
                           "not_auditable")
    check("判据 4：无 ledger 拒绝", ok, code)

    ok, code = expect_code(lambda: opt_in_large_domain(big_task(6), "要确定性",  # |D|=36 ≤ 64
                                                       ledger=Ledger(tempfile.mktemp()),
                                                       allow=True),
                           "not_too_large")
    check("判据 6：|D| ≤ T 时无需也不能 opt-in", ok, code)

    print("\n判据 5 · 合规 opt-in 留痕")
    path = Path(tempfile.mkdtemp()) / "ledger.jsonl"
    led = Ledger(path)
    sel2 = opt_in_large_domain(big_task(10), "该任务域只有 100 点，全枚举需 100 次求值（<1ms）",
                               ledger=led, allow=True)
    check("返回 analytic（带审计说明）", sel2.kind is Kind.ANALYTIC, sel2.describe())
    entries = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    rec = entries[-1] if entries else {}
    check("ledger 落盘且含 opt_in / reason / domain_size / threshold / task_id",
          rec.get("opt_in") is True and rec.get("domain_size") == 100
          and rec.get("threshold") == ENUM_MAX_DEFAULT and rec.get("task_id") == "grid10x10"
          and "100 点" in rec.get("reason", ""), json.dumps(rec, ensure_ascii=False)[:100])

    print("\n判据 7 · T 的约束力（声明域从 65 到 4096 一律 too_large）")
    sizes = {65: None, 128: 16, 256: 16, 1024: 32, 4096: 64}
    kinds = {}
    for d, k in sizes.items():
        t = FiniteTask(f"d{d}", tuple(product(range(d), repeat=1)), lambda pt: pt[0])
        kinds[d] = select_criterion(t).kind.value
        assert len(t.domain) == d
    check("全部 too_large，无例外", set(kinds.values()) == {"too_large"}, str(kinds))

    print("\n" + "=" * 96)
    print(f"opt-in 审计：{len(PASS)} 通过 / {len(FAIL)} 失败")
    if FAIL:
        print("失败项：" + ", ".join(FAIL))
    print("=" * 96)
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
