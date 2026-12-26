#!/usr/bin/env python3
"""证书闭环的最后一环：独立验证器 verify_certificate(cert, task, run_fn)。

问题：上一轮的证书只是"输出格式"（task_id, 程序, |D|, 输出, sha256），
第三方拿到它无法独立复现，所以"可对账"只是声称。本脚本把验证做成可测的东西。

预注册判据（写于运行之前，见 EVIDENCE §16.1）：

  1. 已签发证书验证通过：3/3 布尔任务
  2. 篡改证书任一字段 → 拒绝，且原因码正确（不许只返回 False 不说哪里错）
  3. 篡改任务 → 拒绝：同尺寸改一个输入点 → domain_mismatch；改 oracle → not_equal
  4. 跨任务重放 → 拒绝（B_or 的证书拿去验 B_and）
  5. 验证器不读发现过程状态：函数体引用的全局名不含 gate/engine/closure/judge/certify
  6. provenance 门：反推域上签发的证书默认不算证书；显式放宽才通过
  7. 独立加载：把 cert_verifier.py 单独当文件加载（不 import rsi 任何东西）仍能验证证书
  8. 依赖方向单向：cert_verifier 的静态闭包 = 它自己；analytic 才依赖它
  9. 维度（shape）：1 维 3 点 与 2 维 2×2 的 |D| 分别 3/4，shape 必须进入 hash 与校验
"""
import ast
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rsi.analytic import (  # noqa: E402
    PROVENANCE_INFERRED, Certificate, FiniteTask, certify, verify_certificate,
)
from rsi.bools import TARGETS_BOOL, eval_bool, truth_rows  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def bool_task(name: str) -> FiniteTask:
    target = TARGETS_BOOL[name]
    return FiniteTask(name, tuple(truth_rows()), lambda pt, p=target: eval_bool(p, pt))


def dep_closure(rel_paths) -> set:
    """静态追踪项目内相对 import 的闭包（模块名集合）。"""
    seen, stack = set(), [ROOT / p for p in rel_paths]
    while stack:
        p = stack.pop()
        if not p.exists() or p.stem in seen:
            continue
        seen.add(p.stem)
        for node in ast.walk(ast.parse(p.read_text())):
            mod = None
            if isinstance(node, ast.ImportFrom) and node.module:
                mod = node.module
                if node.level:                     # 相对 import（from .x import y）
                    stack.append(ROOT / "rsi" / f"{mod.split('.')[0]}.py")
                    continue
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.startswith("rsi."):
                        stack.append(ROOT / "rsi" / f"{a.name.split('.')[1]}.py")
            if mod and mod.startswith("rsi."):
                stack.append(ROOT / "rsi" / f"{mod.split('.')[1]}.py")
    return seen


def main():
    print("=" * 96)
    print("证书独立验证器（判据见文件头，预先注册）")
    print("=" * 96)

    # ---- 判据 1：正向
    print("\n判据 1 · 已签发证书必须验证通过")
    certs = {}
    for n in ("B_and", "B_or", "B_not"):
        t = bool_task(n)
        cert, _ = certify(t, TARGETS_BOOL[n], eval_bool)
        ok, why = verify_certificate(cert, t, eval_bool)
        certs[n] = (cert, t)
        print(f"  {n:<8}verify={ok} reason={why}")
    check("3/3 签发证书验证通过", all(verify_certificate(c, t, eval_bool) == (True, "ok")
                                     for c, t in certs.values()))

    # ---- 判据 2：篡改证书字段
    print("\n判据 2 · 篡改证书任一字段必须拒绝且原因码正确")
    cert, task = certs["B_or"]
    mutations = {
        "task_id": (replace(cert, task_id="B_and"), "task_mismatch"),
        "program": (replace(cert, program=("arg0", "arg1", "and")), "replay_mismatch"),
        "domain_size": (replace(cert, domain_size=3), "domain_mismatch"),
        "outputs": (replace(cert, outputs=(0, 0, 0, 0)), "replay_mismatch"),
        "digest": (replace(cert, digest="0" * 16), "digest_mismatch"),
        "domain_hash": (replace(cert, domain_hash="0" * 16), "domain_mismatch"),
    }
    for field_name, (bad, want) in mutations.items():
        ok, why = verify_certificate(bad, task, eval_bool)
        check(f"篡改 {field_name:<12}→ 拒绝（{want}）", (not ok) and why == want, f"reason={why}")

    # ---- 判据 3：篡改任务
    print("\n判据 3 · 篡改任务必须拒绝")
    t_or = bool_task("B_or")
    swapped = replace(t_or, domain=((0, 0), (0, 1), (1, 0), (1, 2)))   # 同尺寸，改一个输入点
    ok, why = verify_certificate(cert, swapped, eval_bool)
    check("同尺寸改一个输入点 → domain_mismatch", (not ok) and why == "domain_mismatch", why)

    class Lying(FiniteTask):
        pass

    lying = FiniteTask("B_or", t_or.domain, lambda pt: 1)              # oracle 说恒真
    ok, why = verify_certificate(cert, lying, eval_bool)
    check("改 oracle（域不变）→ not_equal", (not ok) and why == "not_equal", why)

    # ---- 判据 4：跨任务重放
    print("\n判据 4 · 跨任务重放必须拒绝")
    cert_and, _ = certs["B_and"]
    ok, why = verify_certificate(cert_and, bool_task("B_or"), eval_bool)
    check("B_and 的证书验 B_or → task_mismatch", (not ok) and why == "task_mismatch", why)

    # ---- 判据 5：验证器不读发现状态
    print("\n判据 5 · 验证器只依赖 (cert, task, run_fn)")
    forbidden = {"gate", "engine", "closure", "judge", "certify", "converge_analytic",
                 "select_criterion", "random", "time", "os", "globals"}
    tree = ast.parse((ROOT / "rsi" / "cert_verifier.py").read_text())
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "verify_certificate")
    names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)} | \
            {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
    leaked = names & forbidden
    check("函数体引用的名字不含发现/门控状态", not leaked, f"leaked={sorted(leaked) or '无'}")
    args = [a.arg for a in fn.args.args]
    check("签名恰为 (cert, task, run_fn, require_declared)", args ==
          ["cert", "task", "run_fn", "require_declared"], str(args))

    # ---- 判据 6：provenance 门
    print("\n判据 6 · 反推域证书默认不算证书")
    t_and = bool_task("B_and")
    inf_cert, _ = certify(t_and, TARGETS_BOOL["B_and"], eval_bool, provenance=PROVENANCE_INFERRED)
    ok1, why1 = verify_certificate(inf_cert, t_and, eval_bool)
    ok2, why2 = verify_certificate(inf_cert, t_and, eval_bool, require_declared=False)
    check("inferred 证书默认被拒（provenance_rejected）", (not ok1) and why1 == "provenance_rejected", why1)
    check("显式 require_declared=False 时才通过", ok2 and why2 == "ok", why2)

    # ---- 判据 7：独立加载
    print("\n判据 7 · 把 cert_verifier.py 当独立文件加载，仍能验证证书")
    import importlib.util
    spec = importlib.util.spec_from_file_location("cv_standalone",
                                                  ROOT / "rsi" / "cert_verifier.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ok7 = all(mod.verify_certificate(c, t, eval_bool) == (True, "ok")
              for c, t in certs.values())
    bad7, why7 = mod.verify_certificate(replace(cert, digest="0" * 16), task, eval_bool)
    check("独立模块验证 3/3 通过，篡改仍被拒", ok7 and (not bad7) and why7 == "digest_mismatch",
          f"standalone={ok7} tampered={why7}")
    check("独立模块的 __dict__ 里没有 rsi 的任何东西",
          not [k for k in sys.modules if False] and
          not any(str(getattr(v, "__module__", "")).startswith("rsi")
                  for v in vars(mod).values() if callable(v)))

    # ---- 判据 8：依赖方向
    print("\n判据 8 · 依赖方向单向（签发器 → 验证器）")
    deps_v = dep_closure(["rsi/cert_verifier.py"])
    deps_a = dep_closure(["rsi/analytic.py"])
    check("cert_verifier 的静态闭包只有它自己", deps_v == {"cert_verifier"}, str(sorted(deps_v)))
    check("analytic 依赖 cert_verifier（方向正确）", "cert_verifier" in deps_a, str(sorted(deps_a)))
    check("验证器不依赖 analytic（不可反向）", "analytic" not in deps_v)

    # ---- 判据 9：维度
    print("\n判据 9 · 维度（shape）进入 hash 与校验")
    t1d = FiniteTask("one_dim3", ((1,), (2,), (3,)), lambda pt: pt[0])
    t2d = FiniteTask("two_dim4", ((1, 1), (1, 2), (2, 1), (2, 2)), lambda pt: pt[0] * pt[1])
    sh1 = mod.shape_of(t1d)
    sh2 = mod.shape_of(t2d)
    check("1 维 3 点 → shape=(1,(3,))", sh1 == (1, (3,)), str(sh1))
    check("2 维 2×2 → shape=(2,(2,2))", sh2 == (2, (2, 2)), str(sh2))
    check("shape 进入 domain_hash（两域 hash 不同）",
          mod.hash_domain(t1d) != mod.hash_domain(t2d))
    c1, _ = certify(t1d, ["arg0"], lambda p, i: i[0])
    check("证书带 shape=", tuple(c1.shape) == (1, (3,)), str(c1.shape))
    lied = replace(c1, shape=(2, (2, 2)))
    ok9, why9 = mod.verify_certificate(lied, t1d, lambda p, i: i[0])
    check("谎报 shape → domain_mismatch", (not ok9) and why9 == "domain_mismatch", why9)

    print("\n" + "=" * 96)
    print(f"证书验证器：{len(PASS)} 通过 / {len(FAIL)} 失败")
    if FAIL:
        print("失败项：" + ", ".join(FAIL))
    print("=" * 96)
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
