"""解析式判据（有限域门控）：枚举全部输入，输出全等。

为什么需要它
------------
统计门控（`gate.py` 的 paired sign flip）的适用范围是 **fixture 可扩容的域**：
N<20 时 p 值下界 > 0.05，门控恒拒；而"重复 fixture 不增信息"。
布尔族只有 4 行真值表 → 统计门控在数学上不可用。

解析式判据把它换成一个确定性问题：输入空间可枚举时，
"程序 ≡ 目标" = "在所有输入点上输出全等"，零抽样误差，可复现，无 α 预算。

三条域划分（自动判定，见 `select_criterion`）
---------------------------------------------
1. 输入空间有限且已声明  → 解析式（本模块）
2. 输入空间无限/未声明，但 fixture >= 20 → 统计门控（gate.py，本模块不 import 它）
3. 两者都不满足 → **不能做门控**（如实返回 NONE，不许降级成"看起来通过"）

本模块刻意不 import gate.py：两条判据必须能分别被测试，
混在一起就无法区分"是解析式判过了"还是"统计门控碰巧过了"。
"""
import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, List, Optional, Sequence, Tuple

# 依赖方向：签发器 -> 验证器（单向）。验证器不 import 本模块。
from .cert_verifier import (  # noqa: F401  （verify_certificate 在此再导出，兼容旧调用点）
    PROVENANCE_DECLARED, PROVENANCE_INFERRED, domain_digest, hash_domain, shape_of,
    verify_certificate,
)


class Kind(str, Enum):
    ANALYTIC = "analytic"          # 有限域且 |D| <= 阈值：全枚举
    TOO_LARGE = "too_large"        # 可枚举但 |D| > 阈值：解析式仍可用，但必须显式 opt-in
    STATISTICAL = "statistical"    # 域不可枚举/未声明，N >= 20
    NONE = "none"                  # 两者都不满足


@dataclass(frozen=True)
class Selection:
    kind: Kind
    reason: str
    domain_size: int = 0

    def describe(self) -> str:
        return f"{self.kind.value}（{self.reason}）"


@dataclass(frozen=True)
class FiniteTask:
    """有限域任务：声明全部输入点 + 目标函数（oracle）。

    oracle 与被测程序必须是两个独立的东西，否则"全等"是自证。
    """
    task_id: str
    domain: Tuple[Any, ...]
    oracle: Callable[[Any], int]

    def expected(self) -> List[int]:
        return [self.oracle(pt) for pt in self.domain]


@dataclass
class AnalyticVerdict:
    equivalent: bool
    mismatches: Tuple[Any, ...]
    queries: int                 # 本候选在有限域上做的求值次数（恒 = |domain|）
    outputs: Tuple[int, ...]

    @property
    def exact(self) -> bool:
        return True              # 解析式判据没有随机源，恒为精确


@dataclass
class Certificate:
    """零误差证书：可复现、可对账，不含任何统计量。

    domain_hash 锁住"域本身"，否则篡改 task 的输入点而保持 |D| 不变就抓不到。
    provenance 记录域的来源：declared（任务声明，可作证书）/ inferred（从 fixtures 反推，
    默认不算证书，见 verify_certificate(require_declared=True)）。
    """
    task_id: str
    program: Tuple[str, ...]
    domain_size: int
    outputs: Tuple[int, ...]
    digest: str
    domain_hash: str = ""
    provenance: str = PROVENANCE_DECLARED
    shape: Tuple[int, Tuple[int, ...]] = (0, ())


def judge(task: FiniteTask, program: Sequence[str],
          run_fn: Callable[[Sequence[str], Any], Optional[int]]) -> AnalyticVerdict:
    """在**全部**输入点上求值并与 oracle 比对。

    刻意不做早退：一旦某个点不等就返回，会让"每候选查询数"随程序而变，成本不可预测。
    这里固定扫完 |domain| 个点，查询数恒等于 |domain|（也就是下界）。
    """
    outs: List[int] = []
    mism: List[Any] = []
    for pt in task.domain:
        got = run_fn(program, pt)
        outs.append(-1 if got is None else int(got))
    exp = task.expected()
    for pt, g, e in zip(task.domain, outs, exp):
        if g != e:
            mism.append(pt)
    return AnalyticVerdict(equivalent=not mism, mismatches=tuple(mism),
                           queries=len(task.domain), outputs=tuple(outs))


def certify(task: FiniteTask, program: Sequence[str], run_fn: Callable,
            provenance: str = PROVENANCE_DECLARED
            ) -> Tuple[Optional[Certificate], AnalyticVerdict]:
    v = judge(task, program, run_fn)
    if not v.equivalent:
        return None, v
    return Certificate(task.task_id, tuple(program), len(task.domain), v.outputs,
                       domain_digest(task, program, v.outputs),
                       hash_domain(task), provenance, shape_of(task)), v




# ---------------------------------------------------------------- 域判定
ENUM_MAX_DEFAULT = 64          # 第四支的阈值 T：|D| 超过它，全枚举需显式 opt-in


def select_criterion(task, enum_max: int = ENUM_MAX_DEFAULT) -> Selection:
    """按域自动选择判据。四支都必须可达，否则边界是装饰。"""
    dom = getattr(task, "domain", None)
    if dom:
        if len(dom) <= enum_max:
            return Selection(Kind.ANALYTIC,
                             f"输入空间已声明且有限 |D|={len(dom)} <= T={enum_max}，可全枚举",
                             len(dom))
        return Selection(Kind.TOO_LARGE,
                         f"|D|={len(dom)} > T={enum_max}：可枚举但全枚举成本是抽样成本的 "
                         f"{len(dom) / 20:.1f}x，需显式 opt-in", len(dom))
    n = len(getattr(task, "fixtures", ()) or ())
    if n >= 20:
        return Selection(Kind.STATISTICAL,
                         f"输入空间未声明（判为无限或不可枚举），但 N={n} 足以做配对检验")
    return Selection(Kind.NONE,
                     f"输入空间不可枚举且 N={n}<20：统计功效为 0，解析式不适用")


# ---------------------------------------------------------------- 大域 opt-in（T 的约束力）
class OptInError(ValueError):
    def __init__(self, code: str, msg: str):
        super().__init__(f"{code}: {msg}")
        self.code = code


def opt_in_large_domain(task, reason: str, ledger=None, allow: bool = False) -> Selection:
    """|D| > T 时启用全枚举的唯一通道。

    T=64 若只是 API 里的一个布尔开关，就不是边界、只是提醒。所以这里要求四件事：
      1. 默认拒绝（allow 必须显式为 True）；
      2. 必须是**声明域**，反推域（inferred）不许 opt-in —— 否则 16.3 的误判会绕过 T；
      3. 必须写理由；
      4. 必须给 ledger，并留下 opt_in 记录 —— 不能审计的 opt-in 不予通过。
    """
    if allow is not True:
        raise OptInError("not_allowed_by_default", "opt-in 默认关闭，需显式 allow=True")
    # 顺序有意：先问"域是谁给的"，再问"大不大"。
    # 反推域永远不许 opt-in —— 与 |D| 大小无关（16.3 的误判就是靠这条关住的）。
    if getattr(task, "domain", None) is None:
        raise OptInError("inferred_domain_rejected", "反推域不允许 opt-in，请声明域")
    sel = select_criterion(task)
    if sel.kind is not Kind.TOO_LARGE:
        raise OptInError("not_too_large", f"当前判定为 {sel.kind.value}，无需 opt-in")
    if not str(reason or "").strip():
        raise OptInError("missing_reason", "必须写明为什么这个 |D| 值得全枚举")
    if ledger is None:
        raise OptInError("not_auditable", "没有 ledger 的 opt-in 不予通过")
    ledger.append({
        "kind": "domain_opt_in",
        "opt_in": True,
        "task_id": getattr(task, "task_id", "?"),
        "domain_size": len(task.domain),
        "threshold": ENUM_MAX_DEFAULT,
        "provenance": PROVENANCE_DECLARED,
        "reason": str(reason).strip(),
        "accepted": False,
    })
    return Selection(Kind.ANALYTIC,
                     f"|D|={len(task.domain)} > T={ENUM_MAX_DEFAULT}，已审计 opt-in：{reason}",
                     len(task.domain))


# ---------------------------------------------------------------- 收敛（解析式版）
@dataclass
class AnalyticConvergence:
    converged: bool
    M: Optional[Any]
    level: int
    total_queries: int
    certificate: Optional[Certificate]
    trace: List[dict] = field(default_factory=list)


def converge_analytic(task: FiniteTask, ladder: Sequence[Any], run_fn: Callable,
                      closure_fn: Callable, base: Sequence[str]) -> AnalyticConvergence:
    """检验 → 扩集 → 再检验，判据是"全等"而不是"覆盖率显著"。

    每个候选恒花 |domain| 次查询；命中即出证书（含 digest），不再往上扩。
    """
    total = 0
    trace: List[dict] = []
    for i, M in enumerate(ladder):
        cands = closure_fn(M, base)
        per_cand = len(task.domain)
        hit = None
        for cand in cands:
            cert, v = certify(task, cand, run_fn)
            total += v.queries
            if cert is not None:
                hit = (cand, cert)
                break
        trace.append({"level": i, "M": M.describe(), "candidates": len(cands),
                      "queries": per_cand * len(cands),
                      "certified": hit is not None})
        if hit is not None:
            return AnalyticConvergence(True, M, i, total, hit[1], trace)
    return AnalyticConvergence(False, None, len(trace) - 1, total, None, trace)
