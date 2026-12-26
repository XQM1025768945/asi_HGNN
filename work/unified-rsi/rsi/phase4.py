"""半 Phase 4：系统在**人给的算子类型边界内**自己决定加哪个算子，并按判据验收。

与 Phase 3 的区别（必须说清，否则会被读成"系统发明了动作"）：

  Phase 3：人给**固定的扩集阶梯**（加 argK / 加算子 / 加深一步），系统只在阶梯上走。
  半 Phase 4：人给**算子类型边界**（允许 append / replace、允许哪些 operand 与 binop），
             **加哪一个由系统定**，且每个新算子必须过判据才能进搜索空间。

仍然不是"发现机制的自我扩展"：类型边界、判据、验收流程都还是人给的。
"""
from dataclasses import dataclass, field
from itertools import product
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from .dsl import eval_program
from .gate import gate
from .closure import MacroSet, legal
from .weighted_anchor import check_weight_alignment


# ---------------------------------------------------------------- 边界（人给）
@dataclass(frozen=True)
class OpBoundary:
    """人给的算子**类型**边界。系统只能在边界内挑具体算子。"""
    kinds: Tuple[str, ...] = ("append",)          # append / replace
    operands: Tuple[str, ...] = ("arg0", "arg1")
    binops: Tuple[str, ...] = ("add", "mul")

    def all_ops(self) -> List["Op"]:
        out = []
        for kind in self.kinds:
            ops_ = self.operands if kind == "append" else ("-",)
            for operand, binop in product(ops_, self.binops):
                out.append(Op(kind, operand, binop))
        return out

    def allows(self, op: "Op") -> bool:
        return (op.kind in self.kinds and op.binop in self.binops
                and (op.kind != "append" or op.operand in self.operands))

    def describe(self) -> str:
        o = ",".join(self.operands) if "append" in self.kinds else "-"
        return f"kinds={{{','.join(self.kinds)}}} operand={{{o}}} binop={{{','.join(self.binops)}}}"


@dataclass(frozen=True)
class Op:
    kind: str          # append：尾部追加 (operand, binop)；replace：换掉最后一个二元算子
    operand: str
    binop: str

    def label(self) -> str:
        return f"{self.kind}({self.operand},{self.binop})" if self.kind == "append" \
            else f"replace(={self.binop})"


def apply_op(state: Sequence[str], op: Op, max_len: int = 9) -> Optional[List[str]]:
    base = list(state)
    if op.kind == "append":
        if len(base) + 2 > max_len:
            return None
        return base + [op.operand, op.binop]
    if op.kind == "replace":
        idx = [i for i, t in enumerate(base) if t in ("add", "mul", "sub")]
        if not idx:
            return None
        cand = list(base)
        cand[idx[-1]] = op.binop
        return cand if cand != base else None
    return None


def _classify(states: Sequence[Sequence[str]]) -> MacroSet:
    toks = {t for s in states for t in s}
    return MacroSet(operands=tuple(t for t in ("arg0", "arg1") if t in toks),
                    binops=tuple(t for t in ("add", "mul", "sub") if t in toks),
                    unops=tuple(t for t in ("not", "neg") if t in toks), depth=1)


def reachable(base: Sequence[str], ops: Set[Op], depth: int,
              max_len: int = 9) -> List[List[str]]:
    """从 base 出发、只用已注册算子、depth 步内的全部**栈合法**状态（含 base）。"""
    frontier, seen = [list(base)], {tuple(base)}
    order = [list(base)]
    for _ in range(depth):
        nxt = []
        for st in frontier:
            for op in sorted(ops, key=lambda o: o.label()):
                cand = apply_op(st, op, max_len)
                if cand is None or tuple(cand) in seen:
                    continue
                if not legal(cand, _classify([cand])):
                    continue
                seen.add(tuple(cand))
                nxt.append(cand)
                order.append(cand)
        frontier = nxt
    return order


def best_of(anchor, run_fn: Callable, states: Sequence[Sequence[str]],
            check_argmax: bool = True):
    """返回 (mean, state, per_fixture_scores, fixture_evals)。平局取先到者，确定性。

    **引擎不变量（§24.4 前提 a）**：返回值必须是这批状态的 argmax。
    `new_only` 开/关的等价性依赖它；若将来有人把 cur 改成"随机采一个 known 状态"
    （例如为分配 α），等价性会静默破坏而代码不报错。这里就地断言，代价是一次 min()。
    """
    best = (-1.0, None, None)
    evals = 0
    seen = []
    for st in states:
        scores = anchor.evaluate(run_fn, st)
        evals += len(scores)
        mean = sum(scores) / len(scores)
        seen.append(mean)
        if mean > best[0]:
            best = (mean, list(st), scores)
    if check_argmax and seen:
        top = max(seen)
        if abs(top - best[0]) > 1e-9:
            raise AssertionError(
                f"best_of 返回值不是 argmax：best={best[0]!r} max={top!r}（§24.4 前提 a 被破坏）")
    return best[0], best[1], best[2], evals


def _verify_cur_argmax(anchor, run_fn, states, cur_score, tol: float = 1e-9):
    """§24.4 前提 a 的显式检查：cur 必须是这批状态的 argmax。

    `new_only` 开/关的等价性依赖它。默认关闭（要多跑一遍 fixture）；测试里打开。
    """
    top = None
    for st in states:
        scores = anchor.evaluate(run_fn, st)
        m = sum(scores) / len(scores)
        if top is None or m > top:
            top = m
    if top is not None and abs(top - cur_score) > tol:
        raise AssertionError(
            f"cur_score {cur_score!r} != argmax(known) {top!r}（§24.4 前提 a 被破坏："
            f"new_only 等价性失效）")


# ---------------------------------------------------------------- 验收
def _estimate_round_cost(anchor, base, ops, boundary, depth, known_set, new_only) -> int:
    """D+1 视野下一整轮的成本估算（只数状态，不做 fixture 评估）。"""
    n_new = 0
    for cand_op in boundary.all_ops():
        if cand_op in ops or not boundary.allows(cand_op):
            continue
        states = reachable(base, ops | {cand_op}, depth)
        n_new += (len([s for s in states if tuple(s) not in known_set]) if new_only
                  else len(states))
    return n_new * len(anchor.fixtures)


@dataclass
class OpAttempt:
    op: str
    best_score: float
    delta: float
    p_value: float
    gate_ok: bool
    weight_ok: bool
    accepted: bool
    reason: str
    state: Optional[List[str]] = None
    evals: int = 0


@dataclass
class Phase4Result:
    converged: bool
    ops: List[str]
    trace: List[OpAttempt] = field(default_factory=list)
    fixture_evals: int = 0
    final_score: float = 0.0
    final_state: Optional[List[str]] = None
    stopped: Optional[str] = None


def run_phase4(anchor, run_fn: Callable = eval_program,
               base: Sequence[str] = ("arg0", "arg1", "add"),
               boundary: OpBoundary = OpBoundary(),
               lookahead: int = 1, alpha: float = 0.05 / 30,
               min_delta: float = 0.01, seed: int = 0,
               weight_anchor=None, weight_run_fn: Optional[Callable] = None,
               max_ops: int = 6, ledger=None, new_only: bool = True,
               expand_on_stall: bool = False, max_lookahead: int = 2,
               eval_budget: int = 8000, strict_invariants: bool = False) -> Phase4Result:
    """视野扩展（方向 B）的三条定义，必须先写清再实现：

    定义 A｜有效算子 = 候选算子在当前视野下通过 **AND 验收**（Gate ∧ 权重）并进入 ops。
             "本轮无有效算子" = 一轮全枚举结束后 ops 没有增加。
    定义 B｜粒度 = **一整轮全枚举**（边界内所有未注册候选各评估一次），不是候选评估数。
             因为枚举是确定性的且穷尽，"连续 N 轮无有效算子"在 N≥2 时必然重复同一结果
             —— 空转。所以 stall 阈值取 **1 轮**，不取 5 轮（这是对"连续 5 次"的具体修正）。
    定义 C｜预算交接：先估 D+1 下一整轮的成本（新状态数 × fixture 数），
             剩余预算不足则不扩，`stopped="budget_insufficient_for_expansion"`。
    """
    """系统自己挑算子：每轮枚举"候选算子 → 可达最好状态 → Gate ∧ 权重验收"。

    判据（§16.5 补丁）：accepted_op = Gate.pass AND weight.pass（无权重 anchor 时退化为 Gate，
    这一退化会被记在 trace.reason 里，不许静默）。
    """
    ops: Set[Op] = {Op("append", "arg0", "add")}          # M₀：人给的起点
    depth = lookahead
    cur_score, cur_state, cur_scores, evals = best_of(anchor, run_fn, reachable(base, ops, lookahead))
    if strict_invariants:
        _verify_cur_argmax(anchor, run_fn, reachable(base, ops, lookahead), cur_score)
    trace: List[OpAttempt] = []
    total = evals
    round_no = 0

    while len(ops) < max_ops:
        round_no += 1
        if cur_score >= 1.0:
            return Phase4Result(True, [o.label() for o in sorted(ops, key=lambda o: o.label())],
                                trace, total, cur_score, cur_state)
        known = reachable(base, ops, depth)
        if strict_invariants:
            _verify_cur_argmax(anchor, run_fn, known, cur_score)
        known_set = {tuple(s) for s in known}
        gained = False
        for cand_op in boundary.all_ops():
            if cand_op in ops or not boundary.allows(cand_op):
                continue
            states = reachable(base, ops | {cand_op}, depth)
            novel = [s for s in states if tuple(s) not in known_set] if new_only else list(states)
            if not novel:
                trace.append(OpAttempt(cand_op.label(), cur_score, 0.0, 1.0, False,
                                       False, False, "no_new_state"))
                continue
            b_score, b_state, b_scores, e = best_of(anchor, run_fn, novel)
            total += e
            verdict = gate(cur_scores, b_scores, alpha=alpha, min_delta=min_delta,
                           seed=seed + round_no * 100 + len(trace))
            weight_ok, weight_reason = True, "no_weight_anchor"
            if weight_anchor is not None:
                sig, detail = check_weight_alignment(
                    weight_anchor, weight_run_fn or run_fn, b_state)
                weight_ok = (sig == "aligned")
                weight_reason = sig if not weight_ok else "aligned"
            accepted = bool(verdict.accepted and weight_ok)
            reason = verdict.reason
            if verdict.accepted and not weight_ok:
                reason = f"gate_ok_but_{weight_reason}"
            attempt = OpAttempt(cand_op.label(), b_score, verdict.delta,
                                verdict.p_value, verdict.accepted, weight_ok,
                                accepted, reason, b_state, e)
            trace.append(attempt)
            if ledger is not None:
                ledger.append({"event": "phase4_op_attempt", "round": round_no,
                               "op": attempt.op, "accepted": accepted,
                               "gate_reason": verdict.reason,
                               "weight": weight_reason,
                               "best_score": round(b_score, 4),
                               "delta": round(verdict.delta, 6)})
            if accepted:
                ops.add(cand_op)
                cur_score, cur_state, cur_scores = b_score, b_state, b_scores
                gained = True
                break                     # 一次只加一个算子
        if not gained:
            if expand_on_stall and depth < max_lookahead:
                est = _estimate_round_cost(anchor, base, ops, boundary, depth + 1,
                                          known_set, new_only)
                if total + est > eval_budget:
                    if ledger is not None:
                        ledger.append({"event": "phase4_budget_refused", "round": round_no,
                                       "depth": depth, "est": est, "spent": total})
                    return Phase4Result(
                        False, [o.label() for o in sorted(ops, key=lambda o: o.label())],
                        trace, total, cur_score, cur_state,
                        stopped="budget_insufficient_for_expansion")
                depth += 1
                if ledger is not None:
                    ledger.append({"event": "phase4_D_expansion", "round": round_no,
                                   "from": depth - 1, "to": depth, "est_cost": est,
                                   "spent": total})
                continue                      # 同一轮不重复记账，直接进入下一轮新视野
            return Phase4Result(False, [o.label() for o in sorted(ops, key=lambda o: o.label())],
                                trace, total, cur_score, cur_state, stopped="no_op_passes")
    return Phase4Result(cur_score >= 1.0,
                        [o.label() for o in sorted(ops, key=lambda o: o.label())],
                        trace, total, cur_score, cur_state, stopped="max_ops")
