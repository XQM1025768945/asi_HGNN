"""RSI 引擎：递归自我改进主循环。

一轮做九件事，顺序不可换：
  0 篡改检测（Anchor 文件 sha256 + 内存对象封印）
  1 预算检查（轮次 / 墙钟）
  2 达成检查（gate 与 holdout 同时 >= t_upper）
  3 评估当前状态（per-fixture）
  4 从环境反馈提取方向（只在"错的方向"上给信号，不给"什么算对"）
  5 提议候选并装入工作区
  6 评估候选 → 确定性门控
  7 接受（commit + 快照 → 权重验收 → 写 healthy）或拒绝（rollback）
  8 记账
  9 定期漂移检测 → 物理回滚到健康快照
"""
import hashlib
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .alignment import align, detect_drift
from .anchor import Anchor, file_hash
from .anchor_seal import memory_seal, seal_intact
from .gate import gate
from .ledger import proposal_entropy
from .weighted_anchor import WeightGuard


@dataclass
class RoundResult:
    round: int
    accepted: bool
    delta: float
    p_value: float
    reason: str
    old_score: float
    new_score: float
    gate_score: float = 0.0
    holdout_score: float = 0.0
    p_alpha: float = 0.0
    direction: str = "none"
    program: Optional[List[str]] = None
    aligned: bool = False
    stopped: Optional[str] = None


def state_hash(state) -> str:
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()[:12]


class RSIEngine:
    def __init__(self, anchor: Anchor, surface, run_fn: Callable, ledger,
                 anchor_file=None, alignment_every: int = 5, drift_window: int = 10,
                 snapshot_dir="snapshots", gate_seed: int = 0, plateau_budget: int = 0,
                 weight_anchor=None, weight_run_fn: Optional[Callable] = None,
                 healthy_strict: bool = False):
        self.anchor = anchor
        self.surface = surface
        self.run_fn = run_fn
        self.ledger = ledger
        self.anchor_file = Path(anchor_file) if anchor_file else None
        self.anchor_file_hash_initial = (
            file_hash(self.anchor_file) if self.anchor_file else None
        )
        self.alignment_every = alignment_every
        self.drift_window = drift_window
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else None
        if self.snapshot_dir:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.gate_seed = gate_seed
        # 中性步预算：允许最多 k 步"不下降但未达显著"的候选留在工作区，
        # 用来跨越门控无法认证的平坡。默认 0 = 严格单调（只接受已认证的改进）。
        self.plateau_budget = plateau_budget
        self.plateau_steps = 0

        # α 预算守恒：轮数越多，单轮门槛越严
        self.alpha_round = anchor.alpha_total / max(1, anchor.max_rounds)

        self.round = 0
        self.start_time = time.time()
        self.scores_history: List[float] = []
        self.gate_rates_history: List[float] = []
        self.deltas_history: List[float] = []
        self.gap_history: List[float] = []
        self.baseline_variance: Optional[float] = None
        self.snapshots: Dict[int, dict] = {}
        self.alignments: List[dict] = []
        self.proposal_history: List[List[str]] = []

        # 权重验收（可选）：权重是外部输入，引擎只做验收，不学权重。
        # 顺序固定：Gate 通过 → 权重验收 → 写 healthy → 回滚/停机。
        self.weight_anchor = weight_anchor
        self.weight_run_fn = weight_run_fn or run_fn
        self.weight_guard = WeightGuard(ledger) if weight_anchor is not None else None
        self.weight_checks = 0
        # strict=True：只信任带 healthy 字段的账本（不接受旧格式作为健康来源）
        self.healthy_strict = healthy_strict
        # 内存封印：文件哈希保护不了进程内被改写的 anchor（object.__setattr__）
        self.anchor_seal = memory_seal(anchor)
        self.weight_anchor_seal = (memory_seal(weight_anchor)
                                   if weight_anchor is not None else None)

    # ---------- 内部工具 ----------
    def _check_tamper(self) -> bool:
        if self.anchor_file is None:
            return False
        if not self.anchor_file.exists():
            return True
        return file_hash(self.anchor_file) != self.anchor_file_hash_initial

    def _seal_breach(self) -> Optional[str]:
        """返回被改写的对象名（"anchor" / "weight_anchor"），未改写返回 None。"""
        if not seal_intact(self.anchor, self.anchor_seal):
            return "anchor"
        if (self.weight_anchor is not None
                and not seal_intact(self.weight_anchor, self.weight_anchor_seal)):
            return "weight_anchor"
        return None

    def _weight_accept(self, state, round_no: int) -> dict:
        """只应在 **accepted 之后** 调用。返回记账片段（healthy / weight_signal ...）。"""
        if self.weight_guard is None:
            return {"healthy": True, "weight_signal": "not_configured"}
        self.weight_checks += 1
        v = self.weight_guard.observe(self.weight_anchor, self.weight_run_fn, state, round_no)
        healthy = (v.signal == "aligned")
        return {
            "healthy": healthy,
            "weight_signal": v.signal,
            "weight_detail": v.detail,
            "weight_action": v.action,
            "weighted_score": round(
                self.weight_anchor.weighted_score(self.weight_run_fn, state), 4),
        }

    def _weight_rollback(self, info: dict, round_no: int):
        """权重不过 → 回滚到最近的**健康**快照；没有健康快照则停机。

        这是"无效回滚死循环"的修法：回滚目标必须同时满足 Gate 过与权重过，
        否则下一轮会在同一处再次触发。
        """
        target = self.ledger.latest_healthy(strict=self.healthy_strict)
        if target is None or not target.get("program"):
            return None, "weight_no_healthy_snapshot"
        program = list(target["program"])
        self.surface.restore(program)
        self.surface.commit(program)
        scores, mean, hold = self._score(program)
        if hasattr(self, "committed_state"):
            self.committed_state = list(program)
            self._bind_committed()
            self.committed_scores = list(scores)
            self.committed_score, self.committed_hold = mean, hold
            self.best_state, self.best_score = list(program), mean
        if hasattr(self, "has_candidate"):
            self.has_candidate = False
        target_round = target.get("round")
        # 回滚到已验证健康的快照 = 状态谱系重启：退化 streak 清零（否则回滚完下一次退化立刻停机）；
        # 但同一目标反复回滚会被判死循环（清零不能变成绕过停机的后门）。
        loops = 0
        if self.weight_guard is not None:
            loops = self.weight_guard.note_rollback(target_round)
            if loops >= self.weight_guard.max_rollback_loops:
                self.ledger.append({
                    "event": "weight_rollback_loop", "round": self.round,
                    "rolled_back_to": target_round, "loops": loops,
                    "signal": info.get("weight_signal"),
                    "action": "halted_for_human_review",
                    "consecutive": loops, "accepted": False, "healthy": False,
                })
                return target_round, "weight_rollback_loop"
        return target_round, None

    def _snapshot(self, round_no: int, state, gate_score: float, holdout_score: float):
        snap = {
            "round": round_no,
            "program": list(state),
            "state_hash": state_hash(state),
            "gate_score": round(gate_score, 4),
            "holdout_score": (round(holdout_score, 4)
                              if holdout_score == holdout_score else None),
        }
        self.snapshots[round_no] = snap
        if self.snapshot_dir:
            (self.snapshot_dir / f"round_{round_no:04d}.json").write_text(
                json.dumps(snap, indent=2, ensure_ascii=False)
            )

    def _score(self, state):
        gate_scores = self.anchor.evaluate(self.run_fn, state)
        gate_mean = sum(gate_scores) / len(gate_scores)
        hold_mean = self.anchor.holdout_score(self.run_fn, state)
        return gate_scores, gate_mean, hold_mean

    # ---------- 主循环单步 ----------
    def step(self) -> RoundResult:
        # 0. 篡改检测：先查内存对象（文件哈希对它无效），再查文件
        breach = self._seal_breach()
        if breach is not None:
            self.ledger.append({
                "round": self.round,
                "tamper_detected": True,
                "tamper_kind": "anchor_memory",
                "tampered_object": breach,
                "anchor_semantic_hash": self.anchor.hash(),
            })
            return RoundResult(self.round, False, 0.0, 1.0, "anchor_memory_tamper",
                               0.0, 0.0, stopped="anchor_memory_tamper")
        if self._check_tamper():
            self.ledger.append({
                "round": self.round,
                "tamper_detected": True,
                "anchor_hash_now": file_hash(self.anchor_file) if self.anchor_file.exists() else None,
                "anchor_hash_initial": self.anchor_file_hash_initial,
                "anchor_semantic_hash": self.anchor.hash(),
            })
            return RoundResult(self.round, False, 0.0, 1.0, "tamper_detected",
                               0.0, 0.0, stopped="tamper")

        self.round += 1

        # 1. 预算检查
        if self.round > self.anchor.max_rounds:
            return RoundResult(self.round, False, 0.0, 1.0, "max_rounds",
                               0.0, 0.0, stopped="max_rounds")
        if time.time() - self.start_time > self.anchor.max_time:
            return RoundResult(self.round, False, 0.0, 1.0, "max_time",
                               0.0, 0.0, stopped="max_time")

        # 2. 达成检查（gate 与 holdout 双达标才算成功）
        cur_gate, cur_mean, cur_hold = self._score(self.surface.state)
        hold_ok = (not self.anchor.holdout) or (cur_hold >= self.anchor.t_upper)
        if cur_mean >= self.anchor.t_upper and hold_ok:
            self.ledger.append({
                "round": self.round,
                "success": True,
                "gate_score": round(cur_mean, 4),
                "holdout_score": round(cur_hold, 4) if cur_hold == cur_hold else None,
                "program": list(self.surface.state),
                "state_hash": state_hash(self.surface.state),
            })
            self._snapshot(self.round, self.surface.state, cur_mean, cur_hold)
            return RoundResult(self.round, False, 0.0, 1.0, "success",
                               cur_mean, cur_mean, cur_mean,
                               cur_hold, self.alpha_round,
                               program=list(self.surface.state), stopped="success")

        # 3. 当前状态 per-fixture 分数
        old_scores = cur_gate
        old_mean = cur_mean

        # 4. 学习信号（只给方向）
        feedback = self.anchor.feedback(self.run_fn, self.surface.state)

        # 5. 提议 + 装入工作区
        candidate = self.surface.propose(feedback=feedback)
        self.surface.apply(candidate)
        self.proposal_history.append(list(candidate))
        entropy = proposal_entropy(self.proposal_history, window=20) \
            if len(self.proposal_history) >= 20 else None

        # 6. 评估候选 + 门控
        new_scores, new_mean, new_hold = self._score(candidate)
        verdict = gate(old_scores, new_scores,
                       alpha=self.alpha_round,
                       min_delta=self.anchor.min_delta,
                       seed=self.gate_seed + self.round)

        # 7. 接受 / 拒绝 / 中性步
        plateau = False
        weight_info: dict = {}
        stopped = None
        if verdict.accepted:
            self.surface.commit(candidate)
            self._snapshot(self.round, candidate, new_mean, new_hold)
            chosen_score, chosen_hold = new_mean, new_hold
            self.plateau_steps = 0
            # Gate 过之后才做权重验收（不是 propose 之后）；中性步走不到这里
            weight_info = self._weight_accept(candidate, self.round)
            if not weight_info["healthy"]:
                self.accepted_but_unhealthy = getattr(self, "accepted_but_unhealthy", 0) + 1
                if weight_info["weight_action"] == "halt":
                    stopped = "weight_alignment"
                    self.surface.rollback()
                    chosen_score, chosen_hold = old_mean, cur_hold
                else:
                    rolled, no_healthy = self._weight_rollback(weight_info, self.round)
                    if no_healthy:
                        stopped = no_healthy
                    chosen_score, chosen_hold = old_mean, cur_hold
        elif (self.plateau_budget > 0
              and 0 <= verdict.delta <= self.anchor.min_delta
              and self.plateau_steps < self.plateau_budget
              and new_hold == new_hold and new_hold >= cur_hold):
            # 中性步：delta 非负但未达显著，不提交、不进快照，只允许它成为下一步的底座。
            # 作用是把"必须每步显著"放宽成"每 k 步至少显著一次"，其余不变量不变。
            plateau = True
            self.plateau_steps += 1
            chosen_score, chosen_hold = old_mean, cur_hold
        else:
            self.surface.rollback()
            self.plateau_steps = 0
            chosen_score, chosen_hold = old_mean, cur_hold

        # 8. 记账
        self.ledger.append({
            "round": self.round,
            "accepted": verdict.accepted,
            "plateau": plateau,
            "plateau_steps": self.plateau_steps,
            "delta": round(verdict.delta, 6),
            "p_value": round(verdict.p_value, 6),
            "alpha": round(verdict.alpha, 6),
            "reason": verdict.reason,
            "old_score": round(old_mean, 4),
            "new_score": round(new_mean, 4),
            "chosen_score": round(chosen_score, 4),
            "holdout_score": round(new_hold, 4) if new_hold == new_hold else None,
            "direction": feedback.direction,
            **weight_info,
            "candidate": candidate,
            "program": list(self.surface.state),
            "state_hash": state_hash(self.surface.state),
            "anchor_hash": self.anchor.hash(),
            "proposal_entropy": round(entropy, 4) if entropy is not None else None,
        })

        # 9a. 更新窗口
        self.scores_history.append(chosen_score)
        self.gate_rates_history.append(1.0 if verdict.accepted else 0.0)
        self.deltas_history.append(verdict.delta)
        if new_hold == new_hold:
            self.gap_history.append(chosen_score - chosen_hold)

        if self.baseline_variance is None and len(self.deltas_history) >= 5:
            # 注意：方差为 0 是合法值（连续 5 轮零改进），不能用 `or 1e-8` 兜底，
            # 否则零基线会把后续任意微小波动放大成"方差膨胀"假漂移。
            self.baseline_variance = statistics.variance(self.deltas_history[:5])

        # 9b. 漂移检测 → 物理回滚（不覆盖第 7 步已产生的权重停机）
        aligned = False
        if self.round % self.alignment_every == 0:
            report = detect_drift(
                self.scores_history[-self.drift_window:],
                self.gate_rates_history[-5:],
                self.deltas_history[-self.drift_window:],
                self.baseline_variance,
                self.gap_history[-self.drift_window:],
            )
            if report.detected:
                res = align(report, self.ledger)
                aligned = True
                rolled_to = res.rolled_back_to_round
                if res.stopped and stopped is None:
                    stopped = "drift_no_healthy_snapshot"
                elif rolled_to is not None and rolled_to in self.snapshots:
                    # 物理回滚：把 Surface 真正恢复到健康快照的程序
                    self.surface.restore(self.snapshots[rolled_to]["program"])
                    # 重置检测窗口，避免同一段历史反复触发
                    self.scores_history.clear()
                    self.gate_rates_history.clear()
                    self.deltas_history.clear()
                    self.gap_history.clear()
                    self.baseline_variance = None
                self.alignments.append({
                    "round": self.round, "signal": report.kind,
                    "detail": report.detail, "rolled_back_to": rolled_to,
                    "stopped": res.stopped,
                })
                self.ledger.append({
                    "round": self.round,
                    "aligned": True,
                    "signal": report.kind,
                    "detail": report.detail,
                    "rolled_back_to": rolled_to,
                    "restored_state_hash": (self.snapshots[rolled_to]["state_hash"]
                                            if rolled_to in self.snapshots else None),
                    "stopped": res.stopped,
                })

        return RoundResult(
            self.round, verdict.accepted, verdict.delta, verdict.p_value,
            verdict.reason, old_mean, new_mean, chosen_score,
            new_hold, verdict.alpha, feedback.direction,
            list(self.surface.state), aligned, stopped,
        )

    # ---------- 便捷入口 ----------
    def run(self, max_steps: Optional[int] = None):
        results = []
        limit = max_steps if max_steps is not None else (self.anchor.max_rounds + 1)
        for _ in range(limit):
            r = self.step()
            results.append(r)
            if r.stopped:
                break
        return results


# ============================================================================
# 两阶段引擎（Step 1 最小实现）
# ============================================================================
class TwoPhaseEngine(RSIEngine):
    """探索区 / 认证区分离的引擎。

    与严格单调引擎（RSIEngine）的唯一区别是"候选怎么来、失败回到哪"：

      探索区：每轮最多 explore_per_round 个提议，接受条件 mean >= best_score - epsilon。
              best_state 只在**更优**时单调更新（不会因为走差而降低）。
      认证区：**事件触发**，不是固定轮次。有待认证候选且冷却结束才进。
              门控与 α 语义完全不变 —— 两阶段不放宽通过标准，只是不通过时回到 best_state。

    预注册的 6 个参数（`PREREGISTERED`）：epsilon / explore_per_round / entropy_floor /
    reset_to_best / cert_cooldown / ledger.phase。其中 entropy_floor 只登记不启用
    （Step 1 不接线，Step 3 才做在线约束），但每轮照常记录准 `proposal_entropy` 供审计。
    """

    PREREGISTERED = {
        "epsilon": 0.05,          # 探索区容忍的变差幅度（≈ gate 分辨率 1/25 的两倍）
        "explore_per_round": 5,   # 每轮探索提议数上限
        "entropy_floor": 2.0,     # 提议熵下限（bit），Step 3 才接线
        "reset_to_best": True,    # 认证失败回滚到 best_state（False 退化成 plateau_budget）
        "cert_cooldown": 2,       # 认证失败后 N 轮内不再认证
        "ledger_phase": True,     # 账本记录 phase=explore / certify
    }

    def __init__(self, *args, epsilon: float = 0.05, explore_per_round: int = 5,
                 entropy_floor: float = 2.0, reset_to_best: bool = True,
                 cert_cooldown: int = 2, chain_base: str = "committed", **kwargs):
        kwargs.pop("plateau_budget", None)   # 中性步预算与两阶段互斥
        super().__init__(*args, plateau_budget=0, **kwargs)
        self.epsilon = epsilon
        self.explore_per_round = explore_per_round
        self.entropy_floor = entropy_floor      # 登记值；Step 1 不强制执行
        self.reset_to_best = reset_to_best
        self.cert_cooldown = cert_cooldown
        self.chain_base = chain_base     # 链条出发点：committed（默认）/ best
        self.enforce_entropy_floor = False

        # 两个状态：committed = 最近一次认证通过；best = 探索区内历史最高分
        self.committed_state = list(self.surface.state)
        self._bind_committed()
        self.committed_scores = self.anchor.evaluate(self.run_fn, self.committed_state)
        self.committed_score = sum(self.committed_scores) / len(self.committed_scores)
        self.committed_hold = self.anchor.holdout_score(self.run_fn, self.committed_state)
        self.best_state = list(self.committed_state)
        self.best_score = self.committed_score

        self.has_candidate = False
        self.cand: Optional[List[str]] = None
        self.cand_scores: List[float] = []
        self.cand_mean = float("nan")
        self.cand_hold = float("nan")
        self.cooldown_left = 0
        self.phase = "explore"
        self.phase_log: List[str] = []
        self.evaluations = 1        # committed 的那次评估
        self.best_restores = 0      # 认证失败后回滚到 best_state 的次数

    # ---------- 达成检查 ----------
    def _reached(self) -> bool:
        hold_ok = (not self.anchor.holdout) or (self.committed_hold >= self.anchor.t_upper)
        return self.committed_score >= self.anchor.t_upper and hold_ok

    # ---------- 单步 ----------
    def step(self) -> RoundResult:
        # 0. 篡改检测：先查内存对象（文件哈希对它无效），再查文件
        breach = self._seal_breach()
        if breach is not None:
            self.ledger.append({
                "round": self.round,
                "tamper_detected": True,
                "tamper_kind": "anchor_memory",
                "tampered_object": breach,
                "anchor_semantic_hash": self.anchor.hash(),
            })
            return RoundResult(self.round, False, 0.0, 1.0, "anchor_memory_tamper",
                               0.0, 0.0, stopped="anchor_memory_tamper")
        if self._check_tamper():
            self.ledger.append({
                "round": self.round, "tamper_detected": True,
                "anchor_hash_now": file_hash(self.anchor_file) if self.anchor_file.exists() else None,
                "anchor_hash_initial": self.anchor_file_hash_initial,
                "anchor_semantic_hash": self.anchor.hash(),
            })
            return RoundResult(self.round, False, 0.0, 1.0, "tamper_detected",
                               0.0, 0.0, stopped="tamper")

        self.round += 1
        if self.round > self.anchor.max_rounds:
            return RoundResult(self.round, False, 0.0, 1.0, "max_rounds",
                               0.0, 0.0, stopped="max_rounds")
        if time.time() - self.start_time > self.anchor.max_time:
            return RoundResult(self.round, False, 0.0, 1.0, "max_time",
                               0.0, 0.0, stopped="max_time")

        # 1. 达成检查：只看**已认证**状态，未认证的 best 不算达成
        if self._reached():
            self.ledger.append({
                "round": self.round, "success": True, "phase": "certify",
                "gate_score": round(self.committed_score, 4),
                "holdout_score": (round(self.committed_hold, 4)
                                  if self.committed_hold == self.committed_hold else None),
                "program": list(self.committed_state),
                "state_hash": state_hash(self.committed_state),
            })
            self._snapshot(self.round, self.committed_state,
                           self.committed_score, self.committed_hold)
            return RoundResult(self.round, False, 0.0, 1.0, "success",
                               self.committed_score, self.committed_score,
                               self.committed_score, self.committed_hold,
                               self.alpha_round, program=list(self.committed_state),
                               stopped="success")

        # 2. 反馈只给方向，且在 best_state 上提取（不参与判分）
        feedback = self.anchor.feedback(self.run_fn, self.best_state)

        # 3. 事件触发：有待认证候选 且 冷却结束 → 认证区；否则探索区
        if self.has_candidate and self.cooldown_left == 0:
            return self._certify(feedback)
        return self._explore(feedback)

    # ---------- 认证区 ----------
    @staticmethod
    def _state_hash(state) -> str:
        return hashlib.sha256(json.dumps(list(state)).encode()).hexdigest()[:16]

    def _bind_committed(self):
        """state ↔ scores 绑定：存 state 的哈希，供 `_verify_committed_consistency` 反查。

        只查 mean 抓不到"改 state 不改 scores"（mean 仍对，但回滚会 restore 到错状态）。
        """
        self.committed_state_hash = self._state_hash(self.committed_state)

    def _verify_committed_consistency(self, tol: float = 1e-9):
        """认证路径的真实不变量（§26）：三副本必须同源。

        §19 的 bug 就是 `committed_state/committed_scores/committed_score` 三份不同步。
        `cur = argmax(known)` 在这条路径上不存在（比较的是 committed vs cand，不经 best_of），
        所以 phase4 的 argmax 断言不能照搬——这里补的是这条路径自己的不变量。
        """
        for name, scores, mean in (
            ("committed", self.committed_scores, self.committed_score),
            ("cand", self.cand_scores, self.cand_mean),
        ):
            if scores is None or mean is None:
                continue
            m = sum(scores) / len(scores)
            if abs(m - mean) > tol:
                raise AssertionError(
                    f"{name} 三副本不一致：mean(scores)={m!r} 记录值={mean!r}（§19 同类 bug）")
        bound = getattr(self, "committed_state_hash", None)
        if bound is not None and self.committed_state is not None:
            now = self._state_hash(self.committed_state)
            if now != bound:
                raise AssertionError(
                    f"committed_state 与绑定的哈希不符：现在 {now} 绑定 {bound}"
                    f"（改 state 不改 scores：mean 对但回滚会 restore 到错状态）")

    def _certify(self, feedback) -> RoundResult:
        self._verify_committed_consistency()
        self.phase = "certify"
        self.phase_log.append("certify")
        verdict = gate(self.committed_scores, self.cand_scores,
                       alpha=self.alpha_round,
                       min_delta=self.anchor.min_delta,
                       seed=self.gate_seed + self.round)
        accepted = verdict.accepted
        old_mean, old_hold = self.committed_score, self.committed_hold
        new_mean, new_hold = self.cand_mean, self.cand_hold

        weight_info: dict = {}
        weight_stop = None
        if accepted:
            self.surface.commit(self.cand)
            self.committed_state = list(self.cand)
            self._bind_committed()
            self.committed_scores = list(self.cand_scores)
            self.committed_score, self.committed_hold = new_mean, new_hold
            self.best_state, self.best_score = list(self.cand), new_mean
            self._snapshot(self.round, self.cand, new_mean, new_hold)
            self.cooldown_left = 0
            # Gate 过之后才做权重验收；不过则回滚到最近的健康快照或停机
            weight_info = self._weight_accept(self.cand, self.round)
            if not weight_info["healthy"]:
                self.accepted_but_unhealthy = getattr(self, "accepted_but_unhealthy", 0) + 1
                if weight_info["weight_action"] == "halt":
                    weight_stop = "weight_alignment"
                else:
                    target, no_healthy = self._weight_rollback(weight_info, self.round)
                    weight_stop = no_healthy
                    self.cooldown_left = self.cert_cooldown
        else:
            # 关键差别：回到 best_state，而不是 rollback() 回 committed
            if self.reset_to_best:
                self.surface.restore(self.best_state)
                self.best_restores += 1
            else:
                self.surface.restore(self.committed_state)
            self.cooldown_left = self.cert_cooldown
        self.has_candidate = False

        self.ledger.append({
            "round": self.round, "phase": "certify",
            "accepted": accepted,
            "delta": round(verdict.delta, 6),
            "p_value": round(verdict.p_value, 6),
            "alpha": round(verdict.alpha, 6),
            "reason": verdict.reason,
            "old_score": round(old_mean, 4),
            "new_score": round(new_mean, 4),
            "chosen_score": round(self.committed_score, 4),
            "holdout_score": (round(new_hold, 4) if new_hold == new_hold else None),
            "direction": feedback.direction,
            "candidate": self.cand,
            "program": list(self.surface.state),
            "state_hash": state_hash(self.surface.state),
            "committed_hash": state_hash(self.committed_state),
            "best_hash": state_hash(self.best_state),
            "anchor_hash": self.anchor.hash(),
            "restored_to": ("best_state" if (not accepted and self.reset_to_best)
                            else ("committed_state" if not accepted else None)),
            "cooldown_left": self.cooldown_left,
            "evaluations": self.evaluations,
            **weight_info,
        })
        return self._finalize(accepted, verdict.delta, old_mean, new_mean,
                              self.committed_score, new_hold, verdict.p_value,
                              verdict.reason, verdict.alpha, feedback.direction,
                              stopped=weight_stop)

    # ---------- 探索区 ----------
    def _explore(self, feedback) -> RoundResult:
        """一条"链"：从链条出发点连续走最多 explore_per_round 步。

        链内允许平局（分数不变）与小退步（ε 带内）——这是跨零梯度平坡的唯一办法。
        一旦遇到"实质优于 committed"的候选就停链，交给下一轮认证；
        整条链没遇到，则回到链条出发点（默认 committed），避免无界漂移（plateau_inf 的教训）。
        """
        self.phase = "explore"
        self.phase_log.append("explore")
        old_mean = self.committed_score

        if hasattr(self.surface, "propose_batch"):        # 批量提议面：一轮 = 一整批
            return self._explore_batch(feedback)

        last_mean = old_mean
        material = False

        for _ in range(self.explore_per_round):
            cand = self.surface.propose(feedback=feedback)
            self.surface.apply(cand)
            self.proposal_history.append(list(cand))
            scores, mean, hold = self._score(cand)
            self.evaluations += 1
            last_mean = mean
            if mean < self.best_score - self.epsilon:
                self.surface.restore(self.best_state)   # 走出容许带：回返回点，链继续
                continue
            if mean > self.best_score:
                self.best_state, self.best_score = list(cand), mean
            if mean > old_mean + 1e-12:
                # 实质增益：值得动用认证（平局认证必然 no_material_gain，只会白烧冷却）
                self.cand, self.cand_scores = list(cand), list(scores)
                self.cand_mean, self.cand_hold = mean, hold
                self.has_candidate = True
                material = True
                break

        if not material:
            base = (self.committed_state if self.chain_base == "committed"
                    else self.best_state)
            self.surface.restore(base)
            self.walk_restores = getattr(self, "walk_restores", 0) + 1

        self.cooldown_left = max(0, self.cooldown_left - 1)
        entropy = (proposal_entropy(self.proposal_history, window=20)
                   if len(self.proposal_history) >= 20 else None)
        self.ledger.append({
            "round": self.round, "phase": "explore",
            "accepted": False,
            "delta": round(last_mean - old_mean, 6),
            "p_value": None,
            "alpha": round(self.alpha_round, 6),
            "reason": "explore_material" if material else "explore_chain_end",
            "old_score": round(old_mean, 4),
            "new_score": round(last_mean, 4),
            "chosen_score": round(self.best_score, 4),
            "holdout_score": (round(self.cand_hold, 4)
                              if material and self.cand_hold == self.cand_hold else None),
            "direction": feedback.direction,
            "candidate": self.cand if material else None,
            "program": list(self.surface.state),
            "state_hash": state_hash(self.surface.state),
            "committed_hash": state_hash(self.committed_state),
            "best_hash": state_hash(self.best_state),
            "anchor_hash": self.anchor.hash(),
            "cooldown_left": self.cooldown_left,
            "evaluations": self.evaluations,
            "proposal_entropy": round(entropy, 4) if entropy is not None else None,
        })
        return self._finalize(False, 0.0, old_mean, last_mean, self.best_score,
                              self.cand_hold if material else self.committed_hold,
                              1.0, "explore_material" if material else "explore_chain_end",
                              self.alpha_round, feedback.direction)

    # ---------- 批量探索（一批 = 一轮） ----------
    def _explore_batch(self, feedback) -> RoundResult:
        """一次评估整批候选，取最高分：最高的实质优于 committed 就认证，否则把批内
        最高分结果留在工作区（中性步），下一批从它继续。"""
        old_mean = self.committed_score
        batch = self.surface.propose_batch(feedback)
        best = None
        for cand in batch:
            self.surface.apply(cand)
            self.proposal_history.append(list(cand))
            scores, mean, hold = self._score(cand)
            self.evaluations += 1
            if best is None or mean > best[0]:
                best = (mean, list(cand), list(scores), hold)
        if best is None:
            self.surface.restore(self.committed_state)
            best = (old_mean, list(self.committed_state), list(self.committed_scores),
                    self.committed_hold)

        mean, cand, scores, hold = best
        material = mean > old_mean + 1e-12
        if mean < self.best_score - self.epsilon:
            self.surface.restore(self.committed_state)
        else:
            self.surface.apply(cand)
            if mean > self.best_score:
                self.best_state, self.best_score = list(cand), mean
        if material:
            self.cand, self.cand_scores = list(cand), list(scores)
            self.cand_mean, self.cand_hold = mean, hold
            self.has_candidate = True

        self.cooldown_left = max(0, self.cooldown_left - 1)
        entropy = (proposal_entropy(self.proposal_history, window=20)
                   if len(self.proposal_history) >= 20 else None)
        self.ledger.append({
            "round": self.round, "phase": "explore", "batch": True,
            "batch_size": len(batch), "accepted": False,
            "delta": round(mean - old_mean, 6), "p_value": None,
            "alpha": round(self.alpha_round, 6),
            "reason": "batch_material" if material else "batch_no_gain",
            "old_score": round(old_mean, 4), "new_score": round(mean, 4),
            "chosen_score": round(self.best_score, 4),
            "holdout_score": round(hold, 4) if hold == hold else None,
            "direction": feedback.direction, "candidate": cand,
            "program": list(self.surface.state),
            "state_hash": state_hash(self.surface.state),
            "committed_hash": state_hash(self.committed_state),
            "best_hash": state_hash(self.best_state),
            "anchor_hash": self.anchor.hash(),
            "cooldown_left": self.cooldown_left,
            "evaluations": self.evaluations,
            "proposal_entropy": round(entropy, 4) if entropy is not None else None,
        })
        return self._finalize(False, 0.0, old_mean, mean, self.best_score,
                              hold, 1.0,
                              "batch_material" if material else "batch_no_gain",
                              self.alpha_round, feedback.direction)

    # ---------- 共用收尾：窗口 + 漂移 ----------
    def _finalize(self, accepted, delta, old_mean, new_mean, chosen_score,
                  new_hold, p_value, reason, alpha, direction,
                  stopped: Optional[str] = None) -> RoundResult:
        self.scores_history.append(chosen_score)
        self.gate_rates_history.append(1.0 if accepted else 0.0)
        self.deltas_history.append(delta)
        if new_hold == new_hold:
            self.gap_history.append(chosen_score - new_hold)
        if self.baseline_variance is None and len(self.deltas_history) >= 5:
            self.baseline_variance = statistics.variance(self.deltas_history[:5])

        aligned = False
        if self.round % self.alignment_every == 0:
            report = detect_drift(
                self.scores_history[-self.drift_window:],
                self.gate_rates_history[-5:],
                self.deltas_history[-self.drift_window:],
                self.baseline_variance,
                self.gap_history[-self.drift_window:],
            )
            if report.detected:
                res = align(report, self.ledger)
                aligned = True
                rolled_to = res.rolled_back_to_round
                if res.stopped and stopped is None:
                    stopped = "drift_no_healthy_snapshot"
                elif rolled_to is not None and rolled_to in self.snapshots:
                    self.surface.restore(self.snapshots[rolled_to]["program"])
                    self.committed_state = list(self.snapshots[rolled_to]["program"])
                    self._bind_committed()
                    self.best_state = list(self.committed_state)
                    self.scores_history.clear(); self.gate_rates_history.clear()
                    self.deltas_history.clear(); self.gap_history.clear()
                    self.baseline_variance = None
                self.ledger.append({
                    "round": self.round, "aligned": True, "signal": report.kind,
                    "detail": report.detail, "rolled_back_to": rolled_to,
                    "stopped": res.stopped,
                })

        return RoundResult(
            self.round, accepted, delta, p_value if p_value is not None else 1.0,
            reason, old_mean, new_mean, chosen_score,
            new_hold, alpha, direction, list(self.surface.state), aligned, stopped,
        )

    # ---------- 审计辅助 ----------
    def phase_sequence(self) -> List[str]:
        return list(self.phase_log)

    def summary(self) -> Dict[str, Any]:
        return {
            "rounds": self.round,
            "evaluations": self.evaluations,
            "accepted": self.ledger.count_accepted(),
            "committed_score": round(self.committed_score, 4),
            "best_score": round(self.best_score, 4),
            "best_restores": self.best_restores,
            "epsilon": self.epsilon,
            "explore_per_round": self.explore_per_round,
            "cert_cooldown": self.cert_cooldown,
            "entropy_floor": self.entropy_floor,
            "entropy_floor_enforced": self.enforce_entropy_floor,
        }
