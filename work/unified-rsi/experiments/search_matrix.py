"""搜索有效性矩阵实验：区分"搜索有效"与"运气好"。

设计要点
--------
1. 预算按**候选评估次数**计，不按轮数——避免"30 轮 vs 10000 次变异"的不对等对照。
2. 同一 Anchor、同一 Gate（α 固定为 0.05/30 的部署配置）、同一 run_fn，只换提议器。
3. 三种难度：编辑距离 1 / 2 / 4（从 arg0 arg1 add 出发）。
4. BFS 臂作为"空间覆盖上界"参照：它不学习，只枚举。

判据：若某任务上所有基于分数的提议器都是 0 成功、而枚举可达，
则说明"发现能力来自提议器的空间覆盖，而不是门控或反馈"。
"""
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from rsi.anchor import Anchor
from rsi.dsl import eval_program, run_program
from rsi.gate import gate
from rsi.program_surface import ProgramSurface, single_edits

INITIAL = ["arg0", "arg1", "add"]

# 目标程序：编辑距离 1 / 2 / 4
TARGETS: Dict[str, List[str]] = {
    "T1_mul": ["arg0", "arg1", "mul"],                              # x*y
    "T2_shift": ["arg0", "arg1", "add", "arg1", "mul"],             # (x+y)*y
    "T3_deep": ["arg0", "arg1", "add", "arg1", "mul", "arg0", "add"],  # (x+y)*y+x
}


def build_task(name: str, holdout: bool = True) -> Tuple[Anchor, List[str]]:
    target = TARGETS[name]
    rng = random.Random(2026)
    pairs, seen = [], set()
    while len(pairs) < 35:
        x, y = rng.randint(1, 9), rng.randint(1, 9)
        if (x, y) in seen:
            continue
        seen.add((x, y))
        pairs.append((x, y))
    fixtures = tuple(((x, y), run_program(target, (x, y))) for x, y in pairs[:25])
    hold = tuple(((x, y), run_program(target, (x, y))) for x, y in pairs[25:]) if holdout else ()
    anchor = Anchor(task_id=name, fixtures=fixtures, holdout=hold,
                    max_rounds=30, t_upper=1.0, alpha_total=0.05, min_delta=0.01)
    return anchor, target


@dataclass
class RunOutcome:
    arm: str
    task: str
    seed: int
    success: bool
    evals: int
    final_score: float
    accepts: int
    final_program: List[str] = field(default_factory=list)
    certified: Optional[bool] = None


class BaseArm:
    name = "base"

    def propose(self) -> Optional[List[str]]:
        raise NotImplementedError

    def observe(self, cand: List[str], scores: List[float], mean: float) -> None:
        raise NotImplementedError


class BlindArm(BaseArm):
    """随机变异，无条件接受（纯随机游走，无选择压力）。"""
    name = "blind"

    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.state = list(INITIAL)

    def propose(self):
        cand = list(self.state)
        action = self.rng.random()
        if action < 0.2 and len(cand) > 1:
            cand.pop(self.rng.randrange(len(cand)))
        elif action < 0.6 and len(cand) < 8:
            cand.insert(self.rng.randrange(len(cand) + 1), self.rng.choice(
                ["arg0", "arg1", "add", "sub", "mul", "push0", "push1", "push2"]))
        else:
            cand[self.rng.randrange(len(cand))] = self.rng.choice(
                ["arg0", "arg1", "add", "sub", "mul", "push0", "push1", "push2"])
        return cand

    def observe(self, cand, scores, mean):
        self.state = list(cand)


class GreedyArm(BlindArm):
    """随机变异，分数不降就接受（有选择，但无显著性检验）。"""
    name = "greedy"

    def __init__(self, seed: int):
        super().__init__(seed)
        self.best = -1.0

    def observe(self, cand, scores, mean):
        if mean >= self.best:
            self.best = mean
            self.state = list(cand)


class RSIArm(BaseArm):
    """门控裁决：与引擎 step() 的接受/拒绝语义一致（α 固定 0.05/30）。"""

    def __init__(self, anchor: Anchor, seed: int, guided: bool = False,
                 plateau: int = 0, alpha: float = 0.05 / 30):
        self.anchor = anchor
        self.guided = guided
        self.plateau_budget = plateau
        self.plateau_steps = 0
        self.alpha = alpha
        self.surface = ProgramSurface(INITIAL, seed=seed, max_len=8,
                                      p_replace=0.5, p_insert=0.35, p_delete=0.15)
        self.old_scores = anchor.evaluate(eval_program, self.surface.state)
        self.current_mean = sum(self.old_scores) / len(self.old_scores)
        self.accepts = 0
        self.name = ("rsi" + ("_guided" if guided else "")
                     + ("_plateau" + ("inf" if plateau < 0 else str(plateau)) if plateau else ""))

    def propose(self):
        fb = self.anchor.feedback(eval_program, self.surface.state) if self.guided else None
        cand = self.surface.propose(feedback=fb)
        self.surface.apply(cand)
        return cand

    def observe(self, cand, scores, mean):
        v = gate(self.old_scores, scores, alpha=self.alpha,
                 min_delta=self.anchor.min_delta)
        unbounded = self.plateau_budget < 0
        if v.accepted:
            self.surface.commit(cand)
            self.old_scores = scores
            self.current_mean = mean
            self.accepts += 1
            self.plateau_steps = 0
        elif (self.plateau_budget and 0 <= v.delta <= self.anchor.min_delta
              and (unbounded or self.plateau_steps < self.plateau_budget)):
            self.plateau_steps += 1  # 中性步：留在工作区，不提交
        else:
            self.surface.rollback()
            self.plateau_steps = 0

    @property
    def state(self):
        return self.surface.state


class TwoPhaseArm(BaseArm):
    """两阶段（探索区 / 认证区）：与 `rsi.engine.TwoPhaseEngine` 同一语义。

    与严格单调的 RSIArm 的差别只有三处：
      1. 探索区接受条件 mean >= best_score - epsilon（容忍小幅变差），best 单调更新；
      2. 认证是**事件**：收进候选后立刻认证，失败则 restore(best_state)；
      3. 认证失败后 cert_cooldown 轮内只探索不认证。

    诚实性：`check_success` 要求**已认证**的 committed 分数达标，而不是"某个候选被评估到达标"。
    """
    name = "rsi_two_phase"

    def __init__(self, anchor: Anchor, seed: int, epsilon: float = 0.05,
                 explore_per_round: int = 5, cert_cooldown: int = 2,
                 reset_to_best: bool = True, chain_base: str = "committed"):
        self.anchor = anchor
        self.seed = seed
        self.alpha = 0.05 / 30
        self.epsilon = epsilon
        self.explore_per_round = explore_per_round
        self.cert_cooldown = cert_cooldown
        self.reset_to_best = reset_to_best
        self.chain_base = chain_base      # 链条从哪出发：committed（认证过的）/ best（探索最高）
        self.surface = ProgramSurface(INITIAL, seed=seed, max_len=8,
                                      p_replace=0.5, p_insert=0.35, p_delete=0.15)
        self.committed_scores = anchor.evaluate(eval_program, INITIAL)
        self.committed_mean = sum(self.committed_scores) / len(self.committed_scores)
        self.committed_state = list(INITIAL)
        self.best_state = list(INITIAL)
        self.best_score = self.committed_mean
        self.has_candidate = False
        self.cand = None
        self.cand_scores = None
        self.cand_mean = float("nan")
        self.cooldown = 0
        self.walk_steps = 0
        self.accepts = 0
        self.cert_fails = 0
        self.best_restores = 0

    def _admit(self, cand, scores, mean):
        if (not self.has_candidate) or mean > self.cand_mean:
            self.cand, self.cand_scores, self.cand_mean = list(cand), list(scores), mean
            self.has_candidate = True
        # 严格更优才更新 best（平局不更新）：best 是"回滚返回点"，不是"最近一站"。
        # 平坡上把 best 换成任意同分状态等于丢掉回程路标，会退化成 plateau_inf。
        if mean > self.best_score:
            self.best_state, self.best_score = list(cand), mean

    def _return_to_best(self):
        """链条终点：回到本轮链条的出发点（默认 committed，而不是探索最高分）。"""
        base = self.committed_state if self.chain_base == "committed" else self.best_state
        self.surface.restore(base)
        self.walk_steps = 0

    def _certify(self):
        v = gate(self.committed_scores, self.cand_scores, alpha=self.alpha,
                 min_delta=self.anchor.min_delta)
        if v.accepted:
            self.surface.commit(self.cand)
            self.committed_scores = list(self.cand_scores)
            self.committed_mean = self.cand_mean
            self.committed_state = list(self.cand)
            self.best_state, self.best_score = list(self.cand), self.cand_mean
            self.accepts += 1
            self.cooldown = 0
            self.walk_steps = 0
        else:
            # 回到 best（spec 默认）或 committed（可证伪的对照设置）
            target = self.best_state if self.reset_to_best else self.committed_state
            self.surface.restore(target)
            self.best_restores += 1
            self.cert_fails += 1
            self.cooldown = self.cert_cooldown
        self.has_candidate = False

    def propose(self):
        fb = self.anchor.feedback(eval_program, self.best_state)
        cand = self.surface.propose(feedback=fb)
        self.surface.apply(cand)
        return cand

    def observe(self, cand, scores, mean):
        if mean < self.best_score - self.epsilon:
            # 走出容许带：立刻回到返回点，不让工作区继续 downhill 漂移
            self._return_to_best()
            return
        self._admit(cand, scores, mean)
        self.walk_steps += 1
        if self.walk_steps >= self.explore_per_round and not (
                self.has_candidate and self.cand_mean > self.committed_mean + 1e-12):
            # 走了 explore_per_round 步还没摸到"值得认证"的东西 → 回到返回点重新出发。
            # 这是对"平坡上无界游走"的唯一约束：漂移距离有界，回程路标不动。
            self._return_to_best()
            return
        # 只有"看起来比 committed 更好"才值得动用认证（event 触发）。
        # 平局时认证必然 no_material_gain，失败回滚还会把刚踩到的台阶踢掉——纯浪费。
        material = mean > self.committed_mean + 1e-12
        if self.cooldown > 0:          # 冷却期：只探索，不认证
            self.cooldown -= 1
            return
        if self.has_candidate and material:
            self._certify()

    def check_success(self, mean: float, anchor: Anchor) -> bool:
        # 只认**已认证**的 committed 分数
        return self.committed_mean >= anchor.t_upper

    @property
    def state(self):
        return self.surface.state


class BFSArm(BaseArm):
    """枚举式提议器（上界参照）：按编辑距离逐层展开，不做任何选择。"""
    name = "bfs"

    def __init__(self, seed: int, max_depth: int = 4, max_len: int = 8):
        self.q = deque([(list(INITIAL), 0)])
        self.seen = {tuple(INITIAL)}
        self.max_depth = max_depth
        self.max_len = max_len
        self.state = list(INITIAL)

    def propose(self):
        # 弹出即展开（子节点入队尾），再返回该状态本身去评估 → 天然的 BFS 顺序
        while self.q:
            st, depth = self.q.popleft()
            if depth < self.max_depth:
                for nb in single_edits(st, self.max_len):
                    key = tuple(nb)
                    if key in self.seen:
                        continue
                    self.seen.add(key)
                    self.q.append((nb, depth + 1))
            if depth > 0:
                return st
        return None

    def observe(self, cand, scores, mean):
        self.state = list(cand)


def run_arm(arm: BaseArm, anchor: Anchor, budget: int) -> RunOutcome:
    evals = 0
    best_mean = anchor.mean_score(eval_program, INITIAL)
    success = best_mean >= anchor.t_upper
    while evals < budget and not success:
        cand = arm.propose()
        if cand is None:
            break
        scores = anchor.evaluate(eval_program, cand)
        evals += 1
        mean = sum(scores) / len(scores)
        arm.observe(cand, scores, mean)
        if mean > best_mean:
            best_mean = mean
        check = getattr(arm, "check_success", None)
        success = check(mean, anchor) if check else (mean >= anchor.t_upper)

    return RunOutcome(
        arm=arm.name, task=anchor.task_id, seed=getattr(arm, "seed", 0),
        success=success, evals=evals, final_score=best_mean,
        accepts=getattr(arm, "accepts", 0),
        final_program=list(getattr(arm, "state", INITIAL)),
        certified=getattr(arm, "committed_mean", None) is not None and
                  getattr(arm, "committed_mean", -1) >= anchor.t_upper,
    )
