"""ProgramSurface: 基于 DSL 程序的改进面（可编辑对象）。

Surface 只暴露六个动作：state / propose / apply / commit / rollback / restore。
它永远看不到 Anchor、Gate、Ledger——改进面越界，递归就变成"改裁判"。

变异算子（对齐"程序自我改写"的实际动作）
--------------------------------------
  replace  换一个 token（近邻优先）
  insert   插入一个 token（70% 复用当前程序里已有的 token，避免复制路径概率指数衰减）
  delete   删掉一个 token（长度 > 1 时）

只做 replace 时，长度固定，add→mul 这类目标 1 步即达，无法区分"搜索"与"运气"；
insert/delete 让程序可以变长，多步目标才成为真正的搜索问题。
"""
import random
from typing import Any, Iterator, List, Optional, Tuple

TOKEN_POOL = [
    "arg0", "arg1", "arg2",
    "push0", "push1", "push2",
    "add", "sub", "mul", "eq", "gt",
]

# 语义相近的 token：盲变异时优先选择
NEAR_TOKENS = {
    "arg0": ["arg1", "arg2"],
    "arg1": ["arg0", "arg2"],
    "arg2": ["arg0", "arg1"],
    "add": ["sub", "mul"],
    "sub": ["add", "mul"],
    "mul": ["add", "sub"],
    "eq": ["gt"],
    "gt": ["eq"],
    "push0": ["push1", "push2"],
    "push1": ["push0", "push2"],
    "push2": ["push0", "push1"],
}

# 算子"方向强度"：只用于把 feedback 的方向转成具体候选，不参与判分
OP_STRENGTH = {"sub": 0, "add": 1, "mul": 2}

DEFAULT_MAX_LEN = 8


def single_edits(state: List[str], max_len: int = DEFAULT_MAX_LEN) -> Iterator[List[str]]:
    """枚举全部单点编辑（delete / insert / replace），用于枚举式提议器与 BFS 基线。

    顺序固定（删除→插入→替换），保证可复现；不做去重，去重交给调用方。
    """
    cur = list(state)
    n = len(cur)
    # delete
    if n > 1:
        for i in range(n):
            yield cur[:i] + cur[i + 1:]
    # insert
    if n < max_len:
        for i in range(n + 1):
            for tok in TOKEN_POOL:
                yield cur[:i] + [tok] + cur[i:]
    # replace
    for i in range(n):
        for tok in TOKEN_POOL:
            if tok != cur[i]:
                yield cur[:i] + [tok] + cur[i + 1:]


class ProgramSurface:
    """可编辑面：一个 DSL 程序（token list）。

    propose(feedback) 有两种模式：
      - 引导模式：若 feedback.direction ∈ {increase, decrease}，把某个算子换成
        该方向上更强/更弱的算子（例：全样本输出偏小 → add 换 mul）。
        这是"自主学习"的真实通路：方向来自环境残差，不是随机碰运气。
      - 盲模式：按 p_delete / p_insert / p_replace 走插入-删除-替换混合变异。
    """

    def __init__(self, initial_program: List[str], seed: int = 0,
                 max_len: int = DEFAULT_MAX_LEN,
                 p_replace: float = 0.5, p_insert: float = 0.3, p_delete: float = 0.2,
                 epsilon: float = 0.3):
        self._state = list(initial_program)
        self._history: List[List[str]] = [list(initial_program)]
        self.rng = random.Random(seed)
        self.max_len = max_len
        self.p_replace = p_replace
        self.p_insert = p_insert
        self.p_delete = p_delete
        # ε-探索：引导分支有 epsilon 概率让位给盲变异。
        # 没有它，引导在"一次跳不过去"的任务上会退化成每轮重复同一候选（熵塌缩）。
        self.epsilon = epsilon

    @property
    def state(self) -> List[str]:
        return list(self._state)

    # ---------- 复制友好：插入时 70% 复用当前出现的 token ----------
    def _random_token(self) -> str:
        if self._state and self.rng.random() < 0.7:
            return self.rng.choice(self._state)
        return self.rng.choice(TOKEN_POOL)

    def propose(self, feedback=None) -> List[str]:
        cand = list(self._state)

        # --- 引导模式：只作用于"换算子"，不改变长度 ---
        direction = getattr(feedback, "direction", None)
        if direction in ("increase", "decrease") and self.rng.random() >= self.epsilon:
            op_positions = [i for i, t in enumerate(cand) if t in OP_STRENGTH]
            if op_positions:
                pos = self.rng.choice(op_positions)
                cur = OP_STRENGTH[cand[pos]]
                if direction == "increase":
                    options = sorted((op for op, s in OP_STRENGTH.items() if s > cur),
                                     key=lambda op: -OP_STRENGTH[op])
                else:
                    options = sorted((op for op, s in OP_STRENGTH.items() if s < cur),
                                     key=lambda op: OP_STRENGTH[op])
                if options:
                    cand[pos] = options[0] if self.rng.random() < 0.8 else self.rng.choice(options)
                    return cand

        # --- 盲模式：删除 / 插入 / 替换 ---
        if not cand:
            return [self._random_token()]
        action = self.rng.random()
        if action < self.p_delete and len(cand) > 1:
            cand.pop(self.rng.randrange(len(cand)))
            return cand
        if action < self.p_delete + self.p_insert and len(cand) < self.max_len:
            cand.insert(self.rng.randrange(len(cand) + 1), self._random_token())
            return cand
        idx = self.rng.randrange(len(cand))
        old_tok = cand[idx]
        neighbors = NEAR_TOKENS.get(old_tok, [])
        if neighbors and self.rng.random() < 0.7:
            cand[idx] = self.rng.choice(neighbors)
        else:
            cand[idx] = self._random_token()
        return cand

    # ---------- 状态迁移 ----------
    def apply(self, candidate: Any) -> None:
        """把候选装进工作区（还没提交，可回滚）。"""
        self._state = list(candidate)

    def rollback(self) -> None:
        """丢弃未提交的工作区改动，回到最后一次 commit 的状态。"""
        self._state = list(self._history[-1])

    def commit(self, candidate: Any) -> None:
        """门控通过：把候选写进历史，成为新的基线。"""
        self._history.append(list(candidate))
        self._state = list(candidate)

    def restore(self, state: Any) -> None:
        """外部强制恢复（Alignment 物理回滚用）。"""
        self._state = list(state)
        self._history.append(list(state))

    @property
    def history(self) -> List[List[str]]:
        return [list(h) for h in self._history]
