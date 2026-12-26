"""最小 DSL VM：栈式算术表达式解释器。

这是"被递归改进的那个程序"。它是一个真程序（token 序列），
不是参数向量——所以每一轮接受候选，实质上就是一次**代码自我改写**。
"""
from typing import Any, List, Tuple

MAX_STEPS = 200
MAX_STACK = 32

BINARY_OPS = ("add", "sub", "mul", "eq", "gt")


def run_program(program: List[str], inputs: Tuple[int, ...]) -> Any:
    """执行 DSL 程序。

    token：
      argK       取第 K 个输入
      pushK      压入整数 K
      add/sub/mul 二元算术
      eq/gt      比较，返回 0/1
    非法 token / 栈下溢 / 超步数 → 抛异常（Anchor 会把它记成 0 分）。
    """
    if not isinstance(inputs, tuple):
        inputs = (inputs,)
    stack: List[Any] = []
    steps = 0

    for tok in program:
        steps += 1
        if steps > MAX_STEPS:
            raise ValueError("step budget exceeded")
        if len(stack) > MAX_STACK:
            raise ValueError("stack overflow")

        if tok.startswith("arg"):
            idx = int(tok[3:])
            if idx >= len(inputs):
                raise ValueError(f"arg{idx} out of range")
            stack.append(inputs[idx])
        elif tok.startswith("push"):
            stack.append(int(tok[4:]))
        elif tok in BINARY_OPS:
            if len(stack) < 2:
                raise ValueError(f"stack underflow at {tok}")
            b = stack.pop()
            a = stack.pop()
            if tok == "add":
                stack.append(a + b)
            elif tok == "sub":
                stack.append(a - b)
            elif tok == "mul":
                stack.append(a * b)
            elif tok == "eq":
                stack.append(int(a == b))
            elif tok == "gt":
                stack.append(int(a > b))
        else:
            raise ValueError(f"unknown token: {tok}")

    if not stack:
        raise ValueError("empty stack")
    if len(stack) != 1:
        raise ValueError(f"stack not reduced to 1 value (left {len(stack)})")
    return stack[-1]


def eval_program(state, inp) -> Any:
    """统一签名：state 是程序 list，inp 是输入 tuple。"""
    return run_program(state, inp if isinstance(inp, tuple) else (inp,))
