"""独立证书验证器：只依赖标准库，不 import rsi 内任何模块。

为什么单独一个文件：验证器的可信度来自"它不需要生成器的代码"。
第三方只要拿到 `cert_verifier.py` + 证书 + 任务定义（duck-typed：有 task_id / domain /
expected()），就能验证，完全不必 import `analytic.py`（更不必 import 搜索侧）。

依赖方向是单向的：**签发器依赖验证器**（analytic 从这里取 hash 与校验），
反向不成立。这条方向由 `scripts/verify_cert.py` 的静态闭包检查守着。

本模块不读任何全局状态、不碰随机、不碰文件系统。
"""
import hashlib
from typing import Any, Callable, Sequence, Tuple

PROVENANCE_DECLARED = "declared"
PROVENANCE_INFERRED = "inferred"


def shape_of(task) -> Tuple[int, Tuple[int, ...]]:
    """域的维度结构（不是只有 |D|）。

    "1 维 3 点" 与 "2 维 2×2 再少 1 点" 的 |D| 可能都是 3，语义却不同；
    只记 |D| 会把维度丢掉。这里从 domain 的点派生出 (arity, 每位取值数)。
    """
    dom = tuple(task.domain)
    if not dom:
        return (0, ())
    arity = len(tuple(dom[0]))
    slots = tuple(len({p[i] for p in dom}) for i in range(arity))
    return (arity, slots)


def hash_domain(task) -> str:
    """锁住"域本身"：task_id + 全部输入点 + 维度结构。"""
    arity, slots = shape_of(task)
    payload = "|".join([
        str(task.task_id),
        ",".join(str(p) for p in task.domain),
        f"shape={arity}:{','.join(str(s) for s in slots)}",
    ])
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def domain_digest(task, program: Sequence[str], outputs: Sequence[int]) -> str:
    """证书正文的 sha256。口径固定，改动会让历史证书全部失效，故不含 shape。"""
    payload = "|".join([
        str(task.task_id),
        ",".join(str(p) for p in task.domain),
        ",".join(program),
        ",".join(str(o) for o in outputs),
    ])
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def verify_certificate(cert, task, run_fn: Callable[[Sequence[str], Any], Any],
                       require_declared: bool = True) -> Tuple[bool, str]:
    """独立验证：只依赖 (cert, task, run_fn)。

    顺序固定，返回第一个失败原因：
      task_mismatch → domain_mismatch → provenance_rejected
      → replay_mismatch → digest_mismatch → not_equal → ok
    """
    if cert.task_id != task.task_id:
        return False, "task_mismatch"
    if cert.domain_size != len(tuple(task.domain)):
        return False, "domain_mismatch"
    if tuple(cert.shape) != shape_of(task):
        return False, "domain_mismatch"          # 尺寸对但结构不对（维度丢失）
    if hash_domain(task) != cert.domain_hash:
        return False, "domain_mismatch"          # 同尺寸同结构，但输入点被改
    if require_declared and cert.provenance != PROVENANCE_DECLARED:
        return False, "provenance_rejected"      # 反推域上签发的证书默认不算证书
    replay = []
    for pt in task.domain:
        got = run_fn(cert.program, pt)
        replay.append(-1 if got is None else int(got))
    if tuple(replay) != tuple(cert.outputs):
        return False, "replay_mismatch"
    if domain_digest(task, cert.program, cert.outputs) != cert.digest:
        return False, "digest_mismatch"
    if tuple(replay) != tuple(task.expected()):
        return False, "not_equal"
    return True, "ok"
