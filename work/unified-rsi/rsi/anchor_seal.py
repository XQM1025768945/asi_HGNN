"""内存 anchor 封印：检测"进程内被改写"，而不是"文件被改写"。

为什么要单独一层：`Anchor` 的文件 sha256 保护的是磁盘上的那份，
`object.__setattr__(anchor, "t_upper", 0.99)` 改的是内存对象——文件哈希不变，
`_check_tamper` 返回 False，篡改静默通过。这正是上一轮现场演示过的 Goodhart 路径。

做不到"物理不可写"（Python 语言边界），所以做成**检测到就停机**，
语义与文件 sha256 一致：不阻止，但绝不静默。
"""
import hashlib
import json


def memory_seal(anchor) -> str:
    """对目标定义的关键字段做 sha256。字段取"能改变判定结果的那些"。"""
    payload = {
        "task_id": getattr(anchor, "task_id", None),
        "t_upper": getattr(anchor, "t_upper", None),
        "max_rounds": getattr(anchor, "max_rounds", None),
        "alpha_total": getattr(anchor, "alpha_total", None),
        "min_delta": getattr(anchor, "min_delta", None),
        "min_high_weight_pass": getattr(anchor, "min_high_weight_pass", None),
        "high_weight_threshold": getattr(anchor, "high_weight_threshold", None),
        "fixtures": [list(map(repr, f)) for f in getattr(anchor, "fixtures", ())],
        "domain": [repr(d) for d in getattr(anchor, "domain", ())] or None,
        "holdout": [list(map(repr, f)) for f in getattr(anchor, "holdout", ())],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def seal_intact(anchor, seal: str) -> bool:
    return memory_seal(anchor) == seal
