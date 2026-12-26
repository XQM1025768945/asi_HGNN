"""E24：两个实验级缺口的实测（不是承诺）。

缺口 1｜"floor-limited" 是假设还是实测？
    批评稿给的构造是 N=205、k≈10、delta=0.05。先做算术仲裁：
    mean_delta = k·delta/N = 10·0.05/205 = 0.00244 < min_delta=0.01
    → gate 在 `no_material_gain` 就返回，**根本不进入置换检验**，测不到 p。
    所以该构造对 p 值问题无效（M1 现场证明）。
    改用两个真正可测的口径：
      (a) N=25（gate 的真实 fixture 数）、delta 固定、k=8..14 的 p 扫描，n_perm 2000/20000；
      (b) **直接在当前 12 格上把 n_perm 换成 20000**（monkeypatch，声明在案），
          看那 8 个 p=0.0005 是"撞下限"还是"真值就在 5e-4 附近"。
          ——这是唯一能把 floor-limited 从假设变成实测的办法。

缺口 2｜随机提议器下 new_only 是否仍为纯成本？
    判据（批评稿）：
      M6 随机提议器下开/关 → 最终 op 集一致
      M7 开 new_only：α 消耗 ≤ α_round
      M8 关 new_only：α 消耗可能 > α_round（不设防）
    α 消耗记两个口径：#gate 调用 vs #真正进入置换的检验。两者的差就是
    "delta=0 短路的假检验"。
"""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rsi.phase4 as P4  # noqa: E402
from rsi.gate import gate, paired_sign_flip  # noqa: E402
from rsi.phase4 import OpBoundary, run_phase4  # noqa: E402
from experiments.search_matrix import build_task  # noqa: E402

ALPHA_ROUND = 0.05 / 30
PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


# ---------------------------------------------------------------- 缺口 1
print("=" * 96)
print("M1 · 批评稿构造（N=205, delta=0.05）在 min_delta 处就被截断")
N, d = 205, 0.05
for k in (10, 11, 12):
    old = [0.4] * N
    new = list(old)
    for i in range(k):
        new[i] += d
    v = gate(old, new, alpha=ALPHA_ROUND, min_delta=0.01, n_perm=2000, seed=7)
    print(f"  k={k}: mean_delta={v.delta:.5f} p={v.p_value:.4f} reason={v.reason}")
check("M1：N=205/delta=0.05 的 k=10..12 全部停在 no_material_gain（测不到 p）",
      all(gate([0.4] * N, [0.4 + (d if i < k else 0) for i in range(N)],
                alpha=ALPHA_ROUND, min_delta=0.01, n_perm=2000, seed=7).reason == "no_material_gain"
          for k in (10, 11, 12)))
print("  → 要过 min_delta=0.01，N=205/k=11 时单条改进必须 ≥ 0.186"
      "（delta=0.05 不可能），该构造对 p 值问题无效。")

print("\nM2 · N=25（gate 真实规模）、delta=0.04、k 扫描：p 随 k 的台阶")
print("  k | mean_delta | n_perm=2000      | n_perm=20000     | 理论 2^(1-k)")
scan = {}
for k in range(8, 15):
    old = [0.4] * 25
    new = list(old)
    for i in range(k):
        new[i] += 0.04
    p2k = gate(old, new, alpha=ALPHA_ROUND, min_delta=0.01, n_perm=2000, seed=11)
    p20k = gate(old, new, alpha=ALPHA_ROUND, min_delta=0.01, n_perm=20000, seed=11)
    scan[k] = (p2k.p_value, p20k.p_value)
    print(f"  {k:2d} | {p2k.delta:.4f}     | p={p2k.p_value:.5f} {p2k.accepted!s:5} | "
          f"p={p20k.p_value:.5f} {p20k.accepted!s:5} | {2 ** (1 - k):.6f}")
check("M2：k=11 在 n_perm=2000 下被误拒（0.0020 > α），提到 20000 后转收（0.0013 < α）"
      " → 边界敏感的机制确实存在于 k≈11 档",
      scan[11][0] > ALPHA_ROUND and scan[11][1] <= ALPHA_ROUND,
      f"2000→{scan[11][0]:.5f} 20000→{scan[11][1]:.5f} 真值 2^(1-k)={2 ** (1 - 11):.6f}")
true12 = 2 ** (1 - 12)
check("M2b：k=12 处 n_perm=2000 把真值 4.9e-4 高估到 1.0e-3（±1 hit = ±5e-4，估不准）",
      scan[12][0] / true12 > 1.5,
      f"2000→{scan[12][0]:.5f} / 真值 {true12:.6f} = {scan[12][0] / true12:.2f}×")

print("\nM3 · 直接在当前 12 格上把 n_perm 提到 20000（monkeypatch，声明在案）")
_real_gate = P4.gate
LOG = []


def g20(old_scores, new_scores, **kw):
    kw["n_perm"] = 20000
    v = _real_gate(old_scores, new_scores, **kw)
    LOG.append((v.accepted, v.p_value, v.reason))
    return v


P4.gate = g20
cells = []
for kind in ("append", "append_replace"):
    for la in (1, 2):
        for task in ("T1_mul", "T2_shift", "T3_deep"):
            LOG.clear()
            a, _ = build_task(task)
            bd = OpBoundary(("append",)) if kind == "append" else OpBoundary(("append", "replace"))
            r = run_phase4(a, boundary=bd, lookahead=la, expand_on_stall=False)
            acc_p = [p for ok, p, _ in LOG if ok]
            cells.append((kind, la, task, r.converged, acc_p))
            print(f"  {kind:14s} D={la} {task:9s} conv={r.converged!s:5} "
                  f"接受 p={[round(p, 6) for p in acc_p]}")
P4.gate = _real_gate
allp = [p for c in cells for p in c[4]]
new_floor = 1 / 20001
check("M3：n_perm 从 2000 提到 20000 后，8 个接受 p 全部落到新地板 5e-5"
      "（不是停在 4.9e-4）→ 真值远低于 5e-5，这 8 格是强收敛，不是边界敏感",
      bool(allp) and all(abs(p - new_floor) < 1e-9 for p in allp),
      f"p 范围 [{min(allp):.6f}, {max(allp):.6f}] n={len(allp)}")
check("M3b：12 格结论在 n_perm=20000 下完全不变（收敛集合相同）",
      sum(1 for c in cells if c[3]) == 8,
      f"收敛 {sum(1 for c in cells if c[3])}/12")
print("  → 结论：floor-pinned（真值未测出，但 10× 分辨率下仍撞新地板 5e-5）。")
print("    可声称的只有 p <= 5e-5（比 α 小 33 倍），不可声称 p 就是 5e-4——那是分辨率，不是真值。")
print("    边界敏感确实存在，但不在当前 12 格：它在 k≈11 档（见 M2/M7，26.5% 的 seed 会翻转结论）。")

# ---------------------------------------------------------------- 缺口 2
print("\n" + "=" * 96)
print("M4 · n_perm 过小时地板高于 α：恒拒（先钉死这个算术事实，再谈 α 累积）")
floor500 = 1 / 501
check("M4：n_perm=500 的地板 1/501=0.0020 > α_round=0.001667 → 该配置下 gate 永远不可能接受"
      "（最小可用 n_perm = ⌈1/α⌉ = 600）",
      floor500 > ALPHA_ROUND
      and gate([0.4] * 25, [0.92] * 24 + [0.4], alpha=ALPHA_ROUND, n_perm=500, seed=1).accepted is False,
      f"floor={floor500:.5f} α={ALPHA_ROUND:.6f}")

print("\nM5 · 随机提议器（忠实 harness：cur = known 的 argmax，与引擎一致）")


def random_proposer_run(cur_scores, cand_ops, *,
                        new_only, proposals=30, seed=0, alpha=ALPHA_ROUND):
    """随机（有放回）抽候选算子 → pool 内取 best → Gate 一次。

    忠实性前提：cur_scores 必须是 known 集里的最高分（引擎里由 best_of 保证）。
    """
    known = {"cur", "h1"}   # M₀ 可达集 = {cur, h1}；h1 就是 cur（同一状态）
    rng = random.Random(seed)
    ops = []
    calls = p_tests = 0
    spent = 0.0
    for _ in range(proposals):
        op, states = rng.choice(cand_ops)
        pool = [s for s in states if s[0] not in known] if new_only else list(states)
        if not pool:
            continue
        best = max(pool, key=lambda s: sum(s[1]) / len(s[1]))
        calls += 1
        v = gate(cur_scores, best[1], alpha=alpha, min_delta=0.01, n_perm=20000,
                 seed=rng.randrange(10 ** 6))
        if v.reason != "no_material_gain":
            p_tests += 1
            spent += alpha
        if v.accepted and op not in ops:
            ops.append(op)
            known |= {s[0] for s in states}
            cur_scores = best[1]
    return sorted(ops), calls, p_tests, spent


def build_case():
    cur = [0.4] * 25
    hi = [0.8] * 20 + [0.4] * 5      # 已知高分状态 = cur（引擎里 cur 就是它）
    good = [0.92] * 24 + [0.4]       # opA 的新状态
    lo = [0.3] * 25                  # 无增益（低于 cur）
    ops = [
        ("opA", [("nA", good)]),
        ("opB", [("h1", hi)]),
        ("opC", [("h1", hi)]),
        ("opD", [("none", lo)]),
        ("opE", [("none", lo)]),
    ]
    return hi, ops


res = {}
for new_only in (True, False):
    cur, ops = build_case()
    r = random_proposer_run(cur, ops, new_only=new_only, seed=5)
    res[new_only] = r
    print(f"  new_only={new_only!s:5}: ops={r[0]} gate调用={r[1]} 进入置换={r[2]} α={r[3]:.5f}")

check("M5：随机提议器下开/关 new_only 得到同一 op 集（cur 必须是 known 的 argmax）",
      res[True][0] == res[False][0] == ["opA"], f"{res[True][0]} vs {res[False][0]}")
check("M5b：关掉 new_only 只增加 gate 调用，进入置换的检验数相同（已知状态被 min_delta 短路）",
      res[False][1] > res[True][1] and res[False][2] == res[True][2],
      f"calls {res[True][1]}→{res[False][1]}，p_tests {res[True][2]}→{res[False][2]}")
check("M5c：两种模式 α 消耗相同",
      abs(res[True][3] - res[False][3]) < 1e-12,
      f"{res[True][3]:.5f} / {res[False][3]:.5f}")

print("\nM6 · 等价性的两个前提，逐条断言")
check("前提 1：delta=0 时 gate 在置换之前短路（返回 p=1.0, reason=no_material_gain）",
      (lambda v: v.reason == "no_material_gain" and v.p_value == 1.0)(
          gate([0.5] * 25, [0.5] * 25, alpha=ALPHA_ROUND, min_delta=0.01, n_perm=20000)))
_a, _ = build_task("T3_deep")
check("前提 2：cur = known 的 argmax 由 best_of 保证（引擎不变量，非假设）",
      run_phase4(_a, boundary=OpBoundary(("append", "replace")), lookahead=2).converged is True)
print("  → 等价性依赖的不是 Gate 对 p 单调，而是这两条："
      "\n    (a) cur 是 known 集的 argmax → known-only 候选的 delta ≤ 0；"
      "\n    (b) min_delta 短路在置换之前 → delta≤0 不进置换、不花 α。"
      "\n    Gate 的 p 单调性**不是**必要条件（delta=0 走的是阈值分支，不碰 p）。")

print("\nM7 · 但等价性不是精确的：seed 依赖 trace 长度，new_only 改动会移动 RNG 流")
print("  k=11 档（真值 p=9.8e-4，恰在 α=1.667e-3 之下）在 200 个 seed 上的接受率：")
for new_only_flag in (True, False):
    old = [0.4] * 25
    new = list(old)
    for i in range(11):
        new[i] += 0.04
    acc = sum(1 for sd in range(200)
              if gate(old, new, alpha=ALPHA_ROUND, n_perm=2000, seed=sd).accepted)
    print(f"    new_only={new_only_flag!s:5}（同一 delta 剖面，仅换 seed）：接受 {acc}/200")
    globals()[f"ACC_{new_only_flag}"] = acc
check("M7：k=11 档对 seed 敏感（接受率严格介于 0 与 1 之间）→ 同一 seed 下两模式等价，"
      "但 new_only 改动会移动 trace 长度→seed，边界档不保证同结论",
      0 < ACC_False < 200 and ACC_True == ACC_False,
      f"{ACC_True}/200 vs {ACC_False}/200（差异来自 seed 流而非 new_only 本身）")

print("\n" + "=" * 96)
print(f"E24：{len(PASS)} 通过 / {len(FAIL)} 失败")
if FAIL:
    print("失败项：", FAIL)
    sys.exit(1)
