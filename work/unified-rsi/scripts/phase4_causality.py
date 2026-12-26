"""E25：三处追问的闭合（26.5% 的因果归属 / cur=argmax 的代码保证 / 8 格不可区分）。

追问 1｜k=11 档 26.5% 翻转是"分辨率误拒"还是"真实任务边界"？
    §24.1(a) 提示是前者（n_perm=20000 下同剖面转收），但没做 200 seed × 20000 的重跑。
    判别：同一 200 个 seed，n_perm=20000 重跑 →
      全部接受 → 26.5% 是 **n_perm=2000 的误拒率**，不是任务的不确定性；
      仍有一批被拒 → 另有原因。
    再做一层算术预测：hits ~ Bin(2000, p_true=9.77e-4)，接受条件 hits ≤ 2
    → 预测接受率 P(Bin(2000,9.77e-4) ≤ 2)。观测应落在预测附近（±0.1）。

追问 2｜cur = argmax(known) 需要代码保证
    `best_of` 内就地断言（check_argmax=True）；另加一个 mutant 演示：
    把 cur 换成"随机采一个 known 状态"后，new_only 开/关的 op 集是否真的分开——
    用来证明这条断言保护的是什么，而不是空断言。

追问 3｜8 格在观测精度内不可区分
    断言 8 格 p 全等于 1/20001（同一值），并给出"区分它们需要的 n_perm"：
    要分辨 5e-5 与 1e-4，地板需求 ≥ 1e5。
    另测一个反例：把某格 delta 从 1.0 降到 0.99，看 p 是否跳出地板
    ——若跳出，"floor-pinned 掩盖了接近 α 的风险"这条就被量化了。

术语｜n_perm 的两档下限
    硬下限 ⌈1/α⌉=600（否则永不可接受）；推荐下限 ⌈10/α⌉=20000（地板 ≤ α/10）。
    当前 2000 介于两者之间：地板 5e-4 < α 但 > α/10。
"""
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rsi.phase4 as P4  # noqa: E402
from rsi.gate import gate, recommended_n_perm  # noqa: E402
from rsi.phase4 import OpBoundary, best_of, run_phase4  # noqa: E402
from experiments.search_matrix import build_task  # noqa: E402

ALPHA = 0.05 / 30
PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def binom_cdf(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


print("=" * 96)
print("N1 · k=11 档：同一 200 seed，两种 n_perm（因果归属判别）")
old = [0.4] * 25
new = list(old)
for i in range(11):
    new[i] += 0.04

acc2000 = sum(1 for sd in range(200)
              if gate(old, new, alpha=ALPHA, n_perm=2000, seed=sd).accepted)
acc20000 = sum(1 for sd in range(200)
               if gate(old, new, alpha=ALPHA, n_perm=20000, seed=sd).accepted)
p_true = 2 ** (1 - 11)
print(f"  n_perm=2000 : 接受 {acc2000}/200（拒绝率 {1 - acc2000 / 200:.1%}）")
print(f"  n_perm=20000: 接受 {acc20000}/200（拒绝率 {1 - acc20000 / 200:.1%}）")
print(f"  理论真值 p=2^(1-11)={p_true:.6f}，α={ALPHA:.6f}")

check("N1：同一批 seed 在 n_perm=20000 下几乎全收（拒绝率 ≤ 5%）→ 26.5% 是分辨率误拒，"
      "不是任务边界的不确定性",
      (1 - acc20000 / 200) <= 0.05,
      f"2000:{acc2000}/200 → 20000:{acc20000}/200")

# 算术预测：接受条件 hits+1 <= α(n_perm+1)
for np_, label in ((2000, "2000"), (20000, "20000")):
    cap = int(math.floor(ALPHA * (np_ + 1) - 1))
    pred = binom_cdf(cap, np_, p_true)
    obs = acc2000 / 200 if np_ == 2000 else acc20000 / 200
    print(f"  预测 n_perm={label}: 接受条件 hits<={cap}，P={pred:.3f}；观测 {obs:.3f}")
    if np_ == 2000:
        pred2000, obs2000 = pred, obs
    else:
        pred20000, obs20000 = pred, obs

sig2000 = math.sqrt(pred2000 * (1 - pred2000) / 200)
z2000 = abs(obs2000 - pred2000) / sig2000
check(f"N2：n_perm=2000 的接受率与二项预测相符（判据 ≤2σ，实测 {z2000:.1f}σ）"
      " → 翻转是蒙特卡洛采样噪声，机制可算",
      z2000 <= 2.0, f"预测 {pred2000:.3f} / 观测 {obs2000:.3f}，σ={sig2000:.3f}，{z2000:.2f}σ")
sig20000 = math.sqrt(pred20000 * (1 - pred20000) / 200)
z20000 = abs(obs20000 - pred20000) / max(sig20000, 1e-6)
check(f"N2b：n_perm=20000 的接受率也符合预测（判据 ≤2σ，实测 {z20000:.1f}σ）",
      z20000 <= 2.0, f"预测 {pred20000:.3f} / 观测 {obs20000:.3f}，{z20000:.2f}σ")

print("\nN3 · n_perm 的两档下限，当前 2000 的位置")
hard = math.ceil(1 / ALPHA)
rec = recommended_n_perm(ALPHA)
print(f"  硬下限 ⌈1/α⌉={hard}；推荐下限 ⌈10/α⌉={rec}；当前默认 2000")
print(f"  地板 1/2001={1 / 2001:.6f}：< α({ALPHA:.6f}) ✓，但 > α/10({ALPHA / 10:.6f}) ✗")
check("N3：当前 n_perm=2000 满足硬下限 600、不满足推荐下限 6000（=⌈10/α⌉），"
      "地板 5e-4 落在 α/10 与 α 之间 → 是中间状态，不能写成'满足下限'",
      1 / 2001 < ALPHA and 1 / 2001 > ALPHA / 10 and hard == 600 and rec == 6000,
      f"hard={hard} rec={rec} floor={1 / 2001:.6f} α/10={ALPHA / 10:.6f}")
print(f"  注：批评稿写的推荐下限 20000 与公式不符——⌈10/α⌉=⌈6000.0⌉=6000；"
      f"20000 满足的是地板 ≤ α/30。")

print("\nN4 · cur = argmax(known) 的代码级保证")
from rsi.phase4 import _verify_cur_argmax, eval_program  # noqa: E402
_A0, _ = build_task("T3_deep")
_states = [["arg0", "arg1", "add"], ["arg0", "arg1", "add", "arg0", "add"]]
try:
    _verify_cur_argmax(_A0, eval_program, _states, -0.5)   # 故意给错 cur_score
    _direct = False
except AssertionError:
    _direct = True
check("N4：_verify_cur_argmax 对非 argmax 的 cur_score 直接报错（断言可触发）", _direct)


def shifted_best_of(anchor, run_fn, states, check_argmax=True):
    m, st, sc, ev = _orig_best_of(anchor, run_fn, states, check_argmax)
    return m - 0.1, st, sc, ev          # cur 不再是 argmax


_orig_best_of = P4.best_of
P4.best_of = shifted_best_of
silent = run_phase4(_A0, boundary=OpBoundary(("append", "replace")), lookahead=1)
loud = None
try:
    run_phase4(_A0, boundary=OpBoundary(("append", "replace")), lookahead=1, strict_invariants=True)
except AssertionError as e:
    loud = str(e)[:40]
P4.best_of = _orig_best_of
check("N4b：cur≠argmax 时，非 strict 模式静默跑完（converged 有值），"
      "strict 模式抛异常 → 断言堵住了'静默破坏'这条路径",
      isinstance(silent.converged, bool) and loud is not None,
      f"silent converged={silent.converged}, strict 报错={loud}")

_ok = 0
for kind in ("append", "append_replace"):
    for la in (1, 2):
        for task in ("T1_mul", "T2_shift", "T3_deep"):
            a, _ = build_task(task)
            bd = OpBoundary(("append",)) if kind == "append" else OpBoundary(("append", "replace"))
            try:
                run_phase4(a, boundary=bd, lookahead=la, strict_invariants=True)
                _ok += 1
            except AssertionError:
                pass
check("N4c：12 格在 strict_invariants=True 下全部不触发断言（真实路径满足不变量）",
      _ok == 12, f"{_ok}/12")

print("\nN5 · 8 格在观测精度内不可区分（含一个跳出地板的对照）")
LOG = []
_real_gate = P4.gate


def g20(old_s, new_s, **kw):
    kw["n_perm"] = 20000
    v = _real_gate(old_s, new_s, **kw)
    LOG.append(v.p_value)
    return v


P4.gate = g20
acc_p = []
for kind in ("append", "append_replace"):
    for la in (1, 2):
        for task in ("T1_mul", "T2_shift", "T3_deep"):
            LOG.clear()
            a, _ = build_task(task)
            bd = OpBoundary(("append",)) if kind == "append" else OpBoundary(("append", "replace"))
            run_phase4(a, boundary=bd, lookahead=la)
            acc_p += [p for p in LOG if p < ALPHA]
P4.gate = _real_gate
check("N5：8 个接受格在 n_perm=20000 下 p 完全相同（=1/20001），本实验无法区分谁更稳",
      len(acc_p) == 8 and len(set(round(p, 9) for p in acc_p)) == 1,
      f"n={len(acc_p)} 唯一值数={len(set(round(p, 9) for p in acc_p))}")

# 反例：把 k 从 12 降到 11（等价于某格 delta 略降），p 是否跳出地板
old11 = [0.4] * 25
new11 = list(old11)
for i in range(11):
    new11[i] += 0.04
p11 = gate(old11, new11, alpha=ALPHA, n_perm=20000, seed=3).p_value
print(f"  对照：k=11 档 p={p11:.5f}；8 个接受格 p={1 / 20001:.5f}（地板）")
check("N5b：真值极小（< 1e-5）与 k=11（1.3e-3）差 26 倍，说明地板来自真值极小、不是'任务稳'；"
      "地板把 '5e-5 与 1e-4' 这类逼近都压成同一个读数",
      p11 > 20 * (1 / 20001) and acc_p and max(acc_p) == min(acc_p),
      f"p11={p11:.5f} vs 地板={1 / 20001:.5f}")

pp, gap = 5e-5, 5e-5          # 要分辨 p=5e-5 与 1e-4
need = math.ceil(pp / (gap / 2) ** 2)   # se=sqrt(p/n) <= gap/2
print(f"  分辨 5e-5 与 1e-4 需要 se ≤ {gap / 2:.1e} → n_perm ≥ p/(δ/2)² = {need}")
check("N5c：当前 n_perm=20000 不足以分辨该量级（算术下限约 8e4），"
      "所以 8 格之间'谁更稳'在本实验里不可回答",
      20000 < need <= 200000, f"need={need}")

print("\nN7 · 8 格各自的 k（决定 'p ≤ ?' 的上界，不能只看地板）")
LOG2 = []


def g20b(old_s, new_s, **kw):
    kw["n_perm"] = 20000
    v = _real_gate(old_s, new_s, **kw)
    if v.accepted:
        d = [b - a for a, b in zip(old_s, new_s)]
        LOG2.append((sum(1 for x in d if x > 1e-12), v.p_value))
    return v


P4.gate = g20b
ks = []
for kind in ("append", "append_replace"):
    for la in (1, 2):
        for task in ("T1_mul", "T2_shift", "T3_deep"):
            LOG2.clear()
            a, _ = build_task(task)
            bd = OpBoundary(("append",)) if kind == "append" else OpBoundary(("append", "replace"))
            run_phase4(a, boundary=bd, lookahead=la)
            ks += [k for k, _ in LOG2]
P4.gate = _real_gate
kmin, kmax = min(ks), max(ks)
bound = 2 ** (1 - kmin)
print(f"  k 分布：min={kmin} max={kmax}（n={len(ks)}）→ 理论上界 2^(1-kmin)={bound:.2e}")
print(f"  观测地板 1/20001={1 / 20001:.1e}；地板覆盖 k ≥ 16（delta ≥ 0.64）")
check("N7：8 格 k 全 ≥ 24 → 可声称 p ≤ 2^(1-24)=1.19e-7（比观测地板 5e-5 严 420 倍），"
      "'p ≤ 5e-5' 是保守说法而不是上界",
      kmin >= 24 and bound < 1 / 20001 / 100,
      f"kmin={kmin} bound={bound:.2e}")

print("\nN8 · 地板覆盖的 k 区间 = 下一轮 delta 扫描的悬崖区")
k_alpha = math.ceil(1 + math.log2(1 / ALPHA))          # 理论 p ≤ α 的最小 k
k_floor = math.ceil(1 + math.log2(20000))              # 理论 p ≤ 地板 的最小 k
print(f"  理论 p=2^(1-k)：k≥{k_alpha} 才过 α；k≥{k_floor} 才落到地板")
print(f"  N=25 均匀 delta 时：悬崖区 delta ∈ [{k_alpha / 25:.2f}, {(k_floor - 1) / 25:.2f}]")
check("N8：悬崖区是 k∈[11,15]（N=25 均匀 delta → delta∈[0.44,0.60]），"
      "不是'delta 从 1.0 到 0.05 都稳'；下一轮 delta 扫描落这里",
      k_alpha == 11 and k_floor == 16, f"k_alpha={k_alpha} k_floor={k_floor}")

print("\nN6 · 文档落点（结构检查）")
readme = (ROOT / "README.md").read_text()
ev = (ROOT / "EVIDENCE.md").read_text()
check("N6：README 写明 8 格不可区分 + 两档 n_perm 下限（6000 为推荐下限，不是 20000）",
      "不可区分" in readme and "⌈1/α⌉" in readme and "⌈10/α⌉=6000" in readme)
check("N6c：README 明确 strict_invariants 默认关闭 = 默认不做完整检查",
      "默认关闭" in readme and "默认不是完整保证" in readme)
check("N6d：README 把观测地板(5e-5)与理论上界(1.19e-7)分开写，并给出验证所需 n_perm≈8.4e6",
      "观测地板" in readme and "1.19e-7" in readme and "8.4e6" in readme)
check("N6f：README 标注 delta 悬崖带 0.44–0.60 与当前 8 格均值 0.96",
      "0.44–0.60" in readme and "0.96" in readme)
check("N6g：README 区分两期 n_perm（E21=2000 / E25=20000），不混引",
      "两个时期" in readme and "E21 主实验用 2000" in readme)
check("N6e：README/EVIDENCE 的二项偏差按 σ 记（1.4σ，≤2σ），不写'±0.10 容差'",
      "1.4" in readme and "±0.10" not in readme)
check("N6b：EVIDENCE §25 记录 26.5% 的因果归属（分辨率误拒，不是任务边界）",
      "分辨率误拒" in ev)

print("\n" + "=" * 96)
print(f"E25：{len(PASS)} 通过 / {len(FAIL)} 失败")
if FAIL:
    print("失败项：", FAIL)
    sys.exit(1)
