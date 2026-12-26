#!/usr/bin/env bash
# 一键全量回归：anchor → demo A/B/C/D → 27 项验证 → 对照 → 扩展统计 → 两阶段不变量 → 宏算子探针
set -euo pipefail
cd "$(dirname "$0")/.."

python3 scripts/make_anchor.py
python3 scripts/make_anchor_tiers.py
echo
python3 scripts/run_demo.py
echo
python3 scripts/run_tiers_demo.py
echo
python3 scripts/demo_c.py
echo
python3 scripts/demo_d_recovery.py
echo
python3 scripts/verify.py
echo
python3 scripts/run_controls.py
echo
python3 scripts/verify_c1_extended.py
echo
python3 scripts/verify_p6_gradual_drift.py
echo
python3 scripts/verify_two_phase.py
echo
python3 experiments/macro_probe.py
echo
python3 experiments/macro_enum.py
echo
python3 experiments/batch_macro.py
echo
python3 scripts/verify_batch.py
echo
python3 scripts/phase3_closure.py
echo
python3 scripts/phase3_t4.py
echo
python3 scripts/phase3_analytic.py
echo
python3 scripts/verify_cert.py
echo
python3 scripts/domain_scale.py
echo
python3 scripts/infer_domain.py
echo
python3 scripts/opt_in_audit.py
echo
python3 scripts/crossover_by_effect.py
echo
python3 scripts/weight_align.py
python3 scripts/weight_seam.py
python3 scripts/weight_temporal.py
echo
python3 scripts/phase4.py
echo
python3 scripts/phase4_causality.py
python3 scripts/certify_invariant.py
python3 scripts/phase4_marginal.py
python3 scripts/phase4_audit.py
