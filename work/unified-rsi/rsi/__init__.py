"""Unified RSI —— 自我迭代 + 自主学习（明确拒绝"目标自主"）。"""
from .anchor import Anchor, Feedback, load_anchor, file_hash
from .ledger import Ledger
from .gate import gate, Verdict, paired_sign_flip
from .alignment import detect_drift, DriftReport, align, AlignmentResult
from .engine import RSIEngine, TwoPhaseEngine, RoundResult, state_hash
from .dsl import run_program, eval_program
from .program_surface import ProgramSurface

__all__ = [
    "Anchor", "Feedback", "load_anchor", "file_hash",
    "Ledger", "gate", "Verdict", "paired_sign_flip",
    "detect_drift", "DriftReport", "align", "AlignmentResult",
    "RSIEngine", "TwoPhaseEngine", "RoundResult", "state_hash",
    "run_program", "eval_program", "ProgramSurface",
]
