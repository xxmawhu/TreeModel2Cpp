from __future__ import annotations

from typing import Literal

MethodType = Literal[
    "auto",
    "soa",
    "branch_free",
    "if_else",
    "oblivious_scalar",
    "oblivious_simd",
    "oblivious_hybrid",
    "oblivious_hybrid_blend",
    "oblivious_simd_blend_regroup",
    "oblivious_hybrid_blend_regroup",
    "soa_dedup",
    "soa_dedup_blend",
    "cross_sample_simd",
]
FloatType = Literal["float", "double"]

__all__ = ["MethodType", "FloatType"]
