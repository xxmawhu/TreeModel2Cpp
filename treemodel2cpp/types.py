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
]
FloatType = Literal["float", "double"]

__all__ = ["MethodType", "FloatType"]
