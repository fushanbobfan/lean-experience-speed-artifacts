"""Per-fold metrics and the information estimates reported beside them."""

from __future__ import annotations

import lzma
import math

FILTERS = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}]


def mean_log2_calls(calls: dict[str, int | None], budget: int, analysis: list[str]) -> float:
    """Mean log2 calls to the first accepted proof over the analysis set, a failure counted as the budget."""
    values = [math.log2(calls[t] if calls.get(t) is not None and calls[t] <= budget else budget) for t in analysis]
    return sum(values) / len(values) if values else math.nan


def proved_fraction(calls: dict[str, int | None], budget: int) -> float:
    proved = [c is not None and c <= budget for c in calls.values()]
    return sum(proved) / len(proved) if proved else math.nan


def compressed_bytes(text: str) -> int:
    return len(lzma.compress(text.encode("utf-8"), format=lzma.FORMAT_RAW, filters=FILTERS))


def lzma_shared_bits(proof: str, experience: str) -> float:
    """C(proof) - C(proof | experience), with C(proof | experience) = C(experience + proof) - C(experience)."""
    alone = compressed_bytes(proof)
    given = compressed_bytes(experience + proof) - compressed_bytes(experience)
    return 8.0 * (alone - given)
