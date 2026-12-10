"""Canonical serialization, digests, vector distances and percentiles."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from typing import Any


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(value: Any) -> str:
    return sha256_hex(canonical_bytes(value))


def text_bytes(value: str) -> int:
    return len(value.encode("utf-8"))


def segment_checksum(records: Sequence[Any]) -> str:
    return digest([record.canonical() for record in records])


def vector_distance(left: Sequence[float], right: Sequence[float], metric: str) -> float:
    if len(left) != len(right):
        raise ValueError("vector dimensions differ")
    if metric == "l2":
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))
    if metric == "cosine":
        dot = sum(a * b for a, b in zip(left, right))
        norm_left = math.sqrt(sum(a * a for a in left))
        norm_right = math.sqrt(sum(b * b for b in right))
        if norm_left == 0.0 or norm_right == 0.0:
            return math.inf
        cosine = dot / (norm_left * norm_right)
        cosine = max(-1.0, min(1.0, cosine))
        return 1.0 - cosine
    raise ValueError(f"unknown metric: {metric}")


def percentile(samples: Sequence[float], percent: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (percent / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = min(low + 1, len(ordered) - 1)
    fraction = rank - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


def stable_top_k(
    candidates: Sequence[tuple[str, float, str]],
    k: int,
) -> list[tuple[str, float, str]]:
    """Select deterministic top-k by distance and then vector id."""
    if k <= 0:
        raise ValueError("k must be positive")
    ordered = sorted(candidates, key=lambda item: (item[1], item[0], item[2]))
    return ordered[:k]
