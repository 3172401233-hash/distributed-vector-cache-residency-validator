"""Deterministic vector fixtures and timeline inputs."""

from __future__ import annotations

from dataclasses import dataclass

from .models import QueryRequest, QueryStrategy, VectorRecord, VectorSegment

MAIN_INDEX = "vector-main"
OTHER_INDEX = "vector-analytics"
DELETED_NEIGHBOR_ID = "v-deleted-neighbor"

MAIN_STRATEGY_V1 = QueryStrategy(
    strategy_id="dense-topk",
    version=1,
    metric="l2",
    k=5,
    scoring_revision="distance-id-v1",
)

MAIN_STRATEGY_V2 = QueryStrategy(
    strategy_id="dense-topk",
    version=2,
    metric="l2",
    k=5,
    scoring_revision="distance-id-v2",
)

OTHER_STRATEGY = QueryStrategy(
    strategy_id="analytics-topk",
    version=1,
    metric="l2",
    k=3,
    scoring_revision="distance-id-v1",
)

MAIN_QUERY_VECTOR = (1.0, 0.0, 0.0, 0.0)
OTHER_QUERY_VECTOR = (0.2, -0.1, 0.3)


def record(vector_id: str, coordinates: tuple[float, ...], **metadata: str) -> VectorRecord:
    return VectorRecord(vector_id=vector_id, vector=coordinates, metadata=metadata)


def _main_records() -> tuple[VectorRecord, ...]:
    records = [
        record(
            DELETED_NEIGHBOR_ID,
            (0.985, 0.018, 0.0, 0.0),
            tenant="search",
            tier="hot",
        ),
        record(
            "v-live-neighbor-1",
            (0.92, 0.18, 0.02, 0.0),
            tenant="search",
            tier="hot",
        ),
        record(
            "v-live-neighbor-2",
            (0.86, 0.28, -0.03, 0.02),
            tenant="search",
            tier="warm",
        ),
        record(
            "v-live-neighbor-3",
            (0.80, 0.35, 0.05, -0.01),
            tenant="search",
            tier="warm",
        ),
    ]
    for index in range(44):
        coordinates = (
            round(0.15 + (index % 6) * 0.09, 4),
            round(0.45 + ((index * 5) % 7) * 0.05, 4),
            round(-0.35 + ((index * 3) % 5) * 0.12, 4),
            round(0.25 + ((index * 7) % 4) * 0.10, 4),
        )
        records.append(
            record(
                f"v-fill-{index:03d}",
                coordinates,
                tenant=f"tenant-{index % 4}",
                shard=str(index % 8),
            )
        )
    return tuple(records)


def _chunk_segments(
    records: tuple[VectorRecord, ...],
    prefix: str,
    *,
    version: int,
    chunk_size: int = 12,
    created_at_ms: int = 0,
) -> tuple[VectorSegment, ...]:
    segments: list[VectorSegment] = []
    for start in range(0, len(records), chunk_size):
        chunk = records[start : start + chunk_size]
        segment_index = start // chunk_size
        segments.append(
            VectorSegment.create(
                f"{prefix}-{segment_index:02d}",
                version,
                chunk,
                created_at_ms=created_at_ms + segment_index,
            )
        )
    return tuple(segments)


def main_segments_v1() -> tuple[VectorSegment, ...]:
    return _chunk_segments(_main_records(), "seg-main", version=1, created_at_ms=0)


def main_segments_v2() -> tuple[VectorSegment, ...]:
    live_records = tuple(
        item for item in _main_records() if item.vector_id != DELETED_NEIGHBOR_ID
    )
    new_records = [
        record("v-reindex-new-00", (0.72, 0.42, 0.11, 0.03), tenant="search", tier="new"),
        record("v-reindex-new-01", (0.66, 0.48, -0.08, 0.07), tenant="search", tier="new"),
        record("v-reindex-new-02", (0.74, 0.39, 0.16, -0.04), tenant="search", tier="new"),
        record("v-reindex-new-03", (0.61, 0.52, 0.04, 0.12), tenant="search", tier="new"),
    ]
    return _chunk_segments(
        live_records + tuple(new_records),
        "seg-new",
        version=2,
        chunk_size=13,
        created_at_ms=1000,
    )


def other_index_segments() -> tuple[VectorSegment, ...]:
    records = []
    for index in range(16):
        coordinates = (
            round(-0.8 + ((index * 11) % 17) * 0.1, 4),
            round(-0.6 + ((index * 7) % 13) * 0.09, 4),
            round(-0.5 + ((index * 5) % 11) * 0.1, 4),
        )
        records.append(record(f"analytics-v-{index:02d}", coordinates, board=f"b{index % 3}"))
    return _chunk_segments(tuple(records), "seg-analytics", version=1, chunk_size=16)


def canonical_main_query(strategy: QueryStrategy = MAIN_STRATEGY_V1, *, at_ms: int = 0) -> QueryRequest:
    return QueryRequest(
        query_id="q-main-canonical",
        vector=MAIN_QUERY_VECTOR,
        strategy=strategy,
        at_ms=at_ms,
    )


def canonical_other_query(*, at_ms: int = 0) -> QueryRequest:
    return QueryRequest(
        query_id="q-analytics-canonical",
        vector=OTHER_QUERY_VECTOR,
        strategy=OTHER_STRATEGY,
        at_ms=at_ms,
    )


def workload_query(index: int, strategy: QueryStrategy, *, at_ms: int = 0) -> QueryRequest:
    base = MAIN_QUERY_VECTOR
    perturbation = (
        0.015 * ((index * 13) % 9 - 4),
        0.012 * ((index * 7) % 11 - 5),
        0.010 * ((index * 5) % 7 - 3),
        0.008 * ((index * 3) % 5 - 2),
    )
    vector = tuple(round(base[dimension] + perturbation[dimension], 6) for dimension in range(4))
    return QueryRequest(
        query_id=f"q-work-{index:05d}",
        vector=vector,
        strategy=strategy,
        at_ms=at_ms,
    )


@dataclass(frozen=True)
class VectorFixture:
    main_index: str
    other_index: str
    main_segments_v1: tuple[VectorSegment, ...]
    main_segments_v2: tuple[VectorSegment, ...]
    other_segments: tuple[VectorSegment, ...]
    deleted_neighbor_id: str
    strategy_v1: QueryStrategy
    strategy_v2: QueryStrategy
    other_strategy: QueryStrategy


def build_fixture() -> VectorFixture:
    return VectorFixture(
        main_index=MAIN_INDEX,
        other_index=OTHER_INDEX,
        main_segments_v1=main_segments_v1(),
        main_segments_v2=main_segments_v2(),
        other_segments=other_index_segments(),
        deleted_neighbor_id=DELETED_NEIGHBOR_ID,
        strategy_v1=MAIN_STRATEGY_V1,
        strategy_v2=MAIN_STRATEGY_V2,
        other_strategy=OTHER_STRATEGY,
    )
