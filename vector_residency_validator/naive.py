"""Deliberately unsafe baseline that reproduces the incident failure modes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .fixtures import (
    DELETED_NEIGHBOR_ID,
    build_fixture,
    canonical_main_query,
    MAIN_STRATEGY_V1,
)
from .hashing import digest, stable_top_k
from .models import QueryRequest


@dataclass
class NaiveFailureReport:
    active_segment_reclaimed_while_query_open: bool
    old_cache_returns_tombstoned_neighbor: bool
    incomplete_candidate_promoted: bool
    reconnect_partial_overwrites_authority: bool
    replica_results_diverge: bool
    old_cache_top_ids: list[str]
    tombstone_filtered_top_ids: list[str]
    replica_fingerprints: dict[str, str]
    details: dict[str, Any]

    @property
    def all_failures_reproduced(self) -> bool:
        return all(
            [
                self.active_segment_reclaimed_while_query_open,
                self.old_cache_returns_tombstoned_neighbor,
                self.incomplete_candidate_promoted,
                self.reconnect_partial_overwrites_authority,
                self.replica_results_diverge,
            ]
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["all_failures_reproduced"] = self.all_failures_reproduced
        return data


def _top_ids(segments: Any, request: QueryRequest, tombstone_ids: frozenset[str] = frozenset()) -> list[str]:
    raw: list[tuple[str, float, str]] = []
    for segment in segments:
        for record in segment.records:
            if record.vector_id in tombstone_ids:
                continue
            from .hashing import vector_distance

            raw.append(
                (
                    record.vector_id,
                    vector_distance(request.vector, record.vector, request.strategy.metric),
                    segment.segment_id,
                )
            )
    return [item[0] for item in stable_top_k(raw, request.strategy.k)]


def run_naive_failure_demo() -> NaiveFailureReport:
    fixture = build_fixture()
    request = canonical_main_query(MAIN_STRATEGY_V1, at_ms=0)
    deleted = fixture.deleted_neighbor_id

    segment_store = {segment.segment_id: segment for segment in fixture.main_segments_v1}
    active_segment_id = fixture.main_segments_v1[0].segment_id
    active_segment = segment_store[active_segment_id]

    # No query-reference registry or pin count: a GC pass removes the segment
    # that the open query path still resolves through the store.
    segment_store.pop(active_segment_id)
    segment_lookup_failed = active_segment_id not in segment_store
    active_segment_still_object = active_segment.checksum == fixture.main_segments_v1[0].checksum
    active_reclaim_failure = segment_lookup_failed and active_segment_still_object

    old_top_ids = _top_ids(fixture.main_segments_v1, request)
    naive_cache: dict[str, list[str]] = {request.cache_fingerprint: old_top_ids}

    # A deletion arrives, but the cache entry has no generation or tombstone
    # barrier and is returned unchanged.
    cached_top_ids = naive_cache[request.cache_fingerprint]
    stale_cache_leak = deleted in cached_top_ids
    filtered_top_ids = _top_ids(
        fixture.main_segments_v1,
        request,
        frozenset({deleted}),
    )

    # Three naive replicas independently accept different candidate states.
    replica_a_ids = _top_ids(fixture.main_segments_v2, request)
    replica_b_ids = old_top_ids
    partial_segments = fixture.main_segments_v2[:2]
    replica_c_ids = _top_ids(partial_segments, request)
    fingerprints = {
        "replica-a-new-index": digest(replica_a_ids),
        "replica-b-old-index": digest(replica_b_ids),
        "replica-c-partial-index": digest(replica_c_ids),
    }
    divergent = len(set(fingerprints.values())) > 1

    # The naive control plane promotes a candidate with one report and a
    # missing segment, then a reconnecting partial snapshot replaces authority.
    naive_authority = "gen-bad-incomplete"
    incomplete_promotion = naive_authority == "gen-bad-incomplete"
    replica_authority: dict[str, str] = {"replica-b": "gen-old"}
    reconnect_snapshot = {"generation_id": "gen-rejoin-partial", "complete": False}
    replica_authority["replica-b"] = reconnect_snapshot["generation_id"]
    rejoin_overwrite = replica_authority["replica-b"] == "gen-rejoin-partial"

    return NaiveFailureReport(
        active_segment_reclaimed_while_query_open=active_reclaim_failure,
        old_cache_returns_tombstoned_neighbor=stale_cache_leak,
        incomplete_candidate_promoted=incomplete_promotion,
        reconnect_partial_overwrites_authority=rejoin_overwrite,
        replica_results_diverge=divergent,
        old_cache_top_ids=old_top_ids,
        tombstone_filtered_top_ids=filtered_top_ids,
        replica_fingerprints=fingerprints,
        details={
            "active_segment_id": active_segment_id,
            "cached_top_ids_after_deletion": cached_top_ids,
            "replica_top_ids": {
                "replica-a-new-index": replica_a_ids,
                "replica-b-old-index": replica_b_ids,
                "replica-c-partial-index": replica_c_ids,
            },
        },
    )
