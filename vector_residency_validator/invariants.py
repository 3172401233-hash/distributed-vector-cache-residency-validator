"""Independent reference evaluation and cluster invariant checks."""

from __future__ import annotations

from typing import Any

from .hashing import stable_top_k
from .models import Candidate, QueryRequest, QueryResult, TombstoneSnapshot
from .service import VectorReplica, result_fingerprint


def reference_candidates(
    segments: Any,
    request: QueryRequest,
    tombstone_ids: frozenset[str],
) -> list[tuple[str, float, str]]:
    raw: list[tuple[str, float, str]] = []
    for segment in segments:
        for record in segment.records:
            if record.vector_id in tombstone_ids:
                continue
            from .hashing import vector_distance

            distance = vector_distance(request.vector, record.vector, request.strategy.metric)
            raw.append((record.vector_id, distance, segment.segment_id))
    return stable_top_k(raw, request.strategy.k)


def reference_result(
    manifest: Any,
    segments: Any,
    tombstone_snapshot: TombstoneSnapshot,
    request: QueryRequest,
    *,
    replica_id: str = "reference",
) -> QueryResult:
    selected = reference_candidates(segments, request, tombstone_snapshot.tombstone_ids)
    candidates = tuple(
        Candidate(
            vector_id=vector_id,
            distance=distance,
            segment_id=segment_id,
            rank=rank + 1,
        )
        for rank, (vector_id, distance, segment_id) in enumerate(selected)
    )
    fingerprint = result_fingerprint(
        request,
        manifest.digest,
        manifest.tombstone_version,
        candidates,
    )
    return QueryResult(
        query_id=request.query_id,
        generation_id=manifest.generation_id,
        epoch=manifest.epoch,
        strategy_digest=manifest.strategy_digest,
        tombstone_version=manifest.tombstone_version,
        candidates=candidates,
        fingerprint=fingerprint,
        replica_id=replica_id,
    )


def check_replica_invariants(replica: VectorReplica) -> list[str]:
    violations: list[str] = []

    for lease in replica.references._leases.values():  # noqa: SLF001 - validator inspection
        for segment_id in lease.segment_ids:
            if not replica.segments.contains(segment_id):
                violations.append(
                    f"{replica.replica_id}: lease {lease.lease_id} references missing segment {segment_id}"
                )
                continue
            pins = replica.segments._pins.get(segment_id, set())  # noqa: SLF001
            if lease.lease_id not in pins:
                violations.append(
                    f"{replica.replica_id}: lease {lease.lease_id} does not pin {segment_id}"
                )

    for entry in replica.cache._entries.values():  # noqa: SLF001
        snapshot = replica.tombstones.snapshot(entry.tombstone_version)
        leaked = [
            candidate.vector_id
            for candidate in entry.result.candidates
            if candidate.vector_id in snapshot.tombstone_ids
        ]
        if leaked:
            violations.append(
                f"{replica.replica_id}: cache entry {entry.key[:12]} resurrects tombstoned ids {leaked}"
            )

    usage = replica.resource_usage()
    for name, item in usage.items():
        if item.bytes_used > item.max_bytes or item.count > item.max_count:
            violations.append(f"{replica.replica_id}/{name} exceeds hard cap")

    return violations


def check_cluster(
    cluster: Any,
    index_name: str,
    *,
    require_converged: bool = True,
) -> dict[str, Any]:
    runtime = cluster.indexes[index_name]
    violations: list[str] = []
    resource_ok, resource_violations = cluster.resource_within_limits()
    violations.extend(resource_violations)

    authority_id = runtime.authority.current.generation_id
    for replica_id, replica in runtime.replicas.items():
        violations.extend(check_replica_invariants(replica))
        current_id = replica.current_generation.generation_id if replica.current_generation else None
        if require_converged and current_id != authority_id:
            violations.append(
                f"{index_name}/{replica_id}: generation {current_id} != authority {authority_id}"
            )
        if len(replica.sync_queue) > replica.limits.sync_queue_max_messages:
            violations.append(f"{index_name}/{replica_id}: sync queue count cap exceeded")

    return {
        "index": index_name,
        "authority_generation": authority_id,
        "replica_generations": {
            replica_id: replica.current_generation.generation_id if replica.current_generation else None
            for replica_id, replica in runtime.replicas.items()
        },
        "resource_ok": resource_ok,
        "passed": not violations,
        "violations": violations,
    }
