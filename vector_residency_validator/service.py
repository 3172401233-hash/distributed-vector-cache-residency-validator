"""Replica query path with generation pinning, leases and result caching."""

from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass
from typing import Any

from .cache import CandidateResultCache
from .errors import StaleGenerationError
from .hashing import digest, stable_top_k, vector_distance
from .models import (
    Candidate,
    Limits,
    QueryLease,
    QueryRequest,
    QueryResult,
    ResourceUsage,
)
from .residency import QueryReferenceRegistry, SegmentStore, TombstoneStore
from .budget import SyncMessageQueue


def result_fingerprint(
    request: QueryRequest,
    generation_digest: str,
    tombstone_version: int,
    candidates: tuple[Candidate, ...],
) -> str:
    return digest(
        {
            "query_fingerprint": request.cache_fingerprint,
            "generation_digest": generation_digest,
            "tombstone_version": tombstone_version,
            "candidates": [candidate.canonical() for candidate in candidates],
        }
    )


class QueryResponse:
    def __init__(self, result: QueryResult, lease: QueryLease, replica: "VectorReplica"):
        self.result = result
        self.lease = lease
        self._replica = replica
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._replica.finish_query(self.lease)

    def __enter__(self) -> "QueryResponse":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()


@dataclass
class ReplicaStats:
    queries: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    errors: int = 0
    leases_created: int = 0
    leases_closed: int = 0


class VectorReplica:
    def __init__(
        self,
        replica_id: str,
        index_name: str,
        limits: Limits,
        strategy_registry: Any,
    ):
        self.replica_id = replica_id
        self.index_name = index_name
        self.limits = limits
        self.strategy_registry = strategy_registry
        self.segments = SegmentStore(limits, name=f"segments:{replica_id}:{index_name}")
        self.tombstones = TombstoneStore(limits, name=f"tombstones:{replica_id}:{index_name}")
        self.references = QueryReferenceRegistry(
            limits, name=f"query-references:{replica_id}:{index_name}"
        )
        self.cache = CandidateResultCache(
            limits, name=f"candidate-cache:{replica_id}:{index_name}"
        )
        self.sync_queue = SyncMessageQueue(
            replica_id,
            limits.sync_queue_max_messages,
            limits.sync_queue_max_bytes,
        )
        self.current_generation: Any = None
        self._lock = threading.RLock()
        self._lease_counter = itertools.count(1)
        self.stats = ReplicaStats()

    def activate(self, manifest: Any) -> None:
        problems = self._validate_local_manifest(manifest)
        if problems:
            from .errors import IncompleteGenerationError

            raise IncompleteGenerationError(
                f"replica {self.replica_id} cannot activate {manifest.generation_id}: "
                + "; ".join(problems)
            )
        with self._lock:
            self.current_generation = manifest

    def _validate_local_manifest(self, manifest: Any) -> list[str]:
        problems: list[str] = []
        if not manifest.complete:
            problems.append("manifest incomplete flag")
        try:
            strategy = self.strategy_registry.get(manifest.strategy_key)
            if strategy.digest != manifest.strategy_digest:
                problems.append("strategy digest mismatch")
        except Exception as exc:  # registry error is part of completeness
            problems.append(str(exc))
        for segment_id in manifest.segment_ids:
            if not self.segments.contains(segment_id):
                problems.append(f"missing segment {segment_id}")
            else:
                segment = self.segments.get(segment_id)
                if segment.checksum != manifest.segment_checksums.get(segment_id):
                    problems.append(f"checksum mismatch {segment_id}")
        snapshot = self.tombstones.snapshot(manifest.tombstone_version)
        if snapshot.digest != manifest.tombstone_digest:
            problems.append("tombstone digest mismatch")
        return problems

    def finish_query(self, lease: QueryLease) -> None:
        for segment_id in lease.segment_ids:
            self.segments.unpin(segment_id, lease.lease_id)
        released = self.references.release(lease.lease_id)
        if released is not None:
            self.stats.leases_closed += 1

    def query(self, request: QueryRequest, *, now_ms: int | None = None) -> QueryResponse:
        now = request.at_ms if now_ms is None else now_ms
        lease: QueryLease | None = None
        try:
            with self._lock:
                manifest = self.current_generation
                if manifest is None:
                    raise StaleGenerationError(
                        f"replica {self.replica_id} has no active generation for {self.index_name}"
                    )
                if request.strategy.digest != manifest.strategy_digest:
                    raise StaleGenerationError(
                        "request query strategy is not bound to the authoritative generation"
                    )
                problems = self._validate_local_manifest(manifest)
                if problems:
                    from .errors import IncompleteGenerationError

                    raise IncompleteGenerationError("; ".join(problems))

                tombstone_snapshot = self.tombstones.snapshot(manifest.tombstone_version)
                lease_id = f"lease-{self.replica_id}-{request.query_id}-{next(self._lease_counter)}"
                lease = QueryLease(
                    lease_id=lease_id,
                    query_id=request.query_id,
                    index_name=self.index_name,
                    generation_id=manifest.generation_id,
                    epoch=manifest.epoch,
                    segment_ids=manifest.segment_ids,
                    tombstone_version=manifest.tombstone_version,
                    strategy_digest=manifest.strategy_digest,
                    created_at_ms=now,
                )
                self.references.acquire(lease)
                for segment_id in manifest.segment_ids:
                    self.segments.pin(segment_id, lease_id, now_ms=now)
                self.stats.leases_created += 1
                self.stats.queries += 1

                cache_key = request.cache_fingerprint
                cached = self.cache.lookup(
                    cache_key,
                    generation_id=manifest.generation_id,
                    tombstone_version=manifest.tombstone_version,
                    strategy_digest=manifest.strategy_digest,
                    tombstone_ids=tombstone_snapshot.tombstone_ids,
                    now_ms=now,
                )
                if cached is not None:
                    self.stats.cache_hits += 1
                    return QueryResponse(cached, lease, self)

                raw_candidates: list[tuple[str, float, str]] = []
                for segment_id in manifest.segment_ids:
                    segment = self.segments.get(segment_id)
                    for record in segment.records:
                        if tombstone_snapshot.contains(record.vector_id):
                            continue
                        distance = vector_distance(
                            request.vector,
                            record.vector,
                            request.strategy.metric,
                        )
                        raw_candidates.append((record.vector_id, distance, segment_id))

                selected = stable_top_k(raw_candidates, request.strategy.k)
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
                result = QueryResult(
                    query_id=request.query_id,
                    generation_id=manifest.generation_id,
                    epoch=manifest.epoch,
                    strategy_digest=manifest.strategy_digest,
                    tombstone_version=manifest.tombstone_version,
                    candidates=candidates,
                    fingerprint=fingerprint,
                    replica_id=self.replica_id,
                )
                self.cache.put(
                    cache_key,
                    result,
                    created_at_ms=now,
                    last_used_ms=now,
                )
                self.stats.cache_misses += 1
                return QueryResponse(result, lease, self)
        except Exception:
            self.stats.errors += 1
            if lease is not None:
                self.finish_query(lease)
            raise

    def execute(self, request: QueryRequest, *, now_ms: int | None = None) -> QueryResult:
        with self.query(request, now_ms=now_ms) as response:
            return response.result

    def resource_usage(self) -> dict[str, ResourceUsage]:
        return {
            "segments": self.segments.usage(),
            "tombstones": self.tombstones.usage(),
            "query_references": self.references.usage(),
            "candidate_cache": self.cache.usage(),
            "sync_queue": self.sync_queue.usage(),
        }

    def memory_report(self) -> dict[str, Any]:
        return {name: usage.to_dict() for name, usage in self.resource_usage().items()}

    def summary(self) -> dict[str, Any]:
        return {
            "replica_id": self.replica_id,
            "index_name": self.index_name,
            "current_generation_id": (
                self.current_generation.generation_id if self.current_generation else None
            ),
            "stats": self.stats.__dict__,
            "cache": {
                "entries": len(self.cache),
                "hits": self.cache.hits,
                "misses": self.cache.misses,
                "stale_generation_rejections": self.cache.stale_generation_rejections,
                "tombstone_rejections": self.cache.tombstone_rejections,
                "evictions": self.cache.evictions,
                "candidates": self.cache.candidate_count_usage()[0],
            },
            "active_leases": self.references.active_count(),
            "pinned_segments": sorted(self.segments.pinned_segment_ids()),
            "queue_size": len(self.sync_queue),
            "resources": self.memory_report(),
        }
