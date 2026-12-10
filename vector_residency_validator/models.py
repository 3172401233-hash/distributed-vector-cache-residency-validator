"""Immutable domain objects and configurable memory/SLO limits."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .hashing import canonical_bytes, digest, text_bytes

L2 = "l2"
COSINE = "cosine"


@dataclass(frozen=True)
class QueryStrategy:
    strategy_id: str
    version: int
    metric: str = L2
    k: int = 5
    scoring_revision: str = "distance-id-v1"

    @property
    def digest(self) -> str:
        return digest(
            {
                "strategy_id": self.strategy_id,
                "version": self.version,
                "metric": self.metric,
                "k": self.k,
                "scoring_revision": self.scoring_revision,
            }
        )

    @property
    def strategy_key(self) -> str:
        return f"{self.strategy_id}@v{self.version}:{self.metric}:k{self.k}:{self.scoring_revision}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "version": self.version,
            "metric": self.metric,
            "k": self.k,
            "scoring_revision": self.scoring_revision,
            "digest": self.digest,
        }


@dataclass(frozen=True)
class VectorRecord:
    vector_id: str
    vector: tuple[float, ...]
    metadata: dict[str, str] = field(default_factory=dict)

    def canonical(self) -> dict[str, Any]:
        return {
            "vector_id": self.vector_id,
            "vector": list(self.vector),
            "metadata": dict(sorted(self.metadata.items())),
        }

    @property
    def byte_size(self) -> int:
        metadata_bytes = sum(
            text_bytes(key) + text_bytes(value) + 8
            for key, value in self.metadata.items()
        )
        return 64 + 8 * len(self.vector) + text_bytes(self.vector_id) + metadata_bytes


@dataclass(frozen=True)
class VectorSegment:
    segment_id: str
    version: int
    records: tuple[VectorRecord, ...]
    checksum: str
    created_at_ms: int = 0

    @classmethod
    def create(
        cls,
        segment_id: str,
        version: int,
        records: tuple[VectorRecord, ...],
        created_at_ms: int = 0,
    ) -> "VectorSegment":
        from .hashing import segment_checksum

        return cls(
            segment_id=segment_id,
            version=version,
            records=tuple(records),
            checksum=segment_checksum(records),
            created_at_ms=created_at_ms,
        )

    @property
    def record_ids(self) -> tuple[str, ...]:
        return tuple(record.vector_id for record in self.records)

    @property
    def byte_size(self) -> int:
        return 96 + sum(record.byte_size for record in self.records)

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "version": self.version,
            "checksum": self.checksum,
            "created_at_ms": self.created_at_ms,
            "records": [record.canonical() for record in self.records],
        }


@dataclass(frozen=True)
class Tombstone:
    vector_id: str
    version: int
    reason: str = "deleted"
    at_ms: int = 0

    @property
    def byte_size(self) -> int:
        return 48 + text_bytes(self.vector_id) + text_bytes(self.reason)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vector_id": self.vector_id,
            "version": self.version,
            "reason": self.reason,
            "at_ms": self.at_ms,
        }


@dataclass(frozen=True)
class TombstoneSnapshot:
    version: int
    tombstone_ids: frozenset[str]
    digest: str
    records: tuple[Tombstone, ...] = ()

    def contains(self, vector_id: str) -> bool:
        return vector_id in self.tombstone_ids

    @property
    def byte_size(self) -> int:
        return 64 + sum(text_bytes(vector_id) for vector_id in self.tombstone_ids)


@dataclass(frozen=True)
class GenerationManifest:
    index_name: str
    generation_id: str
    epoch: int
    parent_id: str | None
    segment_ids: tuple[str, ...]
    segment_checksums: dict[str, str]
    tombstone_version: int
    tombstone_digest: str
    strategy_key: str
    strategy_digest: str
    created_at_ms: int
    complete: bool = True

    def core(self) -> dict[str, Any]:
        return {
            "index_name": self.index_name,
            "generation_id": self.generation_id,
            "epoch": self.epoch,
            "parent_id": self.parent_id,
            "segment_ids": list(self.segment_ids),
            "segment_checksums": dict(sorted(self.segment_checksums.items())),
            "tombstone_version": self.tombstone_version,
            "tombstone_digest": self.tombstone_digest,
            "strategy_key": self.strategy_key,
            "strategy_digest": self.strategy_digest,
            "created_at_ms": self.created_at_ms,
            "complete": self.complete,
        }

    @property
    def digest(self) -> str:
        return digest(self.core())

    def to_dict(self) -> dict[str, Any]:
        data = self.core()
        data["digest"] = self.digest
        return data


@dataclass(frozen=True)
class ReplicaEvidence:
    replica_id: str
    generation_id: str
    manifest_digest: str
    segment_checksums_digest: str
    tombstone_version: int
    tombstone_digest: str
    strategy_digest: str
    complete: bool
    ready_at_ms: int

    @property
    def digest(self) -> str:
        return digest(
            {
                "replica_id": self.replica_id,
                "generation_id": self.generation_id,
                "manifest_digest": self.manifest_digest,
                "segment_checksums_digest": self.segment_checksums_digest,
                "tombstone_version": self.tombstone_version,
                "tombstone_digest": self.tombstone_digest,
                "strategy_digest": self.strategy_digest,
                "complete": self.complete,
                "ready_at_ms": self.ready_at_ms,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass(frozen=True)
class QueryRequest:
    query_id: str
    vector: tuple[float, ...]
    strategy: QueryStrategy
    at_ms: int = 0

    @property
    def cache_fingerprint(self) -> str:
        return digest(
            {
                "vector": list(self.vector),
                "strategy_digest": self.strategy.digest,
            }
        )


@dataclass(frozen=True)
class Candidate:
    vector_id: str
    distance: float
    segment_id: str
    rank: int = 0

    @property
    def byte_size(self) -> int:
        return 56 + text_bytes(self.vector_id) + text_bytes(self.segment_id)

    def canonical(self) -> dict[str, Any]:
        return {
            "vector_id": self.vector_id,
            "distance": self.distance,
            "segment_id": self.segment_id,
            "rank": self.rank,
        }


@dataclass(frozen=True)
class QueryResult:
    query_id: str
    generation_id: str
    epoch: int
    strategy_digest: str
    tombstone_version: int
    candidates: tuple[Candidate, ...]
    fingerprint: str
    replica_id: str = ""

    @property
    def byte_size(self) -> int:
        return 128 + sum(candidate.byte_size for candidate in self.candidates)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "generation_id": self.generation_id,
            "epoch": self.epoch,
            "strategy_digest": self.strategy_digest,
            "tombstone_version": self.tombstone_version,
            "candidates": [candidate.canonical() for candidate in self.candidates],
            "fingerprint": self.fingerprint,
            "replica_id": self.replica_id,
        }


@dataclass(frozen=True)
class QueryLease:
    lease_id: str
    query_id: str
    index_name: str
    generation_id: str
    epoch: int
    segment_ids: tuple[str, ...]
    tombstone_version: int
    strategy_digest: str
    created_at_ms: int

    @property
    def byte_size(self) -> int:
        return (
            160
            + text_bytes(self.lease_id)
            + text_bytes(self.query_id)
            + text_bytes(self.index_name)
            + text_bytes(self.generation_id)
            + sum(text_bytes(segment_id) for segment_id in self.segment_ids)
        )


@dataclass(frozen=True)
class SyncMessage:
    message_id: str
    index_name: str
    kind: str
    generation_id: str
    body: bytes
    created_at_ms: int

    @property
    def byte_size(self) -> int:
        return (
            96
            + text_bytes(self.message_id)
            + text_bytes(self.index_name)
            + text_bytes(self.kind)
            + text_bytes(self.generation_id)
            + len(self.body)
        )

    def object_body(self) -> Any:
        import json

        return json.loads(self.body.decode("utf-8"))

    @classmethod
    def from_object(
        cls,
        message_id: str,
        index_name: str,
        kind: str,
        generation_id: str,
        payload: Any,
        created_at_ms: int,
    ) -> "SyncMessage":
        return cls(
            message_id=message_id,
            index_name=index_name,
            kind=kind,
            generation_id=generation_id,
            body=canonical_bytes(payload),
            created_at_ms=created_at_ms,
        )


@dataclass(frozen=True)
class Limits:
    segment_max_segments: int = 96
    segment_max_bytes: int = 16 * 1024 * 1024
    tombstone_max_entries: int = 4096
    tombstone_max_bytes: int = 2 * 1024 * 1024
    query_reference_max_active: int = 512
    query_reference_max_bytes: int = 8 * 1024 * 1024
    candidate_cache_max_entries: int = 256
    candidate_cache_max_candidates: int = 4096
    candidate_cache_max_bytes: int = 4 * 1024 * 1024
    sync_queue_max_messages: int = 128
    sync_queue_max_bytes: int = 2 * 1024 * 1024
    evidence_quorum: int = 2
    convergence_limit_ms: int = 5000
    throughput_floor_ratio: float = 0.75
    p99_limit_ratio: float = 1.15
    benchmark_requests: int = 1200


@dataclass
class ResourceUsage:
    name: str
    count: int
    max_count: int
    bytes_used: int
    max_bytes: int
    peak_count: int = 0
    peak_bytes: int = 0
    rejections: int = 0

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)
