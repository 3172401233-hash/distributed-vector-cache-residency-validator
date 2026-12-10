"""Bounded residency stores for segments, tombstones and query references."""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Iterable

from .budget import MemoryLedger
from .errors import QueryReferenceLimitError, ResourceLimitError, SegmentUnavailableError
from .hashing import digest
from .models import (
    Limits,
    QueryLease,
    ResourceUsage,
    Tombstone,
    TombstoneSnapshot,
    VectorSegment,
)


class SegmentStore:
    """Immutable vector segments with lease pins and generation retention.

    A segment can be reclaimed only when no active query lease pins it and no
    retained generation manifest references it.
    """

    def __init__(self, limits: Limits, name: str = "vector-segments"):
        self.limits = limits
        self.name = name
        self._lock = threading.RLock()
        self._segments: dict[str, VectorSegment] = {}
        self._pins: dict[str, set[str]] = defaultdict(set)
        self._generation_refs: dict[str, set[str]] = defaultdict(set)
        self._last_access_ms: dict[str, int] = {}
        self.ledger = MemoryLedger(name, limits.segment_max_bytes)
        self.reclaimed_segments: list[str] = []

    def add(self, segment: VectorSegment, *, now_ms: int = 0) -> VectorSegment:
        with self._lock:
            existing = self._segments.get(segment.segment_id)
            if existing is not None:
                if existing.checksum != segment.checksum:
                    raise ResourceLimitError(
                        f"{self.name}: segment {segment.segment_id} checksum conflict"
                    )
                return existing
            if len(self._segments) >= self.limits.segment_max_segments:
                self.ledger.rejections += 1
                raise ResourceLimitError(
                    f"{self.name}: segment count cap {self.limits.segment_max_segments} reached"
                )
            self.ledger.reserve(segment.byte_size)
            self._segments[segment.segment_id] = segment
            self._last_access_ms[segment.segment_id] = now_ms
            return segment

    def get(self, segment_id: str) -> VectorSegment:
        with self._lock:
            segment = self._segments.get(segment_id)
            if segment is None:
                raise SegmentUnavailableError(f"segment {segment_id} is not resident")
            return segment

    def contains(self, segment_id: str) -> bool:
        with self._lock:
            return segment_id in self._segments

    def pin(self, segment_id: str, lease_id: str, *, now_ms: int = 0) -> None:
        with self._lock:
            if segment_id not in self._segments:
                raise SegmentUnavailableError(f"cannot pin missing segment {segment_id}")
            self._pins[segment_id].add(lease_id)
            self._last_access_ms[segment_id] = now_ms

    def unpin(self, segment_id: str, lease_id: str) -> None:
        with self._lock:
            pins = self._pins.get(segment_id)
            if pins:
                pins.discard(lease_id)
                if not pins:
                    self._pins.pop(segment_id, None)

    def pin_count(self, segment_id: str) -> int:
        with self._lock:
            return len(self._pins.get(segment_id, ()))

    def pinned_segment_ids(self) -> set[str]:
        with self._lock:
            return {segment_id for segment_id, pins in self._pins.items() if pins}

    def retain_generation(self, generation_id: str, segment_ids: Iterable[str]) -> None:
        with self._lock:
            for segment_id in segment_ids:
                self._generation_refs[segment_id].add(generation_id)

    def release_generation(self, generation_id: str) -> None:
        with self._lock:
            for segment_id, generations in list(self._generation_refs.items()):
                generations.discard(generation_id)
                if not generations:
                    self._generation_refs.pop(segment_id, None)

    def _reclaimable(self, segment_id: str) -> bool:
        return (
            not self._pins.get(segment_id)
            and not self._generation_refs.get(segment_id)
        )

    def reclaim_unreferenced(self) -> list[str]:
        """Remove segments with neither query pins nor generation references."""
        removed: list[str] = []
        with self._lock:
            for segment_id in list(self._segments):
                if self._reclaimable(segment_id):
                    segment = self._segments.pop(segment_id)
                    self.ledger.release(segment.byte_size)
                    self._pins.pop(segment_id, None)
                    self._generation_refs.pop(segment_id, None)
                    self._last_access_ms.pop(segment_id, None)
                    removed.append(segment_id)
                    self.reclaimed_segments.append(segment_id)
        return removed

    def force_reclaim_for_test(self, segment_id: str) -> None:
        """Test helper that simulates an unsafe GC deleting a pinned segment."""
        with self._lock:
            segment = self._segments.pop(segment_id)
            self.ledger.release(segment.byte_size)
            self.reclaimed_segments.append(segment_id)

    def segments(self) -> tuple[VectorSegment, ...]:
        with self._lock:
            return tuple(self._segments[segment_id] for segment_id in sorted(self._segments))

    def usage(self) -> ResourceUsage:
        with self._lock:
            return self.ledger.usage(
                count=len(self._segments),
                max_count=self.limits.segment_max_segments,
                peak_count=len(self._segments),
            )


class TombstoneStore:
    """Monotonic tombstone records and versioned snapshots."""

    def __init__(self, limits: Limits, name: str = "tombstones"):
        self.limits = limits
        self.name = name
        self._lock = threading.RLock()
        self._records: dict[str, Tombstone] = {}
        self.ledger = MemoryLedger(name, limits.tombstone_max_bytes)
        self.next_version = 1

    def add(
        self,
        vector_id: str,
        *,
        reason: str = "deleted",
        at_ms: int = 0,
        version: int | None = None,
    ) -> Tombstone:
        with self._lock:
            existing = self._records.get(vector_id)
            if existing is not None:
                return existing
            if len(self._records) >= self.limits.tombstone_max_entries:
                self.ledger.rejections += 1
                raise ResourceLimitError(
                    f"{self.name}: tombstone entry cap {self.limits.tombstone_max_entries} reached"
                )
            assigned_version = self.next_version if version is None else version
            if version is None:
                self.next_version += 1
            else:
                self.next_version = max(self.next_version, version + 1)
            tombstone = Tombstone(
                vector_id=vector_id,
                version=assigned_version,
                reason=reason,
                at_ms=at_ms,
            )
            self.ledger.reserve(tombstone.byte_size)
            self._records[vector_id] = tombstone
            return tombstone

    def apply_record(self, tombstone: Tombstone) -> Tombstone:
        return self.add(
            tombstone.vector_id,
            reason=tombstone.reason,
            at_ms=tombstone.at_ms,
            version=tombstone.version,
        )

    def contains(self, vector_id: str) -> bool:
        with self._lock:
            return vector_id in self._records

    def records(self) -> tuple[Tombstone, ...]:
        with self._lock:
            return tuple(sorted(self._records.values(), key=lambda item: (item.version, item.vector_id)))

    def snapshot(self, version: int | None = None) -> TombstoneSnapshot:
        with self._lock:
            records = self.records()
            if version is None:
                selected = records
                snapshot_version = max((item.version for item in records), default=0)
            else:
                selected = tuple(item for item in records if item.version <= version)
                snapshot_version = version
            ids = frozenset(item.vector_id for item in selected)
            digest_value = digest([item.to_dict() for item in selected])
            return TombstoneSnapshot(
                version=snapshot_version,
                tombstone_ids=ids,
                digest=digest_value,
                records=selected,
            )

    def digest_at(self, version: int) -> str:
        return self.snapshot(version).digest

    def latest_version(self) -> int:
        with self._lock:
            return max((item.version for item in self._records.values()), default=0)

    def usage(self) -> ResourceUsage:
        with self._lock:
            return self.ledger.usage(
                count=len(self._records),
                max_count=self.limits.tombstone_max_entries,
                peak_count=len(self._records),
            )


class QueryReferenceRegistry:
    """Hard-bounded active query references to index generations and segments."""

    def __init__(self, limits: Limits, name: str = "query-references"):
        self.limits = limits
        self.name = name
        self._lock = threading.RLock()
        self._leases: dict[str, QueryLease] = {}
        self.ledger = MemoryLedger(name, limits.query_reference_max_bytes)
        self.created = 0
        self.released = 0

    def acquire(self, lease: QueryLease) -> QueryLease:
        with self._lock:
            if len(self._leases) >= self.limits.query_reference_max_active:
                self.ledger.rejections += 1
                raise QueryReferenceLimitError(
                    f"{self.name}: active query cap {self.limits.query_reference_max_active} reached"
                )
            self.ledger.reserve(lease.byte_size)
            self._leases[lease.lease_id] = lease
            self.created += 1
            return lease

    def release(self, lease_id: str) -> QueryLease | None:
        with self._lock:
            lease = self._leases.pop(lease_id, None)
            if lease is not None:
                self.ledger.release(lease.byte_size)
                self.released += 1
            return lease

    def get(self, lease_id: str) -> QueryLease | None:
        with self._lock:
            return self._leases.get(lease_id)

    def active_count(self) -> int:
        with self._lock:
            return len(self._leases)

    def leases_for_generation(self, generation_id: str) -> tuple[QueryLease, ...]:
        with self._lock:
            return tuple(
                lease for lease in self._leases.values() if lease.generation_id == generation_id
            )

    def usage(self) -> ResourceUsage:
        with self._lock:
            return self.ledger.usage(
                count=len(self._leases),
                max_count=self.limits.query_reference_max_active,
                peak_count=self.created,
            )
