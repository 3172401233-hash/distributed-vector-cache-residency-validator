"""Generation and tombstone-aware candidate result cache."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

from .budget import MemoryLedger
from .errors import ResourceLimitError
from .models import Candidate, Limits, QueryResult, ResourceUsage


@dataclass
class CacheEntry:
    key: str
    result: QueryResult
    generation_id: str
    tombstone_version: int
    strategy_digest: str
    created_at_ms: int
    last_used_ms: int

    @property
    def byte_size(self) -> int:
        return self.result.byte_size + 128 + len(self.key.encode("utf-8"))


class CandidateResultCache:
    """LRU candidate cache with count, candidate-count and byte caps.

    Entries are not shared across generation, tombstone barrier or strategy.
    Lookup also rechecks every candidate against the generation tombstone set.
    """

    def __init__(self, limits: Limits, name: str = "candidate-result-cache"):
        self.limits = limits
        self.name = name
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self._candidate_count = 0
        self.ledger = MemoryLedger(name, limits.candidate_cache_max_bytes)
        self.hits = 0
        self.misses = 0
        self.stale_generation_rejections = 0
        self.tombstone_rejections = 0
        self.evictions = 0
        self.puts = 0

    def _evict_one(self) -> CacheEntry:
        _, entry = self._entries.popitem(last=False)
        self._candidate_count -= len(entry.result.candidates)
        self.ledger.release(entry.byte_size)
        self.evictions += 1
        return entry

    def _make_room(self, incoming: CacheEntry) -> None:
        while self._entries and (
            len(self._entries) >= self.limits.candidate_cache_max_entries
            or self._candidate_count + len(incoming.result.candidates)
            > self.limits.candidate_cache_max_candidates
            or self.ledger.used_bytes + incoming.byte_size > self.limits.candidate_cache_max_bytes
        ):
            self._evict_one()

        if (
            len(self._entries) >= self.limits.candidate_cache_max_entries
            or self._candidate_count + len(incoming.result.candidates)
            > self.limits.candidate_cache_max_candidates
            or incoming.byte_size > self.limits.candidate_cache_max_bytes
        ):
            raise ResourceLimitError(
                f"{self.name}: single candidate result exceeds cache limits "
                f"(entries={len(self._entries)}, candidates={self._candidate_count}, "
                f"bytes={self.ledger.used_bytes}, incoming={incoming.byte_size})"
            )

    def put(
        self,
        key: str,
        result: QueryResult,
        *,
        created_at_ms: int,
        last_used_ms: int | None = None,
    ) -> CacheEntry:
        existing = self._entries.get(key)
        if existing is not None:
            self._entries.pop(key)
            self._candidate_count -= len(existing.result.candidates)
            self.ledger.release(existing.byte_size)

        entry = CacheEntry(
            key=key,
            result=result,
            generation_id=result.generation_id,
            tombstone_version=result.tombstone_version,
            strategy_digest=result.strategy_digest,
            created_at_ms=created_at_ms,
            last_used_ms=created_at_ms if last_used_ms is None else last_used_ms,
        )
        self._make_room(entry)
        self.ledger.reserve(entry.byte_size)
        self._entries[key] = entry
        self._candidate_count += len(result.candidates)
        self.puts += 1
        return entry

    def lookup(
        self,
        key: str,
        *,
        generation_id: str,
        tombstone_version: int,
        strategy_digest: str,
        tombstone_ids: frozenset[str],
        now_ms: int,
    ) -> QueryResult | None:
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        if (
            entry.generation_id != generation_id
            or entry.tombstone_version != tombstone_version
            or entry.strategy_digest != strategy_digest
        ):
            self.stale_generation_rejections += 1
            self.misses += 1
            return None
        if any(candidate.vector_id in tombstone_ids for candidate in entry.result.candidates):
            self.tombstone_rejections += 1
            self.misses += 1
            self._entries.pop(key, None)
            self._candidate_count -= len(entry.result.candidates)
            self.ledger.release(entry.byte_size)
            self.evictions += 1
            return None
        entry.last_used_ms = now_ms
        self._entries.move_to_end(key)
        self.hits += 1
        return entry.result

    def invalidate_generation(self, generation_id: str) -> int:
        removed = 0
        for key in list(self._entries):
            entry = self._entries[key]
            if entry.generation_id == generation_id:
                self._entries.pop(key)
                self._candidate_count -= len(entry.result.candidates)
                self.ledger.release(entry.byte_size)
                removed += 1
        self.evictions += removed
        return removed

    def __len__(self) -> int:
        return len(self._entries)

    def contains_generation(self, generation_id: str) -> bool:
        return any(entry.generation_id == generation_id for entry in self._entries.values())

    def usage(self) -> ResourceUsage:
        usage = self.ledger.usage(
            count=len(self._entries),
            max_count=self.limits.candidate_cache_max_entries,
            peak_count=len(self._entries),
        )
        usage.name = self.name
        return usage

    def candidate_count_usage(self) -> tuple[int, int]:
        return self._candidate_count, self.limits.candidate_cache_max_candidates
