import unittest

from vector_residency_validator.budget import SyncMessageQueue
from vector_residency_validator.cache import CandidateResultCache
from vector_residency_validator.errors import QueueFullError, QueryReferenceLimitError, ResourceLimitError
from vector_residency_validator.models import (
    Candidate,
    Limits,
    QueryLease,
    QueryResult,
    SyncMessage,
    Tombstone,
    VectorRecord,
    VectorSegment,
)
from vector_residency_validator.residency import QueryReferenceRegistry, SegmentStore, TombstoneStore


def segment(segment_id: str, vector_id: str = "v", dimension: int = 1) -> VectorSegment:
    return VectorSegment.create(
        segment_id,
        1,
        (VectorRecord(vector_id, tuple(0.1 * i for i in range(dimension))),),
    )


def result(result_id: str = "q", vector_id: str = "v", generation: str = "g1") -> QueryResult:
    return QueryResult(
        query_id=result_id,
        generation_id=generation,
        epoch=1,
        strategy_digest="strategy-digest",
        tombstone_version=0,
        candidates=(Candidate(vector_id, 0.1, "s1", 1),),
        fingerprint=f"fp-{result_id}",
    )


class SegmentStoreTests(unittest.TestCase):
    def test_pinned_segment_is_not_reclaimed(self):
        store = SegmentStore(Limits())
        seg = segment("s1")
        store.add(seg)
        store.retain_generation("g1", ("s1",))
        store.pin("s1", "lease-1")
        self.assertEqual(store.reclaim_unreferenced(), [])
        self.assertTrue(store.contains("s1"))
        store.unpin("s1", "lease-1")
        store.release_generation("g1")
        self.assertEqual(store.reclaim_unreferenced(), ["s1"])
        self.assertFalse(store.contains("s1"))

    def test_segment_count_cap_is_hard(self):
        store = SegmentStore(Limits(segment_max_segments=1, segment_max_bytes=10_000))
        store.add(segment("s1"))
        with self.assertRaises(ResourceLimitError):
            store.add(segment("s2"))

    def test_checksum_conflict_is_rejected(self):
        store = SegmentStore(Limits())
        first = segment("s1", "v1")
        second = VectorSegment(
            segment_id="s1",
            version=1,
            records=(VectorRecord("v2", (9.0,)),),
            checksum="bad",
        )
        store.add(first)
        with self.assertRaises(ResourceLimitError):
            store.add(second)


class TombstoneStoreTests(unittest.TestCase):
    def test_snapshot_version_filters_records(self):
        store = TombstoneStore(Limits())
        first = store.add("a", at_ms=1)
        second = store.add("b", at_ms=2)
        old = store.snapshot(first.version)
        latest = store.snapshot(second.version)
        self.assertEqual(old.tombstone_ids, frozenset({"a"}))
        self.assertEqual(latest.tombstone_ids, frozenset({"a", "b"}))
        self.assertNotEqual(old.digest, latest.digest)

    def test_entry_cap_is_hard(self):
        store = TombstoneStore(Limits(tombstone_max_entries=1, tombstone_max_bytes=10_000))
        store.apply_record(Tombstone("a", 1))
        with self.assertRaises(ResourceLimitError):
            store.apply_record(Tombstone("b", 2))


class QueryReferenceTests(unittest.TestCase):
    def test_active_lease_cap_and_release(self):
        registry = QueryReferenceRegistry(Limits(query_reference_max_active=1))
        lease = QueryLease("l1", "q1", "idx", "g1", 1, ("s1",), 0, "d", 0)
        registry.acquire(lease)
        second = QueryLease("l2", "q2", "idx", "g1", 1, ("s1",), 0, "d", 1)
        with self.assertRaises(QueryReferenceLimitError):
            registry.acquire(second)
        registry.release("l1")
        registry.acquire(second)
        self.assertEqual(registry.active_count(), 1)


class CandidateCacheTests(unittest.TestCase):
    def test_generation_and_tombstone_barrier(self):
        cache = CandidateResultCache(Limits())
        cache.put("key", result(), created_at_ms=0)
        hit = cache.lookup(
            "key",
            generation_id="g1",
            tombstone_version=0,
            strategy_digest="strategy-digest",
            tombstone_ids=frozenset(),
            now_ms=1,
        )
        self.assertEqual(hit.fingerprint, "fp-q")
        stale = cache.lookup(
            "key",
            generation_id="g2",
            tombstone_version=0,
            strategy_digest="strategy-digest",
            tombstone_ids=frozenset(),
            now_ms=2,
        )
        self.assertIsNone(stale)
        poisoned = cache.lookup(
            "key",
            generation_id="g1",
            tombstone_version=0,
            strategy_digest="strategy-digest",
            tombstone_ids=frozenset({"v"}),
            now_ms=3,
        )
        self.assertIsNone(poisoned)
        self.assertEqual(cache.tombstone_rejections, 1)

    def test_lru_entry_cap_evicts_oldest(self):
        cache = CandidateResultCache(Limits(candidate_cache_max_entries=2))
        cache.put("k1", result("q1", "v1"), created_at_ms=0)
        cache.put("k2", result("q2", "v2"), created_at_ms=1)
        cache.lookup(
            "k1",
            generation_id="g1",
            tombstone_version=0,
            strategy_digest="strategy-digest",
            tombstone_ids=frozenset(),
            now_ms=2,
        )
        cache.put("k3", result("q3", "v3"), created_at_ms=3)
        self.assertIsNone(
            cache.lookup(
                "k2",
                generation_id="g1",
                tombstone_version=0,
                strategy_digest="strategy-digest",
                tombstone_ids=frozenset(),
                now_ms=4,
            )
        )
        self.assertIsNotNone(
            cache.lookup(
                "k1",
                generation_id="g1",
                tombstone_version=0,
                strategy_digest="strategy-digest",
                tombstone_ids=frozenset(),
                now_ms=5,
            )
        )
        self.assertGreaterEqual(cache.evictions, 1)


class SyncQueueTests(unittest.TestCase):
    def test_message_count_and_byte_caps(self):
        queue = SyncMessageQueue("r1", max_messages=1, max_bytes=10_000)
        message = SyncMessage.from_object("m1", "idx", "segment", "g1", {"ok": True}, 0)
        queue.put(message)
        with self.assertRaises(QueueFullError):
            queue.put(SyncMessage.from_object("m2", "idx", "segment", "g1", {"ok": True}, 1))
        self.assertEqual(len(queue.drain()), 1)


if __name__ == "__main__":
    unittest.main()
