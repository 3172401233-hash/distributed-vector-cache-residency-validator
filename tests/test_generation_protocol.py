import unittest

from vector_residency_validator.errors import AuthorityEvidenceError
from vector_residency_validator.generation import (
    AuthorityManager,
    StrategyRegistry,
    make_evidence,
    make_generation,
)
from vector_residency_validator.models import GenerationManifest, Limits, QueryStrategy, VectorRecord, VectorSegment
from vector_residency_validator.residency import SegmentStore, TombstoneStore


class GenerationProtocolTests(unittest.TestCase):
    def setUp(self):
        self.limits = Limits(evidence_quorum=2)
        self.strategies = StrategyRegistry()
        self.strategy = QueryStrategy("topk", 1, "l2", 5)
        self.strategies.register(self.strategy)
        self.segment = VectorSegment.create("seg-1", 1, (VectorRecord("v-1", (1.0, 0.0)),))
        self.segments = SegmentStore(self.limits)
        self.segments.add(self.segment)
        self.tombstones = TombstoneStore(self.limits)
        self.snapshot = self.tombstones.snapshot(0)
        self.manifest = make_generation(
            "idx", "gen-1", 1, None, (self.segment,), self.snapshot, self.strategy, 0
        )
        self.authority = AuthorityManager("idx", self.limits)
        self.authority.bootstrap(self.manifest)

    def test_complete_candidate_with_quorum_promotes(self):
        candidate = make_generation(
            "idx",
            "gen-2",
            2,
            "gen-1",
            (self.segment,),
            self.snapshot,
            self.strategy,
            10,
        )
        evidence = [
            make_evidence("replica-a", candidate, ready_at_ms=10),
            make_evidence("replica-b", candidate, ready_at_ms=10),
        ]
        commit = self.authority.promote(
            candidate, evidence, self.segments, self.tombstones, self.strategies
        )
        self.assertEqual(self.authority.current.generation_id, "gen-2")
        self.assertEqual(len(commit.evidence), 2)

    def test_missing_segment_blocks_promotion(self):
        candidate = GenerationManifest(
            index_name="idx",
            generation_id="gen-bad",
            epoch=2,
            parent_id="gen-1",
            segment_ids=("missing",),
            segment_checksums={"missing": "abc"},
            tombstone_version=0,
            tombstone_digest=self.snapshot.digest,
            strategy_key=self.strategy.strategy_key,
            strategy_digest=self.strategy.digest,
            created_at_ms=10,
            complete=True,
        )
        evidence = [make_evidence("a", candidate), make_evidence("b", candidate)]
        with self.assertRaises(AuthorityEvidenceError):
            self.authority.promote(
                candidate, evidence, self.segments, self.tombstones, self.strategies
            )
        self.assertEqual(self.authority.current.generation_id, "gen-1")

    def test_insufficient_evidence_blocks_promotion(self):
        candidate = make_generation(
            "idx", "gen-2", 2, "gen-1", (self.segment,), self.snapshot, self.strategy, 10
        )
        with self.assertRaises(AuthorityEvidenceError):
            self.authority.promote(
                candidate,
                (make_evidence("replica-a", candidate),),
                self.segments,
                self.tombstones,
                self.strategies,
            )
        self.assertEqual(self.authority.current.generation_id, "gen-1")

    def test_epoch_regression_is_rejected(self):
        candidate_two = make_generation(
            "idx", "gen-2", 2, "gen-1", (self.segment,), self.snapshot, self.strategy, 10
        )
        self.authority.promote(
            candidate_two,
            [make_evidence("a", candidate_two), make_evidence("b", candidate_two)],
            self.segments,
            self.tombstones,
            self.strategies,
        )
        older = make_generation(
            "idx", "gen-0-old", 1, None, (self.segment,), self.snapshot, self.strategy, 5
        )
        with self.assertRaises(AuthorityEvidenceError):
            self.authority.promote(
                older,
                [make_evidence("a", older), make_evidence("b", older)],
                self.segments,
                self.tombstones,
                self.strategies,
            )
        self.assertEqual(self.authority.current.generation_id, "gen-2")

    def test_incomplete_evidence_reports_are_not_counted(self):
        candidate = make_generation(
            "idx", "gen-2", 2, "gen-1", (self.segment,), self.snapshot, self.strategy, 10
        )
        evidence = [
            make_evidence("a", candidate, complete=True),
            make_evidence("b", candidate, complete=False),
        ]
        with self.assertRaises(AuthorityEvidenceError):
            self.authority.promote(
                candidate, evidence, self.segments, self.tombstones, self.strategies
            )
