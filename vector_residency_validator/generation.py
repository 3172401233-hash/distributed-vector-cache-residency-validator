"""Generation manifests, strategy registry and authoritative promotion."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from .errors import AuthorityEvidenceError, IncompleteGenerationError
from .hashing import digest
from .models import (
    GenerationManifest,
    Limits,
    QueryStrategy,
    ReplicaEvidence,
    TombstoneSnapshot,
    VectorSegment,
)
from .residency import SegmentStore, TombstoneStore


class StrategyRegistry:
    def __init__(self) -> None:
        self._strategies: dict[str, QueryStrategy] = {}

    def register(self, strategy: QueryStrategy) -> QueryStrategy:
        self._strategies[strategy.strategy_key] = strategy
        return strategy

    def get(self, strategy_key: str) -> QueryStrategy:
        try:
            return self._strategies[strategy_key]
        except KeyError as exc:
            raise IncompleteGenerationError(f"query strategy {strategy_key} is unavailable") from exc

    def digest(self, strategy_key: str) -> str:
        return self.get(strategy_key).digest

    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._strategies))


def make_generation(
    index_name: str,
    generation_id: str,
    epoch: int,
    parent_id: str | None,
    segments: tuple[VectorSegment, ...] | list[VectorSegment],
    tombstone_snapshot: TombstoneSnapshot,
    strategy: QueryStrategy,
    created_at_ms: int,
    *,
    complete: bool = True,
) -> GenerationManifest:
    segment_tuple = tuple(segments)
    return GenerationManifest(
        index_name=index_name,
        generation_id=generation_id,
        epoch=epoch,
        parent_id=parent_id,
        segment_ids=tuple(segment.segment_id for segment in segment_tuple),
        segment_checksums={segment.segment_id: segment.checksum for segment in segment_tuple},
        tombstone_version=tombstone_snapshot.version,
        tombstone_digest=tombstone_snapshot.digest,
        strategy_key=strategy.strategy_key,
        strategy_digest=strategy.digest,
        created_at_ms=created_at_ms,
        complete=complete,
    )


def make_evidence(
    replica_id: str,
    manifest: GenerationManifest,
    *,
    complete: bool = True,
    ready_at_ms: int = 0,
) -> ReplicaEvidence:
    return ReplicaEvidence(
        replica_id=replica_id,
        generation_id=manifest.generation_id,
        manifest_digest=manifest.digest,
        segment_checksums_digest=digest(manifest.segment_checksums),
        tombstone_version=manifest.tombstone_version,
        tombstone_digest=manifest.tombstone_digest,
        strategy_digest=manifest.strategy_digest,
        complete=complete,
        ready_at_ms=ready_at_ms,
    )


@dataclass(frozen=True)
class AuthorityCommit:
    commit_id: str
    manifest: GenerationManifest
    evidence: tuple[ReplicaEvidence, ...]
    committed_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "commit_id": self.commit_id,
            "generation_id": self.manifest.generation_id,
            "epoch": self.manifest.epoch,
            "committed_at_ms": self.committed_at_ms,
            "evidence_replicas": [item.replica_id for item in self.evidence],
            "manifest_digest": self.manifest.digest,
        }


class AuthorityManager:
    """Single authoritative generation for one vector index."""

    def __init__(self, index_name: str, limits: Limits, max_history: int = 16):
        self.index_name = index_name
        self.limits = limits
        self.max_history = max_history
        self._current: GenerationManifest | None = None
        self._history: OrderedDict[str, GenerationManifest] = OrderedDict()
        self._evidence: dict[str, dict[str, ReplicaEvidence]] = {}
        self.commits: list[AuthorityCommit] = []
        self.rejected_promotions: list[dict[str, Any]] = []

    @property
    def current(self) -> GenerationManifest:
        if self._current is None:
            raise AuthorityEvidenceError(f"index {self.index_name} has no authoritative generation")
        return self._current

    @property
    def current_id(self) -> str:
        return self.current.generation_id

    def bootstrap(self, manifest: GenerationManifest) -> AuthorityCommit:
        if self._current is not None:
            raise AuthorityEvidenceError("authority is already bootstrapped")
        commit = AuthorityCommit(
            commit_id=f"commit-{manifest.generation_id}",
            manifest=manifest,
            evidence=(),
            committed_at_ms=manifest.created_at_ms,
        )
        self._set_current(manifest)
        self.commits.append(commit)
        return commit

    def _set_current(self, manifest: GenerationManifest) -> None:
        self._current = manifest
        self._history[manifest.generation_id] = manifest
        self._history.move_to_end(manifest.generation_id)
        while len(self._history) > self.max_history:
            self._history.popitem(last=False)

    def record_evidence(self, evidence: ReplicaEvidence) -> None:
        self._evidence.setdefault(evidence.generation_id, {})[evidence.replica_id] = evidence

    def evidence_for(self, generation_id: str) -> tuple[ReplicaEvidence, ...]:
        return tuple(self._evidence.get(generation_id, {}).values())

    def validate_manifest(
        self,
        manifest: GenerationManifest,
        segments: SegmentStore,
        tombstones: TombstoneStore,
        strategies: StrategyRegistry,
    ) -> list[str]:
        problems: list[str] = []
        if not manifest.complete:
            problems.append(f"generation {manifest.generation_id} is marked incomplete")
        if not manifest.generation_id or manifest.epoch <= 0:
            problems.append("generation id and epoch must be positive/non-empty")
        try:
            strategy = strategies.get(manifest.strategy_key)
            if strategy.digest != manifest.strategy_digest:
                problems.append("query strategy digest does not match registered strategy")
        except IncompleteGenerationError as exc:
            problems.append(str(exc))

        if len(manifest.segment_ids) != len(set(manifest.segment_ids)):
            problems.append("duplicate segment ids in generation manifest")
        for segment_id in manifest.segment_ids:
            segment = segments.get(segment_id) if segments.contains(segment_id) else None
            if segment is None:
                problems.append(f"missing segment {segment_id}")
                continue
            expected_checksum = manifest.segment_checksums.get(segment_id)
            if expected_checksum != segment.checksum:
                problems.append(f"checksum mismatch for segment {segment_id}")
        if set(manifest.segment_checksums) != set(manifest.segment_ids):
            problems.append("segment checksum map does not cover exactly the segment set")

        snapshot = tombstones.snapshot(manifest.tombstone_version)
        if snapshot.digest != manifest.tombstone_digest:
            problems.append(
                f"tombstone digest mismatch at version {manifest.tombstone_version}"
            )
        return problems

    def promote(
        self,
        manifest: GenerationManifest,
        evidence: Iterable[ReplicaEvidence],
        segments: SegmentStore,
        tombstones: TombstoneStore,
        strategies: StrategyRegistry,
        *,
        committed_at_ms: int | None = None,
    ) -> AuthorityCommit:
        problems = self.validate_manifest(manifest, segments, tombstones, strategies)
        current = self._current
        if current is not None and manifest.epoch <= current.epoch:
            problems.append(
                f"epoch regression: candidate {manifest.epoch} <= authority {current.epoch}"
            )

        distinct: dict[str, ReplicaEvidence] = {}
        expected_segment_digest = digest(manifest.segment_checksums)
        for item in evidence:
            if item.generation_id != manifest.generation_id:
                problems.append(f"evidence {item.replica_id} is for another generation")
                continue
            if item.manifest_digest != manifest.digest:
                problems.append(f"evidence {item.replica_id} has a different manifest digest")
            if not item.complete:
                problems.append(f"replica {item.replica_id} reports incomplete generation")
            if item.strategy_digest != manifest.strategy_digest:
                problems.append(f"replica {item.replica_id} strategy digest differs")
            if item.tombstone_version != manifest.tombstone_version:
                problems.append(f"replica {item.replica_id} tombstone version differs")
            if item.tombstone_digest != manifest.tombstone_digest:
                problems.append(f"replica {item.replica_id} tombstone digest differs")
            if item.segment_checksums_digest != expected_segment_digest:
                problems.append(f"replica {item.replica_id} segment checksum set differs")
            if item.complete:
                distinct[item.replica_id] = item

        if len(distinct) < self.limits.evidence_quorum:
            problems.append(
                f"evidence quorum {self.limits.evidence_quorum} not reached: "
                f"{len(distinct)} complete replicas"
            )

        if problems:
            record = {
                "generation_id": manifest.generation_id,
                "at_ms": manifest.created_at_ms if committed_at_ms is None else committed_at_ms,
                "problems": problems,
                "evidence_replicas": sorted({item.replica_id for item in evidence}),
            }
            self.rejected_promotions.append(record)
            raise AuthorityEvidenceError("; ".join(problems))

        committed_at = manifest.created_at_ms if committed_at_ms is None else committed_at_ms
        commit = AuthorityCommit(
            commit_id=f"commit-{manifest.generation_id}-{len(self.commits) + 1}",
            manifest=manifest,
            evidence=tuple(sorted(distinct.values(), key=lambda item: item.replica_id)),
            committed_at_ms=committed_at,
        )
        self._set_current(manifest)
        for item in commit.evidence:
            self.record_evidence(item)
        self.commits.append(commit)
        return commit

    def history_ids(self) -> tuple[str, ...]:
        return tuple(self._history)

    def report(self) -> dict[str, Any]:
        return {
            "index_name": self.index_name,
            "current_generation_id": self._current.generation_id if self._current else None,
            "current_epoch": self._current.epoch if self._current else None,
            "history": list(self.history_ids()),
            "commits": [commit.to_dict() for commit in self.commits],
            "rejected_promotions": self.rejected_promotions,
        }
