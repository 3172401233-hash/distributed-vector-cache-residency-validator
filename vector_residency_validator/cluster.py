"""In-process distributed vector cluster and deterministic chaos control plane."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .generation import (
    AuthorityManager,
    StrategyRegistry,
    make_evidence,
    make_generation,
)
from .models import (
    GenerationManifest,
    Limits,
    QueryRequest,
    QueryResult,
    ReplicaEvidence,
    QueryStrategy,
    SyncMessage,
    Tombstone,
    VectorRecord,
    VectorSegment,
)
from .residency import SegmentStore, TombstoneStore
from .service import VectorReplica


@dataclass
class IndexRuntime:
    name: str
    limits: Limits
    strategies: StrategyRegistry
    authority: AuthorityManager
    catalog_segments: SegmentStore
    catalog_tombstones: TombstoneStore
    replicas: dict[str, VectorReplica] = field(default_factory=dict)
    generation_counter: int = 1
    message_counter: int = 0
    event_log: list[dict[str, Any]] = field(default_factory=list)

    def next_generation_id(self) -> str:
        self.generation_counter += 1
        return f"gen-{self.generation_counter:06d}"

    def next_message_id(self) -> str:
        self.message_counter += 1
        return f"msg-{self.name}-{self.message_counter:06d}"

    def event(self, kind: str, **details: Any) -> dict[str, Any]:
        item = {"kind": kind, **details}
        self.event_log.append(item)
        return item


class VectorCluster:
    def __init__(
        self,
        limits: Limits | None = None,
        replica_ids: tuple[str, ...] = ("replica-a", "replica-b", "replica-c"),
        now_ms: int = 0,
    ):
        self.limits = limits or Limits()
        self.replica_ids = tuple(replica_ids)
        self.now_ms = now_ms
        self.indexes: dict[str, IndexRuntime] = {}

    def advance(self, milliseconds: int) -> int:
        self.now_ms += int(milliseconds)
        return self.now_ms

    def retire_generation(self, index_name: str, generation_id: str) -> dict[str, list[str]]:
        """Drop generation retention after all query leases for it have ended."""
        runtime = self._runtime(index_name)
        removed: dict[str, list[str]] = {"catalog": []}
        runtime.catalog_segments.release_generation(generation_id)
        removed["catalog"] = runtime.catalog_segments.reclaim_unreferenced()
        for replica_id, replica in runtime.replicas.items():
            replica.segments.release_generation(generation_id)
            removed[replica_id] = replica.segments.reclaim_unreferenced()
        runtime.event("generation-retired", generation_id=generation_id, removed=removed)
        return removed

    def _runtime(self, index_name: str) -> IndexRuntime:
        try:
            return self.indexes[index_name]
        except KeyError as exc:
            raise KeyError(f"unknown index {index_name}") from exc

    def _new_replica(self, index_name: str, replica_id: str) -> VectorReplica:
        return VectorReplica(replica_id, index_name, self.limits, self.indexes[index_name].strategies)

    def bootstrap_index(
        self,
        index_name: str,
        segments: tuple[VectorSegment, ...] | list[VectorSegment],
        tombstones: tuple[Tombstone, ...] | list[Tombstone] = (),
        strategy: Any | None = None,
        *,
        now_ms: int | None = None,
    ) -> IndexRuntime:
        if index_name in self.indexes:
            raise ValueError(f"index {index_name} already bootstrapped")
        at = self.now_ms if now_ms is None else now_ms
        strategies = StrategyRegistry()
        if strategy is not None:
            strategies.register(strategy)
        runtime = IndexRuntime(
            name=index_name,
            limits=self.limits,
            strategies=strategies,
            authority=AuthorityManager(index_name, self.limits),
            catalog_segments=SegmentStore(self.limits, name=f"catalog-segments:{index_name}"),
            catalog_tombstones=TombstoneStore(self.limits, name=f"catalog-tombstones:{index_name}"),
        )
        self.indexes[index_name] = runtime

        segment_tuple = tuple(segments)
        for segment in segment_tuple:
            runtime.catalog_segments.add(segment, now_ms=at)
        for tombstone in tombstones:
            runtime.catalog_tombstones.apply_record(tombstone)

        snapshot = runtime.catalog_tombstones.snapshot(0)
        manifest = make_generation(
            index_name,
            "gen-000001",
            1,
            None,
            segment_tuple,
            snapshot,
            strategy,
            at,
            complete=True,
        )
        runtime.authority.bootstrap(manifest)
        runtime.catalog_segments.retain_generation(manifest.generation_id, manifest.segment_ids)

        for replica_id in self.replica_ids:
            replica = self._new_replica(index_name, replica_id)
            for segment in segment_tuple:
                replica.segments.add(segment, now_ms=at)
                replica.segments.retain_generation(manifest.generation_id, (segment.segment_id,))
            for tombstone in tombstones:
                replica.tombstones.apply_record(tombstone)
            replica.activate(manifest)
            replica.staged_generation = manifest
            runtime.replicas[replica_id] = replica

        runtime.event(
            "bootstrap",
            at_ms=at,
            generation_id=manifest.generation_id,
            segment_count=len(segment_tuple),
            tombstone_count=len(tombstones),
            replicas=list(self.replica_ids),
        )
        return runtime

    def add_tombstone_generation(
        self,
        index_name: str,
        vector_id: str,
        *,
        reason: str = "deleted-by-validator",
        at_ms: int | None = None,
        distribute: bool = True,
    ) -> GenerationManifest:
        runtime = self._runtime(index_name)
        at = self.now_ms if at_ms is None else at_ms
        tombstone = runtime.catalog_tombstones.add(vector_id, reason=reason, at_ms=at)
        current = runtime.authority.current
        snapshot = runtime.catalog_tombstones.snapshot(tombstone.version)
        strategy = runtime.strategies.get(current.strategy_key)
        segments = runtime.catalog_segments.segments()
        manifest = make_generation(
            index_name,
            runtime.next_generation_id(),
            current.epoch + 1,
            current.generation_id,
            segments,
            snapshot,
            strategy,
            at,
            complete=True,
        )
        runtime.event(
            "tombstone-added",
            at_ms=at,
            vector_id=vector_id,
            version=tombstone.version,
            generation_id=manifest.generation_id,
        )
        if distribute:
            self.distribute_generation(index_name, manifest, now_ms=at)
            self.drain_all_queues(index_name)
            evidence = self.collect_evidence(index_name, manifest, ready_at_ms=at)
            self.promote(index_name, manifest, evidence, committed_at_ms=at)
            self.drain_all_queues(index_name)
        return manifest

    def prepare_rolling_generation(
        self,
        index_name: str,
        new_segments: tuple[VectorSegment, ...] | list[VectorSegment],
        strategy: Any | None = None,
        *,
        tombstone_version: int | None = None,
        at_ms: int | None = None,
        complete: bool = True,
    ) -> GenerationManifest:
        runtime = self._runtime(index_name)
        at = self.now_ms if at_ms is None else at_ms
        current = runtime.authority.current
        chosen_strategy = strategy or runtime.strategies.get(current.strategy_key)
        runtime.strategies.register(chosen_strategy)
        for segment in new_segments:
            runtime.catalog_segments.add(segment, now_ms=at)
        version = runtime.catalog_tombstones.latest_version() if tombstone_version is None else tombstone_version
        snapshot = runtime.catalog_tombstones.snapshot(version)
        manifest = make_generation(
            index_name,
            runtime.next_generation_id(),
            current.epoch + 1,
            current.generation_id,
            tuple(new_segments),
            snapshot,
            chosen_strategy,
            at,
            complete=complete,
        )
        runtime.event(
            "candidate-prepared",
            at_ms=at,
            generation_id=manifest.generation_id,
            epoch=manifest.epoch,
            segment_ids=list(manifest.segment_ids),
            complete=complete,
        )
        return manifest

    def _enqueue(self, replica: VectorReplica, message: SyncMessage) -> None:
        replica.sync_queue.put(message)

    def distribute_generation(
        self,
        index_name: str,
        manifest: GenerationManifest,
        *,
        now_ms: int | None = None,
        include_manifest_message: bool = True,
    ) -> list[SyncMessage]:
        runtime = self._runtime(index_name)
        at = self.now_ms if now_ms is None else now_ms
        messages: list[SyncMessage] = []
        tombstone_snapshot = runtime.catalog_tombstones.snapshot(manifest.tombstone_version)
        strategy = runtime.strategies.get(manifest.strategy_key)

        for replica_id in self.replica_ids:
            replica = runtime.replicas[replica_id]
            for segment_id in manifest.segment_ids:
                catalog_segment = runtime.catalog_segments.get(segment_id)
                local = replica.segments.get(segment_id) if replica.segments.contains(segment_id) else None
                if local is None or local.checksum != catalog_segment.checksum:
                    message = SyncMessage.from_object(
                        runtime.next_message_id(),
                        index_name,
                        "segment",
                        manifest.generation_id,
                        catalog_segment.to_dict(),
                        at,
                    )
                    self._enqueue(replica, message)
                    messages.append(message)

            tombstone_payload = [item.to_dict() for item in tombstone_snapshot.records]
            tombstone_message = SyncMessage.from_object(
                runtime.next_message_id(),
                index_name,
                "tombstones",
                manifest.generation_id,
                {"version": tombstone_snapshot.version, "records": tombstone_payload},
                at,
            )
            self._enqueue(replica, tombstone_message)
            messages.append(tombstone_message)

            strategy_message = SyncMessage.from_object(
                runtime.next_message_id(),
                index_name,
                "strategy",
                manifest.generation_id,
                strategy.to_dict(),
                at,
            )
            self._enqueue(replica, strategy_message)
            messages.append(strategy_message)

            if include_manifest_message:
                manifest_message = SyncMessage.from_object(
                    runtime.next_message_id(),
                    index_name,
                    "manifest",
                    manifest.generation_id,
                    manifest.to_dict(),
                    at,
                )
                self._enqueue(replica, manifest_message)
                messages.append(manifest_message)

        runtime.event(
            "distribution-queued",
            at_ms=at,
            generation_id=manifest.generation_id,
            messages=len(messages),
        )
        return messages

    def _reconstruct_segment(self, payload: dict[str, Any]) -> VectorSegment:
        records = tuple(
            VectorRecord(
                vector_id=item["vector_id"],
                vector=tuple(float(value) for value in item["vector"]),
                metadata=dict(item.get("metadata", {})),
            )
            for item in payload["records"]
        )
        return VectorSegment(
            segment_id=payload["segment_id"],
            version=int(payload["version"]),
            records=records,
            checksum=payload["checksum"],
            created_at_ms=int(payload.get("created_at_ms", 0)),
        )

    def _reconstruct_manifest(self, payload: dict[str, Any]) -> GenerationManifest:
        fields = GenerationManifest.__dataclass_fields__
        data = {key: value for key, value in payload.items() if key in fields}
        data["segment_ids"] = tuple(data["segment_ids"])
        data["segment_checksums"] = dict(data["segment_checksums"])
        return GenerationManifest(**data)

    def deliver_message(self, replica: VectorReplica, message: SyncMessage) -> None:
        payload = message.object_body()
        runtime = self._runtime(replica.index_name)
        if message.kind == "segment":
            segment = self._reconstruct_segment(payload)
            replica.segments.add(segment)
        elif message.kind == "tombstones":
            for item in payload.get("records", []):
                replica.tombstones.apply_record(Tombstone(**item))
        elif message.kind == "strategy":
            strategy = QueryStrategy(
                strategy_id=payload["strategy_id"],
                version=int(payload["version"]),
                metric=payload.get("metric", "l2"),
                k=int(payload.get("k", 5)),
                scoring_revision=payload.get("scoring_revision", "distance-id-v1"),
            )
            replica.strategy_registry.register(strategy)
        elif message.kind == "manifest":
            replica.staged_generation = self._reconstruct_manifest(payload)
        elif message.kind == "commit":
            manifest = self._reconstruct_manifest(payload)
            replica.activate(manifest)
            replica.segments.retain_generation(
                manifest.generation_id,
                manifest.segment_ids,
            )
            runtime.event(
                "replica-activated",
                replica_id=replica.replica_id,
                generation_id=manifest.generation_id,
                at_ms=message.created_at_ms,
            )
        else:
            raise ValueError(f"unknown sync message kind {message.kind}")

    def drain_replica_queue(self, index_name: str, replica_id: str) -> list[SyncMessage]:
        runtime = self._runtime(index_name)
        replica = runtime.replicas[replica_id]
        messages = replica.sync_queue.drain()
        for message in messages:
            self.deliver_message(replica, message)
        return messages

    def drain_all_queues(self, index_name: str) -> dict[str, int]:
        runtime = self._runtime(index_name)
        counts: dict[str, int] = {}
        for replica_id in self.replica_ids:
            messages = self.drain_replica_queue(index_name, replica_id)
            counts[replica_id] = len(messages)
        return counts

    def collect_evidence(
        self,
        index_name: str,
        manifest: GenerationManifest,
        *,
        incomplete_replicas: tuple[str, ...] = (),
        ready_at_ms: int | None = None,
    ) -> tuple[ReplicaEvidence, ...]:
        runtime = self._runtime(index_name)
        at = self.now_ms if ready_at_ms is None else ready_at_ms
        evidence: list[ReplicaEvidence] = []
        for replica_id in self.replica_ids:
            replica = runtime.replicas[replica_id]
            complete = replica_id not in incomplete_replicas and not replica._validate_local_manifest(manifest)
            item = make_evidence(
                replica_id,
                manifest,
                complete=complete,
                ready_at_ms=at,
            )
            runtime.authority.record_evidence(item)
            evidence.append(item)
        return tuple(evidence)

    def promote(
        self,
        index_name: str,
        manifest: GenerationManifest,
        evidence: tuple[ReplicaEvidence, ...] | list[ReplicaEvidence],
        *,
        committed_at_ms: int | None = None,
        send_commit: bool = True,
    ) -> Any:
        runtime = self._runtime(index_name)
        at = self.now_ms if committed_at_ms is None else committed_at_ms
        commit = runtime.authority.promote(
            manifest,
            evidence,
            runtime.catalog_segments,
            runtime.catalog_tombstones,
            runtime.strategies,
            committed_at_ms=at,
        )
        runtime.catalog_segments.retain_generation(manifest.generation_id, manifest.segment_ids)
        runtime.event(
            "authority-promoted",
            generation_id=manifest.generation_id,
            epoch=manifest.epoch,
            at_ms=at,
            evidence=[item.replica_id for item in commit.evidence],
        )
        if send_commit:
            for replica_id in self.replica_ids:
                replica = runtime.replicas[replica_id]
                message = SyncMessage.from_object(
                    runtime.next_message_id(),
                    index_name,
                    "commit",
                    manifest.generation_id,
                    manifest.to_dict(),
                    at,
                )
                replica.sync_queue.put(message)
        return commit

    def commit_and_converge(
        self,
        index_name: str,
        manifest: GenerationManifest,
        evidence: tuple[ReplicaEvidence, ...],
        *,
        promoted_at_ms: int,
        propagation_delay_ms: int,
    ) -> dict[str, Any]:
        self.promote(index_name, manifest, evidence, committed_at_ms=promoted_at_ms)
        self.advance(propagation_delay_ms)
        counts = self.drain_all_queues(index_name)
        runtime = self._runtime(index_name)
        converged_at = self.now_ms
        statuses = {
            replica_id: runtime.replicas[replica_id].current_generation.generation_id
            for replica_id in self.replica_ids
        }
        return {
            "promoted_at_ms": promoted_at_ms,
            "converged_at_ms": converged_at,
            "convergence_elapsed_ms": converged_at - promoted_at_ms,
            "queue_messages_delivered": counts,
            "replica_generations": statuses,
            "all_converged": all(gid == manifest.generation_id for gid in statuses.values()),
            "queues_drained": all(len(runtime.replicas[r].sync_queue) == 0 for r in self.replica_ids),
        }

    def query_all_replicas(
        self,
        index_name: str,
        request: QueryRequest,
        *,
        now_ms: int | None = None,
    ) -> tuple[QueryResult, ...]:
        runtime = self._runtime(index_name)
        return tuple(
            runtime.replicas[replica_id].execute(request, now_ms=now_ms)
            for replica_id in self.replica_ids
        )

    def resource_report(self) -> dict[str, Any]:
        report: dict[str, Any] = {"indexes": {}}
        for index_name, runtime in self.indexes.items():
            index_report: dict[str, Any] = {
                "catalog": {
                    "segments": runtime.catalog_segments.usage().to_dict(),
                    "tombstones": runtime.catalog_tombstones.usage().to_dict(),
                },
                "replicas": {},
            }
            for replica_id, replica in runtime.replicas.items():
                index_report["replicas"][replica_id] = replica.memory_report()
            report["indexes"][index_name] = index_report
        return report

    def resource_within_limits(self) -> tuple[bool, list[str]]:
        violations: list[str] = []
        for index_name, runtime in self.indexes.items():
            stores = [
                ("catalog-segments", runtime.catalog_segments),
                ("catalog-tombstones", runtime.catalog_tombstones),
            ]
            for replica in runtime.replicas.values():
                stores.extend(
                    [
                        (f"{replica.replica_id}-segments", replica.segments),
                        (f"{replica.replica_id}-tombstones", replica.tombstones),
                        (f"{replica.replica_id}-references", replica.references),
                        (f"{replica.replica_id}-candidate-cache", replica.cache),
                        (f"{replica.replica_id}-sync-queue", replica.sync_queue),
                    ]
                )
            for name, store in stores:
                usage = store.usage()
                if usage.bytes_used > usage.max_bytes or usage.count > usage.max_count:
                    violations.append(
                        f"{index_name}/{name} exceeded cap: "
                        f"bytes {usage.bytes_used}/{usage.max_bytes}, "
                        f"count {usage.count}/{usage.max_count}"
                    )
        return not violations, violations
