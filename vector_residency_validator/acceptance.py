"""Aggregate campaigns, naive control, benchmarks, resource caps and gates."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .benchmark import benchmark_slo
from .cache import CandidateResultCache
from .budget import SyncMessageQueue
from .errors import QueueFullError, QueryReferenceLimitError, ResourceLimitError
from .naive import run_naive_failure_demo
from .residency import QueryReferenceRegistry, SegmentStore, TombstoneStore
from .scenario import run_campaign, run_interleaving_matrix, run_realtime_convergence
from .models import (
    Candidate,
    Limits,
    QueryLease,
    QueryResult,
    SyncMessage,
    Tombstone,
    VectorRecord,
    VectorSegment,
)

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_PATH = ARTIFACT_DIR / "vector-residency-report.json"


def current_uid() -> str:
    workspace_path = ARTIFACT_DIR / "workspace.json"
    try:
        data = json.loads(workspace_path.read_text(encoding="utf-8"))
        return Path(str(data.get("root", ROOT))).name or "local"
    except (OSError, json.JSONDecodeError):
        return ROOT.name


def _campaign_check(campaign: dict[str, Any], name: str) -> bool:
    return any(item["name"] == name and item["passed"] for item in campaign["checks"])


def resource_cap_gate() -> dict[str, Any]:
    limits = Limits(
        segment_max_segments=1,
        segment_max_bytes=4096,
        tombstone_max_entries=1,
        tombstone_max_bytes=4096,
        query_reference_max_active=1,
        query_reference_max_bytes=4096,
        candidate_cache_max_entries=1,
        candidate_cache_max_candidates=1,
        candidate_cache_max_bytes=4096,
        sync_queue_max_messages=1,
        sync_queue_max_bytes=4096,
        evidence_quorum=1,
    )
    checks: dict[str, bool] = {}

    segment_store = SegmentStore(limits)
    first_segment = VectorSegment.create("seg-a", 1, (VectorRecord("a", (1.0,)),))
    second_segment = VectorSegment.create("seg-b", 1, (VectorRecord("b", (2.0,)),))
    segment_store.add(first_segment)
    try:
        segment_store.add(second_segment)
        checks["segment_count_or_bytes_cap"] = False
    except ResourceLimitError:
        checks["segment_count_or_bytes_cap"] = True

    tombstone_store = TombstoneStore(limits)
    tombstone_store.apply_record(Tombstone("vector-a", 1))
    try:
        tombstone_store.apply_record(Tombstone("vector-b", 2))
        checks["tombstone_entry_cap"] = False
    except ResourceLimitError:
        checks["tombstone_entry_cap"] = True

    reference_registry = QueryReferenceRegistry(limits)
    lease_one = QueryLease(
        lease_id="lease-1",
        query_id="q1",
        index_name="idx",
        generation_id="gen-1",
        epoch=1,
        segment_ids=("seg-a",),
        tombstone_version=0,
        strategy_digest="strategy",
        created_at_ms=0,
    )
    lease_two = QueryLease(
        lease_id="lease-2",
        query_id="q2",
        index_name="idx",
        generation_id="gen-1",
        epoch=1,
        segment_ids=("seg-a",),
        tombstone_version=0,
        strategy_digest="strategy",
        created_at_ms=1,
    )
    reference_registry.acquire(lease_one)
    try:
        reference_registry.acquire(lease_two)
        checks["query_reference_active_cap"] = False
    except QueryReferenceLimitError:
        checks["query_reference_active_cap"] = True

    candidate = Candidate("vector-a", 0.1, "seg-a", 1)
    result_one = QueryResult(
        query_id="q1",
        generation_id="gen-1",
        epoch=1,
        strategy_digest="strategy",
        tombstone_version=0,
        candidates=(candidate,),
        fingerprint="fp-1",
    )
    cache = CandidateResultCache(limits, name="cap-cache")
    cache.put("key-1", result_one, created_at_ms=0)
    oversized_result = QueryResult(
        query_id="q2",
        generation_id="gen-1",
        epoch=1,
        strategy_digest="strategy",
        tombstone_version=0,
        candidates=(candidate, Candidate("vector-b", 0.2, "seg-a", 2)),
        fingerprint="fp-2",
    )
    try:
        cache.put("key-2", oversized_result, created_at_ms=1)
        checks["candidate_result_count_cap"] = False
    except ResourceLimitError:
        checks["candidate_result_count_cap"] = True

    byte_cache = CandidateResultCache(
        Limits(candidate_cache_max_bytes=50),
        name="byte-cap-cache",
    )
    try:
        byte_cache.put("key", result_one, created_at_ms=0)
        checks["candidate_result_byte_cap"] = False
    except ResourceLimitError:
        checks["candidate_result_byte_cap"] = True

    queue = SyncMessageQueue("cap-replica", limits.sync_queue_max_messages, limits.sync_queue_max_bytes)
    message_one = SyncMessage.from_object("m1", "idx", "segment", "gen-1", {"value": 1}, 0)
    message_two = SyncMessage.from_object("m2", "idx", "segment", "gen-1", {"value": 2}, 1)
    queue.put(message_one)
    try:
        queue.put(message_two)
        checks["sync_queue_message_cap"] = False
    except QueueFullError:
        checks["sync_queue_message_cap"] = True

    passed = all(checks.values())
    return {"passed": passed, "checks": checks}


def run_acceptance(
    quick: bool = False,
    profile: str | None = None,
    write_report: bool = True,
    report_path: Path | str | None = None,
) -> dict[str, Any]:
    benchmark_profile = profile or ("fast" if quick else "standard")
    primary = run_campaign(seed=7, quick=quick)
    matrix = run_interleaving_matrix(count=2 if quick else 4, quick=True)
    realtime = run_realtime_convergence()
    naive = run_naive_failure_demo()
    performance = benchmark_slo(profile=benchmark_profile)
    caps = resource_cap_gate()

    convergence_max = max(
        primary["convergence_max_elapsed_ms"],
        matrix["max_convergence_ms"],
    )
    gates = {
        "safe_campaign_passed": bool(primary["passed"]),
        "active_reference_protected_passed": _campaign_check(
            primary, "active_query_reference_prevents_reclaim"
        )
        and _campaign_check(primary, "active_old_query_still_protected_after_cutover"),
        "segment_recycled_after_lease_end_passed": _campaign_check(
            primary, "segments_reclaimed_after_lease_end"
        ),
        "tombstone_cache_no_resurrection_passed": _campaign_check(
            primary, "tombstone_cache_no_resurrection"
        )
        and _campaign_check(primary, "old_cache_contains_deleted_before_barrier"),
        "authority_evidence_gate_passed": _campaign_check(
            primary, "incomplete_candidate_rejected"
        )
        and _campaign_check(primary, "weak_evidence_rejected"),
        "rejoin_incomplete_rejected_passed": _campaign_check(
            primary, "rejoin_incomplete_cannot_overwrite_authority"
        ),
        "rolling_convergence_passed": _campaign_check(
            primary, "rolling_generation_converges_within_5s"
        ),
        "realtime_wall_convergence_passed": bool(realtime["passed"]),
        "realtime_convergence_elapsed_ms": realtime["convergence_wall_elapsed_ms"],
        "cross_replica_results_consistent_passed": _campaign_check(
            primary, "cross_replica_topk_consistent"
        ),
        "unaffected_index_normal_passed": _campaign_check(
            primary, "unaffected_index_normal"
        ),
        "concurrent_load_passed": _campaign_check(primary, "concurrent_load_completed"),
        "interleaving_matrix_passed": bool(matrix["passed"]),
        "resource_caps_passed": bool(caps["passed"]),
        "convergence_max_elapsed_ms": convergence_max,
        "convergence_limit_ms": Limits().convergence_limit_ms,
        "convergence_gate_passed": convergence_max <= Limits().convergence_limit_ms,
        "throughput_ratio": round(performance.throughput_ratio, 6),
        "throughput_floor_ratio": Limits().throughput_floor_ratio,
        "throughput_gate_passed": performance.throughput_gate_passed,
        "p99_overhead_ratio": round(performance.p99_overhead_ratio, 6),
        "p99_limit_ratio": Limits().p99_limit_ratio,
        "p99_gate_passed": performance.p99_gate_passed,
        "naive_baseline_reproduces_failure": bool(naive.all_failures_reproduced),
    }
    overall_passed = all(
        bool(value)
        for key, value in gates.items()
        if key.endswith("_passed") or key == "naive_baseline_reproduces_failure"
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "uid": current_uid(),
        "passed": overall_passed,
        "quick": quick,
        "profile": benchmark_profile,
        "python": sys.version.split()[0],
        "dependencies": [],
        "gates": gates,
        "primary_campaign": primary,
        "interleaving_matrix": matrix,
        "realtime_convergence": realtime,
        "naive_baseline": naive.to_dict(),
        "performance": performance.to_dict(),
        "resource_cap_gate": caps,
    }

    if write_report:
        target = Path(report_path) if report_path is not None else REPORT_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
