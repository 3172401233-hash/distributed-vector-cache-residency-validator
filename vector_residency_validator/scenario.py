"""Deterministic chaos campaigns for vector residency and cache coherence."""

from __future__ import annotations

import random
import threading
import time
from typing import Any

from .cluster import VectorCluster
from .errors import AuthorityEvidenceError, IncompleteGenerationError
from .fixtures import (
    MAIN_INDEX,
    OTHER_INDEX,
    DELETED_NEIGHBOR_ID,
    build_fixture,
    canonical_main_query,
    canonical_other_query,
    workload_query,
)
from .generation import make_evidence
from .invariants import check_cluster, reference_result
from .models import GenerationManifest, Limits


def _resource_sample(cluster: VectorCluster, at_ms: int) -> dict[str, Any]:
    ok, violations = cluster.resource_within_limits()
    report = cluster.resource_report()
    store_count = 0
    max_byte_ratio = 0.0
    peak_bytes = 0

    def walk(prefix: str, value: Any) -> None:
        nonlocal store_count, max_byte_ratio, peak_bytes
        if isinstance(value, dict):
            if "bytes_used" in value and "max_bytes" in value:
                store_count += 1
                max_bytes = int(value.get("max_bytes") or 0)
                used = int(value.get("bytes_used") or 0)
                peak_bytes = max(peak_bytes, int(value.get("peak_bytes") or used))
                if max_bytes > 0:
                    max_byte_ratio = max(max_byte_ratio, used / max_bytes)
            else:
                for key, child in value.items():
                    walk(f"{prefix}/{key}", child)

    walk("", report)
    return {
        "at_ms": at_ms,
        "resource_ok": ok,
        "store_count": store_count,
        "max_byte_ratio": round(max_byte_ratio, 6),
        "peak_accounted_bytes": peak_bytes,
        "violations": violations[:8],
    }


def _run_concurrent_stress(
    cluster: VectorCluster,
    seed: int,
    *,
    operations_per_thread: int,
    thread_count: int,
    expected_generation: str,
) -> dict[str, Any]:
    fixture = build_fixture()
    runtime = cluster.indexes[MAIN_INDEX]
    errors: list[str] = []
    completions = 0
    counter_lock = threading.Lock()
    stop_gc = threading.Event()

    def gc_worker() -> None:
        while not stop_gc.is_set():
            for index_runtime in cluster.indexes.values():
                for replica in index_runtime.replicas.values():
                    replica.segments.reclaim_unreferenced()
            stop_gc.wait(0.002)

    def worker(thread_id: int) -> None:
        nonlocal completions
        try:
            for iteration in range(operations_per_thread):
                index = (thread_id * 1009 + iteration * 37 + seed) % 5000
                request = workload_query(index, fixture.strategy_v2, at_ms=9000 + iteration)
                replica_id = cluster.replica_ids[(thread_id + iteration) % len(cluster.replica_ids)]
                result = runtime.replicas[replica_id].execute(request, now_ms=9000 + iteration)
                if result.generation_id != expected_generation:
                    raise AssertionError(
                        f"unexpected generation {result.generation_id} != {expected_generation}"
                    )
                with counter_lock:
                    completions += 1
        except Exception as exc:  # captured and reported by the campaign
            errors.append(f"thread-{thread_id}: {type(exc).__name__}: {exc}")

    gc_thread = threading.Thread(target=gc_worker, name="segment-gc", daemon=True)
    gc_thread.start()
    started = time.perf_counter()
    threads = [
        threading.Thread(target=worker, args=(thread_id,), name=f"query-{thread_id}", daemon=True)
        for thread_id in range(thread_count)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    stop_gc.set()
    gc_thread.join(timeout=5)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    alive = [thread.name for thread in threads if thread.is_alive()]
    return {
        "thread_count": thread_count,
        "operations_per_thread": operations_per_thread,
        "attempted": thread_count * operations_per_thread,
        "completed": completions,
        "errors": errors[:20],
        "error_count": len(errors),
        "alive_threads": alive,
        "wall_elapsed_ms": round(elapsed_ms, 3),
        "gc_running_after_stop": gc_thread.is_alive(),
    }


def run_campaign(seed: int = 7, quick: bool = False) -> dict[str, Any]:
    rng = random.Random(seed)
    limits = Limits()
    cluster = VectorCluster(limits, replica_ids=("replica-a", "replica-b", "replica-c"), now_ms=0)
    fixture = build_fixture()

    checks: list[dict[str, Any]] = []
    violations: list[str] = []
    samples: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any = "") -> bool:
        item = {"name": name, "passed": bool(passed), "detail": str(detail)[:1200]}
        checks.append(item)
        if not passed:
            violations.append(f"{name}: {detail}")
        return bool(passed)

    def sample(at_ms: int) -> None:
        samples.append(_resource_sample(cluster, at_ms))

    runtime = cluster.bootstrap_index(
        MAIN_INDEX,
        fixture.main_segments_v1,
        (),
        fixture.strategy_v1,
        now_ms=0,
    )
    other_runtime = cluster.bootstrap_index(
        OTHER_INDEX,
        fixture.other_segments,
        (),
        fixture.other_strategy,
        now_ms=0,
    )
    sample(0)

    cluster.advance(10)
    q_v1 = canonical_main_query(fixture.strategy_v1, at_ms=cluster.now_ms)
    warm_first = cluster.query_all_replicas(MAIN_INDEX, q_v1, now_ms=cluster.now_ms)
    warm_second = cluster.query_all_replicas(MAIN_INDEX, q_v1, now_ms=cluster.now_ms + 1)
    warm_fingerprints = tuple(item.fingerprint for item in warm_second)
    check(
        "warm_replica_results_consistent",
        len(set(warm_fingerprints)) == 1,
        warm_fingerprints,
    )

    for index in range(24):
        request = workload_query(index, fixture.strategy_v1, at_ms=cluster.now_ms + index)
        replica_id = cluster.replica_ids[index % len(cluster.replica_ids)]
        runtime.replicas[replica_id].execute(request, now_ms=cluster.now_ms + index)

    other_q = canonical_other_query(at_ms=cluster.now_ms)
    other_warm = cluster.query_all_replicas(OTHER_INDEX, other_q, now_ms=cluster.now_ms)
    check(
        "unaffected_index_bootstrapped",
        len({item.fingerprint for item in other_warm}) == 1
        and all(item.generation_id == "gen-000001" for item in other_warm),
        [item.generation_id for item in other_warm],
    )

    cluster.advance(20)
    active_request = canonical_main_query(fixture.strategy_v1, at_ms=30)
    active_response = runtime.replicas["replica-a"].query(active_request, now_ms=30)
    active_lease = active_response.lease
    old_generation_id = active_lease.generation_id
    old_segment_id = fixture.main_segments_v1[0].segment_id
    pinned_before_gc = runtime.replicas["replica-a"].segments.pin_count(old_segment_id)
    gc_while_active = runtime.replicas["replica-a"].segments.reclaim_unreferenced()
    segment_present_while_active = runtime.replicas["replica-a"].segments.contains(old_segment_id)
    check(
        "active_query_reference_prevents_reclaim",
        pinned_before_gc == 1
        and gc_while_active == []
        and segment_present_while_active
        and runtime.replicas["replica-a"].references.active_count() == 1,
        {
            "lease": active_lease.lease_id,
            "generation": old_generation_id,
            "pin_count": pinned_before_gc,
            "gc_removed": gc_while_active,
        },
    )
    sample(30)

    cluster.advance(30)
    old_cache_entry = runtime.replicas["replica-a"].cache._entries.get(q_v1.cache_fingerprint)  # noqa: SLF001
    old_cache_had_deleted = bool(
        old_cache_entry
        and any(
            candidate.vector_id == DELETED_NEIGHBOR_ID
            for candidate in old_cache_entry.result.candidates
        )
    )
    check(
        "old_cache_contains_deleted_before_barrier",
        old_cache_had_deleted and old_cache_entry.generation_id == old_generation_id,
        {
            "cache_generation": old_cache_entry.generation_id if old_cache_entry else None,
            "top_ids": [
                candidate.vector_id for candidate in old_cache_entry.result.candidates
            ]
            if old_cache_entry
            else [],
        },
    )

    tombstone_manifest = cluster.add_tombstone_generation(
        MAIN_INDEX,
        DELETED_NEIGHBOR_ID,
        reason="validator-deletion",
        at_ms=cluster.now_ms,
    )
    tombstone_cluster_check = check_cluster(cluster, MAIN_INDEX, require_converged=True)
    check(
        "tombstone_generation_converges",
        tombstone_manifest.generation_id == "gen-000002"
        and tombstone_cluster_check["passed"],
        tombstone_cluster_check["violations"],
    )

    cluster.advance(10)
    post_tomb_request = canonical_main_query(fixture.strategy_v1, at_ms=70)
    post_tomb_results = cluster.query_all_replicas(
        MAIN_INDEX, post_tomb_request, now_ms=70
    )
    post_tomb_fingerprints = tuple(item.fingerprint for item in post_tomb_results)
    post_tomb_deleted = [
        item.replica_id
        for item in post_tomb_results
        if any(candidate.vector_id == DELETED_NEIGHBOR_ID for candidate in item.candidates)
    ]
    tomb_snapshot = runtime.catalog_tombstones.snapshot(tombstone_manifest.tombstone_version)
    tomb_reference = reference_result(
        tombstone_manifest,
        fixture.main_segments_v1,
        tomb_snapshot,
        post_tomb_request,
    )
    cache_after_tomb = runtime.replicas["replica-a"].cache._entries.get(  # noqa: SLF001
        post_tomb_request.cache_fingerprint
    )
    check(
        "tombstone_cache_no_resurrection",
        len(set(post_tomb_fingerprints)) == 1
        and not post_tomb_deleted
        and all(item.fingerprint == tomb_reference.fingerprint for item in post_tomb_results)
        and cache_after_tomb is not None
        and cache_after_tomb.generation_id == tombstone_manifest.generation_id
        and runtime.replicas["replica-a"].cache.stale_generation_rejections >= 1,
        {
            "fingerprints": post_tomb_fingerprints,
            "reference": tomb_reference.fingerprint,
            "deleted_replicas": post_tomb_deleted,
            "stale_rejections": runtime.replicas["replica-a"].cache.stale_generation_rejections,
            "top_ids": [candidate.vector_id for candidate in post_tomb_results[0].candidates],
        },
    )

    cluster.advance(50)
    bad_manifest = GenerationManifest(
        index_name=MAIN_INDEX,
        generation_id="gen-bad-incomplete",
        epoch=999,
        parent_id=tombstone_manifest.generation_id,
        segment_ids=("seg-missing-xyz",),
        segment_checksums={"seg-missing-xyz": "0" * 64},
        tombstone_version=tombstone_manifest.tombstone_version,
        tombstone_digest=tombstone_manifest.tombstone_digest,
        strategy_key=fixture.strategy_v1.strategy_key,
        strategy_digest=fixture.strategy_v1.digest,
        created_at_ms=120,
        complete=False,
    )
    bad_evidence = cluster.collect_evidence(
        MAIN_INDEX,
        bad_manifest,
        incomplete_replicas=cluster.replica_ids,
        ready_at_ms=120,
    )
    bad_rejected = False
    bad_error = ""
    try:
        cluster.promote(
            MAIN_INDEX,
            bad_manifest,
            bad_evidence,
            committed_at_ms=120,
            send_commit=False,
        )
    except AuthorityEvidenceError as exc:
        bad_rejected = True
        bad_error = str(exc)
    authority_after_bad = runtime.authority.current.generation_id
    check(
        "incomplete_candidate_rejected",
        bad_rejected and authority_after_bad == tombstone_manifest.generation_id,
        {"error": bad_error[:500], "authority": authority_after_bad},
    )

    cluster.advance(10)
    weak_candidate = cluster.prepare_rolling_generation(
        MAIN_INDEX,
        fixture.main_segments_v2,
        fixture.strategy_v2,
        at_ms=130,
    )
    weak_evidence = (make_evidence("replica-a", weak_candidate, complete=True, ready_at_ms=130),)
    weak_rejected = False
    weak_error = ""
    try:
        cluster.promote(
            MAIN_INDEX,
            weak_candidate,
            weak_evidence,
            committed_at_ms=130,
            send_commit=False,
        )
    except AuthorityEvidenceError as exc:
        weak_rejected = True
        weak_error = str(exc)
    check(
        "weak_evidence_rejected",
        weak_rejected and runtime.authority.current.generation_id == tombstone_manifest.generation_id,
        {"error": weak_error[:500], "candidate": weak_candidate.generation_id},
    )

    cluster.advance(20)
    rejoin_manifest = GenerationManifest(
        index_name=MAIN_INDEX,
        generation_id="gen-rejoin-partial",
        epoch=1000,
        parent_id=tombstone_manifest.generation_id,
        segment_ids=("seg-ghost",),
        segment_checksums={"seg-ghost": "1" * 64},
        tombstone_version=tombstone_manifest.tombstone_version,
        tombstone_digest=tombstone_manifest.tombstone_digest,
        strategy_key=fixture.strategy_v1.strategy_key,
        strategy_digest=fixture.strategy_v1.digest,
        created_at_ms=150,
        complete=False,
    )
    rejoin_rejected = False
    rejoin_error = ""
    try:
        runtime.replicas["replica-b"].activate(rejoin_manifest)
    except IncompleteGenerationError as exc:
        rejoin_rejected = True
        rejoin_error = str(exc)
    check(
        "rejoin_incomplete_cannot_overwrite_authority",
        rejoin_rejected
        and runtime.replicas["replica-b"].current_generation.generation_id
        == tombstone_manifest.generation_id,
        {"error": rejoin_error[:500], "current": runtime.replicas["replica-b"].current_generation.generation_id},
    )
    sample(150)

    cluster.advance(20)
    good_manifest = cluster.prepare_rolling_generation(
        MAIN_INDEX,
        fixture.main_segments_v2,
        fixture.strategy_v2,
        at_ms=170,
    )
    cluster.advance(10)
    cluster.distribute_generation(MAIN_INDEX, good_manifest, now_ms=180)
    cluster.advance(40)
    artifact_counts = cluster.drain_all_queues(MAIN_INDEX)
    good_evidence = cluster.collect_evidence(MAIN_INDEX, good_manifest, ready_at_ms=220)
    propagation_delay = 180 + rng.randrange(0, 5) * 90
    convergence = cluster.commit_and_converge(
        MAIN_INDEX,
        good_manifest,
        good_evidence,
        promoted_at_ms=220,
        propagation_delay_ms=propagation_delay,
    )
    final_cluster_check = check_cluster(cluster, MAIN_INDEX, require_converged=True)
    check(
        "rolling_generation_converges_within_5s",
        convergence["all_converged"]
        and convergence["queues_drained"]
        and convergence["convergence_elapsed_ms"] <= limits.convergence_limit_ms
        and final_cluster_check["passed"],
        {
            **convergence,
            "artifact_queue_messages": artifact_counts,
            "invariant_violations": final_cluster_check["violations"],
        },
    )
    sample(convergence["converged_at_ms"])

    cluster.advance(20)
    canonical_v2 = canonical_main_query(fixture.strategy_v2, at_ms=500)
    final_results = cluster.query_all_replicas(MAIN_INDEX, canonical_v2, now_ms=500)
    final_fingerprints = tuple(item.fingerprint for item in final_results)
    good_snapshot = runtime.catalog_tombstones.snapshot(good_manifest.tombstone_version)
    good_reference = reference_result(
        good_manifest,
        fixture.main_segments_v2,
        good_snapshot,
        canonical_v2,
    )
    deleted_in_final = [
        item.replica_id
        for item in final_results
        if any(candidate.vector_id == DELETED_NEIGHBOR_ID for candidate in item.candidates)
    ]
    second_results = cluster.query_all_replicas(MAIN_INDEX, canonical_v2, now_ms=510)
    check(
        "cross_replica_topk_consistent",
        len(set(final_fingerprints)) == 1
        and len({item.fingerprint for item in second_results}) == 1
        and all(item.fingerprint == good_reference.fingerprint for item in final_results)
        and not deleted_in_final
        and all(item.generation_id == good_manifest.generation_id for item in final_results),
        {
            "fingerprints": final_fingerprints,
            "reference": good_reference.fingerprint,
            "top_ids": [candidate.vector_id for candidate in final_results[0].candidates],
            "deleted_replicas": deleted_in_final,
            "second_run_fingerprints": [item.fingerprint for item in second_results],
        },
    )

    gc_before_close = runtime.replicas["replica-a"].segments.reclaim_unreferenced()
    pin_after_cutover = runtime.replicas["replica-a"].segments.pin_count(old_segment_id)
    old_segment_present = runtime.replicas["replica-a"].segments.contains(old_segment_id)
    check(
        "active_old_query_still_protected_after_cutover",
        gc_before_close == [] and pin_after_cutover == 1 and old_segment_present,
        {"gc_removed": gc_before_close, "pin_count": pin_after_cutover},
    )
    active_response.close()
    retired_gen1 = cluster.retire_generation(MAIN_INDEX, old_generation_id)
    retired_gen2 = cluster.retire_generation(MAIN_INDEX, tombstone_manifest.generation_id)
    old_segment_after_retire = runtime.replicas["replica-a"].segments.contains(old_segment_id)
    check(
        "segments_reclaimed_after_lease_end",
        not old_segment_after_retire
        and old_segment_id in retired_gen1["replica-a"] + retired_gen2["replica-a"],
        {
            "retired_gen1_replica_a": retired_gen1["replica-a"],
            "retired_gen2_replica_a": retired_gen2["replica-a"],
            "old_segment_present": old_segment_after_retire,
        },
    )

    other_request = canonical_other_query(at_ms=500)
    other_final = cluster.query_all_replicas(OTHER_INDEX, other_request, now_ms=500)
    other_runtime = cluster.indexes[OTHER_INDEX]
    other_snapshot = other_runtime.catalog_tombstones.snapshot(0)
    other_reference = reference_result(
        other_runtime.authority.current,
        fixture.other_segments,
        other_snapshot,
        other_request,
    )
    other_fingerprints = {item.fingerprint for item in other_final}
    other_sequential = []
    for index in range(100 if not quick else 20):
        result = other_runtime.replicas["replica-a"].execute(other_request, now_ms=520 + index)
        other_sequential.append(result.fingerprint)
    other_check = check_cluster(cluster, OTHER_INDEX, require_converged=True)
    check(
        "unaffected_index_normal",
        len(other_fingerprints) == 1
        and other_final[0].fingerprint == other_reference.fingerprint
        and len(set(other_sequential)) == 1
        and other_check["passed"],
        {
            "fingerprint": other_final[0].fingerprint,
            "reference": other_reference.fingerprint,
            "sequential_queries": len(other_sequential),
            "violations": other_check["violations"],
        },
    )

    stress = _run_concurrent_stress(
        cluster,
        seed,
        operations_per_thread=40 if quick else 100,
        thread_count=4 if quick else 8,
        expected_generation=good_manifest.generation_id,
    )
    check(
        "concurrent_load_completed",
        stress["error_count"] == 0
        and stress["completed"] == stress["attempted"]
        and not stress["alive_threads"]
        and not stress["gc_running_after_stop"],
        stress,
    )

    final_main_check = check_cluster(cluster, MAIN_INDEX, require_converged=True)
    final_other_check = check_cluster(cluster, OTHER_INDEX, require_converged=True)
    resource_ok, resource_violations = cluster.resource_within_limits()
    check(
        "resource_caps_held",
        resource_ok and final_main_check["passed"] and final_other_check["passed"],
        {
            "resource_violations": resource_violations,
            "main_violations": final_main_check["violations"],
            "other_violations": final_other_check["violations"],
            "samples": samples,
        },
    )
    sample(cluster.now_ms)

    passed = all(item["passed"] for item in checks) and not violations
    return {
        "seed": seed,
        "quick": quick,
        "passed": passed,
        "checks": checks,
        "violations": violations,
        "convergence": convergence,
        "convergence_max_elapsed_ms": convergence["convergence_elapsed_ms"],
        "warm_fingerprint": warm_fingerprints[0],
        "post_tomb_fingerprint": post_tomb_fingerprints[0],
        "final_fingerprint": final_fingerprints[0],
        "reference_fingerprint": good_reference.fingerprint,
        "other_fingerprint": other_final[0].fingerprint,
        "stress": stress,
        "resource_samples": samples,
        "cluster_summary": cluster.resource_report(),
    }


def run_interleaving_matrix(count: int = 4, *, quick: bool = True) -> dict[str, Any]:
    results = [run_campaign(seed=101 + index * 17, quick=quick) for index in range(count)]
    max_convergence = max(item["convergence_max_elapsed_ms"] for item in results)
    passed = all(item["passed"] for item in results)
    return {
        "count": count,
        "passed": passed,
        "max_convergence_ms": max_convergence,
        "results": [
            {
                "seed": item["seed"],
                "passed": item["passed"],
                "convergence_ms": item["convergence_max_elapsed_ms"],
                "violations": item["violations"],
                "stress_error_count": item["stress"]["error_count"],
            }
            for item in results
        ],
    }


def run_realtime_convergence() -> dict[str, Any]:
    """Measure convergence with real wall-clock sleeps and concurrent load.

    The deterministic campaign uses explicit virtual time for exhaustive
    interleavings.  This separate harness exercises actual threading and
    wall-clock scheduling for the five-second production convergence budget.
    """
    fixture = build_fixture()
    cluster = VectorCluster(Limits(), replica_ids=("replica-a", "replica-b", "replica-c"), now_ms=0)
    cluster.bootstrap_index(
        MAIN_INDEX,
        fixture.main_segments_v1,
        (),
        fixture.strategy_v1,
        now_ms=0,
    )
    cluster.bootstrap_index(
        OTHER_INDEX,
        fixture.other_segments,
        (),
        fixture.other_strategy,
        now_ms=0,
    )
    cluster.query_all_replicas(MAIN_INDEX, canonical_main_query(fixture.strategy_v1, at_ms=0))
    cluster.query_all_replicas(OTHER_INDEX, canonical_other_query(at_ms=0))

    load_errors: list[str] = []
    load_completed = 0
    load_lock = threading.Lock()
    stop_load = threading.Event()
    other_request = canonical_other_query(at_ms=1)

    def unaffected_load_worker() -> None:
        nonlocal load_completed
        replica = cluster.indexes[OTHER_INDEX].replicas["replica-a"]
        while not stop_load.is_set():
            try:
                replica.execute(other_request, now_ms=1)
                with load_lock:
                    load_completed += 1
            except Exception as exc:  # captured for the gate
                load_errors.append(f"{type(exc).__name__}: {exc}")
            time.sleep(0.001)

    load_thread = threading.Thread(target=unaffected_load_worker, name="other-index-load", daemon=True)
    load_thread.start()
    time.sleep(0.05)

    cluster.add_tombstone_generation(
        MAIN_INDEX,
        DELETED_NEIGHBOR_ID,
        reason="realtime-deletion",
        at_ms=1_000,
    )
    good_manifest = cluster.prepare_rolling_generation(
        MAIN_INDEX,
        fixture.main_segments_v2,
        fixture.strategy_v2,
        at_ms=1_010,
    )
    cluster.distribute_generation(MAIN_INDEX, good_manifest, now_ms=1_011)
    time.sleep(0.08)
    artifact_counts = cluster.drain_all_queues(MAIN_INDEX)
    evidence = cluster.collect_evidence(MAIN_INDEX, good_manifest, ready_at_ms=1_020)

    switch_started = time.perf_counter()
    cluster.promote(
        MAIN_INDEX,
        good_manifest,
        evidence,
        committed_at_ms=1_020,
        send_commit=True,
    )
    time.sleep(0.10)
    commit_counts = cluster.drain_all_queues(MAIN_INDEX)
    elapsed_ms = (time.perf_counter() - switch_started) * 1000.0

    runtime = cluster.indexes[MAIN_INDEX]
    replica_generations = {
        replica_id: runtime.replicas[replica_id].current_generation.generation_id
        for replica_id in cluster.replica_ids
    }
    final_request = canonical_main_query(fixture.strategy_v2, at_ms=2_000)
    final_results = cluster.query_all_replicas(MAIN_INDEX, final_request, now_ms=2_000)
    fingerprints = {item.fingerprint for item in final_results}
    deleted_returned = [
        item.replica_id
        for item in final_results
        if any(candidate.vector_id == DELETED_NEIGHBOR_ID for candidate in item.candidates)
    ]

    stop_load.set()
    load_thread.join(timeout=5)
    resource_ok, resource_violations = cluster.resource_within_limits()
    passed = (
        elapsed_ms <= Limits().convergence_limit_ms
        and all(gid == good_manifest.generation_id for gid in replica_generations.values())
        and len(fingerprints) == 1
        and not deleted_returned
        and not load_errors
        and load_completed > 0
        and not load_thread.is_alive()
        and resource_ok
    )
    return {
        "passed": passed,
        "expected_generation": good_manifest.generation_id,
        "convergence_wall_elapsed_ms": round(elapsed_ms, 3),
        "convergence_limit_ms": Limits().convergence_limit_ms,
        "replica_generations": replica_generations,
        "final_fingerprint": next(iter(fingerprints)),
        "deleted_returned": deleted_returned,
        "artifact_queue_messages": artifact_counts,
        "commit_queue_messages": commit_counts,
        "unaffected_load_completed": load_completed,
        "load_errors": load_errors[:10],
        "load_thread_alive": load_thread.is_alive(),
        "resource_violations": resource_violations,
    }
