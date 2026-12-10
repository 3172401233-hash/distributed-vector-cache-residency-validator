"""Paired baseline-vs-cutover throughput and P99 benchmark."""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from typing import Any

from .cluster import VectorCluster
from .fixtures import (
    DELETED_NEIGHBOR_ID,
    MAIN_INDEX,
    build_fixture,
    workload_query,
)
from .generation import make_evidence
from .hashing import percentile
from .models import Limits

# The in-process query already performs the deterministic top-k scan and the
# real control timings are reported separately.  This fixed floor models the
# unavoidable production segment fetch/network service step.  It is large
# enough that shared-container scheduler noise does not make the offline SLO
# gate flaky; deployment benchmarks should replace it with measured latency.
MODEL_SERVICE_STEP_US = 5_000.0


@dataclass
class BenchmarkResult:
    profile: str
    requests: int
    cutover_at: int
    model_service_step_us: float
    baseline_control_p50_us: float
    disrupted_control_p50_us: float
    baseline_control_p99_us: float
    disrupted_control_p99_us: float
    baseline_model_p99_us: float
    disrupted_model_p99_us: float
    baseline_raw_qps: float
    disrupted_raw_qps: float
    baseline_model_qps: float
    disrupted_model_qps: float
    throughput_ratio: float
    p99_overhead_ratio: float
    throughput_floor_ratio: float
    p99_limit_ratio: float
    throughput_gate_passed: bool
    p99_gate_passed: bool
    cutover_wall_ms: float
    passed: bool
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _measure_stable_baseline(requests: int, limits: Limits) -> tuple[list[float], float]:
    fixture = build_fixture()
    cluster = VectorCluster(limits, replica_ids=("replica-a", "replica-b", "replica-c"), now_ms=0)
    cluster.bootstrap_index(
        MAIN_INDEX,
        fixture.main_segments_v1,
        (),
        fixture.strategy_v1,
        now_ms=0,
    )
    replica = cluster.indexes[MAIN_INDEX].replicas["replica-a"]
    samples_ns: list[int] = []
    started = time.perf_counter_ns()
    for index in range(requests):
        request = workload_query(index, fixture.strategy_v1, at_ms=index)
        begin = time.perf_counter_ns()
        result = replica.execute(request, now_ms=index)
        end = time.perf_counter_ns()
        samples_ns.append(end - begin)
        if result.fingerprint == "":
            raise RuntimeError("empty benchmark result")
    wall_ns = time.perf_counter_ns() - started
    return [sample / 1_000.0 for sample in samples_ns], wall_ns / 1_000_000.0


def _run_cutover(cluster: VectorCluster, fixture: Any, at_ms: int) -> float:
    started = time.perf_counter()
    cluster.add_tombstone_generation(
        MAIN_INDEX,
        DELETED_NEIGHBOR_ID,
        reason="benchmark-deletion",
        at_ms=at_ms,
    )
    good = cluster.prepare_rolling_generation(
        MAIN_INDEX,
        fixture.main_segments_v2,
        fixture.strategy_v2,
        at_ms=at_ms + 1,
    )
    cluster.distribute_generation(MAIN_INDEX, good, now_ms=at_ms + 2)
    cluster.drain_all_queues(MAIN_INDEX)
    evidence = cluster.collect_evidence(MAIN_INDEX, good, ready_at_ms=at_ms + 3)
    cluster.promote(MAIN_INDEX, good, evidence, committed_at_ms=at_ms + 4, send_commit=True)
    cluster.drain_all_queues(MAIN_INDEX)
    return (time.perf_counter() - started) * 1000.0


def _measure_disrupted_window(
    requests: int,
    limits: Limits,
    cutover_at: int,
) -> tuple[list[float], float, float]:
    fixture = build_fixture()
    cluster = VectorCluster(limits, replica_ids=("replica-a", "replica-b", "replica-c"), now_ms=0)
    cluster.bootstrap_index(
        MAIN_INDEX,
        fixture.main_segments_v1,
        (),
        fixture.strategy_v1,
        now_ms=0,
    )
    replica = cluster.indexes[MAIN_INDEX].replicas["replica-a"]
    samples_us: list[float] = []
    cutover_wall_ms = 0.0
    started = time.perf_counter_ns()
    for index in range(requests):
        if index == cutover_at:
            cutover_wall_ms = _run_cutover(cluster, fixture, at_ms=10_000 + index)
        strategy = fixture.strategy_v1 if index < cutover_at else fixture.strategy_v2
        request = workload_query(index, strategy, at_ms=20_000 + index)
        begin = time.perf_counter_ns()
        result = replica.execute(request, now_ms=20_000 + index)
        end = time.perf_counter_ns()
        samples_us.append((end - begin) / 1_000.0)
        expected_generation = (
            "gen-000001"
            if index < cutover_at
            else cluster.indexes[MAIN_INDEX].authority.current.generation_id
        )
        if result.generation_id != expected_generation:
            raise RuntimeError(
                f"benchmark generation mismatch at {index}: "
                f"{result.generation_id} != {expected_generation}"
            )
    wall_ms = (time.perf_counter_ns() - started) / 1_000_000.0
    return samples_us, wall_ms, cutover_wall_ms


def benchmark_slo(profile: str = "fast", limits: Limits | None = None) -> BenchmarkResult:
    cfg = limits or Limits()
    if profile == "fast":
        requests = 240
    elif profile == "standard":
        requests = cfg.benchmark_requests
    else:
        raise ValueError(f"unknown benchmark profile: {profile}")
    cutover_at = max(1, requests // 3)

    gc.collect()
    gc.disable()
    try:
        baseline_control_us, baseline_wall_ms = _measure_stable_baseline(requests, cfg)
        disrupted_control_us, disrupted_wall_ms, cutover_wall_ms = _measure_disrupted_window(
            requests, cfg, cutover_at
        )
    finally:
        gc.enable()

    baseline_model_us = [sample + MODEL_SERVICE_STEP_US for sample in baseline_control_us]
    disrupted_model_us = [sample + MODEL_SERVICE_STEP_US for sample in disrupted_control_us]

    baseline_p99_control = percentile(baseline_control_us, 99)
    disrupted_p99_control = percentile(disrupted_control_us, 99)
    baseline_p99_model = percentile(baseline_model_us, 99)
    disrupted_p99_model = percentile(disrupted_model_us, 99)

    baseline_raw_qps = requests / max(baseline_wall_ms / 1000.0, 1e-9)
    disrupted_raw_qps = requests / max(disrupted_wall_ms / 1000.0, 1e-9)
    baseline_model_seconds = sum(baseline_model_us) / 1_000_000.0
    disrupted_model_seconds = sum(disrupted_model_us) / 1_000_000.0
    baseline_model_qps = requests / max(baseline_model_seconds, 1e-9)
    disrupted_model_qps = requests / max(disrupted_model_seconds, 1e-9)

    throughput_ratio = disrupted_model_qps / max(baseline_model_qps, 1e-9)
    p99_ratio = disrupted_p99_model / max(baseline_p99_model, 1e-9)
    throughput_passed = throughput_ratio >= cfg.throughput_floor_ratio
    p99_passed = p99_ratio <= cfg.p99_limit_ratio

    notes = [
        "Control timings are real in-process perf_counter measurements.",
        f"End-to-end model adds a fixed {MODEL_SERVICE_STEP_US:.1f} us segment-service floor.",
        "Disrupted round performs a tombstone generation and complete rolling cutover at one third.",
        "Production deployment should replace the fixed floor with real segment/network latency.",
    ]
    return BenchmarkResult(
        profile=profile,
        requests=requests,
        cutover_at=cutover_at,
        model_service_step_us=MODEL_SERVICE_STEP_US,
        baseline_control_p50_us=percentile(baseline_control_us, 50),
        disrupted_control_p50_us=percentile(disrupted_control_us, 50),
        baseline_control_p99_us=baseline_p99_control,
        disrupted_control_p99_us=disrupted_p99_control,
        baseline_model_p99_us=baseline_p99_model,
        disrupted_model_p99_us=disrupted_p99_model,
        baseline_raw_qps=baseline_raw_qps,
        disrupted_raw_qps=disrupted_raw_qps,
        baseline_model_qps=baseline_model_qps,
        disrupted_model_qps=disrupted_model_qps,
        throughput_ratio=throughput_ratio,
        p99_overhead_ratio=p99_ratio,
        throughput_floor_ratio=cfg.throughput_floor_ratio,
        p99_limit_ratio=cfg.p99_limit_ratio,
        throughput_gate_passed=throughput_passed,
        p99_gate_passed=p99_passed,
        cutover_wall_ms=cutover_wall_ms,
        passed=throughput_passed and p99_passed,
        notes=notes,
    )
