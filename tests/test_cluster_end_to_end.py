import threading
import unittest

from vector_residency_validator.cluster import VectorCluster
from vector_residency_validator.fixtures import MAIN_INDEX, build_fixture, workload_query
from vector_residency_validator.naive import run_naive_failure_demo
from vector_residency_validator.models import Limits
from vector_residency_validator.scenario import run_campaign


class ClusterEndToEndTests(unittest.TestCase):
    def test_quick_chaos_campaign_passes_all_gates(self):
        report = run_campaign(seed=11, quick=True)
        self.assertTrue(report["passed"], msg="; ".join(report["violations"]))
        self.assertLessEqual(report["convergence_max_elapsed_ms"], 5000)
        self.assertEqual(report["stress"]["error_count"], 0)
        self.assertEqual(report["stress"]["completed"], report["stress"]["attempted"])

    def test_naive_baseline_reproduces_each_incident_failure(self):
        naive = run_naive_failure_demo()
        self.assertTrue(naive.all_failures_reproduced)
        self.assertIn("v-deleted-neighbor", naive.old_cache_top_ids)
        self.assertNotIn("v-deleted-neighbor", naive.tombstone_filtered_top_ids)

    def test_concurrent_queries_on_one_replica_are_safe(self):
        fixture = build_fixture()
        cluster = VectorCluster(Limits(), replica_ids=("replica-a", "replica-b", "replica-c"))
        cluster.bootstrap_index(
            MAIN_INDEX,
            fixture.main_segments_v1,
            (),
            fixture.strategy_v1,
            now_ms=0,
        )
        replica = cluster.indexes[MAIN_INDEX].replicas["replica-a"]
        errors: list[BaseException] = []

        def worker(thread_id: int) -> None:
            try:
                for iteration in range(50):
                    request = workload_query(
                        thread_id * 100 + iteration,
                        fixture.strategy_v1,
                        at_ms=iteration,
                    )
                    result = replica.execute(request, now_ms=iteration)
                    self.assertEqual(result.generation_id, "gen-000001")
                    self.assertEqual(len(result.candidates), fixture.strategy_v1.k)
            except BaseException as exc:  # report from the joining test
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(thread_id,)) for thread_id in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
            self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        ok, violations = cluster.resource_within_limits()
        self.assertTrue(ok, violations)


if __name__ == "__main__":
    unittest.main()
