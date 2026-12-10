import unittest

from vector_residency_validator.hashing import digest, percentile, stable_top_k, vector_distance
from vector_residency_validator.models import QueryStrategy, VectorRecord


class HashingTests(unittest.TestCase):
    def test_distance_metrics(self):
        self.assertAlmostEqual(vector_distance((1.0, 0.0), (0.0, 0.0), "l2"), 1.0)
        self.assertAlmostEqual(
            vector_distance((1.0, 0.0), (0.9, 0.1), "cosine"),
            1.0 - 0.9 / ((1.0 ** 2) ** 0.5 * (0.9 ** 2 + 0.1 ** 2) ** 0.5),
            places=12,
        )

    def test_stable_top_k_uses_distance_then_id(self):
        candidates = [
            ("b", 0.2, "s2"),
            ("a", 0.2, "s1"),
            ("c", 0.1, "s1"),
            ("d", 0.9, "s1"),
        ]
        selected = stable_top_k(candidates, 3)
        self.assertEqual([item[0] for item in selected], ["c", "a", "b"])

    def test_digest_is_canonical_and_stable(self):
        self.assertEqual(digest({"a": 1, "b": [1, 2]}), digest({"b": [1, 2], "a": 1}))
        self.assertNotEqual(digest({"a": 1}), digest({"a": 2}))

    def test_vector_record_has_real_byte_size(self):
        record = VectorRecord("v-1", tuple(float(i) for i in range(8)), {"tenant": "x"})
        self.assertGreaterEqual(record.byte_size, 8 * 8 + len("v-1"))

    def test_strategy_digest_changes_with_version_or_metric(self):
        v1 = QueryStrategy("topk", 1, "l2", 5)
        v2 = QueryStrategy("topk", 2, "l2", 5)
        cosine = QueryStrategy("topk", 1, "cosine", 5)
        self.assertNotEqual(v1.digest, v2.digest)
        self.assertNotEqual(v1.digest, cosine.digest)

    def test_percentile_interpolation(self):
        self.assertEqual(percentile([1, 2, 3, 4], 50), 2.5)
        self.assertEqual(percentile([7], 99), 7)


if __name__ == "__main__":
    unittest.main()
