"""Distributed vector cache residency validator.

A pure-standard-library reference implementation and deterministic acceptance
harness for generation-pinned vector segments, tombstone barriers, query
leases, bounded candidate caches and replica evidence convergence.
"""

from .acceptance import run_acceptance
from .benchmark import benchmark_slo
from .cluster import VectorCluster
from .fixtures import build_fixture
from .scenario import run_campaign, run_interleaving_matrix

__all__ = [
    "VectorCluster",
    "benchmark_slo",
    "build_fixture",
    "run_acceptance",
    "run_campaign",
    "run_interleaving_matrix",
]

__version__ = "1.0.0"
