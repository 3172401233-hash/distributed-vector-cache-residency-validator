"""Typed failures for the vector residency validator."""

from __future__ import annotations


class VectorResidencyError(Exception):
    """Base class for all validator failures."""


class ResourceLimitError(VectorResidencyError):
    """A bounded resource would exceed its configured cap."""


class QueueFullError(ResourceLimitError):
    """A replica synchronization queue is full."""


class QueryReferenceLimitError(ResourceLimitError):
    """The active query-reference registry is full."""


class SegmentUnavailableError(VectorResidencyError):
    """A pinned or generation-referenced segment cannot be found."""


class StaleGenerationError(VectorResidencyError):
    """A query or cache entry is bound to a non-authoritative generation."""


class IncompleteGenerationError(VectorResidencyError):
    """A generation manifest lacks artifacts, tombstones, policy, or evidence."""


class AuthorityEvidenceError(VectorResidencyError):
    """A candidate cannot become authoritative because evidence is insufficient."""


class TombstoneError(VectorResidencyError):
    """Tombstone state is inconsistent with a generation barrier."""


class InvariantViolationError(VectorResidencyError):
    """One or more cluster invariants were violated."""

    def __init__(self, violations: list[str]):
        self.violations = violations
        super().__init__("; ".join(violations))
