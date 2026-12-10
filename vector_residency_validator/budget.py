"""Hard memory budgets and bounded FIFO queues."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from typing import Generic, TypeVar

from .errors import QueueFullError, ResourceLimitError
from .models import ResourceUsage, SyncMessage

T = TypeVar("T")


class MemoryLedger:
    """Byte accounting with a hard upper bound."""

    def __init__(self, name: str, max_bytes: int):
        self.name = name
        self.max_bytes = max(0, int(max_bytes))
        self.used_bytes = 0
        self.peak_bytes = 0
        self.rejections = 0

    def reserve(self, bytes_needed: int) -> None:
        size = max(0, int(bytes_needed))
        if self.used_bytes + size > self.max_bytes:
            self.rejections += 1
            raise ResourceLimitError(
                f"{self.name}: requested {size} bytes, used {self.used_bytes}, "
                f"limit {self.max_bytes}"
            )
        self.used_bytes += size
        self.peak_bytes = max(self.peak_bytes, self.used_bytes)

    def release(self, bytes_count: int) -> None:
        size = max(0, int(bytes_count))
        self.used_bytes = max(0, self.used_bytes - size)

    def usage(self, count: int = 0, max_count: int = 0, peak_count: int = 0) -> ResourceUsage:
        return ResourceUsage(
            name=self.name,
            count=int(count),
            max_count=int(max_count),
            bytes_used=self.used_bytes,
            max_bytes=self.max_bytes,
            peak_count=int(peak_count),
            peak_bytes=self.peak_bytes,
            rejections=self.rejections,
        )


class BoundedQueue(Generic[T]):
    """FIFO queue bounded by both item count and serialized byte size."""

    def __init__(self, name: str, max_items: int, max_bytes: int):
        self.name = name
        self.max_items = max(1, int(max_items))
        self.max_bytes = max(1, int(max_bytes))
        self._items: deque[T] = deque()
        self._bytes = 0
        self.peak_items = 0
        self.peak_bytes = 0
        self.rejections = 0

    def _item_bytes(self, item: T) -> int:
        return int(getattr(item, "byte_size"))

    def put(self, item: T) -> None:
        size = self._item_bytes(item)
        if len(self._items) >= self.max_items or self._bytes + size > self.max_bytes:
            self.rejections += 1
            raise QueueFullError(
                f"{self.name}: queue full items={len(self._items)}/{self.max_items} "
                f"bytes={self._bytes + size}/{self.max_bytes}"
            )
        self._items.append(item)
        self._bytes += size
        self.peak_items = max(self.peak_items, len(self._items))
        self.peak_bytes = max(self.peak_bytes, self._bytes)

    def get(self) -> T:
        item = self._items.popleft()
        self._bytes -= self._item_bytes(item)
        return item

    def drain(self) -> list[T]:
        items = list(self._items)
        self._items.clear()
        self._bytes = 0
        return items

    def peek(self) -> T | None:
        return self._items[0] if self._items else None

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[T]:
        return iter(self._items)

    def usage(self) -> ResourceUsage:
        return ResourceUsage(
            name=self.name,
            count=len(self._items),
            max_count=self.max_items,
            bytes_used=self._bytes,
            max_bytes=self.max_bytes,
            peak_count=self.peak_items,
            peak_bytes=self.peak_bytes,
            rejections=self.rejections,
        )


class SyncMessageQueue(BoundedQueue[SyncMessage]):
    """Concrete synchronization queue used by replicas."""

    def __init__(self, replica_id: str, max_messages: int, max_bytes: int):
        super().__init__(f"sync-queue:{replica_id}", max_messages, max_bytes)
        self.replica_id = replica_id
