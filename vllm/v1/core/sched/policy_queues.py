# SPDX-License-Identifier: Apache-2.0
"""Waiting-queue implementations for the new policies.

* KeyedRequestQueue: min-heap on a key computed when a request is pushed
  (SJF / SRPT / EMA-SJF). Ties break by arrival time, then push order.
* MLFQRequestQueue: one FIFO per level; pop takes the head of the highest
  non-empty level (level 0 = highest priority). A request's level lives in
  ``request.sched_level``.

RR uses the stock FCFSRequestQueue (voluntary pauses go to the tail with
add_request, forced preemptions to the head with prepend_request).
"""

from __future__ import annotations

import heapq
import itertools
from collections import deque
from collections.abc import Iterable, Iterator
from typing import Callable

from vllm.v1.core.sched.request_queue import RequestQueue
from vllm.v1.request import Request

KeyFn = Callable[[Request], float]


class KeyedRequestQueue(RequestQueue):
    """Smallest key first. ``key_fn`` is evaluated at push time."""

    def __init__(self, key_fn: KeyFn) -> None:
        self._key_fn = key_fn
        self._heap: list[tuple[float, float, int, Request]] = []
        self._counter = itertools.count()

    def _push(self, request: Request) -> None:
        key = float(self._key_fn(request))
        request.sched_queue_key = key
        heapq.heappush(self._heap, (key, request.arrival_time,
                                    next(self._counter), request))

    def add_request(self, request: Request) -> None:
        self._push(request)

    def pop_request(self) -> Request:
        if not self._heap:
            raise IndexError("pop from empty heap")
        return heapq.heappop(self._heap)[-1]

    def peek_request(self) -> Request:
        if not self._heap:
            raise IndexError("peek from empty heap")
        return self._heap[0][-1]

    # A key-ordered queue has no "front": prepending re-inserts by key.
    def prepend_request(self, request: Request) -> None:
        self._push(request)

    def prepend_requests(self, requests: RequestQueue) -> None:
        for request in requests:
            self._push(request)

    def remove_request(self, request: Request) -> None:
        self.remove_requests((request, ))

    def remove_requests(self, requests: Iterable[Request]) -> None:
        drop = set(requests)
        self._heap = [e for e in self._heap if e[-1] not in drop]
        heapq.heapify(self._heap)

    def rekey(self) -> None:
        """Recompute every key (e.g. after the EMA estimate changed)."""
        reqs = [e[-1] for e in self._heap]
        self._heap = []
        for r in reqs:
            self._push(r)

    def min_key(self) -> float:
        return self._heap[0][0] if self._heap else float("inf")

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __len__(self) -> int:
        return len(self._heap)

    def __iter__(self) -> Iterator[Request]:
        return (e[-1] for e in sorted(self._heap))

    def __reversed__(self) -> Iterator[Request]:
        return reversed(list(self))


class MLFQRequestQueue(RequestQueue):
    """Multi-level feedback queue; level 0 is served first."""

    def __init__(self, num_levels: int) -> None:
        self.num_levels = num_levels
        self._levels: list[deque[Request]] = [
            deque() for _ in range(num_levels)
        ]

    def _level_of(self, request: Request) -> int:
        return min(max(int(getattr(request, "sched_level", 0)), 0),
                   self.num_levels - 1)

    def add_request(self, request: Request) -> None:
        self._levels[self._level_of(request)].append(request)

    def prepend_request(self, request: Request) -> None:
        self._levels[self._level_of(request)].appendleft(request)

    def prepend_requests(self, requests: RequestQueue) -> None:
        for request in reversed(list(requests)):
            self.prepend_request(request)

    def _first_level(self) -> deque[Request]:
        for level in self._levels:
            if level:
                return level
        raise IndexError("pop from an empty MLFQ")

    def pop_request(self) -> Request:
        return self._first_level().popleft()

    def peek_request(self) -> Request:
        return self._first_level()[0]

    def best_level(self) -> int:
        for i, level in enumerate(self._levels):
            if level:
                return i
        return self.num_levels

    def remove_request(self, request: Request) -> None:
        self._levels[self._level_of(request)].remove(request)

    def remove_requests(self, requests: Iterable[Request]) -> None:
        drop = set(requests)
        for i, level in enumerate(self._levels):
            self._levels[i] = deque(r for r in level if r not in drop)

    def boost_all(self) -> None:
        """Move every queued request to level 0 (anti-starvation boost)."""
        everything = [r for level in self._levels for r in level]
        for level in self._levels:
            level.clear()
        for r in everything:
            r.sched_level = 0
            self._levels[0].append(r)

    def __bool__(self) -> bool:
        return any(self._levels)

    def __len__(self) -> int:
        return sum(len(level) for level in self._levels)

    def __iter__(self) -> Iterator[Request]:
        for level in self._levels:
            yield from level

    def __reversed__(self) -> Iterator[Request]:
        return reversed(list(self))
