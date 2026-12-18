# SPDX-License-Identifier: Apache-2.0
"""Scheduling-policy switch for the V1 scheduler.

Every knob is an environment variable, read once when the Scheduler is
built. With nothing set the scheduler behaves exactly like stock vLLM
(FCFS, recompute preemption, last-admitted victim, no extra logging).

    VLLM_SCHED_POLICY        fcfs | sjf | srpt | ema_sjf | rr | mlfq | sjmlfq
    VLLM_SCHED_QUANTUM       RR quantum / MLFQ level-0 quantum, decode tokens
    VLLM_SCHED_MLFQ_LEVELS   number of MLFQ levels (quantum doubles per level)
    VLLM_SCHED_MLFQ_BOOST    seconds between MLFQ priority boosts, 0 = off
    VLLM_SCHED_EMA_ALPHA     EMA weight of the newest finished output length
    VLLM_SCHED_EMA_INIT      initial EMA estimate (tokens)
    VLLM_SCHED_SRPT_MARGIN   SRPT preempts only if the waiting job is shorter
                          by this fraction (hysteresis against ping-pong)
    VLLM_SCHED_SJ_PREFILL_RATIO  skip-join MLFQ: prompt tokens that cost as
                          much as one decode token of quantum (default 32)
    VLLM_SCHED_PREEMPT_MODE  recompute | retain   (voluntary pauses)
    VLLM_SCHED_VICTIM        lifo | largest_kv | least_service
    VLLM_SCHED_LOG_DIR       directory for JSONL logs (unset = no logging)
    VLLM_SCHED_RUN_TAG       file-name prefix for the logs
"""

from __future__ import annotations

import os
from dataclasses import dataclass

POLICIES = ("fcfs", "sjf", "srpt", "ema_sjf", "rr", "mlfq", "sjmlfq")
PREEMPT_MODES = ("recompute", "retain")
VICTIMS = ("lifo", "largest_kv", "least_service")

# Policies whose waiting queue is ordered by a length estimate.
LENGTH_POLICIES = ("sjf", "srpt", "ema_sjf")
# Policies that pause running requests after a token quantum.
SLICE_POLICIES = ("rr", "mlfq", "sjmlfq")
MLFQ_POLICIES = ("mlfq", "sjmlfq")


def _choice(name: str, default: str, allowed: tuple[str, ...]) -> str:
    value = os.environ.get(name, default).strip().lower() or default
    if value not in allowed:
        raise ValueError(f"{name}={value!r}: expected one of {allowed}")
    return value


def _int(name: str, default: int, minimum: int) -> int:
    value = int(os.environ.get(name, default))
    if value < minimum:
        raise ValueError(f"{name}={value}: must be >= {minimum}")
    return value


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass(frozen=True)
class PolicyConfig:
    policy: str = "fcfs"
    quantum: int = 64
    mlfq_levels: int = 4
    mlfq_boost_s: float = 0.0
    ema_alpha: float = 0.5
    ema_init: float = 128.0
    srpt_margin: float = 0.1
    sj_prefill_ratio: float = 32.0
    preempt_mode: str = "recompute"
    victim: str = "lifo"
    log_dir: str | None = None
    run_tag: str = "run"

    @classmethod
    def from_env(cls) -> PolicyConfig:
        cfg = cls(
            policy=_choice("VLLM_SCHED_POLICY", "fcfs", POLICIES),
            quantum=_int("VLLM_SCHED_QUANTUM", 64, 1),
            mlfq_levels=_int("VLLM_SCHED_MLFQ_LEVELS", 4, 1),
            mlfq_boost_s=_float("VLLM_SCHED_MLFQ_BOOST", 0.0),
            ema_alpha=_float("VLLM_SCHED_EMA_ALPHA", 0.5),
            ema_init=_float("VLLM_SCHED_EMA_INIT", 128.0),
            srpt_margin=_float("VLLM_SCHED_SRPT_MARGIN", 0.1),
            sj_prefill_ratio=_float("VLLM_SCHED_SJ_PREFILL_RATIO", 32.0),
            preempt_mode=_choice("VLLM_SCHED_PREEMPT_MODE", "recompute",
                                 PREEMPT_MODES),
            victim=_choice("VLLM_SCHED_VICTIM", "lifo", VICTIMS),
            log_dir=os.environ.get("VLLM_SCHED_LOG_DIR") or None,
            run_tag=os.environ.get("VLLM_SCHED_RUN_TAG", "run"),
        )
        if not 0.0 < cfg.ema_alpha <= 1.0:
            raise ValueError("VLLM_SCHED_EMA_ALPHA must be in (0, 1]")
        return cfg

    @property
    def is_default(self) -> bool:
        return (self.policy == "fcfs" and self.preempt_mode == "recompute"
                and self.victim == "lifo")

    @property
    def is_length_policy(self) -> bool:
        return self.policy in LENGTH_POLICIES

    @property
    def is_slice_policy(self) -> bool:
        return self.policy in SLICE_POLICIES

    @property
    def is_mlfq(self) -> bool:
        return self.policy in MLFQ_POLICIES

    def skip_join_level(self, prompt_len: int) -> int:
        """FastServe skip-join: the first level whose quantum covers the
        request's first iteration (prefill), measured in decode-token
        equivalents (prompt_len / sj_prefill_ratio)."""
        cost = prompt_len / self.sj_prefill_ratio
        level = 0
        while level < self.mlfq_levels - 1 and \
                self.level_quantum(level) < cost:
            level += 1
        return level

    def level_quantum(self, level: int) -> int:
        """Quantum (decode tokens) at an MLFQ level; RR uses level 0."""
        return self.quantum * (2**level)
