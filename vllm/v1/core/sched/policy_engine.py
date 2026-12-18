# SPDX-License-Identifier: Apache-2.0
"""Length estimates and queue factory for the new policies."""

from __future__ import annotations

from vllm.v1.core.sched.policy_config import PolicyConfig
from vllm.v1.core.sched.policy_queues import KeyedRequestQueue, MLFQRequestQueue
from vllm.v1.core.sched.request_queue import (FCFSRequestQueue, RequestQueue,
                                              SchedulingPolicy,
                                              create_request_queue)
from vllm.v1.request import Request

ORACLE_KEY = "oracle_output_len"


def oracle_output_len(request: Request) -> int:
    """True output length passed by the client, else max_tokens.

    Clients send ``vllm_xargs={"oracle_output_len": N}`` (OpenAI API) which
    lands in ``sampling_params.extra_args``. Without it, ``max_tokens`` is
    used; that is exact only when the request also sets ``ignore_eos``.
    """
    sp = request.sampling_params
    if sp is not None and sp.extra_args and ORACLE_KEY in sp.extra_args:
        return int(sp.extra_args[ORACLE_KEY])
    return int(request.max_tokens)


def remaining_prefill(request: Request) -> int:
    return max(request.num_tokens - request.num_computed_tokens, 0) \
        if request.num_output_tokens == 0 else 0


class EMAEstimator:
    """Global exponential moving average of finished output lengths."""

    def __init__(self, alpha: float, init: float) -> None:
        self.alpha = alpha
        self.estimate = init
        self.samples = 0

    def update(self, output_len: int) -> None:
        self.estimate = (self.alpha * output_len +
                         (1.0 - self.alpha) * self.estimate)
        self.samples += 1


class PolicyEngine:
    """Holds per-scheduler policy state and builds the waiting queues."""

    def __init__(self, cfg: PolicyConfig, base_policy: SchedulingPolicy) -> None:
        self.cfg = cfg
        self.base_policy = base_policy
        self.ema = EMAEstimator(cfg.ema_alpha, cfg.ema_init)

    # ---- keys (smaller = served first) --------------------------------
    def remaining_key(self, request: Request) -> float:
        """Remaining work in tokens for SJF/SRPT/EMA-SJF."""
        generated = request.num_output_tokens
        if self.cfg.policy == "ema_sjf":
            out_left = max(self.ema.estimate - generated, 1.0)
        else:
            out_left = max(oracle_output_len(request) - generated, 0)
        return out_left

    # ---- queues --------------------------------------------------------
    def new_queue(self) -> RequestQueue:
        if self.cfg.is_length_policy:
            return KeyedRequestQueue(self.remaining_key)
        if self.cfg.is_mlfq:
            return MLFQRequestQueue(self.cfg.mlfq_levels)
        if self.cfg.policy == "rr":
            return FCFSRequestQueue()
        return create_request_queue(self.base_policy)
