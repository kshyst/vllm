# SPDX-License-Identifier: Apache-2.0
"""Per-request and per-step scheduler statistics.

Enabled by VLLM_SCHED_LOG_DIR. Writes two JSONL files:
  <tag>_requests.jsonl  one line per finished request
  <tag>_steps.jsonl     one line per schedule() call

Time accounting per request (seconds, wall clock):
  queue_wait_s  in the waiting queue (new, or preempted with KV freed)
  paused_s      voluntarily paused while keeping its KV (retain mode)
  running_s     engine steps in which it was given >= 1 token
  stalled_s     in the running list but given no tokens in a step
A step's duration is the time from one schedule() call to the next, and it
is charged to the requests according to what that step scheduled.
"""

from __future__ import annotations

import atexit
import json
import os
import time
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from vllm.v1.request import Request


class PolicyTrace:

    def __init__(self, log_dir: Optional[str], tag: str) -> None:
        self.enabled = log_dir is not None
        self.step = 0
        self._prev_t: Optional[float] = None
        self._prev_sched: list[Request] = []
        self._prev_stalled: list[Request] = []
        self._step_buf: list[str] = []
        self._req_f = self._step_f = None
        if self.enabled:
            os.makedirs(log_dir, exist_ok=True)
            suffix = f"{tag}_{os.getpid()}"
            self._req_f = open(os.path.join(log_dir,
                                            f"{suffix}_requests.jsonl"),
                               "a",
                               buffering=1)
            self._step_f = open(os.path.join(log_dir,
                                             f"{suffix}_steps.jsonl"), "a")
            atexit.register(self.close)

    # ---- request state transitions --------------------------------------
    @staticmethod
    def now() -> float:
        return time.time()

    def on_add(self, req: Request) -> None:
        req.sched_state_since = self.now()

    def on_admit(self, req: Request, cache_hit_tokens: int) -> None:
        """Request leaves the waiting queue and joins `running`."""
        now = self.now()
        since = req.sched_state_since if req.sched_state_since else now
        if req.sched_retained:
            req.sched_paused_s += now - since
        else:
            req.sched_queue_wait_s += now - since
            if req.sched_prev_computed > 0:
                # Resumed after a recompute preemption: the tokens it had
                # computed before minus what the prefix cache gave back.
                lost = min(req.sched_prev_computed, req.num_tokens)
                req.sched_recomputed_tokens += max(lost - cache_hit_tokens, 0)
                req.sched_resume_hit_tokens += min(cache_hit_tokens, lost)
                req.sched_prev_computed = 0
        req.sched_retained = False
        if req.sched_first_sched is None:
            req.sched_first_sched = now
        req.sched_state_since = now

    def on_retain_dropped(self, req: Request, computed_before: int) -> None:
        """A retained (paused with KV) request lost its KV under pressure."""
        now = self.now()
        since = req.sched_state_since if req.sched_state_since else now
        req.sched_paused_s += now - since
        req.sched_state_since = now
        req.sched_retained = False
        req.sched_n_retain_dropped += 1
        req.sched_prev_computed = max(req.sched_prev_computed, computed_before)

    def on_preempt(self, req: Request, forced: bool, retained: bool,
                   computed_before: int) -> None:
        if forced:
            req.sched_n_preempt_forced += 1
        else:
            req.sched_n_preempt_voluntary += 1
        if not retained:
            req.sched_prev_computed = max(req.sched_prev_computed, computed_before)
        req.sched_state_since = self.now()

    def on_tokens(self, req: Request) -> None:
        if req.sched_first_token is None:
            req.sched_first_token = self.now()

    def on_finish(self, req: Request) -> None:
        now = self.now()
        if req in self._prev_sched and self._prev_t is not None:
            req.sched_running_s += now - self._prev_t
            self._prev_sched = [r for r in self._prev_sched if r is not req]
        self._prev_stalled = [r for r in self._prev_stalled if r is not req]
        if not self.enabled:
            return
        sp = req.sampling_params
        extra = sp.extra_args if sp is not None and sp.extra_args else {}
        rec = {
            "req_id": req.request_id,
            "status": req.status.name,
            "prompt_len": req.num_prompt_tokens,
            "output_len": req.num_output_tokens,
            "max_tokens": req.max_tokens,
            "oracle_len": extra.get("oracle_output_len"),
            "client_priority": req.priority,
            "arrival": req.arrival_time,
            "first_sched": req.sched_first_sched,
            "first_token": req.sched_first_token,
            "finish": now,
            "queue_wait_s": req.sched_queue_wait_s,
            "paused_s": req.sched_paused_s,
            "running_s": req.sched_running_s,
            "stalled_s": req.sched_stalled_s,
            "n_preempt_forced": req.sched_n_preempt_forced,
            "n_preempt_voluntary": req.sched_n_preempt_voluntary,
            "n_retain_dropped": req.sched_n_retain_dropped,
            "recomputed_tokens": req.sched_recomputed_tokens,
            "resume_prefix_hit_tokens": req.sched_resume_hit_tokens,
            "prefix_cached_tokens": max(req.num_cached_tokens, 0),
            "mlfq_level": req.sched_level,
            "mlfq_join_level": req.sched_join_level,
        }
        self._req_f.write(json.dumps(rec) + "\n")

    # ---- steps --------------------------------------------------------
    def on_step_begin(self) -> None:
        now = self.now()
        if self._prev_t is not None:
            dt = now - self._prev_t
            for r in self._prev_sched:
                r.sched_running_s += dt
            for r in self._prev_stalled:
                r.sched_stalled_s += dt
        self._prev_t = now

    def on_step_end(self, *, t_start: float, scheduled: dict[str, int],
                    requests: dict[str, Request], running: list[Request],
                    n_waiting: int, n_paused: int, n_new: int,
                    n_resumed: int, n_forced: int, n_voluntary: int,
                    kv_usage: float, extra: Optional[dict] = None) -> None:
        sched_reqs = [requests[rid] for rid in scheduled if rid in requests]
        sched_set = set(scheduled)
        self._prev_sched = sched_reqs
        self._prev_stalled = [
            r for r in running if r.request_id not in sched_set
        ]
        if self.enabled:
            decode = 0
            prefill = 0
            for r in sched_reqs:
                n = scheduled[r.request_id]
                if r.num_output_tokens > 0 and (r.num_tokens -
                                                r.num_computed_tokens) <= 1:
                    decode += n
                else:
                    prefill += n
            rec = {
                "step": self.step,
                "t": self._prev_t,
                "schedule_ms": (time.perf_counter() - t_start) * 1e3,
                "n_running": len(running),
                "n_scheduled": len(sched_reqs),
                "n_stalled": len(self._prev_stalled),
                "n_waiting": n_waiting,
                "n_paused": n_paused,
                "scheduled_tokens": sum(scheduled.values()),
                "prefill_tokens": prefill,
                "decode_tokens": decode,
                "n_new": n_new,
                "n_resumed": n_resumed,
                "n_preempt_forced": n_forced,
                "n_preempt_voluntary": n_voluntary,
                "kv_usage": kv_usage,
            }
            if extra:
                rec.update(extra)
            self._step_buf.append(json.dumps(rec))
            if len(self._step_buf) >= 200:
                self.flush()
        self.step += 1

    def flush(self) -> None:
        if self._step_f is not None and self._step_buf:
            self._step_f.write("\n".join(self._step_buf) + "\n")
            self._step_f.flush()
            self._step_buf.clear()

    def close(self) -> None:
        self.flush()
        for f in (self._req_f, self._step_f):
            if f is not None and not f.closed:
                f.close()
