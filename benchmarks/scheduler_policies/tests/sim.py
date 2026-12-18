# SPDX-License-Identifier: Apache-2.0
"""CPU-only driver for the V1 Scheduler (scheduling-policy tests).

Builds a Scheduler with a fake KV cache and fakes the model: every scheduled
request whose prefill is complete "samples" token 1. No GPU needed.
Set SCHED_TEST_MODEL to a local HF model dir (only its config is read).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from tests.v1.core.utils import create_scheduler  # noqa: E402
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.utils import sha256  # noqa: E402
from vllm.v1.core.kv_cache_utils import (get_request_block_hasher,  # noqa
                                         init_none_hash)
from vllm.v1.outputs import ModelRunnerOutput  # noqa: E402
from vllm.v1.request import Request  # noqa: E402

MODEL = os.environ.get(
    "SCHED_TEST_MODEL",
    "Qwen/Qwen3-1.7B")
BLOCK = 16
init_none_hash(sha256)
_HASHER = get_request_block_hasher(BLOCK, sha256)


@dataclass
class Job:
    rid: str
    prompt_len: int
    out_len: int
    arrive_step: int = 0
    oracle: bool = True


@dataclass
class SimResult:
    finish_step: dict[str, int] = field(default_factory=dict)
    first_token_step: dict[str, int] = field(default_factory=dict)
    steps: int = 0
    order_admitted: list[str] = field(default_factory=list)
    preempted: list[str] = field(default_factory=list)
    total_scheduled: int = 0


def make_request(job: Job, salt: int = 0) -> Request:
    extra = {"oracle_output_len": job.out_len} if job.oracle else None
    sp = SamplingParams(ignore_eos=True, max_tokens=job.out_len,
                        extra_args=extra)
    # Distinct prompts so prefix caching does not merge requests.
    base = (abs(hash(job.rid)) % 1000 + 1) * 7 + salt
    prompt = [(base + i) % 30000 + 2 for i in range(job.prompt_len)]
    return Request(request_id=job.rid, prompt_token_ids=prompt,
                   sampling_params=sp, pooling_params=None,
                   eos_token_id=None, arrival_time=float(job.arrive_step),
                   block_hasher=_HASHER)


def run(jobs: list[Job], max_steps: int = 10000, **sched_kwargs):
    kw = dict(model=MODEL, max_num_seqs=8, max_num_batched_tokens=256,
              num_blocks=1000, block_size=BLOCK, max_model_len=4096,
              enable_prefix_caching=True)
    kw.update(sched_kwargs)
    sched = create_scheduler(**kw)
    pending = sorted(jobs, key=lambda j: j.arrive_step)
    res = SimResult()
    reqs: dict[str, Request] = {}
    step = 0
    while step < max_steps:
        while pending and pending[0].arrive_step <= step:
            job = pending.pop(0)
            reqs[job.rid] = make_request(job)
            sched.add_request(reqs[job.rid])
        if not pending and not sched.has_unfinished_requests():
            break
        out = sched.schedule()
        for r in out.scheduled_new_reqs:
            res.order_admitted.append(r.req_id)
        res.preempted.extend(getattr(out, "sched_preempted_ids", []))
        ids = list(out.num_scheduled_tokens.keys())
        res.total_scheduled += sum(out.num_scheduled_tokens.values())
        sampled = []
        for rid in ids:
            r = reqs[rid]
            done_prefill = r.num_computed_tokens >= r.num_tokens
            sampled.append([1] if done_prefill else [])
            if done_prefill and rid not in res.first_token_step:
                res.first_token_step[rid] = step
        mro = ModelRunnerOutput(req_ids=ids,
                                req_id_to_index={r: i
                                                 for i, r in enumerate(ids)},
                                sampled_token_ids=sampled, logprobs=None,
                                prompt_logprobs_dict={}, pooler_output=[])
        eco = sched.update_from_output(out, mro)
        for outs in eco.values():
            for o in outs.outputs:
                if o.finish_reason is not None:
                    res.finish_step[o.request_id] = step
        step += 1
    res.steps = step
    res.scheduler = sched
    res.requests = reqs
    return res
