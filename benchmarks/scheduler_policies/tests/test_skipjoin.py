# SPDX-License-Identifier: Apache-2.0
"""FastServe skip-join MLFQ."""

from sim import Job, run
from vllm.v1.core.sched.policy_config import PolicyConfig


def test_join_level():
    cfg = PolicyConfig(policy="sjmlfq", quantum=8, mlfq_levels=4,
                   sj_prefill_ratio=32)
    assert cfg.skip_join_level(100) == 0  # cost 3.1 <= 8
    assert cfg.skip_join_level(400) == 1  # cost 12.5 <= 16
    assert cfg.skip_join_level(900) == 2  # cost 28 <= 32
    assert cfg.skip_join_level(5000) == 3  # capped at the bottom level


def test_long_prompt_skips_and_short_job_wins(monkeypatch):
    for k, v in dict(policy="sjmlfq", quantum=8, mlfq_levels=4,
                     sj_prefill_ratio=32).items():
        monkeypatch.setenv("VLLM_SCHED_" + k.upper(), str(v))
    jobs = [Job("longprompt", 900, 40, 0), Job("short", 32, 40, 0)]
    res = run(jobs, max_num_seqs=1)
    assert res.requests["longprompt"].sched_join_level == 2
    assert res.requests["short"].sched_join_level == 0
    # Same arrival step: the short-prompt job is admitted first.
    assert res.order_admitted[0] == "short"
    for j in jobs:
        assert res.requests[j.rid].num_output_tokens == j.out_len
