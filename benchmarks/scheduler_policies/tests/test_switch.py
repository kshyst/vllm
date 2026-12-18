# SPDX-License-Identifier: Apache-2.0
"""The policy switch keeps stock behaviour by default."""

import pytest

from sim import Job, run  # noqa: E402
from vllm.v1.core.sched.policy_config import POLICIES, PolicyConfig
from vllm.v1.core.sched.policy_queues import KeyedRequestQueue, MLFQRequestQueue
from vllm.v1.core.sched.request_queue import FCFSRequestQueue

JOBS = [Job("long", 600, 60, 0), Job("s1", 32, 4, 1), Job("s2", 32, 4, 1),
        Job("mid", 200, 20, 2)]


def test_default_is_fcfs(monkeypatch):
    for k in ("VLLM_SCHED_POLICY", "VLLM_SCHED_VICTIM", "VLLM_SCHED_PREEMPT_MODE"):
        monkeypatch.delenv(k, raising=False)
    assert PolicyConfig.from_env().is_default
    res = run(JOBS)
    assert isinstance(res.scheduler.waiting, FCFSRequestQueue)
    assert set(res.finish_step) == {j.rid for j in JOBS}
    assert res.order_admitted == ["long", "s1", "s2", "mid"]


def test_explicit_fcfs_same_schedule(monkeypatch):
    monkeypatch.delenv("VLLM_SCHED_POLICY", raising=False)
    a = run(JOBS)
    monkeypatch.setenv("VLLM_SCHED_POLICY", "fcfs")
    b = run(JOBS)
    assert a.finish_step == b.finish_step
    assert a.first_token_step == b.first_token_step


@pytest.mark.parametrize("policy", POLICIES)
def test_every_policy_builds(monkeypatch, policy):
    monkeypatch.setenv("VLLM_SCHED_POLICY", policy)
    res = run(JOBS)
    expected = {"sjf": KeyedRequestQueue, "srpt": KeyedRequestQueue,
                "ema_sjf": KeyedRequestQueue, "mlfq": MLFQRequestQueue,
                "sjmlfq": MLFQRequestQueue}.get(policy, FCFSRequestQueue)
    assert isinstance(res.scheduler.waiting, expected)
    assert set(res.finish_step) == {j.rid for j in JOBS}


def test_bad_value_rejected(monkeypatch):
    monkeypatch.setenv("VLLM_SCHED_POLICY", "lottery")
    with pytest.raises(ValueError):
        PolicyConfig.from_env()
