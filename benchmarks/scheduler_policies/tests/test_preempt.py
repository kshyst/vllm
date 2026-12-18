# SPDX-License-Identifier: Apache-2.0
"""Victim selection and retain vs recompute."""

import pytest

from sim import Job, run


def _env(mp, **kw):
    for k, v in kw.items():
        mp.setenv("VLLM_SCHED_" + k.upper(), str(v))


def _all_ok(res, jobs, num_blocks):
    for j in jobs:
        assert res.requests[j.rid].num_output_tokens == j.out_len, j.rid
    pool = res.scheduler.kv_cache_manager.block_pool
    assert pool.get_num_free_blocks() == num_blocks - 1  # no leaked blocks
    assert not res.scheduler._policy_retained


PRESSURE = [Job("big", 160, 60, 0), Job("s1", 16, 60, 5),
            Job("s2", 16, 60, 10)]


def _first_victim(res):
    pre = [(r.sched_n_preempt_forced, r.request_id)
           for r in res.requests.values() if r.sched_n_preempt_forced]
    return {rid for _, rid in pre}


@pytest.mark.parametrize("victim,expected", [("lifo", "s2"),
                                             ("largest_kv", "big"),
                                             ("least_service", "s2")])
def test_victim_choice(monkeypatch, victim, expected):
    _env(monkeypatch, victim=victim)
    # 20 blocks x 16 = 320 tokens < 160+60 + 2*(16+60) = 372.
    res = run(PRESSURE, num_blocks=20, enable_prefix_caching=False)
    _all_ok(res, PRESSURE, 20)
    assert expected in _first_victim(res)


def test_victim_keys(monkeypatch):
    _env(monkeypatch, victim="least_service")
    res = run([Job("x", 16, 2, 0)])
    sched = res.scheduler

    class R:

        def __init__(self, computed, out, t):
            self.num_computed_tokens = computed
            self.num_output_tokens = out
            self.arrival_time = t

    a, b, c = R(1000, 5, 0), R(60, 50, 1), R(13, 3, 2)
    assert sched._policy_pick_victim([a, b, c]) is c
    sched.policy_cfg = sched.policy_cfg.__class__(victim="largest_kv")
    assert sched._policy_pick_victim([a, b, c]) is a


def test_retain_avoids_recompute(monkeypatch):
    jobs = [Job(x, 64, 60, 0) for x in "abcd"]
    _env(monkeypatch, policy="rr", quantum=8, preempt_mode="retain")
    ret = run(jobs, max_num_seqs=2, num_blocks=200)
    _all_ok(ret, jobs, 200)
    reqs = ret.requests.values()
    assert sum(r.sched_n_preempt_voluntary for r in reqs) > 5
    assert sum(r.sched_recomputed_tokens for r in reqs) == 0
    assert sum(r.sched_resume_hit_tokens for r in reqs) == 0
    assert all(r.sched_paused_s > 0 for r in reqs)

    _env(monkeypatch, preempt_mode="recompute")
    rec = run(jobs, max_num_seqs=2, num_blocks=200,
              enable_prefix_caching=False)
    _all_ok(rec, jobs, 200)
    assert sum(r.sched_recomputed_tokens for r in rec.requests.values()) > 0
    # Retain computes exactly prompt + output - 1 tokens per job;
    # recompute does that plus the recomputed tokens.
    assert ret.total_scheduled == 4 * (64 + 59)
    assert rec.total_scheduled == ret.total_scheduled + sum(
        r.sched_recomputed_tokens for r in rec.requests.values())


def test_retain_under_kv_pressure_no_deadlock(monkeypatch):
    jobs = [Job(f"r{i}", 64, 80, 0) for i in range(6)]
    _env(monkeypatch, policy="rr", quantum=8, preempt_mode="retain")
    # 30 blocks = 480 tokens; each job needs 9 blocks at the end.
    res = run(jobs, max_num_seqs=2, num_blocks=30, max_steps=5000)
    _all_ok(res, jobs, 30)
    assert sum(r.sched_n_retain_dropped for r in res.requests.values()) > 0
