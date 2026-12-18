# SPDX-License-Identifier: Apache-2.0
"""Round Robin with a token quantum and MLFQ."""

from sim import Job, run


def _env(mp, **kw):
    for k, v in kw.items():
        mp.setenv("VLLM_SCHED_" + k.upper(), str(v))


def _check_lengths(res, jobs):
    for j in jobs:
        assert res.requests[j.rid].num_output_tokens == j.out_len


def test_rr_interleaves(monkeypatch):
    jobs = [Job(x, 32, 100, 0) for x in "abc"]
    _env(monkeypatch, policy="fcfs")
    fcfs = run(jobs, max_num_seqs=1)
    _env(monkeypatch, policy="rr", quantum=10)
    rr = run(jobs, max_num_seqs=1)
    _check_lengths(rr, jobs)
    f = sorted(fcfs.finish_step.values())
    r = sorted(rr.finish_step.values())
    assert f[1] - f[0] > 90  # FCFS: one after another
    assert r[2] - r[0] < 30  # RR: all finish near the end
    n_vol = sum(q.sched_n_preempt_voluntary for q in rr.requests.values())
    assert 20 <= n_vol <= 30  # ~ 300 tokens / 10 per slice
    assert min(r) > f[0]  # mean response worse for the first job


def test_rr_no_rotation_without_contention(monkeypatch):
    jobs = [Job(x, 32, 60, 0) for x in "ab"]
    _env(monkeypatch, policy="rr", quantum=5)
    res = run(jobs, max_num_seqs=4)
    assert sum(q.sched_n_preempt_voluntary
               for q in res.requests.values()) == 0


def test_mlfq_short_job_preempts_demoted_long_job(monkeypatch):
    jobs = [Job("long", 32, 200, 0), Job("short", 32, 6, 50)]
    _env(monkeypatch, policy="fcfs")
    fcfs = run(jobs, max_num_seqs=1)
    _env(monkeypatch, policy="mlfq", quantum=8, mlfq_levels=3)
    ml = run(jobs, max_num_seqs=1)
    _check_lengths(ml, jobs)
    assert fcfs.finish_step["short"] > 200
    assert ml.finish_step["short"] < 50 + 15
    long_req = ml.requests["long"]
    assert long_req.sched_level == 2  # demoted to the bottom level
    assert long_req.sched_n_preempt_voluntary >= 1


def test_mlfq_boost(monkeypatch):
    jobs = [Job("long", 32, 80, 0)]
    _env(monkeypatch, policy="mlfq", quantum=4, mlfq_levels=4,
         mlfq_boost="0.000001")
    res = run(jobs, max_num_seqs=1)
    # Boost every step keeps the lone job at the top level.
    assert res.requests["long"].sched_level <= 1
