# SPDX-License-Identifier: Apache-2.0
"""Oracle SJF / SRPT and EMA-SJF."""

import statistics

from sim import Job, run

# Two seats; four long jobs first, then a burst of short ones.
CONVOY = ([Job(f"long{i}", 200, 120, 0) for i in range(4)] +
          [Job(f"short{i}", 32, 8, 2) for i in range(12)])


def _short_finish(res):
    return statistics.mean(v for k, v in res.finish_step.items()
                           if k.startswith("short"))


def _run(monkeypatch, policy, jobs=CONVOY, **kw):
    monkeypatch.setenv("VLLM_SCHED_POLICY", policy)
    res = run(jobs, max_num_seqs=2, **kw)
    assert set(res.finish_step) == {j.rid for j in jobs}
    assert all(r.num_output_tokens == j.out_len
               for j in jobs for r in [res.requests[j.rid]])
    return res


def test_sjf_beats_fcfs_for_short_jobs(monkeypatch):
    fcfs = _run(monkeypatch, "fcfs")
    sjf = _run(monkeypatch, "sjf")
    srpt = _run(monkeypatch, "srpt")
    assert _short_finish(sjf) < _short_finish(fcfs)
    assert _short_finish(srpt) < _short_finish(sjf)
    # SJF is non-preemptive; SRPT pauses the long jobs.
    assert sum(r.sched_n_preempt_voluntary
               for r in sjf.requests.values()) == 0
    assert sum(r.sched_n_preempt_voluntary
               for r in srpt.requests.values()) > 0


def test_sjf_order(monkeypatch):
    jobs = [Job("blocker", 32, 50, 0), Job("c", 32, 30, 1),
            Job("a", 32, 10, 1), Job("b", 32, 20, 1)]
    monkeypatch.setenv("VLLM_SCHED_POLICY", "sjf")
    res = run(jobs, max_num_seqs=1)
    assert res.order_admitted == ["blocker", "a", "b", "c"]


def test_ema_sjf_collapses_to_fcfs_for_new_jobs(monkeypatch):
    jobs = [Job("blocker", 32, 50, 0), Job("c", 32, 30, 1, oracle=False),
            Job("a", 32, 10, 2, oracle=False),
            Job("b", 32, 20, 3, oracle=False)]
    monkeypatch.setenv("VLLM_SCHED_POLICY", "ema_sjf")
    monkeypatch.setenv("VLLM_SCHED_EMA_ALPHA", "0.5")
    monkeypatch.setenv("VLLM_SCHED_EMA_INIT", "100")
    res = run(jobs, max_num_seqs=1)
    # Every new job gets the same global estimate -> arrival order.
    assert res.order_admitted == ["blocker", "c", "a", "b"]
    ema = res.scheduler.policy_engine.ema
    assert ema.samples == 4
    # 100 -> 75 (50) -> 52.5 (30) -> 31.25 (10) -> 25.625 (20)
    assert abs(ema.estimate - 25.625) < 1e-9
