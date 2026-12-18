# SPDX-License-Identifier: Apache-2.0
"""Instrumentation writes per-request and per-step JSONL."""

import glob
import json

from sim import Job, run


def _load(pattern):
    rows = []
    for f in glob.glob(pattern):
        with open(f) as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    return rows


def test_logs_without_preemption(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_SCHED_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("VLLM_SCHED_RUN_TAG", "t")
    jobs = [Job(f"r{i}", 100, 10, i) for i in range(4)]
    res = run(jobs)
    res.scheduler.shutdown()
    reqs = _load(str(tmp_path / "t_*_requests.jsonl"))
    steps = _load(str(tmp_path / "t_*_steps.jsonl"))
    assert {r["req_id"] for r in reqs} == {j.rid for j in jobs}
    for r in reqs:
        assert r["output_len"] == 10 and r["oracle_len"] == 10
        assert r["n_preempt_forced"] == 0 and r["recomputed_tokens"] == 0
        assert r["first_sched"] <= r["first_token"] <= r["finish"]
        assert r["running_s"] > 0
    assert len(steps) == res.steps
    assert sum(s["scheduled_tokens"] for s in steps) == 4 * (100 + 9)
    assert sum(s["decode_tokens"] for s in steps) == 4 * 9
    assert all(s["schedule_ms"] >= 0 for s in steps)


def test_forced_preemption_counted(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_SCHED_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("VLLM_SCHED_RUN_TAG", "p")
    # 24 blocks x 16 tokens = 384 tokens of KV for 4 x (64 + 80) tokens.
    jobs = [Job(f"r{i}", 64, 80, 0) for i in range(4)]
    res = run(jobs, num_blocks=24)
    res.scheduler.shutdown()
    reqs = _load(str(tmp_path / "p_*_requests.jsonl"))
    steps = _load(str(tmp_path / "p_*_steps.jsonl"))
    assert len(reqs) == 4
    assert sum(r["n_preempt_forced"] for r in reqs) > 0
    assert sum(s["n_preempt_forced"] for s in steps) == \
        sum(r["n_preempt_forced"] for r in reqs)
    victims = [r for r in reqs if r["n_preempt_forced"] > 0]
    # Default LIFO victim: the last admitted request is preempted.
    assert "r3" in {r["req_id"] for r in victims}
    for r in victims:
        assert r["recomputed_tokens"] + r["resume_prefix_hit_tokens"] > 0
    assert all(r["output_len"] == 80 for r in reqs)
    # Free blocks all returned.
    kv = res.scheduler.kv_cache_manager
    assert kv.block_pool.get_num_free_blocks() == 24 - 1
