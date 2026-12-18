#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Collect every run under a results root into runs.csv and agg.csv.

runs.csv: one row per run (client metrics + scheduler log totals).
agg.csv:  mean and std over repetitions of the same configuration.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd


def jsonl(pattern):
    rows = []
    for f in glob.glob(pattern):
        with open(f) as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    return rows


def run_row(d: str, root: str) -> dict | None:
    meta_f = os.path.join(d, "run.json")
    summ_f = os.path.join(d, "client_summary.json")
    if not (os.path.exists(meta_f) and os.path.exists(summ_f)):
        return None
    meta = json.load(open(meta_f))
    summ = json.load(open(summ_f))
    parts = os.path.relpath(d, root).split(os.sep)
    exp, workload, label, scale, rep = parts[-5:]
    env = meta.get("policy_env", {})
    row = {"experiment": exp, "workload": workload, "config": label,
           "time_scale": float(scale[1:]), "rep": int(rep[3:]),
           "policy": env.get("VLLM_SCHED_POLICY", "fcfs"),
           "preempt_mode": env.get("VLLM_SCHED_PREEMPT_MODE", "recompute"),
           "victim": env.get("VLLM_SCHED_VICTIM", "lifo"),
           "quantum": int(env.get("VLLM_SCHED_QUANTUM", 64)),
           "n": summ["n"], "n_err": summ["n_err"],
           "duration_s": summ["duration_s"], "req_per_s": summ["req_per_s"],
           "out_tok_per_s": summ["out_tok_per_s"]}
    for m in ("ttft", "tpot", "e2e", "itl_all"):
        for q in ("mean", "p50", "p95", "p99"):
            row[f"{m}_{q}"] = summ.get(m, {}).get(q)
    for cls, d2 in summ.get("by_class", {}).items():
        for m in ("ttft", "e2e"):
            for q in ("mean", "p99"):
                row[f"{cls}_{m}_{q}"] = d2.get(m, {}).get(q)
    reqs = jsonl(os.path.join(d, "sched", "*_requests.jsonl"))
    steps = jsonl(os.path.join(d, "sched", "*_steps.jsonl"))
    if reqs:
        r = pd.DataFrame(reqs)
        row.update({
            "preempt_forced": int(r.n_preempt_forced.sum()),
            "preempt_voluntary": int(r.n_preempt_voluntary.sum()),
            "retain_dropped": int(r.get("n_retain_dropped",
                                        pd.Series([0])).sum()),
            "recomputed_tokens": int(r.recomputed_tokens.sum()),
            "resume_hit_tokens": int(r.resume_prefix_hit_tokens.sum()),
            "queue_wait_mean": r.queue_wait_s.mean(),
            "paused_mean": r.paused_s.mean(),
            "stalled_mean": r.stalled_s.mean(),
            "running_mean": r.running_s.mean(),
        })
    if steps:
        s = pd.DataFrame(steps)
        row.update({
            "steps": len(s),
            "schedule_ms_mean": s.schedule_ms.mean(),
            "schedule_ms_p99": s.schedule_ms.quantile(.99),
            "kv_usage_mean": s.kv_usage.mean(),
            "prefill_tokens": int(s.prefill_tokens.sum()),
            "decode_tokens": int(s.decode_tokens.sum()),
        })
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="runs/results")
    ap.add_argument("--out", default="runs/analysis")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dirs = sorted({os.path.dirname(p) for p in glob.glob(
        os.path.join(a.root, "*", "*", "*", "*", "*", "run.json"))})
    rows = [r for d in dirs if (r := run_row(d, a.root))]
    if not rows:
        raise SystemExit("no finished runs found")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "runs.csv"), index=False)
    keys = ["experiment", "workload", "config", "time_scale", "policy",
            "preempt_mode", "victim", "quantum"]
    num = [c for c in df.columns if c not in keys + ["rep"]
           and np.issubdtype(df[c].dtype, np.number)]
    g = df.groupby(keys, dropna=False)[num]
    agg = g.mean().join(g.std().add_suffix("_std")).join(
        g.size().rename("reps")).reset_index()
    agg.to_csv(os.path.join(a.out, "agg.csv"), index=False)
    print(f"{len(df)} runs -> {a.out}/runs.csv, {len(agg)} configs -> "
          f"{a.out}/agg.csv")


if __name__ == "__main__":
    main()
