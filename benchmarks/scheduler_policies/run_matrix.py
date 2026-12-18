#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the scheduling-policy experiment matrix (restarts vLLM for every run).

Run from ~/Desktop/OS_Project. Results:
  runs/results/<experiment>/<workload>/<config>/s<time_scale>/rep<k>/
Finished runs (run.json with replay_rc == 0) are skipped, so the script
can be stopped and restarted.

Experiments
  calibrate  FCFS on the trace at several time scales (find saturation)
  policies   every policy x trace rates (low/mid/high) + stress workloads
  preempt    RR/MLFQ x {recompute, retain} x {lifo, largest_kv,
             least_service} on the stress workloads
  quantum    RR/MLFQ quantum sweep x {recompute, retain}
  correct    greedy-output check: FCFS vs RR(+retain) on a small workload
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_one import SERVER_DEFAULTS, run  # noqa: E402

WL = "runs/workloads"
POLICIES = ["fcfs", "sjf", "srpt", "ema_sjf", "rr", "mlfq", "sjmlfq"]
STRESS = ["convoy", "thrash", "starve"]


def plan(exp: str, a) -> list[dict]:
    runs = []

    def add(workload, label, env, scale=1.0, extra=(), client="replay"):
        runs.append({"workload": workload, "label": label, "env": env,
                     "scale": scale, "extra": list(extra),
                     "client": client})

    trace = f"{WL}/{a.trace}.jsonl"
    if exp == "calibrate":
        for s in a.calib_scales:
            add(trace, "fcfs", {"VLLM_SCHED_POLICY": "fcfs"}, s)
    elif exp == "policies":
        for pol in a.policies:
            env = {"VLLM_SCHED_POLICY": pol, "VLLM_SCHED_QUANTUM": str(a.quantum)}
            for s in a.rate_scales:
                add(trace, pol, env, s, client=a.policies_client)
            for w in a.stress:
                add(f"{WL}/{w}.jsonl", pol, env, client=a.policies_client)
    elif exp == "preempt":
        for pol, mode, vic in itertools.product(["rr", "mlfq"],
                                                ["recompute", "retain"],
                                                ["lifo", "largest_kv",
                                                 "least_service"]):
            env = {"VLLM_SCHED_POLICY": pol, "VLLM_SCHED_QUANTUM": str(a.quantum),
                   "VLLM_SCHED_PREEMPT_MODE": mode, "VLLM_SCHED_VICTIM": vic}
            for w in a.preempt_workloads:
                add(f"{WL}/{w}.jsonl", f"{pol}-{mode}-{vic}", env)
    elif exp == "quantum":
        for pol, mode, q in itertools.product(["rr", "mlfq"],
                                              ["recompute", "retain"],
                                              a.quanta):
            env = {"VLLM_SCHED_POLICY": pol, "VLLM_SCHED_QUANTUM": str(q),
                   "VLLM_SCHED_PREEMPT_MODE": mode}
            for w in a.quantum_workloads:
                add(f"{WL}/{w}.jsonl", f"{pol}-{mode}-q{q}", env)
    elif exp == "correct":
        w = f"{WL}/correct.jsonl"
        # Two FCFS runs measure batch-composition numeric noise.
        add(w, "fcfs", {"VLLM_SCHED_POLICY": "fcfs"}, extra=["--save-text"])
        add(w, "fcfs2", {"VLLM_SCHED_POLICY": "fcfs"}, extra=["--save-text"])
        for mode in ("recompute", "retain"):
            add(w, f"rr-{mode}", {"VLLM_SCHED_POLICY": "rr",
                                  "VLLM_SCHED_QUANTUM": "16",
                                  "VLLM_SCHED_PREEMPT_MODE": mode},
                extra=["--save-text"])
    else:
        raise SystemExit(f"unknown experiment {exp}")
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("experiments", nargs="+")
    ap.add_argument("--root", default="runs/results")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--trace", default="mooncake_100",
                    help="trace workload; mooncake_100 = first 100 Mooncake "
                    "requests, prompts x1/4, timed at FCFS capacity "
                    "(0.82 req/s, calibrated 2026-12-18)")
    ap.add_argument("--preempt-workloads", nargs="+",
                    default=["thrash", "starve"])
    ap.add_argument("--policies", nargs="+", default=POLICIES)
    ap.add_argument("--stress", nargs="+", default=STRESS)
    ap.add_argument("--rate-scales", nargs="+", type=float,
                    default=[2.22, 1.47, 1.10],
                    help="time scales for low / mid / near-saturation "
                    "(calibrated 2026-12-18: FCFS capacity ~1.5 req/s on "
                    "traceA_300 = 2.04 req/s at scale 1, so 3/2/1.5 give "
                    "~45/68/91%% load)")
    ap.add_argument("--calib-scales", nargs="+", type=float,
                    default=[4.0, 2.0, 1.0, 0.5, 0.25])
    ap.add_argument("--quantum", type=int, default=32)
    ap.add_argument("--quanta", nargs="+", type=int,
                    default=[8, 16, 32, 64, 128, 256])
    ap.add_argument("--quantum-workloads", nargs="+", default=["thrash"])
    ap.add_argument("--policies-client", choices=["guidellm", "replay"],
                    default="guidellm",
                    help="load generator for the policies experiment")
    ap.add_argument("--dry-run", action="store_true")
    for k, v in SERVER_DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    a = ap.parse_args()
    srv = {k: getattr(a, k) for k in SERVER_DEFAULTS}

    # Repetition-major order: a complete first repetition of every
    # experiment finishes before any second repetition starts.
    todo = []
    for k in range(a.reps):
        for exp in a.experiments:
            if k > 0 and exp in ("calibrate", "correct"):
                continue
            for r in plan(exp, a):
                wname = os.path.basename(
                    r["workload"]).removesuffix(".jsonl")
                out = os.path.join(a.root, exp, wname, r["label"],
                                   f"s{r['scale']:g}", f"rep{k}")
                todo.append((out, r))
    print(f"{len(todo)} runs planned")
    done = 0
    for i, (out, r) in enumerate(todo):
        meta = os.path.join(out, "run.json")
        if os.path.exists(meta) and json.load(open(meta)).get(
                "replay_rc") == 0:
            done += 1
            continue
        print(f"[{i + 1}/{len(todo)}] {out}", flush=True)
        if a.dry_run:
            continue
        t0 = time.time()
        env = dict(r["env"], VLLM_SCHED_RUN_TAG=r["label"])
        try:
            run(out, r["workload"], env, srv,
                ["--time-scale", str(r["scale"])] + r["extra"],
                client=r["client"])
        except Exception as e:  # noqa: BLE001
            print(f"  FAILED: {e!r}", flush=True)
            continue
        print(f"  done in {time.time() - t0:.0f}s", flush=True)
    print(f"skipped {done} finished runs")


if __name__ == "__main__":
    main()
