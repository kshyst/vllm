#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Make the scheduling-policy figures from agg.csv / runs.csv (PNG + PDF).

Colors follow a fixed categorical order (policy -> slot never changes) and
every series also has its own marker or line style, so identity never
depends on color alone. The CSV files are the table view of every figure.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
         "#6a4ce2", "#ec4647"]
POLICY_ORDER = ["fcfs", "sjf", "srpt", "ema_sjf", "rr", "mlfq", "sjmlfq"]
POLICY_COLOR = dict(zip(POLICY_ORDER, SLOTS))
POLICY_MARK = dict(zip(POLICY_ORDER, "osD^vPX"))
LABEL = {"fcfs": "FCFS", "sjf": "SJF (oracle)", "srpt": "SRPT (oracle)",
         "ema_sjf": "EMA-SJF", "rr": "RR", "mlfq": "MLFQ",
         "sjmlfq": "Skip-join MLFQ"}
VICTIM_COLOR = {"lifo": SLOTS[0], "largest_kv": SLOTS[1],
                "least_service": SLOTS[2]}
STRESS = ["convoy", "thrash", "starve"]
# The trace workload file is timed at this rate (req/s) at time scale 1
# (mooncake_100 is generated with --rate 0.82, FCFS capacity).
TRACE_RATE = float(os.environ.get("SCHED_TRACE_RATE", "0.82"))
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "lines.markersize": 6,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200,
    "savefig.bbox": "tight"})


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


def policies_present(df):
    return [p for p in POLICY_ORDER if p in set(df.policy)]


def fig_trace(agg, out):
    d = agg[(agg.experiment == "policies") & ~agg.workload.isin(STRESS)]
    if d.empty:
        return
    metrics = [("ttft_p99", "TTFT P99 (s)"), ("tpot_mean", "TPOT mean (s)"),
               ("e2e_mean", "Request latency mean (s)"),
               ("e2e_p99", "Request latency P99 (s)")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(13, 3.2))
    for ax, (m, title) in zip(axes, metrics):
        for p in policies_present(d):
            s = d[d.policy == p].sort_values("time_scale", ascending=False)
            x = TRACE_RATE / s.time_scale
            ax.errorbar(x, s[m], yerr=s.get(m + "_std"), label=LABEL[p],
                        color=POLICY_COLOR[p], marker=POLICY_MARK[p],
                        capsize=2)
        ax.set_title(title, color=TEXT, fontsize=9, loc="left")
        ax.set_xlabel("offered load (req/s)")
    axes[0].legend(loc="upper left", fontsize=8)
    save(fig, out, "fig_trace_vs_load")


def fig_stress(agg, out):
    d = agg[(agg.experiment == "policies") & agg.workload.isin(STRESS)]
    for w in sorted(set(d.workload)):
        s = d[d.workload == w]
        pols = policies_present(s)
        cls_cols = sorted(c for c in s.columns
                          if c.endswith("_e2e_mean") and
                          not c.startswith(("e2e", "ttft")) and
                          s[c].notna().any())
        panels = [("ttft_mean", "TTFT mean (s)"), ("e2e_p99", "Latency P99 (s)")]
        panels += [(c, c.replace("_e2e_mean", "") + " jobs: latency mean (s)")
                   for c in cls_cols]
        panels += [("recomputed_tokens", "Recomputed tokens")]
        fig, axes = plt.subplots(1, len(panels),
                                 figsize=(3.1 * len(panels), 3.0))
        for ax, (m, title) in zip(axes, panels):
            vals = [s[s.policy == p][m].mean() for p in pols]
            errs = [s[s.policy == p].get(m + "_std",
                                          pd.Series([0])).mean() for p in pols]
            x = np.arange(len(pols))
            ax.bar(x, vals, yerr=errs, width=0.7, capsize=2,
                   color=[POLICY_COLOR[p] for p in pols],
                   edgecolor="white", linewidth=2)
            ax.set_xticks(x, [LABEL[p] for p in pols], rotation=35,
                          ha="right")
            ax.set_title(title, color=TEXT, fontsize=9, loc="left")
            ax.grid(axis="x", visible=False)
        fig.suptitle(f"Stress test: {w}", x=0.01, ha="left", color=TEXT)
        save(fig, out, f"fig_stress_{w}")


def fig_preempt(agg, out):
    d = agg[agg.experiment == "preempt"]
    if d.empty:
        return
    workloads = sorted(set(d.workload))
    metrics = [("e2e_p99", "Latency P99 (s)"),
               ("ttft_p99", "TTFT P99 (s)"),
               ("recomputed_tokens", "Recomputed tokens"),
               ("preempt_forced", "Forced preemptions")]
    fig, axes = plt.subplots(len(workloads), len(metrics),
                             figsize=(3.3 * len(metrics),
                                      2.8 * len(workloads)), squeeze=False)
    victims = ["lifo", "largest_kv", "least_service"]
    for i, w in enumerate(workloads):
        for j, (m, title) in enumerate(metrics):
            ax = axes[i][j]
            groups = [(p, mode) for p in ("rr", "mlfq")
                      for mode in ("recompute", "retain")]
            for gi, (p, mode) in enumerate(groups):
                for vi, v in enumerate(victims):
                    s = d[(d.workload == w) & (d.policy == p) &
                          (d.preempt_mode == mode) & (d.victim == v)]
                    if s.empty:
                        continue
                    ax.bar(gi + (vi - 1) * 0.27, s[m].mean(), width=0.27,
                           color=VICTIM_COLOR[v], edgecolor="white",
                           linewidth=1.5, hatch="///" if mode == "retain"
                           else None,
                           label=v if (gi == 0 and i == 0 and j == 0) else
                           None)
            ax.set_xticks(range(len(groups)),
                          [f"{p.upper()}\n{mode}" for p, mode in groups])
            ax.grid(axis="x", visible=False)
            ax.set_title(f"{w}: {title}", color=TEXT, fontsize=9, loc="left")
    axes[0][0].legend(title="victim", fontsize=8)
    save(fig, out, "fig_preempt_victims")


def fig_quantum(agg, out):
    d = agg[agg.experiment == "quantum"]
    if d.empty:
        return
    metrics = [("e2e_mean", "Latency mean (s)"), ("ttft_p99", "TTFT P99 (s)"),
               ("recomputed_tokens", "Recomputed tokens"),
               ("preempt_voluntary", "Voluntary preemptions"),
               ("out_tok_per_s", "Output tokens/s")]
    for w in sorted(set(d.workload)):
        s0 = d[d.workload == w]
        fig, axes = plt.subplots(1, len(metrics), figsize=(15, 3.1))
        for ax, (m, title) in zip(axes, metrics):
            for p in ("rr", "mlfq"):
                for mode, ls in (("recompute", "-"), ("retain", "--")):
                    s = s0[(s0.policy == p) &
                           (s0.preempt_mode == mode)].sort_values("quantum")
                    if s.empty:
                        continue
                    ax.plot(s.quantum, s[m], ls, color=POLICY_COLOR[p],
                            marker=POLICY_MARK[p],
                            label=f"{p.upper()} {mode}")
            ax.set_xscale("log", base=2)
            ax.set_xlabel("quantum (decode tokens)")
            ax.set_title(title, color=TEXT, fontsize=9, loc="left")
        axes[0].legend(fontsize=8)
        fig.suptitle(f"Quantum sweep: {w}", x=0.01, ha="left", color=TEXT)
        save(fig, out, f"fig_quantum_{w}")


def fig_overhead(runs, out):
    d = runs[runs.experiment == "policies"]
    if d.empty or "schedule_ms_mean" not in d:
        return
    pols = policies_present(d)
    fig, ax = plt.subplots(figsize=(5, 3))
    x = np.arange(len(pols))
    ax.bar(x, [d[d.policy == p].schedule_ms_mean.mean() for p in pols],
           color=[POLICY_COLOR[p] for p in pols], width=0.7,
           edgecolor="white", linewidth=2, label="mean")
    ax.plot(x, [d[d.policy == p].schedule_ms_p99.mean() for p in pols],
            "_", color=TEXT, markersize=18, mew=2, label="P99")
    ax.set_xticks(x, [LABEL[p] for p in pols], rotation=35, ha="right")
    ax.set_ylabel("schedule() time (ms)")
    ax.grid(axis="x", visible=False)
    ax.legend()
    save(fig, out, "fig_schedule_overhead")


def fig_cdf(root, out, scale):
    fig, ax = plt.subplots(figsize=(5.5, 3.3))
    found = False
    for p in POLICY_ORDER:
        files = glob.glob(os.path.join(root, "policies", "mooncake*", p,
                                       f"s{scale:g}", "rep*", "client.jsonl"))
        vals = [r["ttft"] for f in files for r in map(json.loads, open(f))
                if r.get("ttft") is not None]
        if not vals:
            continue
        found = True
        v = np.sort(vals)
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=POLICY_COLOR[p],
                label=LABEL[p])
    if not found:
        plt.close(fig)
        return
    ax.set_xscale("log")
    ax.set_xlabel("TTFT (s)")
    ax.set_ylabel("fraction of requests")
    ax.legend(fontsize=8)
    ax.set_title(f"TTFT CDF, trace at {TRACE_RATE / scale:.2f} req/s",
                 color=TEXT,
                 fontsize=9, loc="left")
    save(fig, out, f"fig_ttft_cdf_s{scale:g}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="runs/results")
    ap.add_argument("--analysis", default="runs/analysis")
    ap.add_argument("--cdf-scales", nargs="+", type=float,
                    default=[2.22, 1.47, 1.10])
    a = ap.parse_args()
    out = os.path.join(a.analysis, "figures")
    os.makedirs(out, exist_ok=True)
    agg = pd.read_csv(os.path.join(a.analysis, "agg.csv"))
    runs = pd.read_csv(os.path.join(a.analysis, "runs.csv"))
    fig_trace(agg, out)
    fig_stress(agg, out)
    fig_preempt(agg, out)
    fig_quantum(agg, out)
    fig_overhead(runs, out)
    for s in a.cdf_scales:
        fig_cdf(a.root, out, s)


if __name__ == "__main__":
    main()
