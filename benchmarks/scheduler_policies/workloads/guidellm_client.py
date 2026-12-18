#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run a workload with GuideLLM (trace replay) and convert its report.

The workload JSONL is turned into GuideLLM's minimal trace format
(timestamp, input_length, output_length) and replayed with
``--profile kind=replay,schedule_turn=timestamp``; GuideLLM builds
synthetic prompts of the right token length and sets max_tokens +
ignore_eos. The JSON report is then converted to the same
client.jsonl / client_summary.json format replay.py writes, so the
analysis scripts treat both clients the same.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay import stats  # noqa: E402

GUIDELLM = os.environ.get("SCHED_GUIDELLM",
                          "Dependencies/bench-venv/bin/guidellm")
TOKENIZER = os.environ.get("SCHED_TOKENIZER", "Dependencies/models/Qwen3-1.7B")


def to_trace(workload: str, path: str) -> list[dict]:
    rows = [json.loads(line) for line in open(workload) if line.strip()]
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps({"timestamp": r["t"],
                                "input_length": r["prompt_len"],
                                "output_length": r["output_len"]}) + "\n")
    return rows


def convert(report: str, rows: list[dict], out_prefix: str) -> dict:
    d = json.load(open(report))
    bench = d["benchmarks"][0]
    reqs = bench["requests"]
    cls_of = {(r["prompt_len"], r["output_len"]): r["cls"] for r in rows}
    out_len_cls = {r["output_len"]: r["cls"] for r in rows}
    t0 = bench["scheduler_metrics"]["request_start_time"]
    recs = []
    for q in reqs["successful"]:
        ttft = (q.get("time_to_first_token_ms") or 0) / 1e3
        n_out = q.get("output_tokens") or 0
        e2e = q["request_latency"]
        recs.append({
            "id": q["request_id"],
            "cls": cls_of.get((q.get("prompt_tokens"), n_out),
                              out_len_cls.get(n_out, "trace")),
            "prompt_len": q.get("prompt_tokens"), "output_len": n_out,
            "send_t": q["request_start_time"] - t0, "ttft": ttft,
            "e2e": e2e,
            "itl_mean": (q.get("inter_token_latency_ms") or 0) / 1e3,
            "tpot": ((e2e - ttft) / (n_out - 1)) if n_out > 1 else None,
            "completion_tokens": n_out, "itl": []})
    n_err = len(reqs.get("errored") or []) + len(reqs.get("incomplete") or [])
    sm = bench["scheduler_metrics"]
    dur = sm["request_end_time"] - sm["request_start_time"]
    with open(out_prefix + ".jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    summary = {"client": "guidellm", "n": len(recs) + n_err, "n_ok": len(recs),
               "n_err": n_err, "duration_s": dur,
               "req_per_s": len(recs) / dur if dur else None,
               "out_tok_per_s": sum(r["completion_tokens"]
                                    for r in recs) / dur if dur else None,
               "short_mismatch": sum(1 for r in recs
                                     if (r["prompt_len"], r["output_len"])
                                     not in cls_of)}
    for key in ("ttft", "tpot", "itl_mean", "e2e"):
        summary[key] = stats([r.get(key) for r in recs])
    summary["itl_all"] = summary["itl_mean"]
    summary["by_class"] = {
        c: {k: stats([r.get(k) for r in recs if r["cls"] == c])
            for k in ("ttft", "tpot", "e2e")}
        for c in sorted({r["cls"] for r in recs})}
    with open(out_prefix + "_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workload")
    ap.add_argument("-o", "--out", required=True, help="output prefix")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen3-1.7B")
    ap.add_argument("--time-scale", type=float, default=1.0)
    a, _ = ap.parse_known_args()
    trace = a.out + "_trace.jsonl"
    report = a.out + "_guidellm.json"
    rows = to_trace(a.workload, trace)
    data = json.dumps({"kind": "trace_synthetic",
                       "source": {"kind": "json_file", "path": trace}})
    cmd = [GUIDELLM, "run", "--disable-console-interactive",
           "--backend", f"kind=openai_http,target={a.url},model={a.model},"
           "request_format=/v1/completions",
           "--profile", f"kind=replay,time_scale={a.time_scale},"
           "schedule_turn=timestamp",
           "--data", data,
           "--tokenizer", f"kind=hf_auto,model={TOKENIZER}",
           "--output", f"kind=json,path={report}"]
    with open(a.out + "_guidellm.log", "w") as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    if rc != 0:
        sys.exit(rc)
    s = convert(report, rows, a.out)
    print(f"guidellm: {s['n_ok']}/{s['n']} ok | TTFT mean "
          f"{s['ttft'].get('mean', 0):.3f} | E2E mean "
          f"{s['e2e'].get('mean', 0):.2f}")


if __name__ == "__main__":
    main()
