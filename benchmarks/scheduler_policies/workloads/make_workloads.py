#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build scheduling-policy workload files (JSONL, one request per line).

Each line: {"id", "t" (send time, s), "blocks" (list of 16-token block ids
for the prompt), "prompt_len", "output_len", "cls"}.
Prompts are made from block ids so requests that share a block id share a
prefix (Qwen traces keep their real prefix sharing; synthetic workloads use
unique blocks).

  trace     slice of a Qwen Bailian trace (default traceA), rescaled to a rate
  mooncake  slice of the Mooncake FAST'25 trace; prompt lengths are scaled by
            --in-scale (default 1/4, Mooncake prompts are 6k+ tokens and the
            server's max-model-len is 4096) and then clipped; each 512-token
            hash block becomes 512*in_scale/16 sub-blocks so prefix sharing
            is kept
  convoy  a few very long jobs, then a burst of short ones
  thrash  many concurrent long decodes that outgrow the KV cache
  starve  steady stream of short jobs alongside long jobs under small KV
"""

from __future__ import annotations

import argparse
import itertools
import json
import random

BLOCK = 16
_uid = itertools.count(10_000_000)


def unique_blocks(n_tokens: int) -> list[int]:
    return [next(_uid) for _ in range((n_tokens + BLOCK - 1) // BLOCK)]


def req(i, t, prompt_len, output_len, cls, blocks=None):
    return {
        "id": f"{cls}-{i}",
        "t": round(t, 4),
        "blocks": blocks if blocks is not None else unique_blocks(prompt_len),
        "prompt_len": prompt_len,
        "output_len": output_len,
        "cls": cls,
    }


def poisson_times(rng, n, rate, start=0.0):
    t = start
    for _ in range(n):
        t += rng.expovariate(rate)
        yield t


def make_trace(a):
    rows = []
    with open(a.trace) as f:
        for line in f:
            r = json.loads(line)
            if r.get("type", "text") != "text" and not a.all_types:
                continue
            rows.append(r)
            if len(rows) >= a.skip + a.n:
                break
    rows = rows[a.skip:a.skip + a.n]
    t0 = rows[0]["timestamp"]
    span = max(rows[-1]["timestamp"] - t0, 1e-6)
    scale = (len(rows) / a.rate) / span if a.rate else 1.0
    out = []
    for i, r in enumerate(rows):
        p = min(r["input_length"], a.max_prompt)
        o = max(1, min(r["output_length"], a.max_output))
        blocks = r["hash_ids"][:(p + BLOCK - 1) // BLOCK]
        out.append(req(i, (r["timestamp"] - t0) * scale, p, o, "trace",
                       blocks))
    return out


def make_mooncake(a):
    rows = []
    with open(a.mooncake) as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= a.skip + a.n:
                break
    rows = rows[a.skip:a.skip + a.n]
    t0 = rows[0]["timestamp"] / 1000.0
    span = max(rows[-1]["timestamp"] / 1000.0 - t0, 1e-6)
    scale = (len(rows) / a.rate) / span if a.rate else 1.0
    sub = max(int(512 * a.in_scale) // BLOCK, 1)
    out = []
    for i, r in enumerate(rows):
        p = max(BLOCK, min(int(r["input_length"] * a.in_scale), a.max_prompt))
        o = max(1, min(r["output_length"], a.max_output))
        blocks = [h * 64 + k for h in r["hash_ids"] for k in range(sub)]
        blocks = blocks[:(p + BLOCK - 1) // BLOCK]
        out.append(req(i, (r["timestamp"] / 1000.0 - t0) * scale, p, o,
                       "trace", blocks))
    return out


def make_convoy(a, rng):
    out = [req(i, 0.05 * i, a.long_prompt, a.long_output, "long")
           for i in range(a.n_long)]
    t_burst = a.burst_at
    for i in range(a.n_short):
        out.append(req(i, t_burst + rng.uniform(0, a.burst_len), a.short_prompt,
                       a.short_output, "short"))
    return out


def make_thrash(a, rng):
    return [req(i, rng.uniform(0, a.burst_len), a.thrash_prompt,
                a.thrash_output, "thrash") for i in range(a.n_thrash)]


def make_starve(a, rng):
    out = [req(i, 0.5 * i, a.long_prompt, a.long_output, "long")
           for i in range(a.n_long)]
    for i, t in enumerate(poisson_times(rng, a.n_short, a.short_rate)):
        out.append(req(i, t, a.short_prompt, a.short_output, "short"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("kind", choices=["trace", "mooncake", "convoy", "thrash",
                                     "starve"])
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    # trace
    ap.add_argument("--trace", default="Dependencies/traces/qwen/"
                    "qwen_traceA_blksz_16.jsonl")
    ap.add_argument("--mooncake", default="Dependencies/traces/mooncake/"
                    "mooncake_trace.jsonl")
    ap.add_argument("--in-scale", type=float, default=0.25)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--rate", type=float, default=0.0,
                    help="target mean req/s (0 = original timing)")
    ap.add_argument("--all-types", action="store_true",
                    help="keep image/file requests too (text only default)")
    ap.add_argument("--max-prompt", type=int, default=3000)
    ap.add_argument("--max-output", type=int, default=1000)
    # stress
    ap.add_argument("--n-long", type=int, default=4)
    ap.add_argument("--long-prompt", type=int, default=2500)
    ap.add_argument("--long-output", type=int, default=1000)
    ap.add_argument("--n-short", type=int, default=64)
    ap.add_argument("--short-prompt", type=int, default=64)
    ap.add_argument("--short-output", type=int, default=16)
    ap.add_argument("--short-rate", type=float, default=4.0)
    ap.add_argument("--burst-at", type=float, default=1.0)
    ap.add_argument("--burst-len", type=float, default=2.0)
    ap.add_argument("--n-thrash", type=int, default=48)
    ap.add_argument("--thrash-prompt", type=int, default=256)
    ap.add_argument("--thrash-output", type=int, default=1500)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = {"trace": lambda: make_trace(a),
            "mooncake": lambda: make_mooncake(a),
            "convoy": lambda: make_convoy(a, rng),
            "thrash": lambda: make_thrash(a, rng),
            "starve": lambda: make_starve(a, rng)}[a.kind]()
    rows.sort(key=lambda r: r["t"])
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tot_in = sum(r["prompt_len"] for r in rows)
    tot_out = sum(r["output_len"] for r in rows)
    print(f"{a.out}: {len(rows)} requests over {rows[-1]['t']:.1f}s, "
          f"{tot_in} prompt + {tot_out} output tokens")


if __name__ == "__main__":
    main()
