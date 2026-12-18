#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay a workload file against a vLLM OpenAI server.

Sends each request at its time ``t`` to /v1/completions with streaming,
prompt given as token ids, ``max_tokens = min_tokens = output_len`` and
``ignore_eos`` so the output length is exact, and
``vllm_xargs = {"oracle_output_len": output_len}`` for the oracle policies.
Records client-side TTFT, inter-token latencies, TPOT and E2E per request.

Output: <out>.jsonl (per request) and <out>_summary.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time

import aiohttp

BLOCK = 16
VOCAB_LO, VOCAB_HI = 1000, 150000


def block_tokens(block_id: int) -> list[int]:
    # Deterministic pseudo-random tokens per block (LCG), so equal block ids
    # give equal prefixes.
    x = (block_id * 2654435761 + 12345) & 0xFFFFFFFF
    out = []
    for _ in range(BLOCK):
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        out.append(VOCAB_LO + x % (VOCAB_HI - VOCAB_LO))
    return out


def prompt_ids(row) -> list[int]:
    ids: list[int] = []
    for b in row["blocks"]:
        ids.extend(block_tokens(b))
    ids = ids[:row["prompt_len"]]
    while len(ids) < row["prompt_len"]:  # trace rows with few hash ids
        ids.extend(block_tokens(hash((row["id"], len(ids))) & 0xFFFFFF))
        ids = ids[:row["prompt_len"]]
    return ids


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return {}
    return {"mean": statistics.fmean(xs), "p50": pct(xs, .5),
            "p90": pct(xs, .9), "p95": pct(xs, .95), "p99": pct(xs, .99),
            "max": max(xs), "n": len(xs)}


async def one(session, url, model, row, t0, oracle, timeout, save_text):
    delay = t0 + row["t"] - time.perf_counter()
    if delay > 0:
        await asyncio.sleep(delay)
    body = {"model": model, "prompt": prompt_ids(row),
            "max_tokens": row["output_len"],
            "min_tokens": row["output_len"], "ignore_eos": True,
            "temperature": 0.0, "stream": True,
            "stream_options": {"include_usage": True}}
    if oracle:
        body["vllm_xargs"] = {"oracle_output_len": row["output_len"]}
    rec = {"id": row["id"], "cls": row["cls"], "prompt_len": row["prompt_len"],
           "output_len": row["output_len"], "sched_t": row["t"]}
    start = time.perf_counter()
    rec["send_t"] = start - t0
    times = []
    texts = []
    usage = None
    try:
        async with session.post(url, json=body,
                                timeout=aiohttp.ClientTimeout(
                                    total=timeout)) as resp:
            if resp.status != 200:
                rec["error"] = f"HTTP {resp.status}: {await resp.text()}"
                return rec
            buf = b""
            async for chunk in resp.content.iter_any():
                now = time.perf_counter()
                buf += chunk
                while b"\n\n" in buf:
                    event, buf = buf.split(b"\n\n", 1)
                    for line in event.split(b"\n"):
                        if not line.startswith(b"data:"):
                            continue
                        data = line[5:].strip()
                        if data == b"[DONE]":
                            continue
                        msg = json.loads(data)
                        if msg.get("usage"):
                            usage = msg["usage"]
                        if msg.get("choices"):
                            texts.append(msg["choices"][0].get("text") or "")
                        if msg.get("choices") and msg["choices"][0].get(
                                "text") is not None and (
                                    msg["choices"][0]["text"] or
                                    msg["choices"][0].get("finish_reason")
                                    is None):
                            times.append(now)
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)
        return rec
    end = time.perf_counter()
    rec["e2e"] = end - start
    rec["ttft"] = times[0] - start if times else None
    itl = [b - a for a, b in zip(times, times[1:])]
    rec["itl_mean"] = statistics.fmean(itl) if itl else None
    rec["itl_max"] = max(itl) if itl else None
    rec["itl"] = [round(x, 5) for x in itl]
    n_out = usage["completion_tokens"] if usage else len(times)
    rec["completion_tokens"] = n_out
    if save_text:
        rec["text"] = "".join(texts)
    rec["tpot"] = ((rec["e2e"] - rec["ttft"]) / (n_out - 1)
                   if rec["ttft"] is not None and n_out > 1 else None)
    return rec


async def main_async(a):
    rows = [json.loads(line) for line in open(a.workload) if line.strip()]
    if a.limit:
        rows = rows[:a.limit]
    for r in rows:
        r["t"] = r["t"] * a.time_scale
    url = a.url.rstrip("/") + "/v1/completions"
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn) as session:
        t0 = time.perf_counter()
        wall0 = time.time()
        recs = await asyncio.gather(*[
            one(session, url, a.model, r, t0, not a.no_oracle, a.timeout,
                a.save_text)
            for r in rows
        ])
        dur = time.perf_counter() - t0
    with open(a.out + ".jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    ok = [r for r in recs if "error" not in r]
    summary = {"workload": a.workload, "n": len(recs), "n_ok": len(ok),
               "n_err": len(recs) - len(ok), "wall_start": wall0,
               "duration_s": dur,
               "req_per_s": len(ok) / dur,
               "out_tok_per_s": sum(r["completion_tokens"] for r in ok) / dur,
               "short_mismatch": sum(1 for r in ok
                                     if r["completion_tokens"] !=
                                     r["output_len"])}
    for key in ("ttft", "tpot", "itl_mean", "e2e"):
        summary[key] = stats([r.get(key) for r in ok])
    summary["itl_all"] = stats([x for r in ok for x in r["itl"]])
    by_cls = {}
    for cls in sorted({r["cls"] for r in ok}):
        sub = [r for r in ok if r["cls"] == cls]
        by_cls[cls] = {k: stats([r.get(k) for r in sub])
                       for k in ("ttft", "tpot", "e2e")}
    summary["by_class"] = by_cls
    with open(a.out + "_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    t = summary["ttft"]
    e = summary["e2e"]
    print(f"{len(ok)}/{len(recs)} ok in {dur:.1f}s | "
          f"TTFT mean {t.get('mean', 0):.3f} p99 {t.get('p99', 0):.3f} | "
          f"E2E mean {e.get('mean', 0):.2f} p99 {e.get('p99', 0):.2f}")
    if summary["n_err"]:
        print("first error:", next(r["error"] for r in recs if "error" in r))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workload")
    ap.add_argument("-o", "--out", required=True, help="output prefix")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen3-1.7B")
    ap.add_argument("--time-scale", type=float, default=1.0,
                    help="multiply send times (0.5 = twice the rate)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--no-oracle", action="store_true")
    ap.add_argument("--save-text", action="store_true",
                    help="store generated text (for correctness checks)")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
