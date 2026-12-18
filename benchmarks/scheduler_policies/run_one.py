#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Start vLLM with one scheduling-policy configuration, replay one workload, stop vLLM.

Run from the project folder (~/Desktop/OS_Project), never from inside the
vLLM source tree. Results go to <out>/: server.log, sched/*.jsonl (scheduler
logs), client.jsonl + client_summary.json (replayer), run.json (exact
command, env, git commit).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))

SERVER_DEFAULTS = {
    "model": "Dependencies/models/Qwen3-1.7B",
    "max_model_len": 4096,
    "gpu_mem": 0.6,
    "max_num_seqs": 32,
    "max_batched": 512,
    "port": 8000,
}


def wait_ready(port: int, proc, timeout: float = 300) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health",
                                        timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2)
    raise TimeoutError("server did not become ready")


def stop(proc) -> None:
    if proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGINT)
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", HERE, "rev-parse", "--short", "HEAD"],
            text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def run(out: str, workload: str, env_over: dict[str, str], srv: dict,
        replay_args: list[str], python: str = sys.executable,
        client: str = "replay") -> dict:
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ)
    env.update(env_over)
    env["VLLM_SCHED_LOG_DIR"] = os.path.join(out, "sched")
    env.setdefault("VLLM_SCHED_RUN_TAG", "run")
    vllm_bin = os.path.join(os.path.dirname(python), "vllm")
    cmd = [vllm_bin, "serve", srv["model"], "--served-model-name",
           "Qwen3-1.7B", "--max-model-len", str(srv["max_model_len"]),
           "--gpu-memory-utilization", str(srv["gpu_mem"]),
           "--max-num-seqs", str(srv["max_num_seqs"]),
           "--max-num-batched-tokens", str(srv["max_batched"]),
           "--port", str(srv["port"]), "--disable-log-requests"]
    meta = {"cmd": cmd, "policy_env": {k: v for k, v in env.items()
                                   if k.startswith("VLLM_SCHED_")},
            "workload": workload, "replay_args": replay_args,
            "client": client,
            "commit": git_commit(), "start": time.time()}
    log = open(os.path.join(out, "server.log"), "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    try:
        wait_ready(srv["port"], proc)
        script = "guidellm_client.py" if client == "guidellm" else \
            "replay.py"
        rc = subprocess.call([python, os.path.join(HERE, "workloads",
                                                   script), workload,
                              "-o", os.path.join(out, "client"), "--url",
                              f"http://127.0.0.1:{srv['port']}"] +
                             replay_args)
        meta["replay_rc"] = rc
    finally:
        stop(proc)
        log.close()
    meta["end"] = time.time()
    with open(os.path.join(out, "run.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workload")
    ap.add_argument("out")
    ap.add_argument("--env", action="append", default=[],
                    help="VLLM_SCHED_X=value (repeatable)")
    for k, v in SERVER_DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--client", choices=["replay", "guidellm"],
                    default="replay")
    ap.add_argument("--replay-arg", action="append", default=[],
                    help="extra replay.py argument (repeatable)")
    a = ap.parse_args()
    env = dict(e.split("=", 1) for e in a.env)
    srv = {k: getattr(a, k) for k in SERVER_DEFAULTS}
    run(a.out, a.workload, env, srv,
        ["--time-scale", str(a.time_scale)] + a.replay_arg,
        client=a.client)


if __name__ == "__main__":
    main()
