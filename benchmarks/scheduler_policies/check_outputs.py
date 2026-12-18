#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare generated text of two replay runs (greedy => should match)."""
import json
import sys


def load(path):
    return {r["id"]: r.get("text") for r in map(json.loads, open(path))}


a, b = load(sys.argv[1]), load(sys.argv[2])
same = sum(1 for k in a if a[k] is not None and a[k] == b.get(k))
diff = [k for k in a if a[k] != b.get(k)]
print(f"{same}/{len(a)} identical; differing: {diff[:10]}")
for k in diff[:2]:
    x, y = a[k] or "", b.get(k) or ""
    i = next((i for i in range(min(len(x), len(y))) if x[i] != y[i]),
             min(len(x), len(y)))
    print(f"  {k}: first difference at char {i}: {x[i:i+40]!r} vs {y[i:i+40]!r}")
