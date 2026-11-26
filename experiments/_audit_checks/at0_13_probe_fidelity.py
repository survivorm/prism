#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""AT0_13 probe: как долго greedy-путь совпадает с человеческим текстом по доменам.

Это ФИЗИБИЛИТИ-замер (мотивация AT0_13), не эксперимент с вердиктами: 6 доков
(wiki/chat/code × 2 первых), 48 greedy-шагов после 128-токенного префикса, считается
fidelity = число совпавших подряд токенов и d_first.

Маркер: AT0_13_PROBE_DONE. Артефакт: results/_audit_checks/at0_13_probe_fidelity.json.
"""
import datetime
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from artifact_io import dump_json_atomic  # noqa: E402

MODEL_DIR = "/data/Qwen/Qwen3.5-0.8B"
POOL = "data/pool_exp27b_20261006.json"
OUT = "results/_audit_checks/at0_13_probe_fidelity.json"
P = 128
STEPS = 48
DOMAINS = ("wiki", "chat", "code")
DOCS_PER = 2


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    t0 = time.time()
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32,
                                             attn_implementation="eager")
    m.eval()
    pool = json.load(open(POOL, encoding="utf-8"))
    rows = []
    for dom in DOMAINS:
        for di in range(DOCS_PER):
            ids = [int(x) for x in pool["input_ids"][dom][di]]
            with torch.no_grad():
                out = m(torch.tensor([ids[:P]]), use_cache=True)
                past = out.past_key_values
                nxt = int(out.logits[0, -1].argmax())
                gen = [nxt]
                for _ in range(STEPS - 1):
                    out = m(torch.tensor([[nxt]]), past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    nxt = int(out.logits[0, -1].argmax())
                    gen.append(nxt)
            fid = 0
            for i, g in enumerate(gen):
                if g != ids[P + i]:
                    break
                fid += 1
            rows.append({"doc": f"{dom}:{di}", "fidelity": fid, "steps": STEPS,
                         "d_first": fid, "gen_head": tok_head(gen)})
            print(f"{dom}:{di} fidelity={fid}/{STEPS}", flush=True)
    payload = {
        "experiment": "at0_13_probe_fidelity", "marker": "AT0_13_PROBE_DONE",
        "purpose": ("физибилити/мотивация AT0_13: сравнение greedy-пути с человеческим "
                    "продолжением на уровне токенов по доменам"),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "sources": {"pool": POOL, "pool_sha256": sha256_file(POOL), "model": MODEL_DIR},
        "constants": {"P": P, "STEPS": STEPS, "domains": list(DOMAINS), "docs_per": DOCS_PER},
        "rows": rows,
        "summary": {"n_rows": len(rows),
                    "max_fidelity": max(r["fidelity"] for r in rows),
                    "median_fidelity": float(np.median([r["fidelity"] for r in rows])),
                    "n_zero_fidelity": sum(1 for r in rows if r["fidelity"] == 0)},
        "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "duration_s": round(time.time() - t0, 1),
    }
    dump_json_atomic(payload, OUT, indent=1)
    print(f"ARTEFAKT: {os.path.abspath(OUT)} ({os.path.getsize(OUT)} B)")
    print("AT0_13_PROBE_DONE")
    return 0


def tok_head(gen):
    return gen[:8]


if __name__ == "__main__":
    rc = main()
    print(f"RUN_RC={rc}", flush=True)
    raise SystemExit(rc)
