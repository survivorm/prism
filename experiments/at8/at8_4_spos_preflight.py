#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""AT8_4 S-pos префлайт (р1.5, ревью r3 B1): 64 форварда (ctrl + self(8)) на всех
32 доках FROZEN32 ДО полного перепуска. Отвечает на вопрос: проходит ли контроль
S-pos на CSPOS = [1, min(71, D-1)] (поддержка сигнала копии) при пре-рег порогах
k_neg >= 23/32 и mean <= -0.5 нат? Если нет — INCONCLUSIVE публикуется дёшево
(без 3.2 ч прогона).

Тот же инструмент, что AT8_4.py: fp32, sdpa, fla off, T_MAX=256, cut=T//2,
self(8) = ids[cut+1:cut+73]*2, пул FROZEN32 (первые 8 пинов домена с T>=192).
НЕ экспериментальный прогон: результат — артефакт-гейт, не вердикт AT8_4.
"""
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.modules["fla"] = None

MODEL = "/data/Qwen/Qwen3.5-0.8B"
T_MIN, T_MAX, N_PER_DOM, N_DOCS = 192, 256, 8, 32
DOMAIN_ORDER = ["wiki", "math", "code", "chat"]
PINS = {
    d: os.path.join(ROOT, "data", "calib_pins",
                    f"{d}___data_Qwen_Qwen3.5_0.8B__n12__min192__max512__plain.json")
    for d in DOMAIN_ORDER
}
POOL_FPS = {"wiki": "34e1b144", "math": "305336b9",
            "code": "a9a27312", "chat": "b5c57da7"}
SPOS_K, SPOS_CE = 23, 0.5   # TZ §6.1 — пороги без изменений (р1.5)
OUT = os.path.join(ROOT, "results", "AT8", "AT8_4_spos_preflight.json")
LOG = os.path.join(ROOT, "logs", "AT8", "AT8_4_spos_preflight.log")


def logline(msg):
    with open(LOG, "a") as fh:
        fh.write(msg + "\n")
    print(msg, flush=True)


def load_pool(tk):
    """Дословно AT8_4.load_pool (FROZEN32, r1.3 п.2)."""
    docs = []
    for d in DOMAIN_ORDER:
        pin = json.load(open(PINS[d]))
        if not pin["fp"].startswith(POOL_FPS[d]):
            raise SystemExit(f"pool: pin {d} fp {pin['fp']} != {POOL_FPS[d]} — стоп")
        chosen = []
        for pi, t in enumerate(pin["texts"]):
            ids = tk(t, max_length=T_MAX, truncation=True,
                     add_special_tokens=True)["input_ids"][:T_MAX]
            if len(ids) < T_MIN:
                continue
            if len(chosen) >= N_PER_DOM:
                continue
            T = len(ids)
            chosen.append(dict(name=f"{d}_{len(chosen)}", T=T,
                               cut=T // 2, D=T - T // 2 - 1, ids=ids))
        if len(chosen) != N_PER_DOM:
            raise SystemExit(f"pool: домен {d} — {len(chosen)} < {N_PER_DOM} — стоп")
        docs.extend(chosen)
    assert len(docs) == N_DOCS
    return docs


def main():
    t0 = time.time()
    logline(f"=== AT8_4 S-pos preflight r1.5 started {datetime.now(timezone.utc).isoformat()} "
            f"(64 фд, 32 доков, machine at8_4-r1.5) ===")
    torch.set_num_threads(6)
    tk = AutoTokenizer.from_pretrained(MODEL)
    m = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, attn_implementation="sdpa").eval()

    def ce(ids_):
        t = torch.tensor([ids_])
        with torch.no_grad():
            o = m(input_ids=t, use_cache=False)
        return F.cross_entropy(o.logits.float()[0, :-1], t[0, 1:],
                               reduction="none").numpy()

    per_doc, n_fwd = {}, 0
    for doc in load_pool(tk):
        ids = doc["ids"]
        T, cut, D = doc["T"], doc["cut"], doc["D"]
        blk = list(ids[cut + 1: cut + 1 + 72]) * 2
        seq = list(ids[:cut]) + blk + list(ids[cut:])
        ca, cb = ce(seq), ce(ids)
        n_fwd += 2
        ds_v4 = list(range(64, D))                    # V4 CE: d = 64..D-1
        ds_cs = list(range(1, min(72, D)))            # CSPOS: d = 1..71
        v4 = [ca[cut + 144 + d] - cb[cut + d] for d in ds_v4]
        cs = [ca[cut + 144 + d] - cb[cut + d] for d in ds_cs]
        per_doc[doc["name"]] = dict(
            T=T, D=D,
            v4_mean=float(np.mean(v4)), v4_k_neg=int(np.sum(np.array(v4) < 0)),
            csp_mean=float(np.mean(cs)), csp_k_neg=int(np.sum(np.array(cs) < 0)),
            csp_n=len(cs),
            tail_64_71=float(np.mean([ca[cut + 144 + d] - cb[cut + d]
                                      for d in range(64, 72)])))
        logline(f"{doc['name']}: V4 {np.mean(v4):+.3f} ({np.sum(np.array(v4) < 0)}/{len(v4)})"
                f" | CSPOS {np.mean(cs):+.3f} ({np.sum(np.array(cs) < 0)}/{len(cs)})"
                f" | EL={time.time() - t0:.0f}s")

    k_neg = sum(1 for r in per_doc.values() if r["csp_mean"] < 0)
    csp_mean_over_docs = float(np.mean([r["csp_mean"] for r in per_doc.values()]))
    v4_mean_over_docs = float(np.mean([r["v4_mean"] for r in per_doc.values()]))
    n_ge = sum(1 for r in per_doc.values() if abs(r["csp_mean"]) >= SPOS_CE)
    gate_pass = (k_neg >= SPOS_K) and (csp_mean_over_docs <= -SPOS_CE)
    art = dict(
        purpose="AT8_4 S-pos preflight (р1.5, ревью r3 B1): CSPOS=[1, min(71,D-1)] "
                "на всех 32 доках FROZEN32 ДО полного перепуска",
        not_an_experiment_run=True,
        script_sha256=None,  # заполняется при записи
        tz="docs/dynamic/TZ_AT8_4.md (р1.5: S-pos по CSPOS, пороги 23/32 и -0.5 без изм.)",
        model=MODEL, device="cpu", threads=6,
        n_fwd=n_fwd,
        gate=dict(k_neg_csp=k_neg, k_neg_required=SPOS_K,
                  csp_mean_over_docs=round(csp_mean_over_docs, 4),
                  csp_mean_required_le=-SPOS_CE,
                  docs_abs_ge_0p5=n_ge,
                  gate_pass=bool(gate_pass)),
        v4_descriptor=dict(mean_over_docs=round(v4_mean_over_docs, 4),
                           note="V4 — дескриптор (окно Q3/Q4), не контроль в р1.5"),
        per_doc=per_doc,
        started_at=datetime.fromtimestamp(t0, timezone.utc).isoformat(),
        finished_at=datetime.now(timezone.utc).isoformat(),
        wall_s=round(time.time() - t0, 1),
        conclusion=("CSPOS-гейт PASS — полный прогон r3 имеет смысл"
                    if gate_pass else
                    "CSPOS-гейт FAIL — публикуем INCONCLUSIVE дёшево, прогон не нужен"))
    with open(__file__, "rb") as f:
        art["script_sha256"] = hashlib.sha256(f.read()).hexdigest()
    art["finished_at"] = datetime.now(timezone.utc).isoformat()
    art["wall_s"] = round(time.time() - t0, 1)
    with open(OUT, "w") as f:
        json.dump(art, f, ensure_ascii=False, indent=1)
    logline(f"preflight: gate={'PASS' if gate_pass else 'FAIL'} "
            f"(k_neg={k_neg}/32, CSPOS mean={csp_mean_over_docs:+.3f}, "
            f"V4 mean={v4_mean_over_docs:+.3f})")
    logline("AT8_4_SPOS_PREFLIGHT_DONE")


if __name__ == "__main__":
    main()
