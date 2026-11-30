"""S11 v2 — зонд предпосылки №2: нуль ВНУТРИ модели (равные веса внимания при той же маске).

Зачем: дизайн v2 §4 (docs/dynamic/S11_INSTRUMENT_V2_DESIGN.md) заменил bag-нуль на детерминированный
нуль «равные веса»: тот же форвард, но на целевом слое логиты внимания обнулены => p = 1/|visible|
по тому же носителю. Этот скрипт проверяет ПРЕДПОСЫЛКУ: есть ли вообще измеримый Δφ между фактом
и равными весами, какого он размера и знака, и монотонен ли он по доле выравнивания (гейт G8).

Геометрия — как в r2c/pilot: носитель perm_w4 = {i-1, i-2, i-3, i-4}, ROWMIN=4, mid-слой, φ по
строкам от ROWMIN. Модель одна (gpt2), CPU/fp32, только форварды.

Плечи:
  fact      — штатный softmax по разрешённым ключам носителя;
  uniform   — p = 1/|visible| по тому же носителю (логиты обнулены) — ЭТО НУЛЬ v2;

СОГЛАШЕНИЕ О СЛОЕ (найдено на этом же зонде, 30.11): `hidden_ctl` возвращает стек, где индекс i
= ВХОД блока i (выход блока i-1): при обнулении логитов блока `mid` max|ΔH[mid]| = 0.000e+00
(записано в артефакт как контроль). Поэтому φ меряется на `mid+1` — первом затронутом слое;
φ на `mid` публикуется как приборный нуль «слой до вмешательства» (обязан быть ровно 0).
В пилоте r2c маска и перестановка применялись на ВСЕХ слоях, поэтому там H[mid] менялся.
  dose(t)   — p(t) = (1-t)·p_fact + t·p_uniform, t ∈ {0,.25,.5,.75,1} (проверка G8: монотонность).

Запуск: PRISM_KAGGLE_ROOT=/tmp/s11aud PRISM_DEV=cpu python experiments/_audit_checks/s11_v2_uniform_null_probe.py
Стоимость: ~20 форвардов gpt2 (≈3 мин CPU). Артефакт: /tmp/s11_v2_uniform_null.json.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath("."))
os.environ.setdefault("PRISM_KAGGLE_ROOT", "/tmp/s11aud")

from phi_lib import TEXTS, tokens_of, load_model, hidden_ctl, phi_of_hidden, model_dtype  # noqa: E402
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: E402

DEV = os.environ.get("PRISM_DEV", "cpu")
MAXLEN = 320
KMAX = 10
ROWMIN = 4
OFFSETS = (1, 2, 3, 4)
N_DOCS = int(os.environ.get("S11_PROBE_DOCS", "8"))
DOSES = (0.0, 0.25, 0.5, 0.75, 1.0)

STATE = {"t": 0.0, "target": None, "mode": "fact", "delta_weights": 0.0}


def _uniform_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
    """На целевом слое: p = (1-t)·softmax + t·uniform(по разрешённым). Остальные слои — штатно."""
    scores = torch.matmul(query, key.transpose(2, 3))
    if scaling is not None:
        scores = scores * scaling
    mask = attention_mask
    if mask is not None:
        m = mask
        if m.dim() == 2:
            m = m[:, None, None, :]
        scores = scores + m.to(scores.dtype)
    p = torch.softmax(scores.float(), dim=-1).to(query.dtype)
    if module is STATE["target"] and STATE["mode"] != "fact":
        allowed = (scores > -1e30).to(p.dtype)              # [B,H,T,T] 1 на разрешённых
        cnt = allowed.sum(-1, keepdim=True).clamp_min(1.0)
        pu = allowed / cnt
        t = STATE["t"]
        p_new = (1.0 - t) * p + t * pu
        STATE["delta_weights"] = float((p_new - p).abs().max().item()) if t > 0 else 0.0
        p = p_new
    out = torch.matmul(p, value)
    return out.transpose(1, 2).contiguous(), None


ALL_ATTENTION_FUNCTIONS.register("prism_uniform", _uniform_attention)


def carrier_allow(T, offsets=OFFSETS):
    allow = np.zeros((T, T), bool)
    for i in range(T):
        for d in offsets:
            j = i - d
            if 0 <= j <= i:
                allow[i, j] = True
        if not allow[i].any():
            allow[i, i] = True
    return allow


def mask_from_allow(allow, dtype):
    T = allow.shape[0]
    m = torch.zeros(1, 1, T, T, dtype=dtype)
    m.masked_fill_(~torch.from_numpy(allow), torch.finfo(dtype).min)
    return m


def mid_module(model, mid):
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h[mid].attn
    return model.model.layers[mid].self_attn


def run_stack(model, ids, allow, mode, t):
    """Все слои: индекс стека i = вход блока i (выход блока i-1), см. шапку."""
    model.config._attn_implementation = "prism_uniform"
    mask = mask_from_allow(allow, model_dtype(model))
    STATE["mode"] = mode
    STATE["t"] = t
    return hidden_ctl(model, ids, None, mask, DEV)[0]


def run_arm(model, ids, allow, mid, mode, t):
    return run_stack(model, ids, allow, mode, t)[mid]


def main():
    model, tok = load_model("gpt2", dtype="float32", dev=DEV)
    n_layers = len(model.transformer.h)
    mid = max(1, min(n_layers - 1, round(0.5 * n_layers)))
    STATE["target"] = mid_module(model, mid)
    names = list(TEXTS)[:N_DOCS]
    dtype = model_dtype(model)

    # приборный контроль: два прогона одного плеча => битово 0
    ids0 = tokens_of(tok, TEXTS[names[0]], MAXLEN)
    a0 = run_arm(model, ids0, carrier_allow(len(ids0)), mid, "fact", 0.0)
    a1 = run_arm(model, ids0, carrier_allow(len(ids0)), mid, "fact", 0.0)
    identity_zero = float(np.abs(np.asarray(a0) - np.asarray(a1)).max())

    rows = []
    for nm in names:
        ids = tokens_of(tok, TEXTS[nm], MAXLEN)
        T = len(ids)
        allow = carrier_allow(T)
        Hf = run_stack(model, ids, allow, "fact", 0.0)
        Hu = run_stack(model, ids, allow, "uniform", 1.0)
        dl = float(np.abs(np.asarray(Hf) - np.asarray(Hu)).max())
        dl_mid = float(np.abs(np.asarray(Hf[mid]) - np.asarray(Hu[mid])).max())
        dl_mid1 = float(np.abs(np.asarray(Hf[mid + 1]) - np.asarray(Hu[mid + 1])).max()) if mid + 1 < len(Hf) else None
        out_layer = {}
        for tag, idx in (("mid", mid), ("mid1", mid + 1), ("last", len(Hf) - 1)):
            if idx >= len(Hf):
                continue
            out_layer[tag] = {
                "phi_fact": phi_of_hidden(Hf[idx][ROWMIN:], kmax=KMAX)["phi"],
                "phi_uniform": phi_of_hidden(Hu[idx][ROWMIN:], kmax=KMAX)["phi"],
            }
        MEAS = os.environ.get("S11_MEAS_LAYER", "mid1")
        pf = out_layer[MEAS]["phi_fact"]; pu = out_layer[MEAS]["phi_uniform"]
        rows.append({"doc": nm, "T": int(T), "phi_fact": pf, "phi_uniform": pu,
                     "d": None if (pf is None or pu is None) else pu - pf,
                     "max_dp": STATE["delta_weights"],
                     "maxdH_all": dl, "maxdH_mid": dl_mid, "maxdH_mid1": dl_mid1,
                     "per_layer": out_layer})

    # доза-лестница на первом доке (G8: монотонность по t)
    ids = tokens_of(tok, TEXTS[names[0]], MAXLEN)
    allow = carrier_allow(len(ids))
    ladder = []
    meas_idx = mid + 1 if os.environ.get("S11_MEAS_LAYER", "mid1") == "mid1" else mid
    for t in DOSES:
        Ht = run_stack(model, ids, allow, "dose", t)
        ladder.append({"t": t, "phi": phi_of_hidden(Ht[meas_idx][ROWMIN:], kmax=KMAX)["phi"],
                       "max_dp": STATE["delta_weights"],
                       "maxdH_meas": float(np.abs(np.asarray(Ht[meas_idx]) - np.asarray(run_stack(model, ids, allow, "fact", 0.0)[meas_idx])).max())})

    d = np.array([r["d"] for r in rows if r["d"] is not None], dtype=float)
    n = int(d.size)
    med = float(np.median(d)) if n else None
    sd = float(d.std(ddof=1)) if n > 1 else None
    tstat = float(med / (sd / np.sqrt(n))) if (n > 1 and sd and sd > 0) else None
    # mde (парная t, 80% мощность, alpha .05 двусторонний) — грубая tf-аппроксимация
    mde = float((2.8 + 1.96) * sd / np.sqrt(n)) if (n > 1 and sd) else None

    out = {"probe": "s11_v2_uniform_null", "date": "2026-11-30", "model": "gpt2",
           "meas_layer": os.environ.get("S11_MEAS_LAYER", "mid1"),
           "device": DEV, "dtype": str(dtype), "mid": int(mid), "n_layers": int(n_layers),
           "rowmin": ROWMIN, "offsets": list(OFFSETS), "n_docs": N_DOCS,
           "identity_zero": identity_zero,
           "summary": {"n": n, "median_d": med, "sd": sd, "t_stat": tstat,
                       "n_pos": int((d > 0).sum()), "mde_80": mde,
                       "phi_fact_median": float(np.median([r["phi_fact"] for r in rows if r["phi_fact"] is not None])) if n else None,
                       "phi_uniform_median": float(np.median([r["phi_uniform"] for r in rows if r["phi_uniform"] is not None])) if n else None},
           "per_doc": rows, "dose_ladder": ladder,
           "note": ("Нуль v2 — равные веса по тому же носителю (детерминированный, без перестановок). "
                    "d = phi_uniform - phi_fact. G8 проверяется по dose_ladder: phi монотонен по t.")}
    print(json.dumps(out["summary"], ensure_ascii=False, indent=1))
    print("dose:", [(r["t"], r["phi"]) for r in ladder])
    print("per_doc d:", [None if r["d"] is None else round(r["d"], 4) for r in rows])
    with open(os.environ.get("S11_V2_UNIFORM_OUT", "/tmp/s11_v2_uniform_null.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("S11_V2_UNIFORM_NULL_PROBE_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
