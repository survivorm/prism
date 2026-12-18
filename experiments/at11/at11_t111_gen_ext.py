#!/usr/bin/env python
"""AT11 / T11.1 data-презумпция: расширенный npz для 16 math-доков.

Причина: T11.1-колонка A-F = cos(ΔF_l, ΔF_{l'}), ΔF_l = Δh_l − Δh_{l−1} (канон §3.3,
«послойное приращение без вложенности») — нужны соседние слои 4/10/16/22, которых нет в
gen_layers_qwen.npz (только {1,5,11,17,23}).

Дословная логика exp62_gen.py (тот же пул-пин, seed 47, eager fp32, greedy) +
(а) сохранение {nm}_prompt_last (последний id промпта — для EΔx_t = E[x_{t+1}] − E[x_t]);
(б) ВЕРИФИКАЦИЯ-ГЕЙТ против оригинала gen_layers_qwen.npz ДО объявления готовности:
    (1) sha(токены) == sha(orig tok) — байт-в-байт та же траектория;
    (2) median_t cos(u_ext, u_orig) > 0.999 для каждого L ∈ {1,5,11,17,23}.
Оригинальный npz не трогается. Маркер: AT11_T111_NPZ_EXT_DONE / AT11_T111_NPZ_EXT_STOP.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(_HERE, "..", ".."))  # = repo/
# calibration.py — leaf-модуль (stdlib/torch/datasets); грузим напрямую, минуя
# prism/__init__ (он тянет prism.diagnostics → matplotlib, нет в системном python3).
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location(
    "prism_calibration", os.path.join(_HERE, "..", "..", "prism", "model", "calibration.py"))
_cal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cal)
load_calibration_data = _cal.load_calibration_data  # noqa: E402

MODEL = "/data/Qwen/Qwen3.5-0.8B"
ORIG_NPZ = "/data/prism_kernels/exp62/gen_layers_qwen.npz"
REF_JSON = "results/exp47b_gen_kinematics.json"
OUT_NPZ = "/data/prism_kernels/exp62/gen_layers_qwen_ext.npz"
LSET = sorted([1, 4, 5, 10, 11, 16, 17, 22, 23])
VERIFY_L = [1, 5, 11, 17, 23]
MAX_NEW, PROMPT_LEN, N_DOCS = 384, 64, 16


def sha(xs):
    """Байт-в-байт exp47b._sha / exp62_gen.sha."""
    return hashlib.sha256(str(xs).encode()).hexdigest()[:12]


def main() -> int:
    t0 = time.time()
    torch.set_num_threads(10)
    torch.manual_seed(47)  # как exp47b (RNG_SEED=47)
    from transformers import AutoModelForCausalLM, DynamicCache

    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32,
                                             attn_implementation="eager")
    m.eval()
    n_layers = int(m.config.num_hidden_layers)
    assert max(LSET) <= n_layers - 1, f"слой {max(LSET)} > n_layers-1={n_layers - 1}"

    ref = {f"{d['dom']}_{d['si']}": d["gen_sha"] for d in json.load(open(REF_JSON))["docs"]}
    pool = load_calibration_data(MODEL, max_length=256, min_length=64,
                                 n_samples=N_DOCS, domain="math")

    orig = np.load(ORIG_NPZ)
    out = {}
    meta = {}
    fail = 0
    for si in range(N_DOCS):
        nm = f"math_{si}"
        ids = pool[si]["input_ids"][:, :PROMPT_LEN]
        prompt_last = int(ids[0, PROMPT_LEN - 1])
        toks = ids[0].tolist()
        uL = {L: [] for L in LSET}
        hns = {L: [] for L in LSET}
        with torch.no_grad():
            cache = DynamicCache(config=m.config)
            o = m(input_ids=ids, past_key_values=cache, use_cache=True,
                  output_hidden_states=True)
        h = {L: o.hidden_states[L + 1][0, -1].double() for L in LSET}
        logits = o.logits[0, -1]
        for step in range(MAX_NEW):
            nxt = int(torch.argmax(logits))
            for L in LSET:
                uL[L].append((h[L] / h[L].norm()).float().numpy())
                hns[L].append(float(h[L].norm()))
            toks.append(nxt)
            with torch.no_grad():
                o = m(input_ids=torch.tensor([[nxt]]), past_key_values=cache,
                      use_cache=True, output_hidden_states=True)
            h = {L: o.hidden_states[L + 1][0, -1].double() for L in LSET}
            logits = o.logits[0, -1]
        gen = toks[PROMPT_LEN:]
        gsha = sha(gen)
        ref_ok = ref.get(nm) == gsha

        # ---- верификация против оригинала ----
        orig_tok = orig[f"{nm}_tok"]
        tok_ok = bool(gsha == sha(orig_tok.tolist()))
        cos_ok, cos_min = True, 1.0
        for L in VERIFY_L:
            u_new = np.stack(uL[L]).astype(np.float32)
            u_old = orig[f"{nm}_L{L}_u"].astype(np.float32)
            med = float(np.median(np.einsum("ij,ij->i", u_new, u_old)))
            cos_ok = cos_ok and med > 0.999
            cos_min = min(cos_min, med)
        ok_all = bool(ref_ok and tok_ok and cos_ok)
        if not ok_all:
            fail += 1
            print(f"STOP {nm}: ref_ok={ref_ok} tok_ok={tok_ok} cos_ok={cos_ok} "
                  f"cos_min={cos_min:.6f} — траектория/слои не совпали с оригиналом",
                  flush=True)
        out[f"{nm}_prompt_last"] = np.array(prompt_last, dtype=np.int32)
        out[f"{nm}_tok"] = np.array(gen, dtype=np.int32)
        for L in LSET:
            out[f"{nm}_L{L}_u"] = np.stack(uL[L]).astype(np.float16)
            out[f"{nm}_L{L}_hn"] = np.array(hns[L], dtype=np.float32)
        meta[nm] = dict(si=si, ref_ok=bool(ref_ok), tok_ok=bool(tok_ok),
                        cos_min=float(cos_min), ok_all=ok_all, wall_s=round(time.time() - t0, 1))
        print(f"{nm}: ref_ok={ref_ok} tok_ok={tok_ok} cos_min={cos_min:.6f} "
              f"[{time.time() - t0:.0f}s]", flush=True)

    if fail:
        print(f"AT11_T111_NPZ_EXT_STOP ({fail}/{N_DOCS} не прошли верификацию)")
        return 2
    # Атомарная запись (tmp + os.replace) — idiom репо (review MINOR-3);
    # gen_ext не перепускается: данные зафиксированы sha-пином у потребителя.
    tmp_npz = OUT_NPZ + ".tmp"
    np.savez_compressed(tmp_npz, **out)
    os.replace(tmp_npz, OUT_NPZ)
    meta_path = OUT_NPZ.replace(".npz", "_meta.json")
    tmp_meta = meta_path + ".tmp"
    with open(tmp_meta, "w") as f:
        json.dump(meta, f)
    os.replace(tmp_meta, meta_path)
    print(f"ГОТОВО: {N_DOCS}/{N_DOCS} верифицированы; {OUT_NPZ}; "
          f"sha256: {hashlib.sha256(open(OUT_NPZ, 'rb').read()).hexdigest()[:16]} "
          f"[{time.time() - t0:.0f}s]")
    print("AT11_T111_NPZ_EXT_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
