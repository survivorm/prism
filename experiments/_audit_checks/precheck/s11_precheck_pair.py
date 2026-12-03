# ПРЕЧЕК (копия исполнявшегося скрипта). CPU/fp32, 8 доков, JSON -> /tmp/s11_pair_<model>.json.
# См. README.md рядом. Запуск: PROBE_MODEL=gpt2|opt|smol .venv/bin/python <этот файл>
"""Проверки для ТЗ-правки r2: (1) пара pair14/pair23 — мощность и знак; (2) лайвность маски."""
import os
import sys
import json
os.environ.setdefault("PRISM_KAGGLE_ROOT", "/tmp/phi_s11_pair")
HERE = os.path.abspath("experiments/_audit_checks")
sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "phi_lib.py")).read() + "\n# ---- stage ----\n" + \
      open(os.path.join(HERE, "phi_s11_importance.py")).read()
ns = {"__name__": "cell"}
exec(compile(src.split("\nstage = Stage(STAGE, MARKER")[0], "cell", "exec"), ns)
np, torch = ns["np"], ns["torch"]
TEXTS, tokens_of, load_model = ns["TEXTS"], ns["tokens_of"], ns["load_model"]
hidden_attn, hidden_ctl, phi_of_hidden = ns["hidden_attn"], ns["hidden_ctl"], ns["phi_of_hidden"]
mask_from_allow = ns["mask_from_allow"]
ROWMIN = 4
NAME = os.environ.get("PROBE_MODEL", "gpt2")
PATH = {"gpt2": "gpt2", "opt": "facebook/opt-125m", "smol": "HuggingFaceTB/SmolLM2-1.7B"}[NAME]
model, tok = load_model(PATH)
ns["force_eager"](model)
mdt = ns["model_dtype"](model)
n_layers = len(ns["blocks_of"](model))
mid = max(1, min(n_layers - 1, int(round(0.5 * n_layers))))
print(f"{NAME}: layers={n_layers} mid={mid} dtype={mdt}", flush=True)
res = {"pair14": [], "pair23": [], "single_prev": [], "win": [], "live_maxdiff": []}
for dname, text in TEXTS.items():
    ids = tokens_of(tok, text, 320)
    T = len(ids)
    H, _ = hidden_attn(model, ids, None, "cpu")
    res["win"].append(phi_of_hidden(H[mid][ROWMIN:])["phi"])
    plans = {}
    for nm, offs in (("pair14", (1, 4)), ("pair23", (2, 3))):
        a = np.zeros((T, T), bool)
        for i in range(T):
            for d in offs:
                j = i - d
                if 0 <= j <= i:
                    a[i, j] = True
            if not a[i].any():
                a[i, i] = True
        plans[nm] = a
    a = np.zeros((T, T), bool)
    for i in range(T):
        a[i, max(0, i - 1)] = True
    plans["single_prev"] = a
    for nm in ("pair14", "pair23", "single_prev"):
        m = mask_from_allow(plans[nm], mdt)
        Hm, _ = hidden_ctl(model, ids, None, m, "cpu")
        if nm == "single_prev":
            # лайвность: та же маска со сдвигом на один токен должна дать ДРУГИЕ состояния
            b = np.zeros((T, T), bool)
            for i in range(T):
                b[i, max(0, i - 2)] = True
            Hb, _ = hidden_ctl(model, ids, None, mask_from_allow(b, mdt), "cpu")
            res["live_maxdiff"].append(float(np.abs(Hm[mid] - Hb[mid]).max()))
        res[nm].append(phi_of_hidden(Hm[mid][ROWMIN:])["phi"])
    print(f"  {dname:14s} T={T:4d}", flush=True)
def med(x):
    x = [v for v in x if v is not None]
    return float(np.median(x)) if x else None
print(f"\n=== {NAME} φ по i>=4, медиана 8 доков ===")
for n in ("win", "pair14", "pair23"):
    print(f"  {n:11s} {med(res[n])}")
d = [a - b for a, b in zip(res["pair23"], res["pair14"])]
sd = float(np.std(d, ddof=1))
print(f"Δ(pair23-pair14) = {med(d):+.4f}  sd={sd:.4f}  MDE80_sign={1.92*sd:.4f}  знак+: {sum(1 for x in d if x>0)}/8")
print(f"лайвность маски: max|ΔH(mid)| при сдвиге окна на 1 = {min(res['live_maxdiff']):.4f} .. {max(res['live_maxdiff']):.4f}")
json.dump(res, open(f"/tmp/s11_pair_{NAME}.json", "w"))
print("S11_PAIR_DONE")
