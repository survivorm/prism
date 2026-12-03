# ПРЕЧЕК (копия исполнявшегося скрипта). CPU/fp32, 8 доков. JSON не писался: числа только в stdout.
# См. README.md рядом. Запуск: PROBE_MODEL=gpt2|opt|smol .venv/bin/python <этот файл>
"""Проверка центрального допущения r2: «win2_hi vs win2_lo = важность при фиксированной опоре».

Мерим на реальных картах (gpt2-124M, 8 доков, mid-слой):
  1) какие расстояния реально выбирают hi2/lo2 внутри окна k=4 (если hi2 ≈ два ближайших,
     а lo2 ≈ два самых дальних — контраст r2 есть контраст РАССТОЯНИЯ, а не важности);
  2) величину чисто дистанционного контраста той же дозы: φ(ближайшие 2) − φ(дальние 2);
  3) w_gap (насколько веса hi2 больше весов lo2) — без него контраст не интерпретируем.
"""
import os
import sys
os.environ.setdefault("PRISM_KAGGLE_ROOT", "/tmp/phi_s11_confound")
HERE = os.path.abspath("experiments/_audit_checks")
sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "phi_lib.py")).read() + "\n# ---- stage ----\n" + \
      open(os.path.join(HERE, "phi_s11_importance.py")).read()
head = src.split("\nstage = Stage(STAGE, MARKER")[0]
ns = {"__name__": "cell"}
exec(compile(head, "cell", "exec"), ns)
np, torch = ns["np"], ns["torch"]
TEXTS, tokens_of, load_model, hidden_attn = ns["TEXTS"], ns["tokens_of"], ns["load_model"], ns["hidden_attn"]
hidden_ctl, phi_of_hidden, mask_from_allow = ns["hidden_ctl"], ns["phi_of_hidden"], ns["mask_from_allow"]
mean_maps, select_window = ns["mean_maps"], ns["select_window"]
ROWMIN, K = 4, 4
dev = "cpu"
NAME = os.environ.get("PROBE_MODEL", "gpt2")
PATH = {"gpt2": "gpt2", "opt": "facebook/opt-125m", "smol": "HuggingFaceTB/SmolLM2-1.7B"}[NAME]
model, tok = load_model(PATH)
ns["force_eager"](model)
mdt = ns["model_dtype"](model)
n_layers = len(ns["blocks_of"](model))
mid = max(1, min(n_layers - 1, int(round(0.5 * n_layers))))
print(f"{NAME}: layers={n_layers} mid={mid} dtype={mdt}", flush=True)

def two_from_window(S, i, which):
    W = np.arange(max(0, i - K + 1), i + 1)          # окно k=4, расстояния 0..3
    if which == "hi":
        order = np.lexsort((W, -S[i, W]))
    else:
        order = np.lexsort((W, S[i, W]))
    return set(int(x) for x in W[order[:2]])

rows = {"hi_d": [], "lo_d": [], "hi_is_near2": 0, "lo_is_far2": 0, "n": 0, "w_gap": [], "tie": [],
        "near2_d": [], "far2_d": []}
phi = {"hi": [], "lo": [], "near2": [], "far2": [], "win": []}
for dname, text in TEXTS.items():
    ids = tokens_of(tok, text, 320)
    T = len(ids)
    H, atts = hidden_attn(model, ids, None, dev)
    got = [li for li, a in enumerate(atts) if a is not None]
    S_all, _ = mean_maps(atts)
    ai = mid - 1
    assert ai in got, (ai, got)
    S = S_all
    allow = {"hi": np.zeros((T, T), bool), "lo": np.zeros((T, T), bool),
             "near2": np.zeros((T, T), bool), "far2": np.zeros((T, T), bool)}
    for i in range(ROWMIN, T):
        hi = two_from_window(S, i, "hi")
        lo = two_from_window(S, i, "lo")
        for j in hi:
            allow["hi"][i, j] = True
        for j in lo:
            allow["lo"][i, j] = True
        # чисто дистанционные плечи той же дозы: два ближайших {i,i-1} и два самых дальних {i-3,i-2}
        for j in (i, i - 1):
            allow["near2"][i, j] = True
        for j in (i - 2, i - 3):
            allow["far2"][i, j] = True
        Wa = S[i, max(0, i - K + 1):i + 1]
        Wsum = float(Wa.sum())
        if Wsum > 0:
            rows["w_gap"].append((float(S[i, list(hi)].sum()) - float(S[i, list(lo)].sum())) / Wsum)
        rows["hi_d"].append(float(np.mean([i - j for j in hi])))
        rows["lo_d"].append(float(np.mean([i - j for j in lo])))
        rows["hi_is_near2"] += int(hi == {i, i - 1})
        rows["lo_is_far2"] += int(lo == {i - 2, i - 3})
        rows["n"] += 1
        v = S[i, max(0, i - K + 1):i + 1]
        rows["tie"].append(int(len(v) - len(set(np.round(v.astype(np.float64), 12)))))
    for i in range(ROWMIN, T):                       # строки i<ROWMIN доопределяем окном
        allow["hi"][i] = allow["hi"][i] | False
    for a in allow:
        for i in range(ROWMIN):
            allow[a][i, max(0, i - K + 1):i + 1] = True
    for a in ("hi", "lo", "near2", "far2"):
        m = mask_from_allow(allow[a], mdt)
        Hm, _ = hidden_ctl(model, ids, None, m, dev)
        phi[a].append(phi_of_hidden(Hm[mid][ROWMIN:])["phi"])
    phi["win"].append(phi_of_hidden(H[mid][ROWMIN:])["phi"])
    print(f"  {dname:14s} T={T:4d} hi_d={np.mean(rows['hi_d'][-1:]):.2f}", flush=True)

def med(x):
    x = [v for v in x if v is not None]
    return float(np.median(x)) if x else None

print("\n=== расстояния выбранных ключей (окно k=4, строки i>=4) ===")
print(f"mean dist hi2 = {np.mean(rows['hi_d']):.3f}   lo2 = {np.mean(rows['lo_d']):.3f}")
print(f"hi2 == два ближайших: {rows['hi_is_near2']}/{rows['n']} = {rows['hi_is_near2']/rows['n']:.3f}")
print(f"lo2 == два самых дальних: {rows['lo_is_far2']}/{rows['n']} = {rows['lo_is_far2']/rows['n']:.3f}")
print(f"ничьи в окне (bf16-дубли весов): mean {np.mean(rows['tie']):.3f} из 4")
print(f"w_gap: med={med(rows['w_gap']):.3f} p10={np.percentile(rows['w_gap'],10):.3f} "
      f"p90={np.percentile(rows['w_gap'],90):.3f} n={len(rows['w_gap'])}")
print("\n=== φ (строки i>=4), медиана по 8 докам ===")
for a in ("win", "hi", "lo", "near2", "far2"):
    print(f"  {a:6s} phi={med(phi[a])}")
d_prim = [h - li for h, li in zip(phi["hi"], phi["lo"])]
d_dist = [n2 - f2 for n2, f2 in zip(phi["near2"], phi["far2"])]
print(f"\nΔ_primary(hi2-lo2)  медиана={med(d_prim):+.4f}  sd={np.std(d_prim, ddof=1):.4f}")
print(f"Δ_distance(near2-far2) медиана={med(d_dist):+.4f}  sd={np.std(d_dist, ddof=1):.4f}")
print(f"corr(Δ_primary, Δ_distance) = {np.corrcoef(d_prim, d_dist)[0,1]:+.3f}")
print("S11_CONFOUND_DONE")
