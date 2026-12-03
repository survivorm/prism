# ПРЕЧЕК (копия исполнявшегося скрипта). ВНИМАНИЕ: поле 'win' в выводе -- НЕ плечо win,
# а forward без маски; валидна только разность hi_c* - lo_c*. См. README.md рядом.
"""Проверка альтернативы r2-контрасту: soft-биас внутри окна (профиль расстояний НЕ меняется).

Идея: вместо бинарного отбора 2 из 4 (что на деле отбирает 2 ближайших/2 дальних — см.
/tmp/s11_r2_confound.py) держим ВСЕ 4 ключа окна видимыми и меняем только РАСПРЕДЕЛЕНИЕ веса:
+ c к логитам двух выбранных ключей (hi) или - c (lo). Профиль дистанций тождественен win@k=4
по построению, так что контраст = «важность при фиксированной опоре» без конфаунда.
Мерим φ и разброс по докам для c=1,2,4 -> отсюда MDE настоящего контраста.
"""
import os
import sys
import json
os.environ.setdefault("PRISM_KAGGLE_ROOT", "/tmp/phi_s11_soft")
HERE = os.path.abspath("experiments/_audit_checks")
sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "phi_lib.py")).read() + "\n# ---- stage ----\n" + \
      open(os.path.join(HERE, "phi_s11_importance.py")).read()
head = src.split("\nstage = Stage(STAGE, MARKER")[0]
ns = {"__name__": "cell"}
exec(compile(head, "cell", "exec"), ns)
np, torch = ns["np"], ns["torch"]
TEXTS, tokens_of, load_model = ns["TEXTS"], ns["tokens_of"], ns["load_model"]
hidden_attn, hidden_ctl = ns["hidden_attn"], ns["hidden_ctl"]
phi_of_hidden, mean_maps = ns["phi_of_hidden"], ns["mean_maps"]
ROWMIN, K = 4, 4
NAME = os.environ.get("PROBE_MODEL", "gpt2")
PATH = {"gpt2": "gpt2", "opt": "facebook/opt-125m",
        "smol": "HuggingFaceTB/SmolLM2-1.7B"}[NAME]
dev = "cpu"
model, tok = load_model(PATH)
ns["force_eager"](model)
mdt = ns["model_dtype"](model)
n_layers = len(ns["blocks_of"](model))
mid = max(1, min(n_layers - 1, int(round(0.5 * n_layers))))
print(f"{NAME}: layers={n_layers} mid={mid} dtype={mdt}", flush=True)

CS = [1.0, 2.0, 4.0]
res = {"win": [], **{f"hi_c{c}": [] for c in CS}, **{f"lo_c{c}": [] for c in CS}}
for dname, text in TEXTS.items():
    ids = tokens_of(tok, text, 320)
    T = len(ids)
    H, atts = hidden_attn(model, ids, None, dev)
    S_all, _ = mean_maps(atts)
    S = S_all
    res["win"].append(phi_of_hidden(H[mid][ROWMIN:])["phi"])
    for c in CS:
        for side in ("hi", "lo"):
            bias = np.zeros((T, T), dtype=np.float32)
            for i in range(T):
                W = np.arange(max(0, i - K + 1), i + 1)
                order = np.lexsort((W, -S[i, W] if side == "hi" else S[i, W]))
                for j in W[order[:2]]:
                    bias[i, int(j)] = c if side == "hi" else -c
            # окно видимо целиком; биас добавлен только к выбранным ключам
            m = torch.zeros(1, 1, T, T, dtype=mdt)
            neg = torch.finfo(mdt).min
            allow = np.zeros((T, T), dtype=bool)
            for i in range(T):
                allow[i, max(0, i - K + 1):i + 1] = True
            m.masked_fill_(~torch.from_numpy(allow), neg)
            m = m + torch.from_numpy(bias)          # add к логитам (включая запрещённые — там neg)
            Hm, _ = hidden_ctl(model, ids, None, m, dev)
            res[f"{side}_c{c}"].append(phi_of_hidden(Hm[mid][ROWMIN:])["phi"])
    print(f"  {dname:14s} T={T:4d}", flush=True)

def med(x):
    x = [v for v in x if v is not None]
    return float(np.median(x)) if x else None
print("\n=== φ по i>=4, медиана 8 доков ===")
print(f"  win        {med(res['win'])}")
for c in CS:
    dh = [h - w for h, w in zip(res[f'hi_c{c}'], res["win"])]
    dl = [li - w for li, w in zip(res[f'lo_c{c}'], res["win"])]
    print(f"  c={c}: hi {med(res[f'hi_c{c}']):.4f} (Δ {med(dh):+.4f} sd {float(np.std(dh, ddof=1)):.4f})"
          f"   lo {med(res[f'lo_c{c}']):.4f} (Δ {med(dl):+.4f} sd {float(np.std(dl, ddof=1)):.4f})")
    d = [h - li for h, li in zip(res[f'hi_c{c}'], res[f'lo_c{c}'])]
    sd = float(np.std(d, ddof=1))
    print(f"        contrast hi-lo: Δ={med(d):+.4f} sd={sd:.4f} MDE80_sign={1.92*sd:.4f} MDE50_sign={1.385*sd:.4f}")
json.dump(res, open(f"/tmp/s11_soft_{NAME}.json", "w"), indent=1)
print("S11_SOFT_DONE")
