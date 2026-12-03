# ПРЕЧЕК (копия исполнявшегося скрипта). Опора здесь -- ВЕСЬ причинный диапазон (не окно k=4).
# См. README.md рядом.
"""Проверка, что hi/lo-биас действительно дают РАЗНЫЕ состояния (не баг), и что стоит мерить."""
import os
import sys
os.environ.setdefault("PRISM_KAGGLE_ROOT", "/tmp/phi_s11_softchk")
HERE = os.path.abspath("experiments/_audit_checks")
sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "phi_lib.py")).read() + "\n# ---- stage ----\n" + \
      open(os.path.join(HERE, "phi_s11_importance.py")).read()
ns = {"__name__": "cell"}
exec(compile(src.split("\nstage = Stage(STAGE, MARKER")[0], "cell", "exec"), ns)
np, torch = ns["np"], ns["torch"]
TEXTS, tokens_of, load_model = ns["TEXTS"], ns["tokens_of"], ns["load_model"]
hidden_attn, hidden_ctl, phi_of_hidden, mean_maps = ns["hidden_attn"], ns["hidden_ctl"], ns["phi_of_hidden"], ns["mean_maps"]
K, ROWMIN = 4, 4
NAME = os.environ.get("PROBE_MODEL", "gpt2")
PATH = {"gpt2": "gpt2", "opt": "facebook/opt-125m", "smol": "HuggingFaceTB/SmolLM2-1.7B"}[NAME]
model, tok = load_model(PATH)
ns["force_eager"](model)
mdt = ns["model_dtype"](model)
nl = len(ns["blocks_of"](model))
mid = max(1, min(nl - 1, int(round(0.5 * nl))))
dname, text = "prose_river", TEXTS["prose_river"]
ids = tokens_of(tok, text, 320)
T = len(ids)
H, atts = hidden_attn(model, ids, None, "cpu")
S, _ = mean_maps(atts)
def soft(side, c):
    m = torch.zeros(1, 1, T, T, dtype=mdt)
    m.masked_fill_(torch.ones(T, T, dtype=torch.bool).triu(1), torch.finfo(mdt).min)
    for i in range(T):
        W = np.arange(max(0, i - K + 1), i + 1)
        order = np.lexsort((W, -S[i, W] if side == "hi" else S[i, W]))
        for j in W[order[:2]]:
            m[0, 0, i, int(j)] = m[0, 0, i, int(j)] + c
    Hm, _ = hidden_ctl(model, ids, None, m, "cpu")
    return Hm[mid]
Hw, Hh, Hl = H[mid], soft("hi", 4.0), soft("lo", 4.0)
print(f"{NAME}: rel|H|={np.abs(Hw).mean():.3f}  max|hi-win|={np.abs(Hh-Hw).max():.3f}  "
      f"max|lo-win|={np.abs(Hl-Hw).max():.3f}  max|hi-lo|={np.abs(Hh-Hl).max():.3f}")
print(f"phi_rows win={phi_of_hidden(Hw[ROWMIN:])['phi']} hi={phi_of_hidden(Hh[ROWMIN:])['phi']} "
      f"lo={phi_of_hidden(Hl[ROWMIN:])['phi']}")
print("S11_SOFTCHK_DONE")
