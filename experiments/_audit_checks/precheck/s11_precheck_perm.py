"""ПРЕЧЕК оси A для S11 r2c: перестановка весов внутри фиксированного носителя.

Механизм (проверен смоуком): кастомная attention-функция в
ALL_ATTENTION_FUNCTIONS['prism_perm'] считает p = softmax(qk*scale + mask) ПО СЛОЮ и
переставляет p внутри носителя: p'[i, dst] = p[i, src], вне носителя — 0.
Носитель (маска) не меняется => профиль расстояний идентичен; перестановка =>
мультимножество весов по строке/голове идентично (энтропия и exp(H) те же) — ровно тот
нуль, который просил внешний ревьюер (docs/S11_review.md §3.1).

Замена «заострения веса» (soft, ±c) отброшена: softmax(l + c*1_A) == softmax(l - c*1_B)
при B = comp(A) — контраст тождественно нулевой по алгебре, а не по измерению.

Носители оси A: W4 = offsets {1,2,3,4} (окно k=4, sink вне), W4S = {0,1,2,3} (окно с sink).
Маски оси B (перестановки нет, только отбор): P14={1,4}, P23={2,3}, P25={2,5}, P34={3,4}
— контроль конфаунда «offset-1 особенный» (ревью §2): суммы расстояний 5/5/7/7,
у P25/P34 offset-1 отсутствует, у P14/P23... (P14 содержит offset 1).

Метрики по доку для оси A:
  phi_act, mean/sd/p5/p95 по P перестановкам, z_doc = (phi_act - mean_perm)/sd_perm,
  p_doc = (1 + #{perm: phi_perm >= phi_act}) / (P + 1) — односторонний.
Проверки механизма:
  same_out_eager — max|H(identity, наш путь) - H(штатный eager)| на полном причинном внимании
                   (обязано быть 0: наш путь не меняет математику);
  perm_changes_H — max|H(perm) - H(identity)| / mean|H| (обязано быть > 0);
  multiset_dev   — max по строкам |sort(p_after) - sort(p_before)| ВНУТРИ носителя (~1e-7).

Запуск: PROBE_MODEL=gpt2|opt|smol PRISM_KAGGLE_ROOT=/tmp/phi_s11_perm .venv/bin/python <этот файл>
"""
import os
import sys
import json
import zlib
import math
import numpy as np
import torch

os.environ.setdefault("PRISM_KAGGLE_ROOT", "/tmp/phi_s11_perm")
HERE = os.path.abspath("experiments/_audit_checks")
sys.path.insert(0, HERE)
src = open(os.path.join(HERE, "phi_lib.py")).read() + "\n# ---- stage ----\n" + \
      open(os.path.join(HERE, "phi_s11_importance.py")).read()
ns = {"__name__": "cell"}
exec(compile(src.split("\nstage = Stage(STAGE, MARKER")[0], "cell", "exec"), ns)
np, torch = ns["np"], ns["torch"]  # noqa: F811  # намеренный rebind: те же объекты, что в exec-ячейке
TEXTS, tokens_of, load_model = ns["TEXTS"], ns["tokens_of"], ns["load_model"]
hidden_ctl, phi_of_hidden, mask_from_allow = ns["hidden_ctl"], ns["phi_of_hidden"], ns["mask_from_allow"]
blocks_of, model_dtype = ns["blocks_of"], ns["model_dtype"]

from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: E402

ROWMIN = 4
P = 8
STATE = {"mode": "identity", "plan": None, "carrier": None, "ms": 0.0, "check_ms": True}


def _perm_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
    scores = torch.matmul(query, key.transpose(2, 3))
    if scaling is not None:
        scores = scores * scaling
    if attention_mask is not None:
        m = attention_mask
        if m.dim() == 2:
            m = m[:, None, None, :]
        scores = scores + m.to(scores.dtype)
    p = torch.softmax(scores.float(), dim=-1).to(query.dtype)
    if STATE["mode"] == "perm":
        plan = STATE["plan"]
        car = torch.from_numpy(STATE["carrier"]).to(p.device)       # [T,S] bool: слот в носителе
        T, S = plan.shape
        idx = torch.from_numpy(plan).to(p.device)
        rows = torch.arange(T, device=p.device)[:, None]
        gidx = torch.where(idx >= 0, idx, rows)[None, None].expand(p.shape[0], p.shape[1], T, S)
        p_new = torch.gather(p, 2, gidx) * car[None, None].to(p.dtype)   # вне носителя строго 0
        if STATE["check_ms"]:
            keep = car[0]                                               # строки, где носитель непуст
            a = torch.sort(p[0, 0][keep], dim=-1).values.detach().float().cpu().numpy()
            b = torch.sort(p_new[0, 0][keep], dim=-1).values.detach().float().cpu().numpy()
            STATE["ms"] = max(STATE["ms"], float(np.abs(a - b).max()))
        p = p_new
    out = torch.matmul(p, value)
    return out.transpose(1, 2).contiguous(), None


ALL_ATTENTION_FUNCTIONS.register("prism_perm", _perm_attention)


def carrier_allow(T, offsets):
    """offsets — кортеж расстояний или строка "sink4": {токен 0} ∪ {i-1, i-2, i-3}."""
    allow = np.zeros((T, T), bool)
    if offsets == "sink4":
        for i in range(T):
            if i >= ROWMIN and i - 3 > 0:                 # sink (j=0) + три предыдущих, 4 слота
                allow[i, 0] = True
                for d in (1, 2, 3):
                    allow[i, i - d] = True
            else:
                for d in range(0, min(4, i + 1)):
                    allow[i, i - d] = True
        return allow
    for i in range(T):
        for d in offsets:
            j = i - d
            if 0 <= j <= i:
                allow[i, j] = True
        if not allow[i].any():
            allow[i, i] = True
    return allow


def perm_plan(allow, rng):
    """plan[i, dst] = src: случайная перестановка внутри носителя строки i (src=-1 вне носителя)."""
    T = allow.shape[0]
    plan = -np.ones((T, T), dtype=np.int64)
    for i in range(T):
        slots = np.flatnonzero(allow[i])
        if len(slots) < 2:
            plan[i, slots] = slots
            continue
        plan[i, slots] = rng.permutation(slots)
    return plan


def fwd(model, ids, allow, mid, mode, plan=None, impl="prism_perm"):
    model.config._attn_implementation = impl
    mask = mask_from_allow(allow, model_dtype(model))
    STATE["mode"] = mode
    STATE["plan"] = plan
    STATE["carrier"] = allow
    H = hidden_ctl(model, ids, None, mask, "cpu")[0]
    return H, H[mid]


NAME = os.environ.get("PROBE_MODEL", "gpt2")
PATH = {"gpt2": "gpt2", "opt": "facebook/opt-125m", "smol": "HuggingFaceTB/SmolLM2-1.7B"}[NAME]
model, tok = load_model(PATH, dtype=torch.float32, dev="cpu")
n_layers = len(blocks_of(model))
mid = max(1, min(n_layers - 1, int(round(0.5 * n_layers))))
print(f"{NAME}: layers={n_layers} mid={mid} dtype={model_dtype(model)}", flush=True)

AXIS_A = {"W4": (1, 2, 3, 4), "W4S": (0, 1, 2, 3), "W4K": "sink4"}
AXIS_B = {"P14": (1, 4), "P23": (2, 3), "P25": (2, 5), "P34": (3, 4)}
_SEL = os.environ.get("PROBE_ARMS")            # напр. "W4K" — прогнать только эти плечи
if _SEL:
    want = set(x.strip() for x in _SEL.split(",") if x.strip())
    AXIS_A = {k: v for k, v in AXIS_A.items() if k in want}
    AXIS_B = {k: v for k, v in AXIS_B.items() if k in want}
res = {c: {"phi_act": [], "phi_perm": [], "z": [], "p": []} for c in AXIS_A}
res.update({c: {"phi_act": [], "dist": []} for c in AXIS_B})
live = {"same_out_eager": [], "perm_changes_H": [], "multiset_dev": []}

for dname, text in TEXTS.items():
    ids = tokens_of(tok, text, 320)
    T = len(ids)
    # plumbing: полное причинное внимание без маски — наш identity vs штатный eager
    STATE["check_ms"] = False
    allow_full = np.tril(np.ones((T, T), bool))
    _, H_ident_full = fwd(model, ids, allow_full, mid, "identity")
    model.config._attn_implementation = "eager"
    H_eager = hidden_ctl(model, ids, None, None, "cpu")[0][mid]
    live["same_out_eager"].append(float(np.abs(H_ident_full - H_eager).max()))
    STATE["check_ms"] = True

    for c, offs in AXIS_A.items():
        allow = carrier_allow(T, offs)
        _, H_id = fwd(model, ids, allow, mid, "identity")
        rng = np.random.default_rng(zlib.crc32(dname.encode()) % (2 ** 31) + 17)
        STATE["ms"] = 0.0
        _, H_p0 = fwd(model, ids, allow, mid, "perm", perm_plan(allow, np.random.default_rng(0)))
        perms = []
        for _ in range(P):
            _, Hp = fwd(model, ids, allow, mid, "perm", perm_plan(allow, rng))
            perms.append(phi_of_hidden(Hp[ROWMIN:])["phi"])
        live["perm_changes_H"].append(float(np.abs(H_p0 - H_id).max() / (np.abs(H_id).mean() + 1e-12)))
        live["multiset_dev"].append(STATE["ms"])
        act = phi_of_hidden(H_id[ROWMIN:])["phi"]
        perms = [x for x in perms if x is not None]
        mu = float(np.mean(perms))
        sd = float(np.std(perms, ddof=1))
        z = (act - mu) / sd if sd > 0 else float("nan")
        p = (1 + sum(1 for x in perms if x >= act)) / (len(perms) + 1)
        res[c]["phi_act"].append(act)
        res[c]["phi_perm"].append(perms)
        res[c]["z"].append(z)
        res[c]["p"].append(p)
        print(f"  {dname:14s} T={T:4d} {c:4s} phi={act} perm_med={np.median(perms)} z={z:+.2f} "
              f"p={p:.3f} dH={np.abs(H_p0 - H_id).max():.2e}", flush=True)
    for c, offs in AXIS_B.items():
        allow = carrier_allow(T, offs)
        _, H_id = fwd(model, ids, allow, mid, "identity")
        res[c]["phi_act"].append(phi_of_hidden(H_id[ROWMIN:])["phi"])
        dd = [d for i in range(T) for d in offs if i - d >= 0]
        res[c]["dist"].append(float(np.mean(dd)))
    print(f"  {dname:14s} axis B: " + " ".join(
        f"{c}={phi_of_hidden(fwd(model, ids, carrier_allow(T, AXIS_B[c]), mid, 'identity')[1][ROWMIN:])['phi']:.4f}"
        for c in AXIS_B), flush=True)

print(f"\n=== {NAME}: ось A (перестановка внутри носителя), φ по i>={ROWMIN} ===")
for c in AXIS_A:
    act = [x for x in res[c]["phi_act"] if x is not None]
    allp = [v for x in res[c]["phi_perm"] for v in x]
    ps = res[c]["p"]
    zs = [x for x in res[c]["z"] if x == x]
    print(f"  {c:4s} phi_act_med={np.median(act):.4f} perm_med={np.median(allp):.4f} "
          f"perm_p5={np.percentile(allp,5):.4f} perm_p95={np.percentile(allp,95):.4f} "
          f"z_med={np.median(zs):+.2f} p_doc={[round(x,3) for x in ps]}")
    print(f"       sd_full_perm(для MDE)={np.std(np.concatenate(res[c]['phi_perm']), ddof=1):.4f}")
print(f"=== {NAME}: ось B (маска), φ по i>={ROWMIN} ===")
for c in AXIS_B:
    v = [x for x in res[c]["phi_act"] if x is not None]
    print(f"  {c:4s} mean_dist={np.mean(res[c]['dist']):.2f} phi_med={np.median(v):.4f} "
          f"vals={[round(x,4) for x in v]}")
print(f"  живость: |id-eager|={max(live['same_out_eager']):.2e} "
      f"dH/m={min(live['perm_changes_H']):.2e}..{max(live['perm_changes_H']):.2e} "
      f"multiset_dev={max(live['multiset_dev']):.2e}")

out = {"model": NAME, "path": PATH, "mid": mid, "n_layers": n_layers, "P": P, "rows0": ROWMIN,
       "axis_a": {k: (list(v) if not isinstance(v, str) else v) for k, v in AXIS_A.items()},
       "axis_b": {k: list(v) for k, v in AXIS_B.items()}, "res": res, "live": live, "seed_base": 17}
_sfx = ("_" + _SEL.replace(",", "-")) if _SEL else ""


def _san(o):
    """NaN/inf -> None: артефакт обязан быть строгим JSON (AGENTS.md п.4 само-аудита)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _san(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_san(v) for v in o]
    return o


json.dump(_san(out), open(f"/tmp/s11_perm_{NAME}{_sfx}.json", "w"), indent=1, allow_nan=False)
print("S11_PERM_DONE")
