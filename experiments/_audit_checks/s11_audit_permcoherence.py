"""Аудит нуля оси A S11 r2c: perm_plan (s11_precheck_perm.py:115) переставляет носитель
НЕЗАВИСИМО В КАЖДОЙ СТРОКЕ. Проверяем, что тогда меряет контраст: спаривание вес<->слот
или кросс-строчную когерентность отображения.
3 варианта на одном доке gpt2: fact / const-perm (одна перестановка на все строки) / row-perm."""
import sys
import numpy as np
import torch
sys.path.insert(0, "/home/survivor/work/prism/experiments/_audit_checks")
sys.path.insert(0, "/home/survivor/work/prism/experiments/_audit_checks/precheck")
from phi_lib import TEXTS, tokens_of, load_model, hidden_ctl, phi_of_hidden, model_dtype

def mask_from_allow(allow, dtype):
    T = allow.shape[0]
    m = torch.zeros(1, 1, T, T, dtype=dtype)
    m.masked_fill_(~torch.from_numpy(allow), torch.finfo(dtype).min)
    return m

STATE = {"mode": "identity", "plan": None, "carrier": None, "ms": 0.0, "check_ms": True}

def perm_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
    scores = torch.matmul(query, key.transpose(2, 3))
    if scaling is not None:
        scores = scores * scaling
    if attention_mask is not None:
        m = attention_mask if attention_mask.dim() == 4 else attention_mask[:, None, None, :]
        scores = scores + m.to(scores.dtype)
    p = torch.softmax(scores.float(), dim=-1).to(query.dtype)
    if STATE["mode"] == "perm":
        plan = torch.from_numpy(STATE["plan"]).to(p.device)
        rows = torch.arange(plan.shape[0], device=p.device)[:, None]
        gidx = torch.where(plan >= 0, plan, rows)[None, None].expand(p.shape[0], p.shape[1], *plan.shape)
        car = torch.from_numpy(STATE["carrier"]).to(p.device)
        p = torch.gather(p, 2, gidx) * car[None, None].to(p.dtype)
    return torch.matmul(p, value).transpose(1, 2).contiguous(), None

from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: E402
ALL_ATTENTION_FUNCTIONS.register("prism_perm_audit", perm_attention)

def carrier_allow(T, offsets):
    allow = np.zeros((T, T), bool)
    for i in range(T):
        for d in offsets:
            j = i - d
            if 0 <= j <= i:
                allow[i, j] = True
        if not allow[i].any():
            allow[i, i] = True
    return allow

def plan_rowperm(allow, rng):
    T = allow.shape[0]
    plan = -np.ones((T, T), np.int64)
    for i in range(T):
        slots = np.flatnonzero(allow[i])
        if len(slots) < 2:
            plan[i, slots] = slots
            continue
        plan[i, slots] = rng.permutation(slots)
    return plan

def plan_constperm(allow, rng):
    """одна и та же перестановка на каждый размер носителя, для ВСЕХ строк (когерентно вдоль i)."""
    T = allow.shape[0]
    plan = -np.ones((T, T), np.int64)
    perms = {}
    for i in range(T):
        slots = np.flatnonzero(allow[i])
        k = len(slots)
        if k < 2:
            plan[i, slots] = slots
            continue
        if k not in perms:
            perms[k] = rng.permutation(k)
        plan[i, slots] = slots[perms[k]]
    return plan

def fwd(model, ids, allow, mid, plan=None):
    model.config._attn_implementation = "prism_perm_audit"
    mask = mask_from_allow(allow, model_dtype(model))
    if plan is None:
        STATE["mode"] = "identity"
    else:
        STATE["mode"] = "perm"
        STATE["plan"] = plan
        STATE["carrier"] = allow
    try:
        H = hidden_ctl(model, ids, None, mask, "cpu")[0]
    finally:
        STATE["mode"] = "identity"
    return H[mid]

model, tok = load_model("gpt2", dtype=torch.float32, dev="cpu")
n_layers = model.config.n_layer
mid = max(1, min(n_layers - 1, round(0.5*n_layers)))
OFF = (1, 2, 3, 4)          # первичный носитель perm_w4
ROWMIN = 4
res = []
for di, txt in enumerate(list(TEXTS.values())):
    ids = tokens_of(tok, txt, 160)
    T = len(ids)
    allow = carrier_allow(T, OFF)
    rng = np.random.default_rng(1234 + di)
    ph = {}
    ph["fact"] = phi_of_hidden(fwd(model, ids, allow, mid, None)[ROWMIN:])["phi"]
    ph["rowperm"] = np.median([phi_of_hidden(fwd(model, ids, allow, mid, plan_rowperm(allow, rng))[ROWMIN:])["phi"] for _ in range(4)])
    ph["constperm"] = np.median([phi_of_hidden(fwd(model, ids, allow, mid, plan_constperm(allow, rng))[ROWMIN:])["phi"] for _ in range(4)])
    print(f"doc{di} T={T}: " + "  ".join(f"{k}={v:.4f}" for k, v in ph.items()), flush=True)
    res.append(ph)
import json  # noqa: E402
agg = {k: float(np.median([r[k] for r in res])) for k in res[0]}
print("\nМЕДИАНА по 4 докам:", json.dumps(agg))
print(f"Δ(rowperm) = {agg['fact']-agg['rowperm']:+.4f}   Δ(constperm) = {agg['fact']-agg['constperm']:+.4f}")
print("S11_AUDIT_PERMCOH_DONE")
