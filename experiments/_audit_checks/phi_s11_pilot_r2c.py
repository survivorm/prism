#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S11 r2c — ПИЛОТ (TZ_S11_fix_r2c.md §4, патч r2c.1/r2c.2). Обязателен ДО основного прогона.

Меряет (3 модели × 8 доков phi_lib.TEXTS × 7 плеч):
  win, perm_w4 (P=8), perm_w4k (P=8), pair34, pair25, pair14, pair23
+ live-контроли: identity≡eager (битово в fp32), multiset_dev (по всем строкам с ≥2 слотами),
  perm_changes_H.
Ось A — точный перестановочный нуль: перестановка КЛЮЧЕЙ внутри носителя (р2c.3, 30.11) —
мультимножество весов строки строго тождественно. Механизм (STATE/carrier_allow/perm_plan/fwd)
скопирован из experiments/_audit_checks/precheck/s11_precheck_perm.py С ПОПРАВКОЙ: пречек и
р2c.1/р2c.2 делали gather по dim 2 (строка-другая на том же ключе) — мультимножество строки
не сохранялось (dev до 1.0). Пилотные числа оси A из р2c.1/р2c.2 (gpt2 W4 Δ=+0.1108 и т.д.)
— это dim-2 механизм, НЕ заявленный эстиманд; TZ-ревизия TZ_S11_fix_r2c_r2.md.
Ось B — контрасты на ОБЩИХ строках i >= max(ROWMIN_a, ROWMIN_b) (TZ §3.1/§3.2),
медиана по-доковых разностей (ревью A N5):
  P34−P25 (primary, i>=5, STOP 2), P23−P14 (i>=4), P25−P14 (i>=5), P34−P23 (i>=4).
ROWMIN_arm = max(4, max(offsets)): pair25 → 5, остальные → 4 (TZ §1 таблица, патч r2c.1).

Платформа: PRISM_DEV=cpu|cuda, PRISM_DTYPE=fp32|bf16 (CPU-шаг: cpu/fp32; T4 — тот же файл).
Артефакт: results/local_probe/s11_pilot_r2c_cpu.json (dump_json_atomic, allow_nan=False).
Смоук: PHI_PILOT_SMOKE=1 → gpt2 × 1 док, артефакт в /tmp, маркер S11_PILOT_SMOKE_OK.
Вердикт STOP-точек НЕ выносится скриптом — только значения (TZ §4.3).
"""
import os
import sys
import math
import json
import zlib
import time
from datetime import datetime, timezone

import numpy as np
import torch

os.environ.setdefault("PRISM_KAGGLE_ROOT", "/tmp/phi_s11_pilot")
HERE = os.path.abspath("experiments/_audit_checks")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath("."))

from phi_lib import (TEXTS, tokens_of, load_model, hidden_ctl, phi_of_hidden,  # noqa: E402
                     blocks_of, model_dtype)  # noqa: E402
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: E402
from tools.artifact_io import dump_json_atomic  # noqa: E402

DEV = os.environ.get("PRISM_DEV", "cpu")
DTYPE = {"fp32": torch.float32, "bf16": torch.bfloat16}[os.environ.get("PRISM_DTYPE", "fp32")]
SMOKE = os.environ.get("PHI_PILOT_SMOKE") == "1"

P = 8          # повторов перестановки (TZ §2.3/§4.1: пилот — P=8 для обоих perm-носителей)
SEED_BASE = 17  # seed = crc32(doc) % 2^31 + 17 (тот же, что в пречеке)
KMAX = 10      # unit_delta_acf (дефолт phi_lib)
MAXLEN = 320   # tokens_of (дефолт пречека)


# ---------------------------------------------------------------- механизм (дословно из пречека)

STATE = {"mode": "identity", "plan": None, "carrier": None, "ms": 0.0, "check_ms": True}


def _perm_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
    """Механизм р2c.3 (30.11): перестановка КЛЮЧЕЙ внутри носителя строки (gather по dim 3):
    p_new[i, j] = p[i, plan[i, j]] — мультимножество весов строки на носителе строго
    тождественно (TZ §2.2), вне носителя строго 0. (Р2c.1/р2c.2 и пречек — dim 2, «строка-
    другая на том же ключе», мультимножество не сохранялось — TZ-ревизия TZ_S11_fix_r2c_r2.md.)"""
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
        cols = torch.arange(S, device=p.device)[None, :]           # fallback: тождественно по КЛЮЧАМ
        gidx = torch.where(idx >= 0, idx, cols)[None, None].expand(p.shape[0], p.shape[1], T, S)
        p_new = torch.gather(p, 3, gidx) * car[None, None].to(p.dtype)   # вне носителя строго 0
        if STATE["check_ms"]:
            # TZ §2.2: multiset_dev = max_row |sort(p′|carrier) − sort(p|carrier)| — по ВСЕМ
            # строкам с ≥2 слотами (строка 0 — одноэлементный носитель, замер по ней вакуумен;
            # дефект пойман внешним ревью 30.11).
            dev = 0.0
            for i in range(T):
                keep = car[i]
                if int(keep.sum()) < 2:
                    continue
                a = torch.sort(p[0, 0, i][keep], dim=-1).values.detach().float().cpu().numpy()
                b = torch.sort(p_new[0, 0, i][keep], dim=-1).values.detach().float().cpu().numpy()
                dev = max(dev, float(np.abs(a - b).max()))
            STATE["ms"] = max(STATE["ms"], dev)
        p = p_new
    out = torch.matmul(p, value)
    return out.transpose(1, 2).contiguous(), None


ALL_ATTENTION_FUNCTIONS.register("prism_perm", _perm_attention)


def mask_from_allow(allow, dtype):
    """дословно из phi_s11_importance.py:165 (additive-маска finfo.min на запрещённых парах)."""
    T = allow.shape[0]
    m = torch.zeros(1, 1, T, T, dtype=dtype)
    m.masked_fill_(~torch.from_numpy(allow), torch.finfo(dtype).min)
    return m


def carrier_allow(T, offsets):
    """дословно из пречека: offsets — кортеж расстояний или строка "sink4"."""
    allow = np.zeros((T, T), bool)
    if offsets == "sink4":
        for i in range(T):
            if i >= 4 and i - 3 > 0:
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
    """дословно из пречека: plan[i, dst] = src — биекция внутри носителя строки i."""
    T = allow.shape[0]
    plan = -np.ones((T, T), dtype=np.int64)
    for i in range(T):
        slots = np.flatnonzero(allow[i])
        if len(slots) < 2:
            plan[i, slots] = slots
            continue
        plan[i, slots] = rng.permutation(slots)
    return plan


def fwd(model, ids, allow, mid, mode, plan=None):
    """forward через prism_perm; STATE записан ДО forward. Возвращает H[mid] [T,D]."""
    model.config._attn_implementation = "prism_perm"
    mask = mask_from_allow(allow, model_dtype(model))
    STATE["mode"] = mode
    STATE["plan"] = plan
    STATE["carrier"] = allow
    H = hidden_ctl(model, ids, None, mask, DEV)[0]
    return H[mid]


# ---------------------------------------------------------------- плечи и контрасты

# имя -> (offsets, ROWMIN_arm, perm-носитель?)
ARMS = {
    "win": ((0, 1, 2, 3), 4, False),       # окно k=4 (r1-совместимое; TZ §4.1)
    "perm_w4": ((1, 2, 3, 4), 4, True),    # TZ §2.2: носитель {i-1..i-4}, sink вне, P=8
    "perm_w4k": ("sink4", 4, True),        # TZ §2.2: {0, i-1, i-2, i-3}, sink внутри, P=8
    "pair34": ((3, 4), 4, False),
    "pair25": ((2, 5), 5, False),          # ROWMIN_arm = 5 (TZ §1/§3.1, ревью §5б)
    "pair14": ((1, 4), 4, False),
    "pair23": ((2, 3), 4, False),
}

# имя -> (arm_a, arm_b); контраст — разность φ на ОБЩИХ строках
CONTRASTS = {
    "P34_minus_P25": ("pair34", "pair25"),   # primary (STOP 2)
    "P23_minus_P14": ("pair23", "pair14"),   # контроль offset-1
    "P25_minus_P14": ("pair25", "pair14"),
    "P34_minus_P23": ("pair34", "pair23"),
}

MODELS = {"gpt2": "gpt2", "opt": "facebook/opt-125m", "smol": "HuggingFaceTB/SmolLM2-1.7B"}


def _san(o):
    """NaN/inf -> None (артефакт — строгий JSON, allow_nan=False; AGENTS.md п.4)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _san(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_san(v) for v in o]
    return o


def _f(v, fmt="+.4f"):
    """None-устойчивый формат (z/t/φ — Optional по TZ §2.3)."""
    return "n/a" if v is None else format(v, fmt)


def run_model(name, path, model, tok):
    n_layers = len(blocks_of(model))
    mid = max(1, min(n_layers - 1, int(round(0.5 * n_layers))))
    print(f"{name}: layers={n_layers} mid={mid} dtype={model_dtype(model)} dev={DEV}", flush=True)
    per_doc = {}
    live = {"same_out_eager": [], "perm_changes_H": [], "multiset_dev": []}

    docs = list(TEXTS.items())
    if SMOKE:
        docs = docs[:1]  # спека: смоук = 1 модель × 1 док, все 7 плеч
    for dname, text in docs:
        ids = tokens_of(tok, text, MAXLEN)
        T = int(len(ids))
        t_d = []

        # --- live 1: identity (полное причинное, prism_perm) vs штатный eager (обязан быть 0.0 в fp32)
        STATE["check_ms"] = False
        t0 = time.time()
        H_ident = fwd(model, ids, np.tril(np.ones((T, T), bool)), mid, "identity")
        t_d.append(time.time() - t0)
        model.config._attn_implementation = "eager"
        t0 = time.time()
        H_eager = hidden_ctl(model, ids, None, None, DEV)[0][mid]
        t_d.append(time.time() - t0)
        live["same_out_eager"].append(float(np.abs(H_ident - H_eager).max()))
        STATE["check_ms"] = True

        H_arm = {}
        perm_stats = {}
        for arm, (offs, rows0, is_perm) in ARMS.items():
            allow = carrier_allow(T, offs)
            t0 = time.time()
            H_arm[arm] = fwd(model, ids, allow, mid, "identity")
            t_d.append(time.time() - t0)
            if is_perm:
                STATE["ms"] = 0.0
                # live 2/3: один перестановочный forward (план seed-0, как в пречеке)
                t0 = time.time()
                Hp0 = fwd(model, ids, allow, mid, "perm", perm_plan(allow, np.random.default_rng(0)))
                t_d.append(time.time() - t0)
                live["perm_changes_H"].append(
                    float(np.abs(Hp0 - H_arm[arm]).max() / (np.abs(H_arm[arm]).mean() + 1e-12)))
                live["multiset_dev"].append(STATE["ms"])
                # P перестановок: ТОТ ЖЕ seed и порядок извлечения, что в пречеке
                rng = np.random.default_rng(zlib.crc32(dname.encode()) % (2 ** 31) + SEED_BASE)
                perms = []
                for _ in range(P):
                    t0 = time.time()
                    Hp = fwd(model, ids, allow, mid, "perm", perm_plan(allow, rng))
                    t_d.append(time.time() - t0)
                    perms.append(phi_of_hidden(Hp[rows0:])["phi"])
                # пер-док статистика оси A (TZ §2.3, дословно)
                act = phi_of_hidden(H_arm[arm][rows0:])["phi"]
                perms = [x for x in perms if x is not None]
                mu = float(np.mean(perms))
                sd = float(np.std(perms, ddof=1))
                perm_stats[arm] = {
                    "act": act,
                    "mean_perm": mu,
                    "d": act - mu,                                   # φ_факт − mean_perm
                    "z": (act - mu) / sd if sd > 0 else None,       # sd=0 -> z неопределён (§2.3)
                    "p": (1 + sum(1 for x in perms if x >= act)) / (len(perms) + 1),
                    "sd_doc": sd,
                    "perms": perms,
                }

        doc_rec = {"T": T, "t_per_forward": float(np.median(t_d)),
                   "phi": {a: phi_of_hidden(H_arm[a][ARMS[a][1]:])["phi"] for a in ARMS},
                   "perm": perm_stats}
        # ось B — пер-док разности на общих строках (медиана по-доковых разностей)
        for cname, (a, b) in CONTRASTS.items():
            i0 = max(ARMS[a][1], ARMS[b][1])
            pa = phi_of_hidden(H_arm[a][i0:])["phi"]
            pb = phi_of_hidden(H_arm[b][i0:])["phi"]
            doc_rec["contrast_" + cname] = (pa - pb) if (pa is not None and pb is not None) else None
        per_doc[dname] = doc_rec
        print(f"  {dname:14s} T={T:4d} phi=" +
              " ".join(f"{a}={_f(doc_rec['phi'][a])}" for a in ARMS) +
              f"  id-eager={live['same_out_eager'][-1]:.2e}", flush=True)

    return {"model": name, "path": path, "mid": mid, "n_layers": n_layers,
            "dtype": str(model_dtype(model)).replace("torch.", ""),
            "per_doc": per_doc, "live": live}


def model_aggregate(mres):
    """Модельные агрегаты: ось A (Z, Z_norm, Δ, sd_perm...), ось B (4 контраста), deg/floor frac."""
    names = list(mres["per_doc"].keys())
    axis_a = {}
    for arm in ("perm_w4", "perm_w4k"):
        zs = [mres["per_doc"][d]["perm"][arm]["z"] for d in names
              if mres["per_doc"][d]["perm"][arm]["z"] is not None]
        dd = [mres["per_doc"][d]["perm"][arm]["d"] for d in names
              if mres["per_doc"][d]["perm"][arm]["d"] is not None]
        n_def = len(zs)
        Z = float(np.mean(zs)) * math.sqrt(n_def) if n_def else None
        Z_norm = Z / math.sqrt(1 + 1 / P) if Z is not None else None
        allp = [v for d in names for v in mres["per_doc"][d]["perm"][arm]["perms"]]
        axis_a[arm] = {
            "Z": Z, "Z_norm": Z_norm,
            "d_med": float(np.median(dd)) if dd else None,      # Δ = median_d(φ_факт − mean_perm)
            "sd_perm": float(np.std(np.asarray(allp, dtype=float), ddof=1)) if len(allp) > 1 else None,
            "sign_pos": f"{sum(1 for z in zs if z > 0)}/{n_def}",
            "n_defined": n_def,
            "z_excluded": [d for d in names if mres["per_doc"][d]["perm"][arm]["z"] is None],
            "p_doc_min": min(mres["per_doc"][d]["perm"][arm]["p"] for d in names
                             if mres["per_doc"][d]["perm"][arm]["p"] is not None),
        }
    axis_b = {}
    for cname, (a, b) in CONTRASTS.items():
        vals = [mres["per_doc"][d]["contrast_" + cname] for d in names
                if mres["per_doc"][d]["contrast_" + cname] is not None]
        n = len(vals)
        dsd = float(np.std(vals, ddof=1)) if n > 1 else None
        t = float(np.mean(vals)) / (dsd / math.sqrt(n)) if (dsd is not None and dsd > 0) else None
        axis_b[cname] = {
            "d_med": float(np.median(vals)) if vals else None,   # Δ_shape
            "sd": dsd, "t": t,
            "sign_pos": f"{sum(1 for v in vals if v > 0)}/{n}",
            "n": n, "rows": max(ARMS[a][1], ARMS[b][1]),
        }
    # deg_frac: доля строк i < ROWMIN_arm, где маска == окно win@k=4 (TZ §3.3).
    # Строки i < rows0 не зависят от T (ячейки только при j <= i), считаем при Tref = MAXLEN.
    win4 = carrier_allow(MAXLEN, (0, 1, 2, 3))
    deg_frac = {}
    for arm, (offs, rows0, _) in ARMS.items():
        allow = carrier_allow(MAXLEN, offs)
        eq = sum(1 for i in range(rows0) if bool((allow[i] == win4[i]).all()))
        deg_frac[arm] = eq / rows0
    # floor_frac: доля доков с φ == 0.005 — нижняя граница сетки fit_phi (TZ §4.1/U10)
    floor_frac = {}
    for arm in ARMS:
        vals = [mres["per_doc"][d]["phi"][arm] for d in names
                if mres["per_doc"][d]["phi"][arm] is not None]
        floor_frac[arm] = (sum(1 for v in vals if v == 0.005) / len(vals)) if vals else None
    return {"axis_a": axis_a, "axis_b": axis_b, "deg_frac": deg_frac, "floor_frac": floor_frac}


def sha16():
    """sha16 исполняемого файла; в Kaggle-notebook нет __file__ — берётся из env PHI_STAGE_SHA
    (задаётся сборщиком керна, sha ТОГО ЖЕ файла, что и локально)."""
    env = os.environ.get("PHI_STAGE_SHA", "")
    if env:
        return env[:16]
    import hashlib
    return hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16]


def main():
    t_start = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    model_names = ["gpt2"] if SMOKE else list(MODELS)
    out_models = {}
    for name in model_names:
        path = MODELS[name]
        model, tok = load_model(path, dtype=DTYPE, dev=DEV)
        try:
            mres = run_model(name, path, model, tok)
        finally:
            del model
        out_models[name] = {**mres, **model_aggregate(mres)}

    # --- STOP-точки: значения; вердикт НЕ выносится (TZ §4.3)
    stop_points = {
        "stop1_identity_max": max(max(m["live"]["same_out_eager"]) for m in out_models.values()),
        "stop1_multiset_max": max(max(m["live"]["multiset_dev"]) for m in out_models.values()),
        "stop2_signs": {n: (1 if m["axis_b"]["P34_minus_P25"]["d_med"] > 0
                            else (-1 if m["axis_b"]["P34_minus_P25"]["d_med"] < 0 else 0))
                        for n, m in out_models.items()},
        "stop3_floor_frac": {n: {"pair25": m["floor_frac"]["pair25"], "pair34": m["floor_frac"]["pair34"]}
                             for n, m in out_models.items()},
    }
    out = {
        "platform": f"{DEV}:{os.environ.get('PRISM_DTYPE', 'fp32')}",
        "per_model": out_models,
        "stop_points": stop_points,
        "P": P, "seed_base": SEED_BASE, "kmax": KMAX, "maxlen": MAXLEN,
        "rowmin_arm": {a: ARMS[a][1] for a in ARMS},
        "stage_sha256_16": sha16(),
        "python": sys.executable,
        "torch": torch.__version__,
        "smoke": SMOKE,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "duration_s": round(time.time() - t_start, 1),
        "done_marker": f"S11_PILOT_R2C_{DEV.upper()}_DONE",
    }
    out = _san(out)
    out_path = os.environ.get("PHI_PILOT_OUT", "results/local_probe/s11_pilot_r2c_cpu.json")

    if SMOKE:
        m = out["per_model"]["gpt2"]
        checks = {
            "same_out_eager_zero": m["live"]["same_out_eager"][0] == 0.0,
            "multiset_dev_zero": m["live"]["multiset_dev"][0] == 0.0,
            "all_phi_defined": all(m["per_doc"][d]["phi"][a] is not None
                                   for d in m["per_doc"] for a in ARMS),
            "contrast_defined": all(m["per_doc"][d]["contrast_" + c] is not None
                                    for d in m["per_doc"] for c in CONTRASTS),
        }
        print("SMOKE_CHECKS " + json.dumps(checks), flush=True)
        dump_json_atomic(out, "/tmp/s11_pilot_r2c_smoke.json")
        print("ARTIFACT /tmp/s11_pilot_r2c_smoke.json", flush=True)
        if not all(checks.values()):
            print("S11_PILOT_SMOKE_FAIL", flush=True)
            sys.exit(1)
        print("S11_PILOT_SMOKE_OK", flush=True)
        return

    dump_json_atomic(out, out_path)
    print(f"ARTIFACT {out_path}", flush=True)
    for n, m in out["per_model"].items():
        for arm in ("perm_w4", "perm_w4k"):
            a = m["axis_a"][arm]
            print(f"  {n} {arm}: d_med={_f(a['d_med'])} Z={_f(a['Z'], '+.2f')} Z_norm={_f(a['Z_norm'], '+.2f')} "
                  f"sd_perm={_f(a['sd_perm'])} sign={a['sign_pos']} n_def={a['n_defined']} "
                  f"z_excl={a['z_excluded']}", flush=True)
        for cname in CONTRASTS:
            b = m["axis_b"][cname]
            print(f"  {n} {cname}: d_med={_f(b['d_med'])} sd={_f(b['sd'])} t={_f(b['t'], '+.2f')} "
                  f"sign={b['sign_pos']} rows>={b['rows']}", flush=True)
        deg = {k: round(v, 3) for k, v in m["deg_frac"].items()}
        flo = {k: round(v, 3) for k, v in m["floor_frac"].items()}
        print(f"  {n} deg_frac={deg} floor_frac={flo}", flush=True)
    print(f"STOP1 identity_max={stop_points['stop1_identity_max']:.2e} "
          f"multiset_max={stop_points['stop1_multiset_max']:.2e}", flush=True)
    print(f"STOP2 signs(P34-P25)={stop_points['stop2_signs']}", flush=True)
    print(f"STOP3 floor_frac={stop_points['stop3_floor_frac']}", flush=True)
    print(out["done_marker"] if not SMOKE else "S11_PILOT_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()
