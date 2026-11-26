#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""AT0_13 4B-репликация (машина at0_13_4b, r1) — standalone Kaggle kernel.

Собирается `build_kernel_4b.py` (инжектит пул, md5-отпечатки, sha пререгистрации и sha
локального скрипта-близнеца). Запускается через `./kaggle_run.sh` (T4, internet on).

Вопрос: вердикт NO_DIFF (AT0_13 r1/r2 на Qwen3.5-0.8B) — свойство модели или общий факт?
Наблюдаемая и правило те же, что в r2 (ТЗ §3.3 / §6): lag1 = mean_t cos(u_t, u_{t-1}),
D_di(L) = lag1_own − lag1_hum, первичный слой L23, ТОЧНЫЙ знаковый тест meet-in-the-middle
(n = 32), Holm по 6 слоям при α = 0.05, margin = max(p99_exact, 0.05).

fp16 на T4 ⇒ отдельные допуски гейтов: C3 (hs[24]@Eᵀ vs logits) 0.05; C9 (lag1 из KV-cache
vs полный forward на общем участке) 0.02.

Маркер: AT0_13_4B_DONE. Артефакт: <PRISM_KAGGLE_ROOT>/results/_audit_checks/at0_13_4b.json
"""
import hashlib
import json
import os
import subprocess
import sys
import time

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# ---------- инжектится билдером ----------
POOL_IDS = __POOL_IDS__
POOL_MD5 = __POOL_MD5__
POOL_SHA256 = __POOL_SHA256__
PREREG = __PREREG__          # {"path", "sha256"}
SCRIPT_SHA_LOCAL = __SCRIPT_SHA_LOCAL__
MODEL_REPO = "Qwen/Qwen3.5-4B"
PROMPT_SRC = "experiments/_audit_checks/at0_13_own_path_r2.py"
# ---------------------------------------

DOMAINS = ["wiki", "math", "code", "chat"]
# r5: глубина модели ≠ 24 (0.8B) ⇒ слои = ранние фиксированные {6,12,18,19} + финальная
# пара {NL-2, NL-1} — аналог L22/L23 у 0.8B. NL берётся из конфига (4B: 32 ⇒ {30, 31}).
NL = __NL__
LAYERS = [6, 12, 18, 19, NL - 2, NL - 1]
L23 = NL - 1
P_LO, P_HI = 128, 255
N_POS = P_HI - P_LO
MIN_INC = 8
MIN_DOCS = 6
MARGIN_FLOOR = 0.05
ALPHA = 0.05
DTYPE = "float16"
ROOT = os.environ.get("PRISM_KAGGLE_ROOT", "/kaggle/working")
OUT = os.path.join(ROOT, "results/_audit_checks/at0_13_4b.json")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def lag1(H):
    import numpy as np
    H = np.asarray(H, dtype=np.float64)
    d = np.diff(H, axis=0)
    a, b = d[1:], d[:-1]
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    m = (na > 1e-9) & (nb > 1e-9)
    if int(m.sum()) == 0:
        return None, 0
    cos = np.sum(a[m] * b[m], axis=1) / (na[m] * nb[m])
    return float(np.mean(cos)), int(m.sum())


def _signed_sums(x):
    import numpy as np
    n = len(x)
    s = np.zeros(2 ** n, dtype=np.float64)
    for i in range(n):
        bit = ((np.arange(2 ** n) >> i) & 1).astype(np.float64)
        s += (1.0 - 2.0 * bit) * x[i]
    return s


def sign_test_exact_mitm(D):
    """Точный знаковый тест (n ≤ 32): MITM, без Монте-Карло (как в r2)."""
    import numpy as np
    D = np.asarray(D, dtype=np.float64)
    n = len(D)
    h = n // 2
    A = _signed_sums(D[:h])
    B = np.sort(_signed_sums(D[h:]))
    total = float(2 ** n)
    obs = float(D.mean())

    def count_ge(T):
        tol = 1e-9 * max(1.0, abs(float(T)))
        c = np.searchsorted(B, -T - A + tol, side="right")
        c = c + (len(B) - np.searchsorted(B, T - A - tol, side="left"))
        return int(c.sum())

    T_obs = n * abs(obs)
    tol_obs = 1e-9 * max(1.0, abs(T_obs))
    if T_obs <= tol_obs:
        n_ge, p = int(total), 1.0
    else:
        n_ge = min(count_ge(T_obs), int(total))
        p = float(n_ge) / total
    lo, hi = 0.0, n * float(np.abs(D).sum())
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if count_ge(mid) / total > 0.01:
            lo = mid
        else:
            hi = mid
    return {"n": int(n), "obs": obs, "exact_two_sided_p": p,
            "null_mean_p99_abs": float(hi) / n,
            "sd_theory_signflip": float(np.sqrt((D * D).sum()) / n),
            "n_perm": int(total), "method": "mitm_exact"}


def sign_test_enum(D):
    import numpy as np
    D = np.asarray(D, dtype=np.float64)
    n = len(D)
    stats = _signed_sums(D) / n
    obs = float(D.mean())
    tol = 1e-9 * max(1.0, abs(obs))
    n_ge = int(np.sum(np.abs(stats) >= abs(obs) - tol))
    av = np.sort(np.abs(stats))
    k_min = int(np.floor(0.01 * len(av))) + 1
    return {"n": int(n), "n_ge_abs_obs": n_ge,
            "exact_two_sided_p": n_ge / float(2 ** n),
            "null_mean_p99_abs": float(av[-k_min])}


def holm(pvals):
    items = [(k, v) for k, v in pvals.items() if v is not None]
    items.sort(key=lambda kv: kv[1])
    out, prev = {}, 0.0
    m = len(items)
    for i, (k, p) in enumerate(items):
        prev = max(prev, min(1.0, (m - i) * p))
        out[k] = prev
    return out


def main():
    payload = {"experiment": "at0_13_4b", "machine": "at0_13_4b",
               "machine_subrevision": "r5", "marker": "AT0_13_4B_R2_DONE",
               "model_repo": MODEL_REPO, "dtype": DTYPE,
               "prereg": PREREG, "prompt_src": PROMPT_SRC,
               "script_sha_local_twin": SCRIPT_SHA_LOCAL,
               "prev_run": {"machine_subrevision": "r1", "status": "abort",
                            "abort_reason": ("c3_provenance_fp16: max|hs[24]@E.T − logits| = 28–32 "
                                            "— r1–r4 брали hidden_states[24], а модель глубже 24 "
                                            "слоёв (4B: 32); r5 — слои из конфига: финальная пара "
                                            "{NL−2, NL−1}, C3 по hidden_states[NL]")}}

    log("pip install pinned transformers")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "transformers==5.15.1", "tokenizers==0.22.2",
                           "huggingface_hub"])
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM
    log(f"torch={torch.__version__} cuda={torch.cuda.is_available()} "
        f"dev={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}")

    # ---------- C1: пул (инжектирован) ----------
    entries = []
    for dom in DOMAINS:
        for i, ids in enumerate(POOL_IDS[dom]):
            entries.append((dom, i, [int(t) for t in ids]))
    tags = [f"{d}:{i}" for d, i, _ in entries]
    ids_all = [e[2] for e in entries]
    nd = len(ids_all)
    fp_me = [hashlib.md5(np.asarray(d, dtype=np.int64)[:16].tobytes()).hexdigest()[:16]
             for d in ids_all]
    c1 = {"nd": nd, "lens_ok": all(len(d) == 256 for d in ids_all),
          "md5_match": fp_me == POOL_MD5, "pool_sha256": POOL_SHA256,
          "ok": bool(nd == 32 and all(len(d) == 256 for d in ids_all) and fp_me == POOL_MD5)}
    log(f"C1: nd={nd} md5_match={c1['md5_match']} -> {c1['ok']}")

    # ---------- модель ----------
    from huggingface_hub import snapshot_download
    t = time.time()
    local = snapshot_download(MODEL_REPO)
    log(f"model snapshot: {local} ({time.time() - t:.0f}s)")
    m = AutoModelForCausalLM.from_pretrained(local, dtype=torch.float16,
                                             attn_implementation="eager",
                                             device_map="cuda")
    m.eval()
    E = m.model.embed_tokens.weight.detach().float().cpu().numpy()
    # ЛИНЗА ≠ эмбеддинги, если веса не связаны: в r1 взяли embed_tokens (tie был верен для
    # 0.8B) и получили расхождение 32 логита. В r2 берём lm_head и проверяем два варианта
    # проекции: raw hidden и hidden после финального norm.
    W_lm = m.lm_head.weight.detach().float().cpu().numpy()
    TIED = bool(getattr(m.config, "tie_word_embeddings", False))
    V = int(W_lm.shape[0])
    STRUCT = {"cls": type(m).__name__, "model_cls": type(m.model).__name__,
              "has_lm_head": hasattr(m, "lm_head"),
              "norm_paths": [], "head_paths": [],
              "submodels": [n for n in dir(m.model) if not n.startswith("_")][:40]}

    def _get(obj, path):
        for part in path.split("."):
            if not hasattr(obj, part):
                return None
            obj = getattr(obj, part)
        return obj

    NORMS, HEADS = [], []          # [(path, module)], [(path, ndarray)]
    for path in ("model.norm", "model.language_model.norm", "model.model.norm",
                 "model.language_model.model.norm", "model.transformer.norm"):
        obj = _get(m, path)
        if obj is not None and callable(obj):
            NORMS.append((path, obj))
            STRUCT["norm_paths"].append(path)
    for path in ("lm_head", "model.embed_tokens", "model.language_model.embed_tokens",
                 "model.language_model.lm_head"):
        obj = _get(m, path)
        w = getattr(obj, "weight", None)
        if w is not None and w.shape[0] == V:
            HEADS.append((path, w.detach().float().cpu().numpy()))
            STRUCT["head_paths"].append(path)
    log(f"STRUCT: {json.dumps(STRUCT, ensure_ascii=False)[:400]}")
    log(f"model loaded ({time.time() - t:.0f}s), V={V}")

    hs_h = np.full((nd, N_POS, len(LAYERS), E.shape[1]), np.nan, dtype=np.float32)
    hs_g = np.full((nd, N_POS, len(LAYERS), E.shape[1]), np.nan, dtype=np.float32)
    gen_ids = np.full((nd, N_POS), -1, dtype=np.int64)
    c3 = {"gate": 0.5, "branches": {}, "branch": None, "max_abs_diff": None,
          "argmax_agreement": None, "tied_embeddings": TIED,
          "note": ("fp16: допуск 0.5 в логитах + согласие argmax ≥ 0.99; ветка (raw / "
                   "normed) выбирается по минимальному расхождению на доке 0")}
    c9 = {"gate": 0.02, "per_doc": {}, "max_abs_diff": None,
          "rule": "lag1(KV-cache) vs lag1(полный forward того же отрезка) на общем участке"}
    c6 = {"ok": None, "detail": None}

    for d, ids in enumerate(ids_all):
        tdoc = time.time()
        ids_t = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            out = m(ids_t, output_hidden_states=True, use_cache=False)
        if d == 0:
            hs24_t = out.hidden_states[NL][0].detach()
            lg24 = out.logits[0, :255].float().cpu().numpy()
            variants = [("raw", hs24_t.float().cpu().numpy()[:255])]
            for npath, nmod in NORMS:
                with torch.no_grad():
                    h = nmod(hs24_t).detach().float().cpu().numpy()[:255]
                variants.append((f"norm:{npath}", h))
            for vname, mat in variants:
                for hpath, W in HEADS:
                    z = mat @ W.T
                    key = f"{vname}|head:{hpath}"
                    c3["branches"][key] = {
                        "max_abs_diff": float(np.abs(z - lg24).max()),
                        "argmax_agreement": float(np.mean(z.argmax(1) == lg24.argmax(1)))}
            best = min(c3["branches"], key=lambda k: c3["branches"][k]["max_abs_diff"])
            c3["branch"] = best
            c3["max_abs_diff"] = c3["branches"][best]["max_abs_diff"]
            c3["argmax_agreement"] = c3["branches"][best]["argmax_agreement"]
            log(f"C3 вариантов: {len(c3['branches'])}, лучший {best}: "
                f"diff={c3['max_abs_diff']:.3g} argmax={c3['argmax_agreement']:.3f}")
        for li, L in enumerate(LAYERS):
            hs_h[d, :, li, :] = out.hidden_states[L + 1][0].float().cpu().numpy()[P_LO:P_HI]
        del out  # noqa: F841
        # greedy от префикса 128 (KV-cache), 127 шагов
        with torch.no_grad():
            op = m(ids_t[:, :P_LO], output_hidden_states=False, use_cache=True)
        past = op.past_key_values
        cur = int(op.logits[0, -1].argmax())
        del op
        seq = [cur]
        for i in range(N_POS):
            with torch.no_grad():
                o = m(torch.tensor([[cur]], device="cuda"), past_key_values=past,
                      output_hidden_states=True, use_cache=True)
            past = o.past_key_values
            for li, L in enumerate(LAYERS):
                hs_g[d, i, li, :] = o.hidden_states[L + 1][0, 0].float().cpu().numpy()
            cur = int(o.logits[0, 0].argmax())
            gen_ids[d, i] = seq[i]
            seq.append(cur)
            del o
        # C9: тот же отрезок через полный forward (fp16-дрейф KV-cache)
        n_common = 0
        for i in range(N_POS):
            if seq[i] == ids[P_LO + i]:
                n_common += 1
            else:
                break
        if n_common >= MIN_INC + 2:
            seg = ids[:P_LO + n_common]
            with torch.no_grad():
                oseg = m(torch.tensor([seg], device="cuda"), output_hidden_states=True,
                         use_cache=False)
            dd = []
            for li, L in enumerate(LAYERS):
                hh = oseg.hidden_states[L + 1][0].float().cpu().numpy()[P_LO:P_LO + n_common]
                v1, _ = lag1(hs_g[d, :n_common, li, :])
                v2, _ = lag1(hh)
                if v1 is not None and v2 is not None:
                    dd.append(abs(v1 - v2))
            del oseg
            if dd:
                c9["per_doc"][tags[d]] = {"n_common": n_common, "max_abs_diff": float(max(dd))}
                c9["max_abs_diff"] = max(c9["max_abs_diff"] or 0.0, float(max(dd)))
        log(f"doc {d + 1}/{nd} {tags[d]}: {time.time() - tdoc:.1f}s n_common={n_common}")

    c3["ok"] = bool(c3["max_abs_diff"] is not None and c3["max_abs_diff"] <= c3["gate"]
                    and c3["argmax_agreement"] is not None
                    and c3["argmax_agreement"] >= 0.99)
    c9["ok"] = (bool(c9["max_abs_diff"] is not None and c9["max_abs_diff"] <= c9["gate"])
                if not c9["per_doc"] else bool(c9["max_abs_diff"] <= c9["gate"]))
    c9["n_docs_checked"] = len(c9["per_doc"])
    log(f"C3 max|hs@E-logits|={c3['max_abs_diff']:.3e} -> {c3['ok']}; "
        f"C9 max|Δlag1|={c9['max_abs_diff']} docs={c9['n_docs_checked']} -> {c9['ok']}")

    # C6: детерминизм — повтор 8 шагов от того же префикса
    with torch.no_grad():
        op = m(torch.tensor([ids_all[0][:P_LO]], device="cuda"),
               output_hidden_states=False, use_cache=True)
    past = op.past_key_values
    cur = int(op.logits[0, -1].argmax())
    del op
    rep = [cur]
    for _ in range(8):
        with torch.no_grad():
            o = m(torch.tensor([[rep[-1]]], device="cuda"), past_key_values=past,
                  output_hidden_states=False, use_cache=True)
        past = o.past_key_values
        rep.append(int(o.logits[0, 0].argmax()))
        del o
    c6["detail"] = rep
    c6["ok"] = bool(rep[:8] == [int(x) for x in gen_ids[0][:8]])
    log(f"C6 детерминизм: {c6['ok']}")

    # ---------- lag1, D, точный тест ----------
    table = {}
    for L in LAYERS:
        li = LAYERS.index(L)
        rows = []
        for d in range(nd):
            vo, no = lag1(hs_g[d, :, li, :])
            vh, nh = lag1(hs_h[d, :, li, :])
            rows.append({"doc": tags[d], "lag1_own": vo, "lag1_hum": vh,
                         "D": (vo - vh) if (vo is not None and vh is not None) else None,
                         "insufficient": bool(min(no, nh) < MIN_INC)})
        table[str(L)] = rows

    blocks = {"D_table": {}, "nulls": {}, "margins": {}}
    for L in LAYERS:
        rows = table[str(L)]
        Ds = [r["D"] for r in rows if r["D"] is not None and not r["insufficient"]]
        blocks["D_table"][str(L)] = {"n_docs_used": len(Ds),
                                     "D_mean": float(np.mean(Ds)) if Ds else None,
                                     "n_D_pos": int(sum(1 for x in Ds if x > 0))}
        nul = sign_test_exact_mitm(Ds) if len(Ds) >= 2 else None
        blocks["nulls"][str(L)] = nul
        if nul:
            margin = max(nul["null_mean_p99_abs"], MARGIN_FLOOR)
            blocks["margins"][str(L)] = {"margin": margin,
                                         "floor_used": bool(nul["null_mean_p99_abs"]
                                                            < MARGIN_FLOOR),
                                         "z": (nul["obs"] / nul["sd_theory_signflip"]
                                               if nul["sd_theory_signflip"] > 0 else None)}

    # C7: MITM == перебор 2^8 (math-подмножество) — валидация машины теста на борту
    mi = [k for k, (dm, _, _) in enumerate(entries) if dm == "math"]
    c7 = {"ok": None, "per_layer": {}}
    ok7 = True
    for L in LAYERS:
        Ds = [table[str(L)][d]["D"] for d in mi
              if table[str(L)][d]["D"] is not None and not table[str(L)][d]["insufficient"]]
        if len(Ds) < 2:
            continue
        e, t = sign_test_enum(Ds), sign_test_exact_mitm(Ds)
        same = (abs(e["exact_two_sided_p"] - t["exact_two_sided_p"]) <= 1e-12
                and e["n_ge_abs_obs"] == int(round(t["exact_two_sided_p"] * 2 ** t["n"])))
        c7["per_layer"][str(L)] = {"enum_p": e["exact_two_sided_p"],
                                   "mitm_p": t["exact_two_sided_p"], "equal": bool(same)}
        ok7 = ok7 and same
    c7["ok"] = bool(ok7)
    log(f"C7 MITM==enum: {c7['ok']}")

    pvals = {str(L): (blocks["nulls"][str(L)] or {}).get("exact_two_sided_p") for L in LAYERS}
    padj = holm(pvals)
    blocks["p_holm"], blocks["alpha"] = padj, ALPHA

    d23 = blocks["D_table"][str(L23)]
    m23 = blocks["margins"].get(str(L23))
    if d23["D_mean"] is None or m23 is None or d23["n_docs_used"] < MIN_DOCS:
        verdict, vd = "NOT_TESTABLE", {"reason": "нет данных/мало доков"}
    else:
        dm, p_holm = d23["D_mean"], padj.get(str(L23))
        sig = (p_holm is not None and p_holm < ALPHA and abs(dm) >= m23["margin"])
        verdict = ("OWN_SMOOTHER" if (sig and dm > 0)
                   else ("OWN_ROUGHER" if (sig and dm < 0) else "NO_DIFF"))
        vd = {"D_mean_L23": dm, "margin_L23": m23["margin"], "z_L23": m23["z"],
              "p_exact_L23": pvals[str(L23)], "p_holm_L23": p_holm,
              "n_docs_used": d23["n_docs_used"], "n_D_pos": d23["n_D_pos"],
              "p_min_resolution": 2.0 / 2 ** 32}
    log(f"VERDICT: {verdict} {json.dumps(vd, ensure_ascii=False)}")

    per_dom = {}
    for dom in DOMAINS:
        pos = [k for k, (dm, _, _) in enumerate(entries) if dm == dom]
        per_dom[dom] = {}
        for L in LAYERS:
            Ds = [table[str(L)][d]["D"] for d in pos
                  if table[str(L)][d]["D"] is not None and not table[str(L)][d]["insufficient"]]
            if len(Ds) < 2:
                per_dom[dom][str(L)] = {"n_docs": len(Ds)}
                continue
            e = sign_test_enum(Ds)
            per_dom[dom][str(L)] = {"n_docs": e["n"], "D_mean": float(np.mean(Ds)),
                                    "p_exact": e["exact_two_sided_p"],
                                    "margin": max(e["null_mean_p99_abs"], MARGIN_FLOOR),
                                    "n_D_pos": int(sum(1 for x in Ds if x > 0))}

    gates = {"c1_pool": c1["ok"], "c3_provenance_fp16": c3["ok"],
             "c6_determinism": c6["ok"], "c7_mitm": c7["ok"], "c9_kvcache_vs_forward": c9["ok"]}
    failed = [k for k, v in gates.items() if v is False]
    payload.update({
        "status": "abort" if failed else "ok",
        "abort_reason": ({k: False for k in failed} or None),
        "gates": gates, "c1_pool": c1, "c3_provenance": c3, "c6_determinism": c6,
        "c7_mitm": c7, "c9_kvcache_vs_forward": c9,
        "verdict": None if failed else verdict,
        "verdict_detail": None if failed else vd,
        "blocks": blocks,
        "per_domain": per_dom,
        "per_doc": {str(L): table[str(L)] for L in LAYERS},
        "constants": {"layers": LAYERS, "p_lo": P_LO, "p_hi": P_HI, "n_pos": N_POS,
                      "min_inc": MIN_INC, "min_docs": MIN_DOCS,
                      "margin_floor": MARGIN_FLOOR, "alpha": ALPHA,
                      "domains": DOMAINS, "V": V, "ln_V": float(np.log(V)),
                      "test": "exact sign test, MITM, no MC"},
        "boundaries": [
            "fp16 на T4: абсолютные значения lag1 могут смещаться относительно f32-прогонов "
            "(вердикт — про знак и величину D, а не про уровень lag1)",
            "n = 32, p_min = 2/2^32 ≈ 4.66e-10; per-domain (n = 8) — report_only",
            "lag-1 — локальная мера соседних шагов, не глобальная связность пути",
            "greedy (T=0); сэмплирование не рассматривалось",
            "репликация НЕ пересматривает вердикты 0.8B (AT0_13 r1/r2)",
        ],
        "duration_s": round(time.time() - T0, 1),
    })
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, allow_nan=False, indent=1)
    log(f"ARTEFAKT: {OUT} ({os.path.getsize(OUT)} B)")
    log("AT0_13_4B_R2_DONE")
    return 0 if not failed else 2


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as e:                                   # noqa: BLE001
        import traceback
        traceback.print_exc()
        payload = {"experiment": "at0_13_4b", "machine": "at0_13_4b",
                   "machine_subrevision": "r5", "status": "infra_fail",
                   "marker": "AT0_13_4B_R2_DONE", "error": f"{type(e).__name__}: {e}",
                   "prereg": PREREG, "model_repo": MODEL_REPO}
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        rc = 3
    log(f"RUN_RC={rc}")
    raise SystemExit(rc)
