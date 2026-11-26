#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""AT0_13 r1: динамика на СОБСТВЕННОМ пути модели vs человеческий путь (lag-1 косинус).

ТЗ: docs/dynamic/TZ_AT0_13_own_path.md. Машина at0_13/r1.

Идея: AT0_12 показал, что человеческое продолжение почти не совпадает с greedy-путём
(медиана fidelity 0.035), т.е. сравнивать «путь модели» с человеческим текстом по CE
бессмысленно. Здесь меняется наблюдаемая: структура динамики траектории —
lag1 = mean_t cos(u_t, u_{t-1}), u_t = Δh_t/|Δh_t|, на одних и тех же позициях
(128..254), одних слоях, с точным знаковым нулём по 8 докам.

Стор AT0_12 (hs_g) уже на диске; человеческий путь — 8 teacher-forced forward (~60 с).
Гейты: C1 pool md5, C2 стор/sha, C3 hs[24]@E.T vs logits, C4 нуль vs аналитика,
C5 тождество на совпадающем участке math:0, C6 детерминизм функции.

Маркер: AT0_13_DONE. Артефакт: results/_audit_checks/at0_13_own_path.json.
"""
import hashlib
import json
import os
import time
import traceback

import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from artifact_io import dump_json_atomic  # noqa: E402

MODEL_DIR = "/data/Qwen/Qwen3.5-0.8B"
POOL = "data/pool_exp27b_20261006.json"
A11F = "results/_audit_checks/at0_11f_math_answer.json"
A12 = "results/_audit_checks/at0_12_generation.json"
STORE = "results/_audit_checks/store/at0_12_gen/gen_hs.npz"
OUT = "results/_audit_checks/at0_13_own_path.json"
PREREG = "docs/dynamic/TZ_AT0_13_own_path.md"

DOMAIN = "math"
LAYERS = [6, 12, 18, 19, 22, 23]
L23 = 23
P_LO, P_HI = 128, 255          # позиции 128..254 -> 127 векторов
N_POS = P_HI - P_LO            # 127
MIN_INC = 8                    # минимум инкрементов для участия дока в среднем
MIN_DOCS = 6                   # минимум доков для вердикта
MARGIN_FLOOR = 0.05            # a-priori гейт размера эффекта
MAXDOCS = int(os.environ.get("AT0_13_MAXDOCS", "0")) or None
SMOKE = MAXDOCS is not None

T0 = time.time()
TRACKIO_RUN = None


def log(msg):
    print(msg, flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lag1(H):
    """lag1 = mean_t cos(u_t, u_{t-1}) для H [T, D]; возвращает (val, n_inc, mean_norm).

    t = 1..T-2 в терминах Δ_t = h_{t+1} − h_t (то есть пары соседних инкрементов).
    Инкременты с |Δ| < 1e-9 пропускаются (n_inc публикуется).
    """
    H = np.asarray(H, dtype=np.float64)
    d = np.diff(H, axis=0)                                  # [T-1, D]
    a, b = d[1:], d[:-1]                                    # пары (u_t, u_{t-1})
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    m = (na > 1e-9) & (nb > 1e-9)
    n_inc = int(m.sum())
    if n_inc == 0:
        return None, 0, None
    cos = np.sum(a[m] * b[m], axis=1) / (na[m] * nb[m])
    return float(np.mean(cos)), n_inc, float(na[m].mean())


def sign_null_exact(D):
    """Точный знаковый нуль: перебор всех 2^n векторов s ∈ {±1}^n.

    D: [n] наблюдаемых разностей (own − hum) по докам. Возвращает dict со sd, p99_abs,
    exact two-sided p и числом перестановок.
    """
    D = np.asarray(D, dtype=np.float64)
    n = len(D)
    if n == 0 or n > 16:
        return None
    signs = np.array([[(i >> b) & 1 for b in range(n)] for i in range(2 ** n)], dtype=np.float64)
    signs = 1.0 - 2.0 * signs                               # 0 -> +1, 1 -> -1
    stats = (signs @ D) / n
    sd = float(stats.std(ddof=1))
    p99 = float(np.percentile(np.abs(stats), 99.0))
    obs = float(D.mean())
    p_exact = float(np.mean(np.abs(stats) >= abs(obs) - 1e-15))
    return {"n_perm": int(2 ** n), "null_mean_sd": sd, "null_mean_p99_abs": p99,
            "exact_two_sided_p": p_exact, "obs": obs,
            "sd_theory_signflip": float(np.sqrt((D * D).sum()) / n)}


def main():
    global TRACKIO_RUN
    try:
        from trackio import init as tj_init  # noqa: F401
        import trackio
        TRACKIO_RUN = trackio
    except Exception as e:                                   # trackio не обязателен
        TRACKIO_RUN = None
        log(f"# trackio недоступен: {type(e).__name__}: {e}")

    def track(step, **kw):
        if TRACKIO_RUN is None:
            return
        try:
            if step == 0:
                TRACKIO_RUN.init(project="prism", name="at0_13_own_path_r1", group="EXPERIMENT",
                                 config=dict(kw))
            else:
                TRACKIO_RUN.log(kw, step=step)
        except Exception as e:
            log(f"# trackio log: {type(e).__name__}: {e}")

    import datetime
    track(0, started_at=datetime.datetime.now().isoformat(timespec="seconds"),
          device="cpu", model=MODEL_DIR, log="/tmp/at0_13.log", revision="r1",
          script_sha=sha256_file(os.path.abspath(__file__)), seed=None, smoke=bool(SMOKE))

    log("=== stage: load_pool")
    pool = json.load(open(POOL, encoding="utf-8"))
    ids_all = [[int(t) for t in doc] for doc in pool["input_ids"][DOMAIN]]
    nd = len(ids_all) if MAXDOCS is None else min(MAXDOCS, len(ids_all))
    ids_all = ids_all[:nd]
    S = 256

    # ---------- C1: pool ----------
    a11f = json.load(open(A11F, encoding="utf-8"))
    fp_ref = ((a11f.get("controls") or {}).get("c1_pool") or {}).get("pool_fp")
    # как в AT0_11f: md5 первых 16 токенов, int64 (controls.c1_pool.pool_fp)
    fp_me = [hashlib.md5(np.asarray(d, dtype=np.int64)[:16].tobytes()).hexdigest()[:16]
             for d in ids_all]
    pool_sha = sha256_file(POOL)
    pool_sha_ref = ((a11f.get("sources") or {}).get("pool") or {}).get("sha256")
    c1 = {"nd": nd, "S": S, "pool_fp": fp_me,
          "pool_sha256": pool_sha, "pool_sha256_ref": pool_sha_ref,
          "pool_sha_ok": (pool_sha[:16] == pool_sha_ref) if pool_sha_ref else None,
          "matches_at0_11f": ([fp_me[d] == (fp_ref or {}).get(str(d)) for d in range(len(fp_me))]
                              if fp_ref else None),
          "ok": None}
    ok_len = all(len(d) == S for d in ids_all)
    if not SMOKE:
        c1["ok"] = bool(nd == 8 and ok_len and c1["matches_at0_11f"] is not None
                        and all(c1["matches_at0_11f"]))
    log(f"=== C1 pool: nd={nd} S_ok={ok_len} fp_match={c1['matches_at0_11f']} -> {c1['ok']}")

    # ---------- C2: стор AT0_12 ----------
    a12 = json.load(open(A12, encoding="utf-8"))
    st = np.load(STORE)
    hs_g = st["hs_g"]
    gen_ids = st["gen_ids"]
    sh_me = sha256_file(STORE)
    c2 = {"store": STORE, "sha256": sh_me,
          "sha256_ref": (a12.get("store") or {}).get("sha256"),
          "shapes": {"hs_g": list(hs_g.shape), "gen_ids": list(gen_ids.shape)},
          "layers": [int(x) for x in st["layers"]], "docs": [str(x) for x in st["docs"]],
          "all_finite": bool(np.isfinite(hs_g).all()), "ok": None}
    shape_ok = (list(hs_g.shape) == [8, N_POS, len(LAYERS), 1024]
                and list(gen_ids.shape) == [8, N_POS]
                and c2["layers"] == LAYERS)
    c2["shape_ok"] = bool(shape_ok)
    if not SMOKE:
        c2["ok"] = bool(c2["sha256"] == c2["sha256_ref"] and shape_ok and c2["all_finite"])
    log(f"=== C2 store: sha={sh_me[:16]} ref={(c2['sha256_ref'] or '')[:16]} "
        f"shapes_ok={shape_ok} finite={c2['all_finite']} -> {c2['ok']}")

    # ---------- forward человеческого пути ----------
    log("=== stage: forward_human")
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32,
                                             attn_implementation="eager")
    m.eval()
    E = m.model.embed_tokens.weight.detach().float().cpu().numpy()
    V = int(E.shape[0])
    hs_h = np.full((nd, N_POS, len(LAYERS), 1024), np.nan, dtype=np.float32)
    c3 = {"max_abs_diff": None, "gate": 1e-4, "ok": None}
    for d, ids in enumerate(ids_all):
        with torch.no_grad():
            out = m(input_ids=torch.tensor([ids]), output_hidden_states=True)
        if d == 0:
            H23 = out.hidden_states[24][0].float().cpu().numpy()[:S - 1]
            lg = out.logits[0, :S - 1].float().cpu().numpy()
            diff = float(np.abs(H23 @ E.T - lg).max())
            c3["max_abs_diff"] = diff
            c3["ok"] = (diff <= 1e-4) if not SMOKE else None
            log(f"=== C3 hs[24]@E.T vs logits: {diff:.3e} (gate 1e-4) -> {c3['ok']}")
        for li, L in enumerate(LAYERS):
            hs_h[d, :, li, :] = out.hidden_states[L + 1][0].float().cpu().numpy()[P_LO:P_HI]
        del out
    log(f"# human forward: {nd} доков за {time.time() - T0:.0f}s всего")
    track(int(time.time() - T0), stage="forward_human", stage_s=int(time.time() - T0))

    # ---------- lag1 по слоям/путям ----------
    log("=== stage: lag1")
    table = {}
    for li, L in enumerate(LAYERS):
        rows = []
        for d in range(nd):
            vo, no, nrmo = lag1(hs_g[d, :, li, :])
            vh, nh, nrmh = lag1(hs_h[d, :, li, :])
            insuff = (min(no, nh) < MIN_INC)
            rows.append({"doc": f"{DOMAIN}:{d}", "lag1_own": vo, "lag1_hum": vh,
                         "D": (vo - vh) if (vo is not None and vh is not None) else None,
                         "n_inc_own": no, "n_inc_hum": nh, "insufficient": bool(insuff),
                         "mean_abs_dh_own": nrmo, "mean_abs_dh_hum": nrmh})
        table[str(L)] = rows
    log(f"# lag1 посчитан за {time.time() - T0:.0f}s")
    track(int(time.time() - T0), stage="lag1", stage_s=int(time.time() - T0))

    # ---------- C6: детерминизм функции ----------
    a = lag1(hs_g[0, :, LAYERS.index(L23), :])
    b = lag1(hs_g[0, :, LAYERS.index(L23), :])
    c6 = {"array_equal_on_repeat": bool(a == b), "ok": bool(a == b)}
    log(f"=== C6 детерминизм: {c6['ok']}")

    # ---------- C5: тождество на совпадающем участке math:0 ----------
    fid0 = None
    for rec in (a12.get("fidelity") or {}).get("per_doc", []):
        if rec.get("doc") == f"{DOMAIN}:0":
            fid0 = int(rec["d_first"])
    # C5: тождество на совпадающем участке (одни токены ⇒ одни представления, в пределах
    # fp-шума ядер). Гейт: |Δlag1| ≤ 0.2·MARGIN_FLOOR = 0.01 (fp-шум обязан быть на порядок
    # ниже гейта размера эффекта), плюс отчёт относительного расхождения hs.
    c5 = {"d_first_math0": fid0, "n_inc_common": None,
          "lag1_own_common": {}, "lag1_hum_common": {}, "abs_diff": None, "gate": 0.2 * MARGIN_FLOOR,
          "rel_hs_diff": None, "rule": "|Δlag1| на общем участке ≤ 0.2·margin_floor (fp-шум "
                                       "ядер: KV-cache single-token vs полный forward)", "ok": None}
    if fid0 is not None and fid0 >= MIN_INC + 2:
        # Общий участок: gen[0..fid0-1] == ids[128..127+fid0] — ровно fid0 векторов
        # (позиция 128+fid0 уже РАЗНАЯ: там gen[fid0] != ids[128+fid0]).
        seg_g = hs_g[0, :fid0, :, :]
        seg_h = hs_h[0, :fid0, :, :]
        diffs = []
        for li in range(len(LAYERS)):
            vg, ng, _ = lag1(seg_g[:, li, :])
            vh, nh, _ = lag1(seg_h[:, li, :])
            if vg is not None and vh is not None:
                diffs.append(abs(vg - vh))
                c5["n_inc_common"] = int(min(ng, nh))
                c5["lag1_own_common"][str(LAYERS[li])] = vg
                c5["lag1_hum_common"][str(LAYERS[li])] = vh
        c5["max_abs_diff_all_layers"] = float(max(diffs)) if diffs else None
        c5["abs_diff"] = c5["max_abs_diff_all_layers"]
        sh = seg_h.astype(np.float64)
        sg = seg_g.astype(np.float64)
        den = float(np.abs(sh).mean())
        c5["rel_hs_diff"] = float(np.abs(sg - sh).mean() / den) if den > 0 else None
        c5["rel_hs_rule"] = "mean|hs_g − hs_h| / mean|hs_h| на общем участке (fp-уровень f32)"
        if not SMOKE:
            c5["ok"] = bool(diffs and c5["abs_diff"] <= c5["gate"])
        log(f"=== C5 тождество на общем участке (d_first={fid0}): max|Δlag1|={c5['abs_diff']:.4e} "
            f"rel_hs={c5['rel_hs_diff']:.2e} (gate {c5['gate']}) -> {c5['ok']}")
    else:
        c5["ok"] = None
        c5["skipped"] = True
        log(f"=== C5: skipped (d_first={fid0}, нужно >= {MIN_INC + 2})")

    # ---------- нули/маргины/вердикт ----------
    log("=== stage: nulls")
    blocks = {"D_table": {}, "nulls": {}, "margins": {}}
    for L in LAYERS:
        rows = table[str(L)]
        Ds = [r["D"] for r in rows
              if r["D"] is not None and not r["insufficient"]]
        blocks["D_table"][str(L)] = {"n_docs_used": len(Ds),
                                     "n_docs_insufficient": int(sum(1 for r in rows
                                                                    if r["insufficient"])),
                                     "D_mean": float(np.mean(Ds)) if Ds else None,
                                     "n_D_pos": int(sum(1 for x in Ds if x > 0))}
        nul = sign_null_exact(Ds) if len(Ds) >= 2 else None
        blocks["nulls"][str(L)] = nul
        if nul:
            margin = max(nul["null_mean_p99_abs"], MARGIN_FLOOR)
            blocks["margins"][str(L)] = {"margin": margin,
                                         "floor_used": bool(nul["null_mean_p99_abs"] < MARGIN_FLOOR),
                                         "z": (nul["obs"] / nul["null_mean_sd"]
                                               if nul["null_mean_sd"] > 0 else None)}
    # C4: нуль против аналитики
    c4 = {"per_layer": {}, "gate": [0.75, 1.30], "ok": None}
    ok4 = True
    for L in LAYERS:
        nul = blocks["nulls"][str(L)]
        if not nul:
            continue
        ratio = (nul["null_mean_sd"] / nul["sd_theory_signflip"]
                 if nul["sd_theory_signflip"] > 0 else None)
        c4["per_layer"][str(L)] = {"ratio": ratio, "null_mean_sd": nul["null_mean_sd"],
                                   "sd_theory": nul["sd_theory_signflip"]}
        ok4 = ok4 and (ratio is not None and 0.75 <= ratio <= 1.30)
    if not SMOKE:
        c4["ok"] = bool(ok4 and c4["per_layer"])
    log(f"=== C4 нуль/аналитика: {[(L, round(v['ratio'], 3)) for L, v in c4['per_layer'].items()]} "
        f"-> {c4['ok']}")

    # вердикт по L23
    d23 = blocks["D_table"][str(L23)]
    m23 = blocks["margins"].get(str(L23))
    if d23["D_mean"] is None or m23 is None or d23["n_docs_used"] < MIN_DOCS:
        verdict = "NOT_TESTABLE"
        verdict_detail = {"reason": "нет данных/мало доков", "n_docs_used": d23["n_docs_used"]}
    else:
        dm = d23["D_mean"]
        if dm > m23["margin"]:
            verdict = "OWN_SMOOTHER"
        elif dm < -m23["margin"]:
            verdict = "OWN_ROUGHER"
        else:
            verdict = "NO_DIFF"
        verdict_detail = {"D_mean_L23": dm, "margin_L23": m23["margin"],
                          "z_L23": m23["z"], "n_docs_used": d23["n_docs_used"],
                          "n_D_pos": d23["n_D_pos"],
                          "p_exact_two_sided": blocks["nulls"][str(L23)]["exact_two_sided_p"],
                          "verdict_layer": "L23 (первичный)", "rule":
                          "OWN_SMOOTHER если Δ̄(L23) > margin(L23); OWN_ROUGHER если "
                          "Δ̄ < −margin; иначе NO_DIFF; margin = max(p99_abs, 0.05)"}
    log(f"=== VERDICT: {verdict} {json.dumps(verdict_detail, ensure_ascii=False)[:220]}")

    # ---------- вторичные (report-only) ----------
    log("=== stage: secondary")
    fid = {rec["doc"]: rec["fidelity"] for rec in
           (a12.get("fidelity") or {}).get("per_doc", [])} if a12 else {}
    rep = []
    for d in range(nd):
        g = gen_ids[d]
        big = [(int(g[i]), int(g[i + 1])) for i in range(len(g) - 1)]
        rep.append(1.0 - len(set(big)) / len(big) if big else None)
    Ds23 = [r["D"] for r in table[str(L23)]]
    corr_fid = corr_rep = None
    try:
        Dv = np.array([x for x in Ds23], dtype=np.float64)
        Fv = np.array([fid.get(f"{DOMAIN}:{d}", np.nan) for d in range(nd)], dtype=np.float64)
        Rv = np.array([x if x is not None else np.nan for x in rep], dtype=np.float64)
        okf = np.isfinite(Dv) & np.isfinite(Fv)
        okr = np.isfinite(Dv) & np.isfinite(Rv)
        if okf.sum() >= 3:
            corr_fid = float(np.corrcoef(Dv[okf], Fv[okf])[0, 1])
        if okr.sum() >= 3:
            corr_rep = float(np.corrcoef(Dv[okr], Rv[okr])[0, 1])
    except Exception as e:
        log(f"# secondary corr: {type(e).__name__}: {e}")
    secondary = {"rep_ratio_own": {f"{DOMAIN}:{d}": rep[d] for d in range(nd)},
                 "corr_D_L23_vs_fidelity": corr_fid,
                 "corr_D_L23_vs_rep_ratio": corr_rep,
                 "n_docs": nd, "note": "n=8: корреляции только отчёт, без выводов"}
    log(f"# secondary: corr(D,fid)={corr_fid} corr(D,rep)={corr_rep}")

    # ---------- итог ----------
    gates = {"c1_pool": c1["ok"], "c2_store": c2["ok"], "c3_provenance": c3["ok"],
             "c4_null_scale": c4["ok"], "c5_identity": c5["ok"], "c6_determinism": c6["ok"]}
    failed = [k for k, v in gates.items() if v is False]
    payload = {
        "experiment": "at0_13_own_path", "machine": "at0_13", "machine_subrevision": "r1",
        "marker": "AT0_13_DONE", "smoke": bool(SMOKE),
        "status": "ok" if not failed else "abort",
        "abort_reason": ({k: False for k in failed} or None),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "prereg": {"path": PREREG, "sha256": sha256_file(PREREG)},
        "gates": gates,
        "c1_pool": c1, "c2_store": c2, "c3_provenance": c3, "c4_null_scale": c4,
        "c5_identity": c5, "c6_determinism": c6,
        "verdict": None if (SMOKE or failed) else verdict,
        "verdict_detail": None if (SMOKE or failed) else verdict_detail,
        "verdict_shadow_smoke": verdict if SMOKE else None,
        "blocks": blocks,
        "per_doc": {str(L): table[str(L)] for L in LAYERS},
        "secondary": secondary,
        "sources": {"pool": POOL, "a11f": A11F, "a12": A12, "store": STORE,
                    "pool_sha256": sha256_file(POOL)},
        "constants": {"layers": LAYERS, "p_lo": P_LO, "p_hi": P_HI, "n_pos": N_POS,
                      "min_inc": MIN_INC, "min_docs": MIN_DOCS,
                      "margin_floor": MARGIN_FLOOR, "V": V,
                      "ln_V": float(np.log(V))},
        "duration_s": round(time.time() - T0, 1),
        "boundaries": [
            "один домен (math) и одна модель; собственный путь — greedy (T=0)",
            "конфаундер дегенерации: 'глаже' может значить вырождение (rep_ratio в secondary)",
            "lag-1 коснус — локальная мера соседних шагов, не глобальная связность пути",
            "сравнение текстов разного содержания: это НЕ мера правильности",
            "n=8 доков: минимальный достижимый точный двусторонний p = 2/256 = 0.0078",
        ],
        "trackio": {"ok": TRACKIO_RUN is not None},
    }
    track(int(time.time() - T0), stage="done", status=payload["status"],
          verdict=payload["verdict"])
    if TRACKIO_RUN is not None:
        try:
            TRACKIO_RUN.finish()
        except Exception:
            pass
    dump_json_atomic(payload, OUT, indent=1)
    log(f"ARTEFAKT: {os.path.abspath(OUT)} ({os.path.getsize(OUT)} B)")
    log("AT0_13_DONE")
    return 0 if not failed else 2


if __name__ == "__main__":
    try:
        rc = main()
    except Exception:
        traceback.print_exc()
        rc = 3
    log(f"RUN_RC={rc}")
    raise SystemExit(rc)
