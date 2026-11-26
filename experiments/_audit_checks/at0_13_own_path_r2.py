#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""AT0_13 r2: динамика собственного пути vs человеческого, n = 32 дока, ТОЧНЫЙ тест.

ТЗ: docs/dynamic/TZ_AT0_12_r3_AT0_13_r2.md §3. Машина at0_13/r2.
Предшественник: r1 (docs/AT0_13_own_path.md; n = 8, перебор 2^8 = 256, p_min = 0.0078).

Отличия от r1 (только данные и разрешение теста; наблюдаемая и правило те же):
  * 32 дока (wiki/math/code/chat × 8) вместо 8 math; собственный путь — стор AT0_12 r3;
  * точный знаковый тест при n = 32 через meet-in-the-middle (2^16 + 2^16 частичных сумм),
    p и p99 считаются ТОЧНО (без Монте-Карло); p_min = 2/2^32 ≈ 4.66e-10;
  * множественность: Holm по 6 слоям (семейная α = 0.05), первичный слой L23;
  * per-domain таблицы (8 доков, перебор 2^8) — report_only;
  * гейт C7: MITM на math-подмножестве обязан совпасть с перебором 2^8 и с p r1.

Гейты: C1 pool, C2 стор r3 (sha + форму), C2b math-срез стора r3 == стор r2, C3 провенанс
hs[24]@E.T vs logits, C4 нуль/аналитика, C5 тождество на общем участке, C6 детерминизм,
C7 MITM == перебор. Нарушение ⇒ abort, вердиктов нет.

Маркер: AT0_13_R2_DONE. Артефакт: results/_audit_checks/at0_13_own_path_r2.json.
Смоук: AT0_13_MAXDOCS=8 (math-подмножество) → status SMOKE, маркер SMOKE_AT0_13_R2_DONE.
"""
import hashlib
import json
import os
import sys
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from artifact_io import dump_json_atomic  # noqa: E402

MODEL_DIR = "/data/Qwen/Qwen3.5-0.8B"
POOL = "data/pool_exp27b_20261006.json"
A11F = "results/_audit_checks/at0_11f_math_answer.json"
A12_R2 = "results/_audit_checks/at0_12_generation.json"
A12_R3 = "results/_audit_checks/at0_12_generation_r3.json"
STORE_R3 = "results/_audit_checks/store/at0_12_gen_r3/gen_hs.npz"
STORE_R2 = "results/_audit_checks/store/at0_12_gen/gen_hs.npz"
OUT_FULL = "results/_audit_checks/at0_13_own_path_r2.json"
# смоук (AT0_13_MAXDOCS — доков НА ДОМЕН) не перезаписывает путь полного прогона
OUT_SMOKE = "results/_audit_checks/at0_13_own_path_r2_smoke.json"
PREREG = "docs/dynamic/TZ_AT0_12_r3_AT0_13_r2.md"

DOMAINS = [d.strip() for d in os.environ.get("AT0_13_DOMAINS",
                                             "wiki,math,code,chat").split(",") if d.strip()]
LAYERS = [6, 12, 18, 19, 22, 23]
L23 = 23
P_LO, P_HI = 128, 255
N_POS = P_HI - P_LO
MIN_INC = 8
MIN_DOCS = 6
MARGIN_FLOOR = 0.05
ALPHA = 0.05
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
    """lag1 = mean_t cos(u_t, u_{t-1}) для H [T, D]; (val, n_inc, mean_norm). Как r1."""
    H = np.asarray(H, dtype=np.float64)
    d = np.diff(H, axis=0)
    a, b = d[1:], d[:-1]
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    m = (na > 1e-9) & (nb > 1e-9)
    n_inc = int(m.sum())
    if n_inc == 0:
        return None, 0, None
    cos = np.sum(a[m] * b[m], axis=1) / (na[m] * nb[m])
    return float(np.mean(cos)), n_inc, float(na[m].mean())


def _signed_sums(x):
    """Все 2^len(x) сумм Σ s_i x_i (s ∈ {±1}^n) — вектор длины 2^n."""
    n = len(x)
    s = np.zeros(2 ** n, dtype=np.float64)
    for i in range(n):
        bit = ((np.arange(2 ** n) >> i) & 1).astype(np.float64)
        s += (1.0 - 2.0 * bit) * x[i]
    return s


def sign_test_exact_enum(D):
    """Полный перебор 2^n (n ≤ 16) — эталон для валидации MITM (C7)."""
    D = np.asarray(D, dtype=np.float64)
    n = len(D)
    stats = _signed_sums(D) / n
    obs = float(D.mean())
    # ТОЧНО семантика r1 (docs: «p = mean(|stats| >= |obs| − 1e-15)»)
    n_ge = int(np.sum(np.abs(stats) >= abs(obs) - 1e-15))
    p = float(n_ge) / float(2 ** n)
    av = np.sort(np.abs(stats))
    k_min = int(np.floor(0.01 * len(av))) + 1
    p99 = float(av[-k_min])          # точный квантиль: max v, при котором P(|X| ≥ v) > 0.01
    return {"n_perm": int(2 ** n), "n": int(n), "obs": obs,
            "n_ge_abs_obs": n_ge,
            "null_mean_sd": float(stats.std(ddof=1)),
            "null_mean_p99_abs": p99,
            "exact_two_sided_p": p,
            "sd_theory_signflip": float(np.sqrt((D * D).sum()) / n)}


def sign_test_exact_mitm(D):
    """ТОЧНЫЙ знаковый тест при n ≤ 32: meet-in-the-middle, без Монте-Карло.

    |D̄(s)| ≥ |obs|  ⇔  |Σ s_i D_i| ≥ n·|obs| =: T.
    Частичные суммы половин (2^16 каждая) сортируются; число пар с |a+b| ≥ T считается
    двумя searchsorted на каждое a. p99(|D̄|) — бисекцией по T (тоже точно).
    """
    D = np.asarray(D, dtype=np.float64)
    n = len(D)
    if n > 32:
        raise ValueError(f"MITM: n={n} > 32 не поддержано")
    h = n // 2
    A = _signed_sums(D[:h])
    B = np.sort(_signed_sums(D[h:]))
    total = float(2 ** n)
    obs = float(D.mean())

    # допуск = n·1e-15 (r1-эпсилон на среднем) + 1 ulp(|T|) на порядок сложений
    TOL = n * 1e-15 + 2.220446049250313e-16 * max(1.0, n * float(np.abs(D).max()))

    def count_ge(T):
        """Число пар с |a+b| ≥ T (допуск TOL — r1-семантика + ulp-защита)."""
        c = np.searchsorted(B, -T - A + TOL, side="right")
        c = c + (len(B) - np.searchsorted(B, T - A - TOL, side="left"))
        return int(c.sum())

    T_obs = n * abs(obs)
    if T_obs <= TOL:                     # |D̄| ≈ 0: под нулём это максимум массы
        n_ge, p = int(total), 1.0
    else:
        n_ge = min(count_ge(T_obs), int(total))
        p = float(n_ge) / total

    # точный p99(|D̄|): минимальный T, при котором P(|D̄| ≥ T) ≤ 0.01
    lo, hi = 0.0, n * float(np.abs(D).sum())
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if count_ge(mid) / total > 0.01:
            lo = mid
        else:
            hi = mid
    return {"n_perm": int(2 ** n), "n": int(n), "obs": obs,
            "exact_two_sided_p": p, "n_ge_abs_obs": int(n_ge),
            "null_mean_p99_abs": float(hi) / n,
            "sd_theory_signflip": float(np.sqrt((D * D).sum()) / n),
            "method": "mitm_exact", "bisect_iters": 80}


def holm(pvals):
    """Holm: p_adj по индексам входа. pvals: dict key -> p (None допускается)."""
    items = [(k, v) for k, v in pvals.items() if v is not None]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    out, prev = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        prev = max(prev, adj)
        out[k] = prev
    return out


def main():
    global TRACKIO_RUN
    try:
        import trackio
        TRACKIO_RUN = trackio
    except Exception as e:                                   # noqa: BLE001
        TRACKIO_RUN = None
        log(f"# trackio недоступен: {type(e).__name__}: {e}")

    def track(step, **kw):
        if TRACKIO_RUN is None:
            return
        try:
            if step == 0:
                TRACKIO_RUN.init(project="prism", name="at0_13_own_path_r2",
                                 group="EXPERIMENT", config=dict(kw))
            else:
                TRACKIO_RUN.log(kw, step=step)
        except Exception as e:                               # noqa: BLE001
            log(f"# trackio log: {type(e).__name__}: {e}")

    import datetime
    track(0, started_at=datetime.datetime.now().isoformat(timespec="seconds"),
          device="cpu", model=MODEL_DIR, log="/tmp/at0_13_r2.log", revision="r2",
          script_sha=sha256_file(os.path.abspath(__file__)), seed=None, smoke=bool(SMOKE))

    # ---------- пул и стор ----------
    log("=== stage: load")
    pool = json.load(open(POOL, encoding="utf-8"))
    entries = []
    for dom in DOMAINS:
        for i, doc in enumerate(pool["input_ids"][dom][:MAXDOCS]):
            entries.append((dom, i, [int(t) for t in doc]))
    tags = [f"{d}:{i}" for d, i, _ in entries]
    ids_all = [e[2] for e in entries]
    nd = len(ids_all)
    dom_pos = {}
    for k, (d, _, _) in enumerate(entries):
        dom_pos.setdefault(d, []).append(k)
    log(f"# pool: {nd} доков { {d: len(v) for d, v in dom_pos.items()} }")

    a12r3 = json.load(open(A12_R3, encoding="utf-8"))
    a12r2 = json.load(open(A12_R2, encoding="utf-8"))
    a11f = json.load(open(A11F, encoding="utf-8"))
    st = np.load(STORE_R3)
    hs_g = st["hs_g"]
    gen_ids = st["gen_ids"]
    store_docs = [str(x) for x in st["docs"]]
    sh_me = sha256_file(STORE_R3)
    ref_sha = (a12r3.get("store") or {}).get("sha256")

    # ---------- C1: пул ----------
    fp_me = [hashlib.md5(np.asarray(d, dtype=np.int64)[:16].tobytes()).hexdigest()[:16]
             for d in ids_all]
    pool_sha = sha256_file(POOL)
    pool_ref = ((a11f.get("sources") or {}).get("pool") or {}).get("sha256")
    c1 = {"nd": nd, "S": 256, "pool_fp": fp_me, "pool_sha256": pool_sha,
          "pool_sha256_ref": pool_ref,
          "pool_sha_ok": (pool_sha[:16] == pool_ref[:16]) if pool_ref else None,
          "docs_tags": tags, "lens_ok": all(len(d) == 256 for d in ids_all),
          "ok": None}
    if not SMOKE:
        c1["ok"] = bool(nd == 8 * len(DOMAINS) and c1["lens_ok"] and c1["pool_sha_ok"])

    # ---------- C2: стор r3 ----------
    c2 = {"store": STORE_R3, "sha256": sh_me, "sha256_ref": ref_sha,
          "shapes": {"hs_g": list(hs_g.shape), "gen_ids": list(gen_ids.shape)},
          "layers": [int(x) for x in st["layers"]], "docs_match": store_docs == tags,
          "domains": [str(x) for x in st["domains"]],
          "all_finite": bool(np.isfinite(hs_g).all()), "ok": None}
    shape_ok = (list(hs_g.shape) == [nd, N_POS, len(LAYERS), 1024]
                and list(gen_ids.shape) == [nd, N_POS]
                and c2["layers"] == LAYERS)
    c2["shape_ok"] = bool(shape_ok)
    if not SMOKE:
        c2["ok"] = bool(sh_me == ref_sha and shape_ok and c2["all_finite"]
                        and c2["docs_match"])
    log(f"=== C2: sha={sh_me[:16]} ref={(ref_sha or '')[:16]} shapes_ok={shape_ok} "
        f"docs_match={c2['docs_match']} -> {c2['ok']}")

    # ---------- C2b: math-срез стора r3 == стор r2 (арифметика машины не съехала) ----------
    c2b = {"ok": None, "max_abs_diff": None}
    if os.path.exists(STORE_R2) and "math" in dom_pos and len(dom_pos["math"]) == 8:
        z2 = np.load(STORE_R2)
        h2 = z2["hs_g"]
        mi = dom_pos["math"]
        c2b["max_abs_diff"] = float(np.abs(hs_g[mi].astype(np.float64)
                                          - h2.astype(np.float64)).max())
        c2b["gen_ids_equal"] = bool(np.array_equal(gen_ids[mi], z2["gen_ids"]))
        c2b["gate"] = 1e-5
        c2b["ok"] = bool(c2b["max_abs_diff"] <= 1e-5 and c2b["gen_ids_equal"])
        log(f"=== C2b math-срез vs стор r2: max|Δhs|={c2b['max_abs_diff']:.3e} "
            f"gen_ids_equal={c2b['gen_ids_equal']} -> {c2b['ok']}")

    # ---------- forward человеческого пути ----------
    log("=== stage: forward_human")
    import torch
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
        diff = float(np.abs(out.hidden_states[24][0].float().cpu().numpy()[:256 - 1] @ E.T
                            - out.logits[0, :256 - 1].float().cpu().numpy()).max())
        c3["max_abs_diff"] = max(c3["max_abs_diff"] or 0.0, diff)
        for li, L in enumerate(LAYERS):
            hs_h[d, :, li, :] = out.hidden_states[L + 1][0].float().cpu().numpy()[P_LO:P_HI]
        del out
        if (d + 1) % 8 == 0:
            log(f"# forward {d + 1}/{nd} ({time.time() - T0:.0f}s)")
    c3["ok"] = (c3["max_abs_diff"] <= c3["gate"]) if not SMOKE else None
    log(f"=== C3 hs[24]@E.T vs logits: {c3['max_abs_diff']:.3e} -> {c3['ok']}")

    # ---------- стор человеческого пути (для disk-only реанализа: lag-k, straightness) ----------
    STORE_HUM_DIR = "results/_audit_checks/store/at0_13_hum_r2"
    os.makedirs(STORE_HUM_DIR, exist_ok=True)
    hum_path = os.path.join(STORE_HUM_DIR, "hs_h" + ("_smoke" if SMOKE else "") + ".npz")
    np.savez(hum_path, hs_h=hs_h.astype(np.float32),
             layers=np.asarray(LAYERS, dtype=np.int32), docs=np.asarray(tags))
    hum_sha = sha256_file(hum_path)
    log(f"# стор человеческого пути: {hum_path} sha={hum_sha[:16]} "
        f"({os.path.getsize(hum_path) / 1e6:.1f} MB)")
    track(int(time.time() - T0), stage="forward_human", stage_s=int(time.time() - T0))

    # ---------- lag1 ----------
    log("=== stage: lag1")
    table = {}
    for L in LAYERS:
        li = LAYERS.index(L)
        rows = []
        for d in range(nd):
            vo, no, _ = lag1(hs_g[d, :, li, :])
            vh, nh, _ = lag1(hs_h[d, :, li, :])
            rows.append({"doc": tags[d], "lag1_own": vo, "lag1_hum": vh,
                         "D": (vo - vh) if (vo is not None and vh is not None) else None,
                         "n_inc_own": no, "n_inc_hum": nh,
                         "insufficient": bool(min(no, nh) < MIN_INC)})
        table[str(L)] = rows
    track(int(time.time() - T0), stage="lag1", stage_s=int(time.time() - T0))

    # ---------- C6 детерминизм функции ----------
    a_ = lag1(hs_g[0, :, LAYERS.index(L23), :])
    b_ = lag1(hs_g[0, :, LAYERS.index(L23), :])
    c6 = {"array_equal_on_repeat": bool(a_ == b_), "ok": bool(a_ == b_)}

    # ---------- C5 тождество на общем участке ----------
    fid = {}
    for rec in (a12r3.get("fidelity") or {}).get("per_doc", []):
        if rec.get("doc") in tags:
            fid[rec["doc"]] = int(rec["d_first"])
    c5 = {"gate": 0.2 * MARGIN_FLOOR, "per_doc": {}, "ok": None,
          "rule": "для доков с d_first ≥ MIN_INC+2: max_L |lag1_own − lag1_hum| на общем "
                  "участке ≤ 0.01 (fp-шум ядер KV-cache vs полный forward)"}
    diffs = []
    for d, t in enumerate(tags):
        df = fid.get(t)
        if df is None or df < MIN_INC + 2:
            continue
        seg_g = hs_g[d, :df, :, :]
        seg_h = hs_h[d, :df, :, :]
        dd = []
        for li in range(len(LAYERS)):
            vg, ng, _ = lag1(seg_g[:, li, :])
            vh, nh, _ = lag1(seg_h[:, li, :])
            if vg is not None and vh is not None:
                dd.append(abs(vg - vh))
        if dd:
            c5["per_doc"][t] = {"d_first": df, "max_abs_diff": float(max(dd))}
            diffs.append(float(max(dd)))
    c5["n_docs_checked"] = len(diffs)
    c5["max_abs_diff"] = float(max(diffs)) if diffs else None
    if not SMOKE:
        c5["ok"] = bool(diffs and c5["max_abs_diff"] <= c5["gate"])
    log(f"=== C5: доков с общим участком {len(diffs)}, max|Δlag1|={c5['max_abs_diff']} "
        f"-> {c5['ok']}")

    # ---------- C7: MITM == перебор (math-подмножество, 2^8) ----------
    c7 = {"ok": None, "per_layer": {}}
    mi = dom_pos.get("math", [])
    if len(mi) == 8:
        Dm = {L: [table[str(L)][d]["D"] for d in mi
                  if table[str(L)][d]["D"] is not None
                  and not table[str(L)][d]["insufficient"]] for L in LAYERS}
        ok = True
        for L in LAYERS:
            if len(Dm[L]) < 2:
                continue
            e = sign_test_exact_enum(Dm[L])
            t = sign_test_exact_mitm(Dm[L])
            same_p = abs(e["exact_two_sided_p"] - t["exact_two_sided_p"]) <= 1e-12
            same_counts = bool(e["n_ge_abs_obs"] == t["n_ge_abs_obs"])
            rec = {"enum_p": e["exact_two_sided_p"], "mitm_p": t["exact_two_sided_p"],
                   "equal_p": bool(same_p), "equal_counts": same_counts,
                   "enum_p99": e["null_mean_p99_abs"],
                   "mitm_p99": t["null_mean_p99_abs"],
                   "p99_abs_diff": abs(e["null_mean_p99_abs"] - t["null_mean_p99_abs"])}
            c7["per_layer"][str(L)] = rec
            ok = ok and same_p and same_counts
        # сверка с r1 (math, 8 доков): опубликованные p
        r1 = json.load(open("results/_audit_checks/at0_13_own_path.json", encoding="utf-8"))
        p1 = {str(L): (r1["blocks"]["nulls"][str(L)] or {}).get("exact_two_sided_p")
              for L in LAYERS}
        c7["r1_p"] = p1
        c7["vs_r1"] = {str(L): {"r2_p": c7["per_layer"].get(str(L), {}).get("mitm_p"),
                                "r1_p": p1[str(L)],
                                "abs_diff": (abs(c7["per_layer"][str(L)]["mitm_p"] - p1[str(L)])
                                             if (str(L) in c7["per_layer"] and p1[str(L)] is not None)
                                             else None)}
                       for L in LAYERS}
        c7["r1_max_abs_diff"] = max((v["abs_diff"] or 0.0) for v in c7["vs_r1"].values())
        # C7 — контрольный гейт САМОГО C7-режима (смоук): оценивается всегда при 8 math-доках
        c7["ok"] = bool(ok and c7["r1_max_abs_diff"] <= 1e-12)
        log(f"=== C7 MITM==enum: ok={ok}, vs r1 max|Δp|={c7['r1_max_abs_diff']:.3e} "
            f"-> {c7['ok']}")

    # ---------- нули, Holm, вердикт ----------
    log("=== stage: nulls")
    blocks = {"D_table": {}, "nulls": {}, "margins": {}}
    for L in LAYERS:
        rows = table[str(L)]
        Ds = [r["D"] for r in rows if r["D"] is not None and not r["insufficient"]]
        blocks["D_table"][str(L)] = {"n_docs_used": len(Ds),
                                     "n_docs_insufficient": int(sum(1 for r in rows
                                                                    if r["insufficient"])),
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

    # ---------- C4: само-тест МАШИНЫ теста (MITM vs перебор), не данных ----------
    # Для знакового нуля Var = ΣD²/n² ТОЧНО (независимые s_i) ⇒ сверять sd с «аналитикой»
    # бессмысленно; проверяем саму реализацию: на n = 10/12/16 точный p и p99 MITM обязаны
    # совпасть с полным перебором (это и есть designed-сценарий нового кода).
    rng = np.random.default_rng(20261126)
    c4 = {"per_layer": {}, "gate": [0.75, 1.30], "ok": None, "self_test": {}}
    ok4 = True
    for trial_n in (10, 12, 16):
        D = rng.normal(0.0, 1.0, size=trial_n)
        D = D - D.mean() + (0.0 if trial_n == 10 else 0.03)   # вкл. вырожденный |D̄|≈0
        e = sign_test_exact_enum(D)
        t = sign_test_exact_mitm(D)
        rec = {"n": trial_n, "enum_p": e["exact_two_sided_p"],
               "mitm_p": t["exact_two_sided_p"],
               "equal_p": bool(abs(e["exact_two_sided_p"] - t["exact_two_sided_p"]) <= 1e-12),
               "equal_counts": bool(e["n_ge_abs_obs"] == t["n_ge_abs_obs"]),
               "p99_diff": abs(e["null_mean_p99_abs"] - t["null_mean_p99_abs"])}
        rec["p99_tol"] = 1e-9 * max(1.0, e["null_mean_p99_abs"])
        rec["ok"] = bool(rec["equal_p"] and rec["equal_counts"]
                         and rec["p99_diff"] <= rec["p99_tol"])
        c4["self_test"][str(trial_n)] = rec
        ok4 = ok4 and rec["ok"]
    for L in LAYERS:
        nul = blocks["nulls"][str(L)]
        if not nul:
            continue
        c4["per_layer"][str(L)] = {"sd_theory": nul["sd_theory_signflip"],
                                   "p99_abs": nul["null_mean_p99_abs"],
                                   "n_docs": nul["n"]}
        ok4 = ok4 and (nul["sd_theory_signflip"] > 0)
    c4["rule"] = ("само-тест: MITM == полный перебор (p точно, счётчики целочисленно, "
                  "p99 до 1e-9) на n = 10/12/16; для n = 32 sd берётся аналитически "
                  "(Var = ΣD²/n² — точная формула для независимых s_i)")
    c4["ok"] = bool(ok4 and c4["per_layer"]) if not SMOKE else None
    log(f"=== C4 само-тест MITM: {[(k, v['ok']) for k, v in c4['self_test'].items()]} -> {c4['ok']}")

    pvals = {str(L): (blocks["nulls"][str(L)] or {}).get("exact_two_sided_p") for L in LAYERS}
    padj = holm(pvals)
    blocks["p_holm"] = padj
    blocks["alpha"] = ALPHA

    d23 = blocks["D_table"][str(L23)]
    m23 = blocks["margins"].get(str(L23))
    if d23["D_mean"] is None or m23 is None or d23["n_docs_used"] < MIN_DOCS:
        verdict = "NOT_TESTABLE"
        vd = {"reason": "нет данных/мало доков", "n_docs_used": d23["n_docs_used"]}
    else:
        dm = d23["D_mean"]
        p_holm = padj.get(str(L23))
        sig = (p_holm is not None and p_holm < ALPHA and abs(dm) >= m23["margin"])
        if sig and dm > 0:
            verdict = "OWN_SMOOTHER"
        elif sig and dm < 0:
            verdict = "OWN_ROUGHER"
        else:
            verdict = "NO_DIFF"
        vd = {"D_mean_L23": dm, "margin_L23": m23["margin"], "z_L23": m23["z"],
              "p_exact_L23": pvals[str(L23)], "p_holm_L23": p_holm,
              "n_docs_used": d23["n_docs_used"], "n_D_pos": d23["n_D_pos"],
              "alpha": ALPHA, "holm_family": [str(L) for L in LAYERS],
              "p_min_resolution": 2.0 / 2 ** 32,
              "rule": ("NO_DIFF если p_holm(L23) ≥ 0.05 или |Δ̄| < margin; иначе "
                       "OWN_SMOOTHER/OWN_ROUGHER по знаку (ТЗ §3.3)")}
    log(f"=== VERDICT: {verdict} {json.dumps(vd, ensure_ascii=False)[:300]}")

    # ---------- per-domain (report_only, перебор 2^8) ----------
    per_dom = {}
    for dom, pos in dom_pos.items():
        drec = {}
        for L in LAYERS:
            Ds = [table[str(L)][d]["D"] for d in pos
                  if table[str(L)][d]["D"] is not None
                  and not table[str(L)][d]["insufficient"]]
            if len(Ds) < 2:
                drec[str(L)] = {"n_docs": len(Ds)}
                continue
            e = sign_test_exact_enum(Ds)
            drec[str(L)] = {"n_docs": e["n"], "D_mean": e["obs"],
                             "p_exact": e["exact_two_sided_p"],
                             "margin": max(e["null_mean_p99_abs"], MARGIN_FLOOR),
                             "n_D_pos": int(sum(1 for x in Ds if x > 0))}
        per_dom[dom] = drec
    log(f"# per-domain готово")

    # ---------- secondary: rep_ratio / fidelity (n = 32) ----------
    fid_all = {rec["doc"]: rec["fidelity"]
               for rec in (a12r3.get("fidelity") or {}).get("per_doc", [])}
    rep = {}
    for d, t in enumerate(tags):
        g = gen_ids[d]
        big = [(int(g[i]), int(g[i + 1])) for i in range(len(g) - 1)]
        rep[t] = 1.0 - len(set(big)) / len(big) if big else None
    Ds23 = [r["D"] for r in table[str(L23)]]
    Dv = np.array([np.nan if x is None else x for x in Ds23], dtype=np.float64)
    Fv = np.array([fid_all.get(t, np.nan) for t in tags], dtype=np.float64)
    Rv = np.array([np.nan if rep[t] is None else rep[t] for t in tags], dtype=np.float64)
    corr = {}
    okf = np.isfinite(Dv) & np.isfinite(Fv)
    okr = np.isfinite(Dv) & np.isfinite(Rv)
    if okf.sum() >= 3:
        corr["corr_D_L23_vs_fidelity"] = float(np.corrcoef(Dv[okf], Fv[okf])[0, 1])
    if okr.sum() >= 3:
        corr["corr_D_L23_vs_rep_ratio"] = float(np.corrcoef(Dv[okr], Rv[okr])[0, 1])
    secondary = {"rep_ratio_own": rep, "n_docs": nd, **corr,
                 "note": ("n = 32: корреляции — отчёт; значимость не тестируется "
                          "(плотная зависимость доков внутри домена)")}

    # ---------- итог ----------
    gates = {"c1_pool": c1["ok"], "c2_store": c2["ok"], "c2b_math_slice": c2b["ok"],
             "c3_provenance": c3["ok"], "c4_null_scale": c4["ok"],
             "c5_identity": c5["ok"], "c6_determinism": c6["ok"], "c7_mitm": c7["ok"]}
    failed = [k for k, v in gates.items() if v is False]
    payload = {
        "experiment": "at0_13_own_path", "machine": "at0_13", "machine_subrevision": "r2",
        "marker": ("SMOKE_AT0_13_R2_DONE" if SMOKE else "AT0_13_R2_DONE"),
        "smoke": bool(SMOKE),
        "status": "abort" if failed else ("SMOKE" if SMOKE else "ok"),
        "abort_reason": ({k: False for k in failed} or None),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "prereg": {"path": PREREG, "sha256": sha256_file(PREREG)},
        "gates": gates,
        "c1_pool": c1, "c2_store": c2, "c2b_math_slice": c2b, "c3_provenance": c3,
        "c4_null_scale": c4, "c5_identity": c5, "c6_determinism": c6, "c7_mitm": c7,
        "verdict": None if (SMOKE or failed) else verdict,
        "verdict_detail": None if (SMOKE or failed) else vd,
        "verdict_shadow_smoke": verdict if SMOKE else None,
        "blocks": blocks,
        "per_domain": per_dom,
        "per_doc": {str(L): table[str(L)] for L in LAYERS},
        "secondary": secondary,
        "human_store": {"path": hum_path, "sha256": hum_sha,
                        "bytes": int(os.path.getsize(hum_path))},
        "sources": {"pool": POOL, "a11f": A11F, "a12_r2": A12_R2, "a12_r3": A12_R3,
                    "smoke_note": (f"AT0_13_MAXDOCS={MAXDOCS} (доков на домен; всего {nd})"
                                   if SMOKE else None),
                    "store_r3": STORE_R3, "store_r3_sha256": sh_me,
                    "a12_r3_sha256": sha256_file(A12_R3) if os.path.exists(A12_R3) else None,
                    "pool_sha256": pool_sha},
        "constants": {"layers": LAYERS, "p_lo": P_LO, "p_hi": P_HI, "n_pos": N_POS,
                      "min_inc": MIN_INC, "min_docs": MIN_DOCS, "margin_floor": MARGIN_FLOOR,
                      "alpha": ALPHA, "domains": DOMAINS, "V": V,
                      "ln_V": float(np.log(V)), "test": "exact sign test, MITM, no MC"},
        "duration_s": round(time.time() - T0, 1),
        "boundaries": [
            "две модели не проверено: только Qwen3.5-0.8B (кросс-модель — отдельная машина)",
            "lag-1 — локальная мера соседних шагов, не глобальная связность пути",
            "сравнение текстов разного содержания: это НЕ мера правильности",
            "n = 32: p_min = 2/2^32 ≈ 4.66e-10; per-domain (n = 8) — report_only",
            "собственный путь — greedy (T=0); сэмплирование не рассматривалось",
            "конфаундер дегенерации: rep_ratio в secondary, корреляции без значимости",
        ],
        "trackio": {"ok": TRACKIO_RUN is not None},
    }
    track(int(time.time() - T0), stage="done", status=payload["status"],
          verdict=payload["verdict"])
    if TRACKIO_RUN is not None:
        try:
            TRACKIO_RUN.finish()
        except Exception:                                    # noqa: BLE001
            pass
    OUT = OUT_SMOKE if SMOKE else OUT_FULL
    dump_json_atomic(payload, OUT, indent=1)
    log(f"ARTEFAKT: {os.path.abspath(OUT)} ({os.path.getsize(OUT)} B)")
    log("SMOKE_AT0_13_R2_DONE" if SMOKE else "AT0_13_R2_DONE")
    return 0 if not failed else 2


if __name__ == "__main__":
    try:
        rc = main()
    except Exception:
        traceback.print_exc()
        rc = 3
    log(f"RUN_RC={rc}")
    raise SystemExit(rc)
