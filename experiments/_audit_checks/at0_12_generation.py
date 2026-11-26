"""AT0_12 r1: генерация — «путь решения» в прямом смысле (math, 8 доков).

Пре-регистрация: docs/dynamic/TZ_AT0_12_generation.md (marker AT0_12_TZ_DONE).
Артефакт: results/_audit_checks/at0_12_generation.json (marker AT0_12_DONE).

Механика (см. ТЗ §2): для каждого math-дока
  1) teacher-forced forward по 256 токенам → hs_t[L+1], CE_t(L,p) для p=0..254;
  2) greedy-генерация: prefix forward по ids[:128] → gen[0]; затем 127 шагов по одному
     токену с KV-cache; на позиции 128+i берём hs_g[L+1], считаем CE_g(L,128+i) против
     ids[129+i], argmax → gen[i+1] (последний не используется);
  3) Match(p) = gen[0:p-128] == ids[128:p] — полное совпадение контекста.

Вердикты (ТЗ §5, margin = max(null_p99, 0.05)):
  A: PATH_HOLDS|PATH_LOSES|PATH_BETTER на W_post (L23) | NOT_TESTABLE_DIVERGE
  B: CE_RELAXES|CE_RISES|CE_FLAT на W_match (L23, rho_pooled) | NOT_TESTABLE_MATCH
  C: DRIFT_EARLY|DRIFT_READOUT_ONLY на W_post (любой L<23) | NOT_TESTABLE

Гейты: C1 пул, C2 структура, C3 (а) hs_g[24]@Eᵀ==logits, (б) CE_t==AT0_11f, (в) на W_match
CE_g==CE_t, C4 масштаб нуля (D1), C5 детерминизм. Нарушение = ABORT (вердиктов нет).

Смоук: AT0_12_MAXDOCS=1 AT0_12_STEPS=8 → status SMOKE, C3/C4 report-only, суффикс _smoke.
Маркер: AT0_12_DONE (полный) / SMOKE_AT0_12_DONE (смоук).
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
from artifact_io import dump_json_atomic  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL = "/data/Qwen/Qwen3.5-0.8B"
POOL = os.path.join(ROOT, "data/pool_exp27b_20261006.json")
A11F = os.path.join(ROOT, "results/_audit_checks/at0_11f_math_answer.json")
OUT = os.path.join(ROOT, "results/_audit_checks/at0_12_generation.json")
STORE_DIR = os.path.join(ROOT, "results/_audit_checks/store/at0_12_gen")

LAYERS = [6, 12, 18, 19, 22, 23]
P_PREFIX = 128
N_POS = 127          # оцениваемые позиции p = 128..254
B_NULL = 200
MARGIN_MIN = 0.05    # нат — априорный гейт размера эффекта
L23 = 23

MAXDOCS = int(os.environ.get("AT0_12_MAXDOCS", "8"))
STEPS = int(os.environ.get("AT0_12_STEPS", str(N_POS)))
SMOKE = (MAXDOCS < 8) or (STEPS < N_POS) or bool(os.environ.get("AT0_12_SMOKE"))
SUFFIX = "_smoke" if SMOKE else ""
N_NULL = 20 if SMOKE else B_NULL


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def md5_ids(ids):
    return hashlib.md5(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()[:16]


def spearman(x, y):
    """Spearman rho без scipy: ранги со средними связями, затем Пирсон."""
    def rank(v):
        v = np.asarray(v, dtype=np.float64)
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), dtype=np.float64)
        sv = v[order]
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and sv[j + 1] == sv[i]:
                j += 1
            r[order[i:j + 1]] = 0.5 * (i + j)
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / den) if den > 0 else None


def log(msg):
    print(msg, flush=True)


def main():
    t_start = time.time()
    out_path = OUT if not SMOKE else OUT.replace(".json", "_smoke.json")
    payload = {"experiment": "at0_12_generation", "machine": "at0_12",
               "machine_subrevision": "r2", "marker": "AT0_12_DONE",
               "smoke": bool(SMOKE)}

    pool = json.load(open(POOL))
    docs_all = pool["input_ids"]["math"]
    docs = docs_all[:MAXDOCS]
    nd = len(docs)
    log(f"# pool: {nd} math docs (of 8), len={sorted({len(d) for d in docs})}")

    # ---------- C1: пул ----------
    c1 = {"n_docs": nd, "lens": sorted({len(d) for d in docs}),
          "md5_first16": {f"math:{i}": md5_ids(d[:16]) for i, d in enumerate(docs)},
          "pool_sha256": sha256_file(POOL)}
    c1["ok"] = bool(nd == 8 and c1["lens"] == [256]) if not SMOKE else None

    from transformers import AutoModelForCausalLM
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    log(f"# model loaded in {time.time() - t0:.1f}s")

    # E: lm_head tied к эмбеддингам (на HF-объекте m.model.embed_tokens)
    E = model.model.embed_tokens.weight.detach().float().cpu().numpy()   # [V, 1024]
    V = E.shape[0]
    log(f"# E: {E.shape} V={V} ln(V)={np.log(V):.4f}")

    def ce_from_hs(hs_np, y, legacy=False):
        """CE(L, p) для hs_np [L, T, D] и y [T]: -log softmax(hs@E^T)[y].

        legacy=True — ТОЧНО метод AT0_11f (f32 np.logaddexp.reduce; он систематически
        занижает CE на ~1.2e-3 в near-uniform, см. TZ r2 §1) — только для гейта C3(б2).
        """
        z = hs_np @ E.T                                   # [L, T, V] f32
        if legacy:
            lse = np.logaddexp.reduce(z, axis=-1)
            return lse - np.take_along_axis(z, y[None, :, None], axis=-1)[..., 0]
        z = z - z.max(axis=-1, keepdims=True)
        logz = np.log(np.exp(z).sum(axis=-1))
        take = np.take_along_axis(z, y[None, :, None], axis=-1)[..., 0]
        return logz - take                                # [L, T]

    CE_t = np.full((len(LAYERS), nd, N_POS), np.nan, dtype=np.float64)   # p=128..254
    CE_t_w00 = np.full((len(LAYERS), nd), np.nan)                        # окно [0,128)
    # legacy (метод AT0_11f) — только для L6 и L23, оба окна (гейт C3б2)
    LEGACY_LAYERS = (6, 23)
    CE_legacy_w00 = {L: np.full(nd, np.nan) for L in LEGACY_LAYERS}
    CE_legacy_sol = {L: np.full(nd, np.nan) for L in LEGACY_LAYERS}
    CE_g = np.full((len(LAYERS), nd, STEPS), np.nan, dtype=np.float64)
    gen_ids = np.full((nd, STEPS), -1, dtype=np.int64)
    hs_store = np.zeros((nd, STEPS, len(LAYERS), E.shape[1]), dtype=np.float32)
    c3a_maxdiff = 0.0
    c3c_maxdiff = 0.0
    determinism_ok = True
    per_doc = []

    for di, ids in enumerate(docs):
        ids = [int(x) for x in ids]
        assert len(ids) == 256, f"doc {di}: len={len(ids)}"
        t_doc = time.time()

        # ---------- teacher-forced: 256 токенов ----------
        ids_t = torch.tensor([ids])
        with torch.no_grad():
            out_t = model(ids_t, output_hidden_states=True, use_cache=False)
        hs_t = np.stack([out_t.hidden_states[L + 1][0].float().cpu().numpy()
                         for L in LAYERS])                     # [6, 256, D]
        logits_t = out_t.logits[0].float().cpu().numpy()       # [256, V]
        # C3(a): hs[24]@E^T == logits (по всем 256 позициям)
        z24 = hs_t[LAYERS.index(23)] @ E.T
        c3a_maxdiff = max(c3a_maxdiff,
                          float(np.abs(z24 - logits_t).max()))
        y_all = np.asarray(ids[1:], dtype=np.int64)            # y[p] = ids[p+1], p=0..254
        ce_all = ce_from_hs(hs_t[:, :255, :], y_all)           # [6, 255]
        CE_t[:, di, :] = ce_all[:, P_PREFIX:P_PREFIX + N_POS]
        CE_t_w00[:, di] = ce_all[:, :P_PREFIX].mean(axis=1)
        # legacy-путь (метод AT0_11f) на тех же hidden states — только L6/L23
        for L in LEGACY_LAYERS:
            ce_lg = ce_from_hs(hs_t[LAYERS.index(L):LAYERS.index(L) + 1, :255, :],
                               y_all, legacy=True)[0]
            CE_legacy_w00[L][di] = float(ce_lg[:P_PREFIX].mean())
            CE_legacy_sol[L][di] = float(ce_lg[P_PREFIX:P_PREFIX + N_POS].mean())
        del ce_all
        del out_t, hs_t, logits_t, z24

        # ---------- генерация ----------
        with torch.no_grad():
            out_p = model(ids_t[:, :P_PREFIX], output_hidden_states=False, use_cache=True)
        past = out_p.past_key_values
        gen_cur = int(out_p.logits[0, -1].argmax())
        del out_p
        gen_seq = [gen_cur]
        for i in range(STEPS):
            tok = torch.tensor([[gen_cur]])
            with torch.no_grad():
                o = model(tok, past_key_values=past, output_hidden_states=True,
                          use_cache=True)
            past = o.past_key_values
            p = P_PREFIX + i
            hs_i = np.stack([o.hidden_states[L + 1][0, 0].float().cpu().numpy()
                             for L in LAYERS])                 # [6, D]
            hs_store[di, i] = hs_i
            lg = o.logits[0, 0].float().cpu().numpy()
            # C3(a) на шаге
            diff_a = float(np.abs(hs_i[LAYERS.index(23)] @ E.T - lg).max())
            c3a_maxdiff = max(c3a_maxdiff, diff_a)
            y = np.asarray([ids[p + 1]], dtype=np.int64)
            CE_g[:, di, i] = ce_from_hs(hs_i[:, None, :], y)[:, 0]
            gen_cur = int(lg.argmax())
            gen_seq.append(gen_cur)
            gen_ids[di, i] = gen_seq[i]
            del o, lg, hs_i

        # ---------- C5: детерминизм (повторный prefix forward) ----------
        with torch.no_grad():
            out_p2 = model(ids_t[:, :P_PREFIX], output_hidden_states=False, use_cache=True)
            gen_check = [int(out_p2.logits[0, -1].argmax())]
            past2 = out_p2.past_key_values
            del out_p2
            for _ in range(min(8, STEPS)):
                with torch.no_grad():
                    o2 = model(torch.tensor([[gen_check[-1]]]), past_key_values=past2,
                               output_hidden_states=False, use_cache=True)
                past2 = o2.past_key_values
                gen_check.append(int(o2.logits[0, 0].argmax()))
                del o2
        same = gen_check[:min(8, STEPS)] == gen_seq[:min(8, STEPS)]
        determinism_ok = determinism_ok and bool(same)

        # ---------- Match / W_match / W_post ----------
        # Match(p) ⟺ контекст, на котором предсказывается токен p+1, равен истинному:
        # на шаге p модель получила токены до p ВКЛЮЧИТЕЛЬНО (позиция p = gen[p-128])
        # ⇒ gen[0:p-128+1] == ids[128:p+1] (срез ВКЛЮЧАЕТ токен позиции p;
        # без +1 Match(128)=True по пустому срезу — ложный ABORT C3(в), ревью ТЗ r1).
        match = np.zeros(STEPS, dtype=bool)
        for i in range(STEPS):
            p = P_PREFIX + i
            match[i] = bool(np.array_equal(np.asarray(gen_seq[:i + 1]),
                                           np.asarray(ids[P_PREFIX:p + 1])))
        d_first = int(np.argmax(~match)) if (~match).any() else STEPS
        # C3(в): тождество на Match-позициях
        wm = match
        if wm.any():
            d = CE_g[:, di, wm] - CE_t[:, di, :STEPS][:, wm]
            c3c_maxdiff = max(c3c_maxdiff, float(np.nanmax(np.abs(d))))
        per_doc.append({"doc": f"math:{di}", "d_first": d_first,
                        "n_match": int(match.sum()), "n_post": int((~match).sum()),
                        "fidelity": float(match.sum() / STEPS),
                        "gen_first": int(gen_seq[0]),
                        "t_s": round(time.time() - t_doc, 1)})
        log(f"# doc {di + 1}/{nd}: {time.time() - t_doc:.1f}s "
            f"fidelity={match.sum()}/{STEPS} d_first={d_first}")

    # ---------- C2: структура ----------
    n_pos_used = STEPS
    c2 = {"ce_g_shape": list(CE_g.shape), "ce_t_shape": list(CE_t.shape),
          "hs_store_shape": list(hs_store.shape),
          "ce_g_finite": bool(np.isfinite(CE_g).all()),
          "ce_t_finite": bool(np.isfinite(CE_t).all()),
          "ce_g_min": float(np.nanmin(CE_g)), "ce_g_max": float(np.nanmax(CE_g)),
          "ce_t_min": float(np.nanmin(CE_t)), "ce_t_max": float(np.nanmax(CE_t)),
          "gen_ids_min": int(gen_ids.min()), "gen_ids_max": int(gen_ids.max()),
          "V": int(V), "n_positions": int(n_pos_used)}
    c2["ok"] = (bool(c2["ce_g_finite"] and c2["ce_t_finite"])
                and c2["ce_g_min"] >= -1e-9 and c2["ce_t_min"] >= -1e-9
                and 0 <= c2["gen_ids_min"] and c2["gen_ids_max"] < V
                and c2["n_positions"] == N_POS and nd == 8) if not SMOKE else None

    # ---------- C3(б): провенанс CE_t vs AT0_11f (ТЗ r2 §2) ----------
    # (б1) Δ-проверка: |Δ_me(L) − delta_AT0_11f(L)| ≤ 1e-3 по всем 6 слоям
    #      (смещение logsumexp в разности окон сокращается ⇒ bias-инвариантно).
    # (б2) legacy-воспроизведение методом AT0_11f (f32 logaddexp) на L6/L23, оба окна:
    #      max|diff| ≤ 1e-4 — проверяет, что расхождение объясняется ИМЕННО методом.
    a11f = json.load(open(A11F))
    pc = a11f["block_C"]["per_layer"]
    c3b = {"per_layer": {}, "ok": None}
    diffs_b1 = []
    for L in LAYERS:
        ce_cond_ref = pc[str(L)]["CE_cond"]
        ce_sol_ref = pc[str(L)]["CE_sol"]
        ce_cond_me = float(CE_t_w00[LAYERS.index(L)].mean())
        ce_sol_me = float(np.nanmean(CE_t[LAYERS.index(L)]))
        delta_me = ce_cond_me - ce_sol_me
        delta_ref = pc[str(L)]["delta"]
        diffs_b1.append(abs(delta_me - delta_ref))
        c3b["per_layer"][str(L)] = {
            "CE_cond_ref": ce_cond_ref, "CE_cond_me": ce_cond_me,
            "CE_sol_ref": ce_sol_ref, "CE_sol_me": ce_sol_me,
            "delta_me": delta_me, "delta_ref": delta_ref,
            "abs_diff_delta": abs(delta_me - delta_ref),
            "abs_diff_abs_cond": abs(ce_cond_me - ce_cond_ref),
            "abs_diff_abs_sol": abs(ce_sol_me - ce_sol_ref)}
    b1 = {"rule": "|Δ_me(L) − delta_AT0_11f(L)| ≤ 1e-3 для всех слоёв",
          "max_abs_diff": float(max(diffs_b1)), "gate": 1e-3}
    b2 = {"rule": ("legacy-путь (f32 np.logaddexp.reduce) vs CE_cond/CE_sol AT0_11f: "
                    "max|diff| ≤ 1e-4 на L6 и L23"), "per_layer": {}, "gate": 1e-4}
    diffs_b2, offsets = [], []
    for L in LEGACY_LAYERS:
        lg_c = float(CE_legacy_w00[L].mean())
        lg_s = float(CE_legacy_sol[L].mean())
        acc_c = c3b["per_layer"][str(L)]["CE_cond_me"]
        acc_s = c3b["per_layer"][str(L)]["CE_sol_me"]
        d = max(abs(lg_c - pc[str(L)]["CE_cond"]), abs(lg_s - pc[str(L)]["CE_sol"]))
        diffs_b2.append(d)
        offsets.append({"L": L, "offset_cond_accurate_minus_legacy": acc_c - lg_c,
                        "offset_sol_accurate_minus_legacy": acc_s - lg_s})
        b2["per_layer"][str(L)] = {"legacy_CE_cond": lg_c, "legacy_CE_sol": lg_s,
                                    "ref_CE_cond": pc[str(L)]["CE_cond"],
                                    "ref_CE_sol": pc[str(L)]["CE_sol"],
                                    "max_abs_diff": d}
    b2["max_abs_diff"] = float(max(diffs_b2)) if diffs_b2 else None
    c3b["b1_delta_invariant"] = b1
    c3b["b2_legacy_reproduce"] = b2
    c3b["offset_accurate_minus_legacy"] = offsets
    c3b["note"] = ("AT0_11f считает CE через f32 np.logaddexp.reduce — систематическое "
                   "смещение ~1.2e-3 нат в near-uniform (L6/L12) и ~4e-4 на L23; AT0_12 "
                   "считает точным max-sub-logsumexp (f32 и f64 совпадают <1e-6). "
                   "Вердикты AT0_11f не пересчитываются: в Δ(L) остаётся ≤5e-4 "
                   "(замер C3b1 = 4.775e-04, из них ≤1e-4 — округление эталона до 4 знаков), "
                   "что несоизмеримо с порогами AT0_11f (p99 0.2–1.3).")
    # Сверка возможна только при nd=8 (AT0_11f хранит pooled-средние по 8 докам)
    c3b["comparable"] = bool(nd == 8 and STEPS == N_POS)
    c3b["ok"] = (bool(b1["max_abs_diff"] <= b1["gate"]
                      and b2["max_abs_diff"] is not None
                      and b2["max_abs_diff"] <= b2["gate"])
                  if (not SMOKE and c3b["comparable"]) else None)
    b1["ok"] = (bool(b1["max_abs_diff"] <= b1["gate"])
                if (not SMOKE and c3b["comparable"]) else None)
    b2["ok"] = (bool(b2["max_abs_diff"] is not None and b2["max_abs_diff"] <= b2["gate"])
                if (not SMOKE and c3b["comparable"]) else None)

    c3 = {"a_hs24_vs_logits": {"max_abs_diff": c3a_maxdiff, "gate": 1e-4,
                               "ok": bool(c3a_maxdiff <= 1e-4) if not SMOKE else None},
          "b_ce_t_vs_at0_11f": c3b,
          "c_match_identity": {"max_abs_diff": c3c_maxdiff, "gate": 1e-4,
                               "n_match_positions": int(sum(d["n_match"] for d in per_doc)),
                               "ok": (bool(c3c_maxdiff <= 1e-4)
                                      if not SMOKE else None)}}
    if SMOKE:
        c3["ok"] = None
    else:
        c3["ok"] = bool(c3["a_hs24_vs_logits"]["ok"]
                         and c3["b_ce_t_vs_at0_11f"]["ok"]
                         and c3["c_match_identity"]["ok"])

    # ---------- блоки A/B/C + нули ----------
    match_mask = np.zeros((nd, n_pos_used), dtype=bool)
    for di, d in enumerate(per_doc):
        i_df = d["d_first"]
        match_mask[di, :min(i_df, n_pos_used)] = True
    post_mask = ~match_mask

    def drift(L, mask):
        """Δ(L; W) по пулу: среднее (CE_g - CE_t) по всем позициям W всех доков."""
        vals = []
        for di in range(nd):
            m = mask[di]
            if not m.any():
                continue
            vals.append(CE_g[LAYERS.index(L), di, m] - CE_t[LAYERS.index(L), di, :n_pos_used][m])
        if not vals:
            return None, None
        d = np.concatenate(vals)
        return float(d.mean()), d

    def sign_null(d, seed):
        """N1: парный знаковый нуль — среднее s_p·d_p, B итераций."""
        rng = np.random.default_rng(seed)
        n = len(d)
        means = np.empty(N_NULL)
        for b in range(N_NULL):
            s = rng.choice([-1.0, 1.0], size=n)
            means[b] = (s * d).mean()
        return (float(means.mean()), float(means.std(ddof=1)),
                float(np.percentile(np.abs(means), 99)), means)

    n1 = {}
    n1_d = {}   # per-layer вектор d_p (CE_g−CE_t) на W_post — для проверки нуля C4
    for L in LAYERS:
        delta, d = drift(L, post_mask)
        if d is None or len(d) < 4:
            n1[str(L)] = {"delta": None, "null_mean_sd": None, "null_mean_p99_abs": None}
            continue
        n1_d[str(L)] = d
        nm, nsd, np99, _ = sign_null(d, 1200 + L)
        # per-doc средние разности (для гейта масштаба C4): нужен ≥2 доков
        per_doc_d = [float((CE_g[LAYERS.index(L), di, post_mask[di]]
                            - CE_t[LAYERS.index(L), di, :STEPS][post_mask[di]]).mean())
                     for di in range(nd) if post_mask[di].any()]
        n1[str(L)] = {"delta": delta, "null_mean_mean": nm, "null_mean_sd": nsd,
                      "null_mean_p99_abs": np99, "z": (delta - nm) / nsd if nsd > 0 else None,
                      "margin": max(np99, MARGIN_MIN), "n_positions": int(len(d)),
                      "n_docs_post": len(per_doc_d),
                      "null_perdoc_sd": (float(np.std(per_doc_d, ddof=1))
                                          if len(per_doc_d) >= 2 else None)}

    # N2: тренд на W_match (L23)
    rho_docs = []
    for di in range(nd):
        m = match_mask[di]
        if m.sum() < 4:
            continue
        p = np.arange(P_PREFIX, P_PREFIX + n_pos_used)[m]
        r = spearman(p, CE_g[LAYERS.index(L23), di, m])
        if r is not None:
            rho_docs.append(r)
    rho_pooled = float(np.mean(rho_docs)) if rho_docs else None

    def rho_null_pooled(mask, seed_base):
        rng = np.random.default_rng(seed_base)
        vals = np.empty(N_NULL)
        for b in range(N_NULL):
            rs = []
            for di in range(nd):
                m = mask[di]
                if m.sum() < 4:
                    continue
                p = np.arange(P_PREFIX, P_PREFIX + n_pos_used)[m]
                y = CE_g[LAYERS.index(L23), di, m].copy()
                rng.shuffle(y)
                r = spearman(p, y)
                if r is not None:
                    rs.append(r)
            vals[b] = float(np.mean(rs)) if rs else np.nan
        vals = vals[np.isfinite(vals)]
        return (float(vals.mean()), float(vals.std(ddof=1)),
                float(np.percentile(np.abs(vals), 99)), vals)

    if rho_pooled is not None:
        nm2, nsd2, np99_2, _ = rho_null_pooled(match_mask, 1300)
        rho_ctl = {"rho_pooled": rho_pooled, "n_docs": len(rho_docs),
                   "null_mean_mean": nm2, "null_mean_sd": nsd2,
                   "null_mean_p99_abs": np99_2,
                   "z": (rho_pooled - nm2) / nsd2 if nsd2 > 0 else None}
    else:
        rho_ctl = {"rho_pooled": None}

    # rho на W_post — только отчёт
    rho_post_docs = []
    for di in range(nd):
        m = post_mask[di]
        if m.sum() < 4:
            continue
        p = np.arange(P_PREFIX, P_PREFIX + n_pos_used)[m]
        r = spearman(p, CE_g[LAYERS.index(L23), di, m])
        if r is not None:
            rho_post_docs.append(r)

    n_post_total = int(post_mask.sum())
    n_match_total = int(match_mask.sum())

    # ---- блок A ----
    a23 = n1[str(L23)]
    if n_post_total < 16:
        vA = "NOT_TESTABLE_DIVERGE"
        detailA = {"reason": f"|W_post|={n_post_total} < 16",
                   "margin": None, "n_post": n_post_total}
    else:
        margin = a23["margin"]
        if abs(a23["delta"]) <= margin:
            vA = "PATH_HOLDS"
        elif a23["delta"] > margin:
            vA = "PATH_LOSES"
        else:
            vA = "PATH_BETTER"
        detailA = {"delta_L23_post": a23["delta"], "z": a23["z"],
                   "null_mean_p99_abs": a23["null_mean_p99_abs"], "margin": margin,
                   "n_post": n_post_total}
    # ---- блок B ----
    # Смешанный случай (часть доков без Match-позиций) покрыт определением: в rho_pooled
    # входят только доки с |W_match| ≥ 4; B тестируется лишь при n_rho_docs ≥ 2 и
    # суммарном |W_match| ≥ 16 (нуль N2 — на том же наборе доков).
    if n_match_total < 16 or rho_pooled is None or len(rho_docs) < 2:
        vB = "NOT_TESTABLE_MATCH"
    elif rho_ctl["rho_pooled"] < 0 and abs(rho_ctl["z"] or 0) >= 3:
        vB = "CE_RELAXES"
    elif rho_ctl["rho_pooled"] > 0 and abs(rho_ctl["z"] or 0) >= 3:
        vB = "CE_RISES"
    else:
        vB = "CE_FLAT"
    # ---- блок C ----
    if n_post_total < 16:
        vC = "NOT_TESTABLE"
        early = []
    else:
        early = [L for L in LAYERS if L < L23
                 and n1[str(L)]["delta"] is not None
                 and n1[str(L)]["delta"] > max(n1[str(L)]["null_mean_p99_abs"], MARGIN_MIN)]
        vC = "DRIFT_EARLY" if early else "DRIFT_READOUT_ONLY"

    # ---------- C4: проверка ГЕНЕРАТОРА нуля (ТЗ r2 §2, замена √nd-эвристики) ----------
    # Для знакового нуля (независимые s_p=±1): Var(mean)=Σd_p²/n² ⇒
    # null_mean_sd_теор = sqrt(Σ d_p²)/n. Сверка наблюдаемого sd с теорией проверяет
    # РЕАЛИЗАЦИЮ нуля (а не «съехавший масштаб», который в r1 ловился эвристикой).
    c4 = {"rule": ("ratio = null_mean_sd_набл / (sqrt(Σd²)/n) ∈ [0.75,1.30] "
                    "для каждого слоя (проверка генератора знакового нуля); "
                    "null_perdoc_sd — только отчёт"),
          "per_layer": {}}
    ok4 = True
    for L in LAYERS:
        v = n1[str(L)]
        d = n1_d.get(str(L))
        if v.get("null_mean_sd") is None or d is None or len(d) < 4:
            continue
        n = len(d)
        sd_theory = float(np.sqrt((d * d).sum()) / n)
        ratio = float(v["null_mean_sd"] / sd_theory) if sd_theory > 0 else None
        c4["per_layer"][str(L)] = {"null_mean_sd": v["null_mean_sd"],
                                   "sd_theory_signflip": sd_theory,
                                   "ratio": ratio,
                                   "null_perdoc_sd_report": v.get("null_perdoc_sd"),
                                   "n_positions": n}
        ok4 = ok4 and (ratio is not None and 0.75 <= ratio <= 1.30)
    if rho_ctl.get("null_mean_sd"):
        c4["rho_null_sd_report"] = rho_ctl["null_mean_sd"]
    # L23 — первичный слой: при наличии W_post проверка там ОБЯЗАНА быть
    c4["ratio_L23"] = (c4["per_layer"].get(str(L23)) or {}).get("ratio")
    if n_post_total >= 16:
        ok4 = ok4 and (c4["ratio_L23"] is not None)
    c4["ok"] = bool(ok4) if not SMOKE else None

    gates = {"c1_pool": c1["ok"], "c2_structure": c2["ok"],
             "c3_provenance_identity": c3["ok"], "c4_null_scale": c4["ok"],
             "c5_determinism": bool(determinism_ok)}
    hard_fail = (gates["c1_pool"] is False or gates["c2_structure"] is False
                 or gates["c3_provenance_identity"] is False
                 or gates["c4_null_scale"] is False or gates["c5_determinism"] is False)

    # ---------- стор ----------
    store_path = os.path.join(STORE_DIR, "gen_hs" + SUFFIX + ".npz")
    os.makedirs(STORE_DIR, exist_ok=True)
    docs_tags = np.asarray([f"math:{i}" for i in range(nd)])
    np.savez(store_path,
             hs_g=hs_store[:, :STEPS].astype(np.float32),
             CE_g=CE_g.astype(np.float32), CE_t=CE_t.astype(np.float32),
             gen_ids=gen_ids.astype(np.int32),
             layers=np.asarray(LAYERS, dtype=np.int32),
             docs=docs_tags)
    store_sha = sha256_file(store_path)
    store_bytes = os.path.getsize(store_path)

    payload.update({
        "status": "abort" if hard_fail else ("SMOKE" if SMOKE else "ok"),
        "marker": ("SMOKE_AT0_12_DONE" if SMOKE else "AT0_12_DONE"),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "prereg": {"path": "docs/dynamic/TZ_AT0_12_generation_r2.md",
                   "sha256": sha256_file(os.path.join(
                       ROOT, "docs/dynamic/TZ_AT0_12_generation_r2.md")),
                   "r1": {"path": "docs/dynamic/TZ_AT0_12_generation.md",
                          "sha256": sha256_file(os.path.join(
                              ROOT, "docs/dynamic/TZ_AT0_12_generation.md"))}},
        "prev_abort": ({"path": "results/_audit_checks/at0_12_generation_abort_r1.json",
                        "md5_16": (hashlib.md5(open(os.path.join(
                            ROOT, "results/_audit_checks/at0_12_generation_abort_r1.json"),
                            "rb").read()).hexdigest()[:16]
                            if os.path.exists(os.path.join(
                                ROOT, "results/_audit_checks/at0_12_generation_abort_r1.json"))
                            else None),
                        "abort_reason": ("c3_provenance_identity (C3б: AT0_11f считает CE через "
                                         "f32 logaddexp.reduce → +1.2e-3 смещение), "
                                         "c4_null_scale (√nd-эвристика неприменима к пулингу "
                                         "с разным числом позиций)")}
                       if os.path.exists(os.path.join(
                           ROOT, "results/_audit_checks/at0_12_generation_abort_r1.json"))
                       else None),
        "config": {"model": MODEL, "pool": os.path.relpath(POOL, ROOT),
                   "pool_sha256": c1["pool_sha256"], "P_prefix": P_PREFIX,
                   "n_positions": STEPS, "n_null": N_NULL, "margin_min": MARGIN_MIN,
                   "layers": LAYERS, "seed_null": 1200, "seed_null_trend": 1300,
                   "maxdocs": MAXDOCS, "greedy": True, "dtype": "float32"},
        "gates": {k: (None if v is None else bool(v)) for k, v in gates.items()},
        "c1_pool": c1, "c2_structure": c2, "c3_provenance_identity": c3,
        "c4_null_scale": c4,
        "n1_drift_nulls": n1,
        "n2_trend_null": rho_ctl,
        "blocks": {"A_path_post": {"verdict": vA, **detailA},
                   "B_relaxation_match": {"verdict": vB, **rho_ctl,
                                          "n_match_positions": n_match_total,
                                          "n_rho_docs": len(rho_docs)},
                   "C_drift_depth": {"verdict": vC, "early_layers": early,
                                     "per_layer_delta": {str(L): (n1[str(L)]["delta"])
                                                         for L in LAYERS}}},
        "verdicts": {"A": vA, "B": vB, "C": vC},
        "fidelity": {"per_doc": per_doc,
                     "median": float(np.median([d["fidelity"] for d in per_doc])),
                     "min": float(min(d["fidelity"] for d in per_doc)),
                     "max": float(max(d["fidelity"] for d in per_doc)),
                     "d_first_median": float(np.median([d["d_first"] for d in per_doc]))},
        "rho_post_report": {"rho_pooled": (float(np.mean(rho_post_docs))
                                           if rho_post_docs else None),
                            "n_docs": len(rho_post_docs)},
        "store": {"path": os.path.relpath(store_path, ROOT), "sha256": store_sha,
                  "bytes": int(store_bytes)},
        "trackio": {"ok": False, "error": None},
        "duration_s": round(time.time() - t_start, 1),
    })

    # trackio (в .venv сломан — импорт в try/except)
    try:
        import trackio  # noqa: F401
        try:
            trackio.init(project="prism", name="at0_12_gen_r1")
            trackio.log({"stage": "done", "t": payload["duration_s"]})
            trackio.finish()
            payload["trackio"] = {"ok": True, "error": None}
        except Exception as e:                                  # noqa: BLE001
            payload["trackio"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    except Exception as e:                                      # noqa: BLE001
        payload["trackio"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    if hard_fail:
        payload["abort_reason"] = {k: v for k, v in gates.items() if v is False}
        payload["verdicts"] = {"A": None, "B": None, "C": None}
    dump_json_atomic(payload, out_path)

    log(f"=== GATES: {json.dumps(payload['gates'])}")
    log(f"=== C3a maxdiff={c3a_maxdiff:.3e} | C3b1 (Δ-инвариант) "
        f"{c3b['b1_delta_invariant']['max_abs_diff']:.3e} | C3b2 (legacy) "
        f"{(c3b['b2_legacy_reproduce']['max_abs_diff'] or float('nan')):.3e} "
        f"(comparable={c3b['comparable']}) | C3c maxdiff={c3c_maxdiff:.3e}")
    log(f"=== offsets accurate−legacy: "
        f"{[round(o['offset_cond_accurate_minus_legacy'], 6) for o in c3b['offset_accurate_minus_legacy']]}")
    log(f"=== C4 нуль/теория: {[ (L, round(v['ratio'], 3)) for L, v in c4['per_layer'].items() ]}")
    if a23.get("delta") is not None:
        log(f"=== N1 L23: delta={a23['delta']} p99={a23['null_mean_p99_abs']} z={a23['z']}")
    else:
        log(f"=== N1 L23: нет W_post-позиций (n_post={n_post_total}) — Δ не считается")
    log(f"=== N2 (W_match): rho={rho_ctl.get('rho_pooled')} z={rho_ctl.get('z')}")
    log(f"=== VERDICTS: A={vA} B={vB} C={vC} (early={early})")
    log(f"=== fidelity median={payload['fidelity']['median']:.3f} "
        f"d_first_median={payload['fidelity']['d_first_median']}")
    log(f"ARTEFAKT: {out_path} ({os.path.getsize(out_path)} B)")
    log("SMOKE_AT0_12_DONE" if SMOKE else "AT0_12_DONE")
    log(f"RUN_RC={2 if hard_fail else 0}")
    return 2 if hard_fail else 0


if __name__ == "__main__":
    sys.exit(main())
