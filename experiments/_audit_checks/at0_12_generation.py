"""AT0_12 r3: генерация — «путь решения»; 4 домена × 8 доков + блок B2.

Пре-регистрация: docs/dynamic/TZ_AT0_12_r3_AT0_13_r2.md (§2, marker AT0_12_R3_TZ_DONE).
Предшественник: r2 (docs/dynamic/TZ_AT0_12_generation_r2.md, машина at0_12/r2).
Артефакт: results/_audit_checks/at0_12_generation_r3.json (marker AT0_12_R3_DONE).

Что нового против r2 (и что НЕ меняется — см. ТЗ §2.2):
  * данные: 32 дока пула (wiki/math/code/chat × 8) вместо 8 math;
  * блоки A/B/C считаются отдельно по каждому домену и по пулу (pooled — report_only),
    формулы и нули — буквально r2 (перенесены в at0_12_r3_analysis.py);
  * блок B2 (новый первичный для вопроса «relaxation»): тренд CE_t по ПОЛНОМУ окну
    128..254, пул = среднее per-doc Spearman, нуль = внутридоковая перестановка;
  * гейт C7: math-подмножество ОБЯЗАНО воспроизвести опубликованные числа r2.

Вердикты r2 (A=PATH_LOSES, B=CE_FLAT, C=DRIFT_EARLY) не пересматриваются: они
воспроизводятся на math-подмножестве (C7) и публикуются рядом с r3.

Смоук: AT0_12_MAXDOCS=1 AT0_12_STEPS=8 → status SMOKE, гейты C3..C7 report-only.
Маркер: AT0_12_R3_DONE (полный) / SMOKE_AT0_12_R3_DONE (смоук).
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from at0_12_r3_analysis import analyze_pool, b2_full  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL = "/data/Qwen/Qwen3.5-0.8B"
POOL = os.path.join(ROOT, "data/pool_exp27b_20261006.json")
A11F = os.path.join(ROOT, "results/_audit_checks/at0_11f_math_answer.json")
R2_ART = os.path.join(ROOT, "results/_audit_checks/at0_12_generation.json")
OUT = os.path.join(ROOT, "results/_audit_checks/at0_12_generation_r3.json")
STORE_DIR = os.path.join(ROOT, "results/_audit_checks/store/at0_12_gen_r3")

LAYERS = [6, 12, 18, 19, 22, 23]
P_PREFIX = 128
N_POS = 127          # оцениваемые позиции p = 128..254
B_NULL = 200
MARGIN_MIN = 0.05    # нат — априорный гейт размера эффекта
L23 = 23

MAXDOCS = int(os.environ.get("AT0_12_MAXDOCS", "8"))
STEPS = int(os.environ.get("AT0_12_STEPS", str(N_POS)))
DOMAINS = [d.strip() for d in os.environ.get("AT0_12_DOMAINS",
                                             "wiki,math,code,chat").split(",") if d.strip()]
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
               "machine_subrevision": "r3", "marker": "AT0_12_R3_DONE",
               "smoke": bool(SMOKE)}

    pool = json.load(open(POOL))
    entries = []           # [(домен, индекс внутри домена, ids)]
    for dom in DOMAINS:
        for i, ids in enumerate(pool["input_ids"][dom][:MAXDOCS]):
            entries.append((dom, i, [int(x) for x in ids]))
    docs = [e[2] for e in entries]
    tags = [f"{e[0]}:{e[1]}" for e in entries]
    nd = len(docs)
    dom_idx = {dom: [i for i, t in enumerate(tags) if t.startswith(dom + ":")]
               for dom in DOMAINS}
    log(f"# pool: {nd} доков, { {d: len(v) for d, v in dom_idx.items()} }, "
        f"len={sorted({len(d) for d in docs})}")

    # ---------- C1: пул ----------
    c1 = {"n_docs": nd, "domains": DOMAINS,
          "n_docs_per_domain": {d: len(v) for d, v in dom_idx.items()},
          "lens": sorted({len(d) for d in docs}),
          "md5_first16": {t: md5_ids(d[:16]) for t, d in zip(tags, docs)},
          "pool_sha256": sha256_file(POOL)}
    c1["ok"] = (bool(nd == 8 * len(DOMAINS) and c1["lens"] == [256]
                      and all(len(v) == 8 for v in dom_idx.values()))
                 if not SMOKE else None)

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
        per_doc.append({"doc": tags[di], "d_first": d_first,
                        "n_match": int(match.sum()), "n_post": int((~match).sum()),
                        "fidelity": float(match.sum() / STEPS),
                        "gen_first": int(gen_seq[0]),
                        "t_s": round(time.time() - t_doc, 1)})
        log(f"# doc {di + 1}/{nd} ({tags[di]}): {time.time() - t_doc:.1f}s "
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
                and c2["n_positions"] == N_POS
                and nd == 8 * len(DOMAINS)) if not SMOKE else None

    # ---------- C3(б): провенанс CE_t vs AT0_11f (ТЗ r2 §2) ----------
    # (б1) Δ-проверка: |Δ_me(L) − delta_AT0_11f(L)| ≤ 1e-3 по всем 6 слоям
    #      (смещение logsumexp в разности окон сокращается ⇒ bias-инвариантно).
    # (б2) legacy-воспроизведение методом AT0_11f (f32 logaddexp) на L6/L23, оба окна:
    #      max|diff| ≤ 1e-4 — проверяет, что расхождение объясняется ИМЕННО методом.
    a11f = json.load(open(A11F))
    pc = a11f["block_C"]["per_layer"]
    # AT0_11f хранит pooled-средние по 8 MATH-докам ⇒ сверка только на math-подмножестве
    MATH_IDX = dom_idx.get("math", [])
    c3b = {"per_layer": {}, "ok": None, "math_idx": MATH_IDX}
    diffs_b1 = []
    for L in LAYERS:
        ce_cond_ref = pc[str(L)]["CE_cond"]
        ce_sol_ref = pc[str(L)]["CE_sol"]
        ce_cond_me = float(CE_t_w00[LAYERS.index(L), MATH_IDX].mean())
        ce_sol_me = float(np.nanmean(CE_t[LAYERS.index(L), MATH_IDX]))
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
        lg_c = float(CE_legacy_w00[L][MATH_IDX].mean())
        lg_s = float(CE_legacy_sol[L][MATH_IDX].mean())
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
    c3b["comparable"] = bool(len(MATH_IDX) == 8 and STEPS == N_POS)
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

    # ---------- блоки A/B/C + B2 + нули: по доменам, пул, math-подмножество ----------
    # Все формулы/нули — из at0_12_r3_analysis.py (буквальный перенос r2); применимость
    # к разным наборам доков не меняет правило, только набор данных (ТЗ r3 §2.2).
    match_mask = np.zeros((nd, n_pos_used), dtype=bool)
    for di, d in enumerate(per_doc):
        match_mask[di, :min(d["d_first"], n_pos_used)] = True

    pools = {dom: {"idx": dom_idx[dom], "role": "domain"} for dom in DOMAINS}
    if len(DOMAINS) > 1:
        pools["pooled_all"] = {"idx": list(range(nd)), "role": "report_only"}

    analysis, b2 = {}, {}
    for tag, spec in pools.items():
        analysis[tag] = analyze_pool(CE_g, CE_t, match_mask, LAYERS, spec["idx"], N_NULL)
        analysis[tag]["role"] = spec["role"]
        b2[tag] = {"role": spec["role"],
                   "per_layer": b2_full(CE_t, LAYERS, spec["idx"], N_NULL)}
        b2[tag]["verdict"] = b2[tag]["per_layer"][str(L23)]["verdict"]

    # первичный набор: math (он же — воспроизведение r2); в смоуке — первый домен
    primary = "math" if "math" in analysis else DOMAINS[0]
    prim = analysis[primary]
    n1, _n1_d, rho_ctl, c4 = prim["n1"], prim["n1_d"], prim["rho_ctl"], prim["c4"]
    vA, vB, vC = prim["verdicts"]["A"], prim["verdicts"]["B"], prim["verdicts"]["C"]
    vB2 = b2[primary]["verdict"]
    n_post_total, _n_match_total = prim["n_post"], prim["n_match"]
    a23 = n1[str(L23)]
    _detailA = prim["blocks"]["A_path_post"]

    # ---------- C4 по всем наборам (гейт: нуль/теория в каждом) ----------
    c4["ok_all_pools"] = {t: bool(a["c4"]["ok"]) for t, a in analysis.items()}
    c4["ok"] = (bool(all(c4["ok_all_pools"].values())) if analysis else False)

    # ---------- C7: math-подмножество воспроизводит опубликованные числа r2 ----------
    # ТЗ r3 §2.2: допуск 1e-6; расхождение ⇒ ABORT (изменилась арифметика, а не данные).
    c7 = {"rule": ("math-подмножество: |Δ(L23;W_post) − r2| ≤ 1e-6, per-layer Δ, "
                   "rho_pooled(r2-окно) и n_match — совпадают с "
                   "results/_audit_checks/at0_12_generation.json"),
          "comparable": False, "per_field": {}, "ok": None}
    if os.path.exists(R2_ART) and primary == "math" and not SMOKE and STEPS == N_POS:
        r2 = json.load(open(R2_ART))
        r2b, r2A = r2["blocks"], r2["blocks"]["A_path_post"]
        checks = [("delta_L23_post", prim["n1"][str(L23)]["delta"],
                   r2A["delta_L23_post"], 1e-6),
                  ("rho_pooled_r2window", prim["rho_ctl"]["rho_pooled"],
                   r2b["B_relaxation_match"]["rho_pooled"], 1e-6),
                  ("n_match_positions", float(prim["n_match"]),
                   float(r2b["B_relaxation_match"]["n_match_positions"]), 0.0)]
        for L in LAYERS:
            checks.append((f"delta_L{L}", prim["n1"][str(L)]["delta"],
                           r2b["C_drift_depth"]["per_layer_delta"][str(L)], 1e-6))
        for name, a, b, tol in checks:
            d = (abs(a - b) if (a is not None and b is not None) else None)
            c7["per_field"][name] = {"r3": a, "r2": b, "abs_diff": d,
                                     "tol": tol,
                                     "ok": (None if d is None else bool(d <= tol))}
        c7["comparable"] = True
        c7["ok"] = bool(all(v["ok"] is not False for v in c7["per_field"].values())
                        and all(v["ok"] is not None for v in c7["per_field"].values()))

    # rho на W_post (report_only, r2-совместимо): тренд CE_g на собственных позициях
    def rho_post_pool(idx):
        rs = []
        for di in idx:
            m = ~match_mask[di]
            if m.sum() < 4:
                continue
            p = np.arange(P_PREFIX, P_PREFIX + n_pos_used)[m]
            r = spearman(p, CE_g[LAYERS.index(L23), di, m])
            if r is not None:
                rs.append(r)
        return {"rho_pooled": (float(np.mean(rs)) if rs else None), "n_docs": len(rs)}

    gates = {"c1_pool": c1["ok"], "c2_structure": c2["ok"],
             "c3_provenance_identity": c3["ok"], "c4_null_scale": c4["ok"],
             "c5_determinism": bool(determinism_ok),
             "c7_r2_reproduction": c7["ok"]}
    hard_fail = any(v is False for v in gates.values())

    # ---------- стор ----------
    store_path = os.path.join(STORE_DIR, "gen_hs" + SUFFIX + ".npz")
    os.makedirs(STORE_DIR, exist_ok=True)
    np.savez(store_path,
             hs_g=hs_store[:, :STEPS].astype(np.float32),
             CE_g=CE_g.astype(np.float32), CE_t=CE_t.astype(np.float32),
             gen_ids=gen_ids.astype(np.int32),
             layers=np.asarray(LAYERS, dtype=np.int32),
             docs=np.asarray(tags),
             domains=np.asarray([e[0] for e in entries]))
    store_sha = sha256_file(store_path)
    store_bytes = os.path.getsize(store_path)

    payload.update({
        "status": "abort" if hard_fail else ("SMOKE" if SMOKE else "ok"),
        "marker": ("SMOKE_AT0_12_R3_DONE" if SMOKE else "AT0_12_R3_DONE"),
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "prereg": {"path": "docs/dynamic/TZ_AT0_12_r3_AT0_13_r2.md",
                   "sha256": sha256_file(os.path.join(
                       ROOT, "docs/dynamic/TZ_AT0_12_r3_AT0_13_r2.md")),
                   "prev": {"path": "docs/dynamic/TZ_AT0_12_generation_r2.md",
                            "sha256": sha256_file(os.path.join(
                                ROOT, "docs/dynamic/TZ_AT0_12_generation_r2.md"))}},
        "config": {"model": MODEL, "pool": os.path.relpath(POOL, ROOT),
                   "pool_sha256": c1["pool_sha256"], "P_prefix": P_PREFIX,
                   "n_positions": STEPS, "n_null": N_NULL, "margin_min": MARGIN_MIN,
                   "layers": LAYERS, "seed_null": 1200, "seed_null_trend": 1300,
                   "maxdocs": MAXDOCS, "domains": DOMAINS, "greedy": True,
                   "dtype": "float32"},
        "gates": {k: (None if v is None else bool(v)) for k, v in gates.items()},
        "c1_pool": c1, "c2_structure": c2, "c3_provenance_identity": c3,
        "c4_null_scale": c4, "c7_r2_reproduction": c7,
        "n1_drift_nulls": n1,
        "n2_trend_null": rho_ctl,
        "blocks": {"A_path_post": prim["blocks"]["A_path_post"],
                   "B_relaxation_match": prim["blocks"]["B_relaxation_match"],
                   "C_drift_depth": prim["blocks"]["C_drift_depth"],
                   "B2_relaxation_full": {"verdict": vB2,
                                          "layer": L23,
                                          "per_layer": b2[primary]["per_layer"]}},
        "verdicts": {"A": vA, "B": vB, "C": vC, "B2": vB2},
        "primary_pool": primary,
        "per_domain": {t: {"role": a["role"], "verdicts": a["verdicts"],
                           "n_post": a["n_post"], "n_match": a["n_match"],
                           "c4_ok": a["c4"]["ok"],
                           "blocks": a["blocks"],
                           "b2": {"verdict": b2[t]["verdict"],
                                  "per_layer": b2[t]["per_layer"]}}
                       for t, a in analysis.items()},
        "fidelity": {"per_doc": per_doc,
                     "median": float(np.median([d["fidelity"] for d in per_doc])),
                     "min": float(min(d["fidelity"] for d in per_doc)),
                     "max": float(max(d["fidelity"] for d in per_doc)),
                     "d_first_median": float(np.median([d["d_first"] for d in per_doc])),
                     "per_domain_median": {dom: float(np.median(
                         [per_doc[i]["fidelity"] for i in dom_idx[dom]]))
                         for dom in DOMAINS}},
        "rho_post_report": {"primary": rho_post_pool(pools[primary]["idx"]),
                            "math": (rho_post_pool(dom_idx["math"])
                                     if "math" in dom_idx else None)},
        "store": {"path": os.path.relpath(store_path, ROOT), "sha256": store_sha,
                  "bytes": int(store_bytes), "docs": tags},
        "trackio": {"ok": False, "error": None},
        "duration_s": round(time.time() - t_start, 1),
    })

    # trackio (в .venv сломан — импорт в try/except)
    try:
        import trackio  # noqa: F401
        try:
            trackio.init(project="prism", name="at0_12_gen_r3")
            trackio.log({"stage": "done", "t": payload["duration_s"]})
            trackio.finish()
            payload["trackio"] = {"ok": True, "error": None}
        except Exception as e:                                  # noqa: BLE001
            payload["trackio"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    except Exception as e:                                      # noqa: BLE001
        payload["trackio"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    if hard_fail:
        payload["abort_reason"] = {k: v for k, v in gates.items() if v is False}
        payload["verdicts"] = {"A": None, "B": None, "C": None, "B2": None}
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
    log(f"=== N2 (W_match, r2-окно): rho={rho_ctl.get('rho_pooled')} z={rho_ctl.get('z')}")
    log(f"=== B2 L23: rho={b2[primary]['per_layer'][str(L23)]['rho_pooled']} "
        f"z={b2[primary]['per_layer'][str(L23)].get('z')} → {vB2}")
    log(f"=== VERDICTS({primary}): A={vA} B={vB} C={vC} B2={vB2}")
    log("=== per-domain: " + " | ".join(
        f"{t}: A={a['verdicts']['A']} C={a['verdicts']['C']} "
        f"B2={b2[t]['verdict']} n_post={a['n_post']} n_match={a['n_match']}"
        for t, a in analysis.items()))
    log(f"=== C7 r2-reproduction: ok={c7['ok']} "
        f"max|c7|={max((v['abs_diff'] or 0.0) for v in c7['per_field'].values()) if c7['per_field'] else None}")
    log(f"=== fidelity median={payload['fidelity']['median']:.3f} "
        f"d_first_median={payload['fidelity']['d_first_median']}")
    log(f"ARTEFAKT: {out_path} ({os.path.getsize(out_path)} B)")
    log("SMOKE_AT0_12_R3_DONE" if SMOKE else "AT0_12_R3_DONE")
    log(f"RUN_RC={2 if hard_fail else 0}")
    return 2 if hard_fail else 0


if __name__ == "__main__":
    sys.exit(main())
