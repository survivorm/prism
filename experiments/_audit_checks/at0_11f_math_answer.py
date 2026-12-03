#!/usr/bin/env python3
"""AT0_11f — math: «приход к ответу». CE истинного продолжения по окнам (условие → решение).

Пре-рег: docs/dynamic/TZ_AT0_11f_math_answer.md (ревью: PROMPT_AT0_11f_REVIEW_TZ.md).

Вопрос: насколько модель увереннее в решении (ответе, позиции [128,255)), чем в условии
(позиции [0,128)), для 8 math-доков, и это дискретный readout (только L23) или накопление
по глубине?

Данные: 8 math-доков пула (256 токенов), forward (eager, f32, output_hidden_states).
Readout (raw lens, как AT0_11/AT0_11b): CE_raw(L,p) = -log softmax(hs[L+1](p) @ E^T)[ids[p+1]],
L in {6,12,18,19,22,23} (карта L -> hidden_states[L+1]). На L23 (hs[24]) = собственный выход
модели (final-normed последний слой).

Статистика: Δ(L) = mean_{docs,p∈cond} CE − mean_{docs,p∈sol} CE (пул по 8 докам). Δ>0 =
увереннее в решении. Нуль: перестановка позиций внутри дока, B=200, сиды 1100+doc_idx,
null_mean_sd = sd(Δ_pooled) (D1 — sd СРЕДНЕГО).

Вердикты (a priori):
  A: SOLUTION_EASIER если Δ(L23) > null_mean_p99_abs(L23), иначе NO_SOLUTION_EDGE.
  B: EARLY_AVAILABLE если ∃ L<L23 с z(L)>1 (Δ значимо ПОЛОЖИТЕЛЬНО — решение
     увереннее уже на промежуточном слое); отрицательный z (решение СЛОЖНЕЕ) НЕ
     считается доступным; иначе L23_ONLY (дискретный readout).

Запуск (только так):
  setsid nohup ./run_one.sh at0_11f \
      ".venv/bin/python -u experiments/_audit_checks/at0_11f_math_answer.py" < /dev/null &

Само-аудит (AGENTS.md, до запуска):
  1. Одна f32-функция cep() для raw lens (H @ W, logsumexp, clip) — та же, что AT0_11b.
  2. Карта слоёв L -> hs[L+1]: модель 24 слоя, hs[24] = выход модели (C3 проверяет
     hs[24]@E^T == out.logits, max|diff| <= 1e-4).
  3. Окна a priori [0,128)/[128,255) — фиксированное позиционное деление, без парсинга.
  4. Нуль D1-корректен: статистика = среднее по докам, нуль = пул Δ_pooled по перестановкам,
     null_mean_sd = sd(Δ_pooled) (sd среднего); C5 ratio ~ sqrt(8).
  5. json.dump — только python-скаляры (float()/int()), allow_nan=False через dump_json_atomic.
  6. Контроли C1-C3, C5 читаются ПЕРВЫМИ; нарушение -> ABORT (status 2, вердиктов нет).
  7. smoke: AT0_11F_MAXDOCS=2 -> status SMOKE, C3/C5 report-only, вердиктов нет.
"""
import atexit
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from tools.artifact_io import dump_json_atomic  # noqa: E402

S = 256
LAYERS = [6, 12, 18, 19, 22, 23]        # jcache-номера; карта L -> hidden_states[L+1]
COND = (0, 128)                          # условие: позиции [0,128)
SOL = (128, 255)                         # решение: позиции [128,255)
B = 200
MAXDOCS = int(os.environ.get("AT0_11F_MAXDOCS", "8"))
OUT_SUFFIX = os.environ.get("AT0_11F_OUT_SUFFIX", "")
OUT = os.path.join(ROOT, "results/_audit_checks/at0_11f_math_answer%s.json" % OUT_SUFFIX)
TZ = os.path.join(ROOT, "docs/dynamic/TZ_AT0_11f_math_answer.md")
POOL = os.path.join(ROOT, "data/pool_exp27b_20261006.json")
MODEL = "/data/Qwen/Qwen3.5-0.8B"
EMBED_PATH = "/data/Qwen/Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors"
EMBED_KEY = "model.language_model.embed_tokens.weight"

SELF_SHA = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
T0 = time.time()
STARTED_AT = time.strftime("%Y-%m-%dT%H:%M:%S")
STATUS = {"status": "crash"}


# ── trackio (AGENTS: обязателен; TRACKIO_DIR — из env) ─
RUN = None
try:
    import trackio
    RUN = trackio.init(project="prism", name="at0_11f_r1", group="EXPERIMENT",
                       config={"started_at": STARTED_AT, "device": "cpu",
                               "model": "Qwen/Qwen3.5-0.8B", "log": "/tmp/at0_11f.log",
                               "revision": "r1", "script_sha": SELF_SHA})
except Exception as e:  # noqa: BLE001
    print(f"trackio init FAILED: {type(e).__name__}: {e} — продолжаю без trackio", flush=True)


def stage(name):
    if RUN is not None:
        try:
            RUN.log({"stage": name, "stage_s": round(time.time() - T0, 1)}, step=time.time() - T0)
        except Exception:  # noqa: BLE001
            pass


def _tk_atexit():
    if RUN is None:
        return
    try:
        RUN.log({"finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "status": STATUS["status"], "duration_s": round(time.time() - T0, 1)},
                step=time.time() - T0)
        RUN.finish()
    except Exception:  # noqa: BLE001
        pass


atexit.register(_tk_atexit)


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()[:16]


def load_e():
    from safetensors import safe_open
    with safe_open(EMBED_PATH, framework="pt") as f:
        return f.get_tensor(EMBED_KEY).float()


def cep(H, W, y):
    """CE = -log softmax(H @ W)[y] по позициям -> (len(y),) f32. Одна функция (raw lens)."""
    z = np.asarray(H, dtype=np.float32) @ np.asarray(W, dtype=np.float32)
    lse = np.logaddexp.reduce(z, axis=1)
    m = np.exp(z[np.arange(len(y)), y] - lse)
    return -np.log(np.clip(m, 1e-30, None))


def main():
    stage("load_pool")
    pool = json.load(open(POOL))
    math_ids = [np.asarray(ids, dtype=np.int64) for ids in pool["input_ids"]["math"][:MAXDOCS]]
    nd = len(math_ids)
    smoke = (nd < 8)
    print(f"# AT0_11f: {nd} math docs, S={S}, layers {LAYERS}, B={B}"
          f"{' [SMOKE]' if smoke else ''}", flush=True)

    # ---------- C1: пул ----------
    pool_fp = {i: hashlib.md5(math_ids[i][:16].tobytes()).hexdigest()[:16] for i in range(nd)}
    lens_ok = all(len(x) == S for x in math_ids)
    c1 = {"n_math_docs": nd, "all_len_256": lens_ok, "pool_fp": pool_fp,
          "ok": (nd == 8 and lens_ok) if not smoke else None}
    print(f"=== C1 (pool): nd={nd} all_len_256={lens_ok} -> "
          f"{'OK' if c1['ok'] else ('SMOKE' if smoke else 'FAIL')}", flush=True)

    stage("model_load")
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32,
                                             attn_implementation="eager")
    m.eval()
    E = load_e()
    V, D = E.shape
    ET_np = E.T.numpy().astype(np.float32)          # [D, V]
    print(f"# E: {tuple(E.shape)} V={V} ln(V)={float(np.log(V)):.4f}", flush=True)

    stage("forward")
    # CE_raw[L][i] = (S-1,) raw lens CE по позициям 0..254 для дока i, слоя L
    CE = {L: [] for L in LAYERS}
    logits23_0 = None
    H23_0 = None
    for i, ids in enumerate(math_ids):
        with torch.no_grad():
            out = m(input_ids=torch.tensor([ids.tolist()]), output_hidden_states=True)
        if i == 0:
            logits23_0 = out.logits[0, :S - 1].numpy().astype(np.float32)  # [255, V]
            H23_0 = out.hidden_states[24][0].numpy().astype(np.float32)[:S - 1]  # [255, D]
        for L in LAYERS:
            H = out.hidden_states[L + 1][0].numpy().astype(np.float32)[:S - 1]  # [255, D]
            CE[L].append(cep(H, ET_np, ids[1:S]))       # y[p]=ids[p+1], p=0..254
        if (i + 1) % 4 == 0:
            print(f"# docs {i + 1}/{nd} ({time.time() - T0:.0f}s)", flush=True)

    # ---------- C3: провенанс readout (raw lens L23 == logits модели, ТОЖЕ док 0) ----------
    z23 = H23_0 @ ET_np
    diff23 = float(np.abs(z23 - logits23_0).max())
    c3 = {"max_abs_diff_rawL23_vs_logits": diff23,
          "gate": 1e-4, "ok": (diff23 <= 1e-4) if not smoke else None}
    print(f"=== C3 (raw lens L23 == model logits): max|diff| = {diff23:.2e} "
          f"(gate 1e-4) -> {'OK' if c3['ok'] else ('SMOKE' if smoke else 'FAIL')}", flush=True)

    # ---------- C2: структура ----------
    max_ce = 0.0
    min_ce = float("inf")
    all_finite = True
    for L in LAYERS:
        for i in range(nd):
            ce = CE[L][i]
            max_ce = max(max_ce, float(ce.max()))
            min_ce = min(min_ce, float(ce.min()))
            all_finite = all_finite and bool(np.isfinite(ce).all())
    c2 = {"n_docs": nd, "S": S, "n_layers": len(LAYERS), "all_finite": all_finite,
          "min_ce": min_ce, "max_ce": max_ce, "ln_V": float(np.log(V)),
          "ok": (all_finite and min_ce >= -1e-9 and nd == 8 and S == 256)
                if not smoke else None}
    print(f"=== C2 (structure): finite={all_finite} min_ce={min_ce:.4f} max_ce={max_ce:.4f} "
          f"(ln_V={float(np.log(V)):.4f}) -> {'OK' if c2['ok'] else ('SMOKE' if smoke else 'FAIL')}",
          flush=True)

    # ---------- Δ(L) по слоям + нули ----------
    stage("deltas_nulls")
    _p = np.arange(S - 1, dtype=np.float64)
    per_layer = {}
    c5_ratios = {}
    for L in LAYERS:
        # per-doc Δ
        delta_per_doc = []
        for i in range(nd):
            ce = CE[L][i]
            mean_cond = float(ce[COND[0]:COND[1]].mean())
            mean_sol = float(ce[SOL[0]:SOL[1]].mean())
            delta_per_doc.append(mean_cond - mean_sol)
        delta_pooled_obs = float(np.mean(delta_per_doc))
        # per-doc CE (для отчёта)
        ce_cond = [float(CE[L][i][COND[0]:COND[1]].mean()) for i in range(nd)]
        ce_sol = [float(CE[L][i][SOL[0]:SOL[1]].mean()) for i in range(nd)]
        # нули: перестановка позиций внутри дока
        null_pooled = np.empty(B)
        null_perdoc = np.empty((B, nd))
        for i in range(nd):
            rng = np.random.default_rng(1100 + i)
            ce = CE[L][i]
            for b in range(B):
                perm = rng.permutation(S - 1)
                null_perdoc[b, i] = float(ce[perm[COND[0]:COND[1]]].mean()
                                          - ce[perm[SOL[0]:SOL[1]]].mean())
        null_pooled = null_perdoc.mean(axis=1)
        null_mean_sd = float(null_pooled.std(ddof=1))
        null_mean_p99 = float(np.percentile(np.abs(null_pooled), 99))
        null_perdoc_sd = float(null_perdoc.ravel().std(ddof=1))
        ratio = null_perdoc_sd / null_mean_sd
        c5_ratios[L] = round(ratio, 4)
        z = delta_pooled_obs / null_mean_sd if null_mean_sd > 0 else 0.0
        per_layer[L] = {
            "delta": round(delta_pooled_obs, 6), "z": round(z, 3),
            "null_mean_sd": round(null_mean_sd, 6), "null_mean_p99_abs": round(null_mean_p99, 6),
            "null_perdoc_sd": round(null_perdoc_sd, 6),
            "CE_cond": round(float(np.mean(ce_cond)), 4), "CE_sol": round(float(np.mean(ce_sol)), 4),
            "CE_cond_per_doc": [round(x, 4) for x in ce_cond],
            "CE_sol_per_doc": [round(x, 4) for x in ce_sol],
            "delta_per_doc": [round(x, 4) for x in delta_per_doc],
        }
        print(f"L{L:2d}: Δ={delta_pooled_obs:+.4f} z={z:+6.2f} "
              f"null_mean_p99={null_mean_p99:.4f} CE_cond={np.mean(ce_cond):.3f} "
              f"CE_sol={np.mean(ce_sol):.3f} ratio={ratio:.3f}", flush=True)

    # ---------- C5: масштаб нуля (ratio = perdoc_sd/mean_sd ~ sqrt(nd)) ----------
    c5 = {"ratios": c5_ratios, "sqrt_nd": float(np.sqrt(nd)), "gate": [0.75, 1.30],
          "ok": (all(0.75 <= r / np.sqrt(nd) <= 1.30 for r in c5_ratios.values()) and nd == 8)
                if not smoke else None}
    print(f"=== C5 (null scale ratio ~ sqrt(nd)={np.sqrt(nd):.3f}): {c5_ratios} -> "
          f"{'OK' if c5['ok'] else ('SMOKE' if smoke else 'FAIL')}", flush=True)

    gates = {
        "c1_pool": c1["ok"],
        "c2_structure": c2["ok"],
        "c3_provenance": c3["ok"],
        "c5_null_scale": c5["ok"],
    }
    gates_ok = all(v for v in gates.values() if v is not None)
    print("=== GATES: %s" % gates, flush=True)

    # ---------- smoke / abort ----------
    if smoke:
        payload = {
            "experiment": "AT0_11f", "machine": "AT0_11f", "subrevision": "r1",
            "prereg": os.path.relpath(TZ, ROOT), "status": "SMOKE", "nd": nd, "B": B,
            "fa_layers": LAYERS, "S": S,
            "windows": {"condition": list(COND), "solution": list(SOL)},
            "controls": {"c1": c1, "c2": c2, "c3": c3, "c5": c5, "gates": gates},
            "per_layer": per_layer,
            "duration_s": round(time.time() - T0, 1), "marker": "SMOKE_AT0_11F_DONE"}
        dump_json_atomic(payload, OUT)
        print(f"ARTEFAKT: {OUT} (status=SMOKE)", flush=True)
        print("SMOKE_AT0_11F_DONE", flush=True)
        return

    if not gates_ok:
        payload = {
            "experiment": "AT0_11f", "machine": "AT0_11f", "subrevision": "r1",
            "prereg": os.path.relpath(TZ, ROOT), "status": "ABORT", "nd": nd, "B": B,
            "fa_layers": LAYERS, "S": S,
            "windows": {"condition": list(COND), "solution": list(SOL)},
            "controls": {"c1": c1, "c2": c2, "c3": c3, "c5": c5, "gates": gates},
            "duration_s": round(time.time() - T0, 1), "marker": None}
        dump_json_atomic(payload, OUT)
        print(f"ARTEFAKT: {OUT} (status=ABORT, вердиктов нет)", flush=True)
        sys.exit(2)

    # ---------- вердикты ----------
    L23 = per_layer[23]
    vA = "SOLUTION_EASIER" if (L23["delta"] > L23["null_mean_p99_abs"]) else "NO_SOLUTION_EDGE"
    early_layers = [L for L in LAYERS if L < 23]
    # EARLY_AVAILABLE: есть ли значимое ПОЛОЖИТЕЛЬНОЕ преимущество решения (z>1) на
    # промежуточном слое (не любой значимый z — отрицательный z = решение СЛОЖНЕЕ).
    any_early_pos = any(per_layer[L]["z"] > 1 for L in early_layers)
    vB = "EARLY_AVAILABLE" if any_early_pos else "L23_ONLY"
    early_pos_layers = [L for L in early_layers if per_layer[L]["z"] > 1]
    print(f"=== VERDICTS: A={vA} (Δ_L23={L23['delta']:+.4f} vs p99 {L23['null_mean_p99_abs']:.4f}) "
          f"B={vB} (early positive-z layers: {early_pos_layers}; "
          f"early z={[per_layer[L]['z'] for L in early_layers]})", flush=True)

    trk = {"ok": RUN is not None, "error": None if RUN is not None else "trackio unavailable"}
    if RUN is None:
        try:
            import trackio  # noqa: F401
            trk = {"ok": True, "error": None}
        except Exception as e:  # noqa: BLE001
            trk = {"ok": False, "error": repr(e)}

    payload = {
        "experiment": "AT0_11f", "machine": "AT0_11f", "subrevision": "r1",
        "prereg": {"path": os.path.relpath(TZ, ROOT), "sha256": sha16(TZ),
                   "role": "ТЗ AT0_11f (math: CE по окнам условие→решение)"},
        "status": "ok", "nd": 8, "B": B, "fa_layers": LAYERS, "S": S,
        "windows": {"condition": list(COND), "solution": list(SOL)},
        "controls": {"c1_pool": c1, "c2_structure": c2, "c3_provenance": c3,
                     "c5_null_scale": c5, "gates": gates},
        "block_A": {
            "delta_L23": L23["delta"], "null_mean_p99_abs_L23": L23["null_mean_p99_abs"],
            "z_L23": L23["z"], "verdict": vA,
            "rule": "SOLUTION_EASIER: Δ(L23) > null_mean_p99_abs(L23); иначе NO_SOLUTION_EDGE "
                    "(Δ = mean_cond − mean_sol, пул по 8 math-докам; raw lens; окна a priori)",
        },
        "block_B": {
            "per_layer": {L: {"delta": per_layer[L]["delta"], "z": per_layer[L]["z"],
                              "null_mean_sd": per_layer[L]["null_mean_sd"],
                              "null_mean_p99_abs": per_layer[L]["null_mean_p99_abs"]}
                         for L in LAYERS},
            "verdict": vB,
            "early_positive_z_layers": early_pos_layers,
            "rule": "EARLY_AVAILABLE: ∃ L<L23 с z(L)>1 (Δ(L) значимо ПОЛОЖИТЕЛЬНО — решение "
                    "увереннее); иначе L23_ONLY (дискретный readout, преимущество решения только "
                    "на L23). Отрицательный z (решение СЛОЖНЕЕ) НЕ считается «доступным».",
        },
        "block_C": {
            "per_layer": {L: {"delta": per_layer[L]["delta"], "z": per_layer[L]["z"],
                              "CE_cond": per_layer[L]["CE_cond"], "CE_sol": per_layer[L]["CE_sol"],
                              "delta_per_doc": per_layer[L]["delta_per_doc"]}
                         for L in LAYERS},
            "note": "отчёт: raw lens CE по окнам (условие/решение), per-doc Δ",
        },
        "verdicts": {"A_solution": vA, "B_depth": vB},
        "sources": {
            "model": MODEL, "embed": {"path": EMBED_PATH, "sha256": sha16(EMBED_PATH)},
            "pool": {"path": os.path.relpath(POOL, ROOT), "sha256": sha16(POOL)},
            "script": {"path": os.path.relpath(__file__, ROOT), "sha256": SELF_SHA[:16]},
        },
        "note": "a priori окна [0,128)/[128,255) (фикс. позиционное деление, без парсинга); "
                "raw lens (как AT0_11/11b), карта L->hs[L+1]; L23 (hs[24]) = собственный выход "
                "модели (C3: raw lens L23 == logits, max|diff| <= 1e-4); 8 math-доков по 256 токенов",
        "trackio": trk,
        "started_at": STARTED_AT, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "duration_s": round(time.time() - T0, 1),
        "script_sha256": SELF_SHA,
        "marker": "AT0_11F_DONE"}
    dump_json_atomic(payload, OUT)
    STATUS["status"] = "ok"
    stage("done")
    print(f"ARTEFAKT: {OUT} ({os.path.getsize(OUT)} B)", flush=True)
    print("AT0_11F_DONE", flush=True)


if __name__ == "__main__":
    main()
