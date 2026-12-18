#!/usr/bin/env python3
"""AT0_15 — «Готовность без ответа»: label-free score по логитам + его калибровка (machine at0_15, r1).

Пре-рег: docs/dynamic/TZ_AT0_15_label_free.md (r1).
Данные те же, что AT0_14: кэши E-27b (L6/12/18/19/22/23) + data/pool_exp27b_20261006.json + таблица
эмбеддингов E. Полная модель НЕ грузится, 0 форвардов. Загрузчики (load_e/h_series/_rowgeom) берутся
из at0_14_tilt_rank.py как модуль — ОДИН источник пайплайна; sha256 этого модуля пишется в артефакт
(sources.loader_at0_14), чтобы связка была проверяема.

Что нового против AT0_14: сохраняются и анализируются ТОЛЬКО label-free величины
  d1 = z_(1)-z_(2), pmax = exp(z_(1)-lse), H(p) = lse - E_p[z], a1 = argmax
и их связь с меткой c = [a1 == y] через AUC / risk-coverage / стабильность между слоями.

Запуск (только так):
  setsid nohup ./run_one.sh at0_15 "python3 experiments/trackio_run.py at0_15_label_free \
      --rev r1 --seed 15 --device cpu --model Qwen/Qwen3.5-0.8B -- \
      .venv/bin/python -u experiments/_audit_checks/at0_15_label_free.py" < /dev/null &

Само-аудит (AGENTS.md 1–10):
1. одна функция AUC (_auc, тай-брейк 0.5) и один пайплайн score (_label_free) — на наблюдаемой стороне
   и на всех нулях; 2. G1–G6 до вердиктов, провал → ABORT/exit 2; 3. всё в f64 после f32-матмулов,
   None от spearman/AUC → 0.0/NOT_TESTABLE, не NaN; 4. dump_json_atomic(allow_nan=False), _f() падает
   на non-finite; 5. самопроверка AUC (G4) печатается ПЕРВОЙ; 6. сиды: 15 (bootstrap/N_shuf), 15 (N_perm,
   метки внутри дока), N3 — соседний док; 7. вердикты — по §5 ТЗ буквально; 8. SMOKE (AT15_MAXDOCS /
   AT15_LAYERS) пишет в *_smoke.json и вердиктов не публикует.
"""
import os
import sys
import json
import time
import importlib.util

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from tools.artifact_io import dump_json_atomic  # noqa: E402
from prism.core.nulls_and_stats import spearman  # noqa: E402

OUT = os.path.join(ROOT, "results/_audit_checks/at0_15_label_free.json")
if os.environ.get("AT15_MAXDOCS") or os.environ.get("AT15_LAYERS"):
    OUT = OUT.replace(".json", "_smoke.json")
PREREG = "docs/dynamic/TZ_AT0_15_label_free.md"
REF_AT0_14 = os.path.join(ROOT, "results/_audit_checks/at0_14_tilt_rank.json")
REF_PREV = os.path.join(ROOT, "results/_audit_checks/at0_15_label_free_r1a.json")  # предыдущая ревизия машины
LOADER = os.path.join(ROOT, "experiments/_audit_checks/at0_14_tilt_rank.py")

ALL_LAYERS = [6, 12, 18, 19, 22, 23]
MAXDOCS = int(os.environ.get("AT15_MAXDOCS", "32"))
LAYERS = [int(x) for x in os.environ.get("AT15_LAYERS", ",".join(map(str, ALL_LAYERS))).split(",")]
SMOKE = (MAXDOCS < 32) or (LAYERS != ALL_LAYERS)

B_BOOT = 2000      # bootstrap по докам
B_NULL = 2000      # N_perm / N_shuf
B_COV = 500        # симуляция случайного покрытия
SEED = 15
MIN_POS = 20       # §4.4: минимум положительных для вердикта по слою
QS = [0.05, 0.10, 0.25, 0.50]
SCORES = ("d1", "pmax", "H")


def _f(x):
    v = float(x)
    if not np.isfinite(v):
        raise ValueError(f"non-finite metric: {v}")
    return v


def _sha256_file(path, chunk=1 << 22):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _md5_file(path, chunk=1 << 22):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load_loader():
    spec = importlib.util.spec_from_file_location("at0_14_mod", LOADER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # модуль без побочных эффектов: main() под __main__
    for name in ("load_e", "h_series", "_rowgeom", "_sha256_np"):
        if not hasattr(mod, name):
            raise SystemExit(f"ABORT: в {LOADER} нет {name} — связка с AT0_14 сломана")
    return mod


# ---------------------------------------------------------------- статистика

def _avg_ranks(x):
    """Средние ранги (1-based) с корректной обработкой тай-групп — ВЕКТОРИЗОВАННО.

    Группа из c равных значений, начинающаяся с 0-based индекса s (в отсортированном массиве),
    занимает ранги s+1..s+c, средний = s + (c+1)/2. Python-цикл по 4096 элементам на каждый
    из ~24 тыс. вызовов AUC давал 16 мин прогона; этот вариант — тот же результат, ~10x быстрее.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    _, starts, counts = np.unique(xs, return_index=True, return_counts=True)
    avg = starts.astype(np.float64) + (counts.astype(np.float64) + 1.0) / 2.0
    out = np.empty(n, dtype=np.float64)
    out[order] = np.repeat(avg, counts)
    return out


def _auc(score, label):
    """AUC (Mann–Whitney, тай-брейк 0.5). None, если один из классов пуст."""
    s = np.asarray(score, dtype=np.float64)
    y = np.asarray(label, dtype=bool)
    n1 = int(y.sum())
    n0 = int(y.size - n1)
    if n1 == 0 or n0 == 0:
        return None
    r = _avg_ranks(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _auc_selfcheck():
    """G4: три синтетических случая ДО прогона (падение = ABORT)."""
    rng = np.random.default_rng(SEED)
    y = rng.integers(0, 2, 20000).astype(bool)
    # (i) идеальное разделение
    a1 = _auc(y.astype(float) + rng.normal(0, 0.01, y.size), y)
    # (ii) независимые score и метка (n=1e5)
    n = 100000
    y2 = rng.integers(0, 2, n).astype(bool)
    a2 = _auc(rng.normal(size=n), y2)
    # (iii) все в одной тай-группе
    a3 = _auc(np.zeros(1000), rng.integers(0, 2, 1000).astype(bool))
    ok = (abs(a1 - 1.0) < 1e-12) and (abs(a2 - 0.5) < 0.01) and (abs(a3 - 0.5) < 1e-12)
    return {"perfect": _f(a1), "independent": _f(a2), "all_tie": _f(a3), "ok": bool(ok)}


def _doc_groups(doc_idx, nd):
    """Индексы позиций по докам: единственный способ ресеплинга (кластер = док)."""
    return [np.flatnonzero(doc_idx == d) for d in range(nd)]


def _resample(groups, nd, rng):
    pick = rng.integers(0, nd, nd)
    return np.concatenate([groups[d] for d in pick])


def _bootstrap_auc(score, label, groups, nd, rng):
    """95 % CI по докам: ресеплинг доков С ВОЗВРАЩЕНИЕМ (кратности сохраняются)."""
    vals = []
    for _ in range(B_BOOT):
        idx = _resample(groups, nd, rng)
        a = _auc(score[idx], label[idx])
        if a is not None:
            vals.append(a)
    if not vals:
        return None, None
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _perm_labels(label, groups, rng):
    """N_perm: метки переставляются ВНУТРИ дока (сохраняет базовую долю каждого дока)."""
    out = np.empty_like(label)
    for idx in groups:
        out[idx] = label[rng.permutation(idx)]
    return out


def _prec_at_k(score, label, k, rng=None):
    """Точность среди k отобранных по score (убывание).

    Тай-брейк: при `rng` задан — добавка 1e-9 (порядок тай-группы случаен, но воспроизводим);
    при `rng=None` (путь нуля) — детерминированный mergesort по score, без шума.
    """
    n = score.size
    if k <= 0 or k > n:
        return None
    if rng is not None:
        key = score + rng.normal(0, 1e-9, n)
        sel = np.argpartition(-key, k - 1)[:k]
    else:
        sel = np.argsort(-score, kind="mergesort")[:k]
    return float(np.mean(label[sel]))


def _boot_prec(score, label, groups, nd, k_frac, rng):
    """CI точности при покрытии k_frac — тот же ресеплинг по докам, k пересчитывается в ресемпле."""
    vals = []
    for _ in range(B_COV):
        idx = _resample(groups, nd, rng)
        k = int(round(k_frac * idx.size))
        p = _prec_at_k(score[idx], label[idx], k, rng)
        if p is not None:
            vals.append(p)
    if not vals:
        return None, None
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _dist(vals):
    """Спектр реплик: mean/p50/p95/p99 (+B), чтобы правило пересчитывалось с диска."""
    if not vals:
        return None
    a = np.asarray(vals, dtype=np.float64)
    return {"B": int(a.size), "mean": _f(a.mean()), "p50": _f(np.percentile(a, 50)),
            "p95": _f(np.percentile(a, 95)), "p99": _f(np.percentile(a, 99))}


def _bootstrap_auc_iid(score, label, rng):
    """iid-CI (по позициям) — публикуется РЯДОМ с доковым: разница и есть вклад кластеризации."""
    vals = []
    n = score.size
    for _ in range(B_BOOT):
        idx = rng.integers(0, n, n)
        a = _auc(score[idx], label[idx])
        if a is not None:
            vals.append(a)
    if not vals:
        return None, None
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _boot_prec_iid(score, label, k_frac, rng):
    vals = []
    n = score.size
    for _ in range(B_COV):
        idx = rng.integers(0, n, n)
        p = _prec_at_k(score[idx], label[idx], int(round(k_frac * n)), rng)
        if p is not None:
            vals.append(p)
    if not vals:
        return None, None
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _ni(prec, base):
    """Нормированный прирост: (prec-base)/(1-base). None, если base=1."""
    if prec is None or base is None or base >= 1.0:
        return None
    return float((prec - base) / (1.0 - base))


# ---------------------------------------------------------------- основной прогон

def label_free(Z, g):
    """Label-free величины строки логитов [S,V]: d1, pmax, H. y НЕ участвует."""
    rowmax = g["rowmax"]                       # f64
    second = g["second"]                       # f64
    d1 = rowmax - second
    pmax = np.exp(rowmax - g["lse"])
    # H = lse - E_p[z], E_p[z] = sum(pz*z)/s, pz = exp(z-rowmax); чанками, суммы в f64.
    # Всё в torch-тензорах (numpy-скаляры в torch вызывают DeprecationWarning numpy 2.0 и лишние копии).
    Zt = torch.from_numpy(Z)
    rmax_full = torch.from_numpy(rowmax.astype(np.float32)).unsqueeze(1)
    n = Z.shape[0]
    num = torch.zeros(n, dtype=torch.float64)
    den = torch.zeros(n, dtype=torch.float64)
    for i in range(0, n, 16):
        blk = Zt[i:i + 16]
        pz = torch.exp(blk - rmax_full[i:i + 16])
        den[i:i + 16] = pz.sum(dim=1, dtype=torch.float64)
        num[i:i + 16] = (pz.to(torch.float64) * blk.to(torch.float64)).sum(dim=1)
    Ep = (num / den).numpy()
    H = g["lse"] - Ep
    return {"d1": d1, "pmax": pmax, "H": H}


def _decide(per_layer, stab, layers, acc_obs=None):
    """Правила §5 ТЗ — ОДНА чистая функция: исполняема в тестах на синтетике (AGENTS п.2, R10).

    Возвращает (verdicts, rules). Никакого I/O, никакого состояния: вход — только то, что лежит
    в артефакте, поэтому правила пересчитываются с диска и тестируются поштучно.
    """
    # ---- вердикты §5 ТЗ
    if acc_obs is None:                     # один источник: те же поля, что в артефакте
        acc_obs = {int(k): v["base_acc"] for k, v in per_layer.items()}
    verdicts, rules = {}, {}
    Lstar = max(layers, key=lambda L: acc_obs[L]) if layers else None
    rules["V1"] = ("READINESS_RANKED ⟺ на L*: AUC(d1)≥0.75 И CI_low>0.5 И AUC>null_perm_p99.9 "
                   "(p95 при 2016/2080 ≈0.515 — конъюнкт был бы вакуумным); AUC≥0.75 при CI, "
                   "задевающем 0.5 → READINESS_WEAK; иначе READINESS_NOT_RANKED")
    if Lstar is not None and per_layer[str(Lstar)]["testable"]:
        a = per_layer[str(Lstar)]["auc"]["d1"]
        if a["obs"] is None:
            verdicts["V1"] = "NOT_TESTABLE"
        elif a["obs"] >= 0.75 and a["ci_low"] is not None and a["ci_low"] > 0.5 \
                and a["null_perm_p999"] is not None and a["obs"] > a["null_perm_p999"]:
            verdicts["V1"] = "READINESS_RANKED"
        elif a["obs"] >= 0.75:
            verdicts["V1"] = "READINESS_WEAK"
        else:
            verdicts["V1"] = "READINESS_NOT_RANKED"
    else:
        verdicts["V1"] = "NOT_TESTABLE"
    verdicts["_Lstar"] = Lstar

    rules["V2"] = ("READINESS_SELECTIVE ⟺ на L*: NI≥0.5 И CI_low(prec@0.10)>base_acc, "
                   "NI=(prec-base)/(1-base); 0<NI<0.5 → SELECTIVE_MARGINAL; NI≤0 → SELECTIVE_NULL")
    if Lstar is not None and per_layer[str(Lstar)]["testable"]:
        rc = per_layer[str(Lstar)]["risk_coverage"]["0.1"]
        base = per_layer[str(Lstar)]["base_acc"]
        if rc["prec"] is None or rc["ci_low"] is None or rc["NI"] is None:
            verdicts["V2"] = "NOT_TESTABLE"
        elif rc["NI"] >= 0.5 and rc["ci_low"] > base:
            verdicts["V2"] = "READINESS_SELECTIVE"
        elif rc["NI"] > 0.0:
            verdicts["V2"] = "SELECTIVE_MARGINAL"
        else:
            verdicts["V2"] = "SELECTIVE_NULL"
    else:
        verdicts["V2"] = "NOT_TESTABLE"

    rules["V3"] = ("STABILITY_IS_ENOUGH ⟺ на L∈{18,19}: AUC(stab_l→23; c_L) ≥ AUC(d1_L) − 0.05 "
                   "И AUC_stab > 0.5 И CI_low(AUC_stab) > 0.5 (оба слоя; иначе SCORE_NEEDED; "
                   "нет слоя 23 → NOT_TESTABLE)")
    v3vals = {}
    for L in (18, 19):
        if str(L) not in per_layer or str(L) not in stab:
            v3vals[str(L)] = "NOT_TESTABLE(layer)"
            continue
        if not per_layer[str(L)]["testable"]:
            v3vals[str(L)] = "NOT_TESTABLE(layer)"
            continue
        st = stab[str(L)]
        a_s, a_d = st["auc_stab"], per_layer[str(L)]["auc"]["d1"]["obs"]
        if a_s is None or a_d is None or st["auc_stab_ci_low"] is None:
            v3vals[str(L)] = "NOT_TESTABLE(auc)"
        elif a_s >= a_d - 0.05 and a_s > 0.5 and st["auc_stab_ci_low"] > 0.5:
            v3vals[str(L)] = "ENOUGH"
        else:
            v3vals[str(L)] = "NOT_ENOUGH"
    verdicts["_V3_by_layer"] = v3vals
    if not v3vals:
        verdicts["V3"] = "NOT_TESTABLE"
    elif all(v == "ENOUGH" for v in v3vals.values()):
        verdicts["V3"] = "STABILITY_IS_ENOUGH"
    elif any(v.startswith("NOT_TESTABLE") for v in v3vals.values()):
        verdicts["V3"] = "NOT_TESTABLE"
    else:
        verdicts["V3"] = "SCORE_NEEDED"

    rules["V4"] = ("только ТЕСТИРУЕМЫЕ слои T={18,19,22,23} (n_correct≥20): "
                   "CONFIDENCE_APPEARS_WITH_DECISION ⟺ Spearman(AUC_l(d1), base_acc_l) ≥ 0.9 по T "
                   "И AUC(18)>null_perm_p99.9(18); CONFIDENCE_NOT_RANKED ⟺ AUC(18)≤p99.9(18); "
                   "иначе CONFIDENCE_DECOUPLED. AUC(6)/AUC(12) — только descriptive (testable=false)")
    T = [L for L in (18, 19, 22, 23) if L in layers and per_layer[str(L)]["testable"]]
    v4, v4rho = "NOT_TESTABLE", None
    if len(T) >= 3:
        aucs = [per_layer[str(L)]["auc"]["d1"]["obs"] for L in T]
        bases = [per_layer[str(L)]["base_acc"] for L in T]
        a18 = per_layer.get("18", {}).get("auc", {}).get("d1", {})
        if all(x is not None for x in aucs) and a18.get("obs") is not None \
                and a18.get("null_perm_p999") is not None:
            rho = spearman(np.asarray(bases), np.asarray(aucs))
            v4rho = 0.0 if rho is None else float(rho)
            if v4rho >= 0.9 and a18["obs"] > a18["null_perm_p999"]:
                v4 = "CONFIDENCE_APPEARS_WITH_DECISION"
            elif a18["obs"] <= a18["null_perm_p999"]:
                v4 = "CONFIDENCE_NOT_RANKED"
            else:
                v4 = "CONFIDENCE_DECOUPLED"
    verdicts["V4"] = v4
    verdicts["_V4_layers_tested"] = T
    verdicts["_V4_note"] = ("ρ считается по 4 точкам, где допустимы только 1.0/0.8/0.6/…, поэтому ρ≥0.9 "
                            "эквивалентно ρ=1.0: правило проверяет МОНОТОННОСТЬ AUC(d1) по глубине и не "
                            "отличает «уверенность следует за решением» от «обе величины растут с глубиной»")
    verdicts["_spearman_auc_base"] = v4rho

    return verdicts, rules


def main():
    t0 = time.time()
    stages = {}
    rng = np.random.default_rng(SEED)

    sc = _auc_selfcheck()
    print(f"=== G4 AUC selfcheck perfect={sc['perfect']:.6f} independent={sc['independent']:.4f} "
          f"all_tie={sc['all_tie']:.4f} ok={sc['ok']}", flush=True)

    L14 = load_loader()
    pool = json.load(open(L14.POOL))
    docs = []
    for dom in sorted(pool["input_ids"]):
        for si, ids in enumerate(pool["input_ids"][dom]):
            docs.append((dom, si, np.asarray(ids, dtype=np.int64)))
    docs = docs[:MAXDOCS]
    nd = len(docs)
    S = L14.S
    print(f"# AT0_15 r1a: {nd} docs, layers {LAYERS}" + (" [SMOKE]" if SMOKE else ""), flush=True)

    E = L14.load_e()
    V, D = int(E.shape[0]), int(E.shape[1])
    g5 = (V, D) == (248320, 1024)
    print(f"=== G5 E {tuple(E.shape)}: {'OK' if g5 else 'ABORT'}", flush=True)
    e_sha = L14._sha256_np(E.numpy())

    cks = {L: torch.load(L14.JC[L], map_location="cpu", weights_only=False, mmap=True) for L in LAYERS}
    ck23 = torch.load(L14.JC[23], map_location="cpu", weights_only=False, mmap=True)

    rebuilt = {}
    for d, ps in pool["input_ids"].items():
        blob = b"".join(np.asarray(x, dtype="int64").tobytes() for x in ps)
        rebuilt[d] = __import__("hashlib").sha256(blob).hexdigest()[:12]
    rebuilt_full = {}
    for d, ps in pool["input_ids"].items():
        blob = b"".join(np.asarray(x, dtype="int64").tobytes() for x in ps)
        rebuilt_full[d] = __import__("hashlib").sha256(blob).hexdigest()
    g2 = all(ck23["pool_fp"][d] == rebuilt[d] for d in pool["input_ids"])
    _g2_full = all(rebuilt_full[d][:len(ck23["pool_fp"][d])] == ck23["pool_fp"][d]
                  for d in pool["input_ids"])
    print(f"=== G2 pool_fp 4/4={g2}", flush=True)

    u128 = torch.tensor([int(t) for t in ck23["U128"]])
    rng_ck = np.random.default_rng(3)
    keys23 = list(ck23["P128_RAW"].keys())
    diffs = []
    for k in [keys23[i] for i in rng_ck.choice(len(keys23), 100, replace=False)]:
        h = torch.from_numpy(np.asarray(ck23["H"][k], dtype=np.float32))
        p_u = torch.softmax(h @ E.T, dim=-1)[u128]
        raw = torch.from_numpy(np.asarray(ck23["P128_RAW"][k], dtype=np.float32))
        diffs.append(float((p_u - raw).abs().max()))
    pipe_max = max(diffs)
    g1 = pipe_max <= 1e-5
    print(f"=== G1 pipeline max|Δ|={pipe_max:.2e}: {'OK' if g1 else 'ABORT'}", flush=True)
    stages["load_caches"] = float(time.time() - t0)

    early_ok = bool(sc["ok"] and g1 and g2 and g5)
    if not early_ok:
        payload = {"experiment": "AT0_15", "machine": "at0_15", "machine_subrevision": "r1c",
                   "marker": "AT0_15_DONE", "status": "ABORT", "smoke": bool(SMOKE),
                   "prereg": PREREG, "prereg_sha256": _sha256_file(os.path.join(ROOT, PREREG)),
                   "script_sha256": _sha256_file(os.path.abspath(__file__)),
                   "gates": {"G4_auc_selfcheck": sc, "G1_pipeline_maxdiff": _f(pipe_max),
                             "G1_ok": bool(g1), "G2_pool_fp": rebuilt, "G2_ok": bool(g2),
                             "G5_E_shape": [V, D], "G5_ok": bool(g5)},
                   "verdicts": {}, "abort_reason": "ранний гейт (G1/G2/G4/G5) не пройден — проход не запускался",
                   "stages": stages, "duration_s": _f(time.time() - t0)}
        dump_json_atomic(payload, OUT)
        print(f"ABORT рано (G1={g1} G2={g2} G4={sc['ok']} G5={g5}); артефакт {OUT}, вердиктов нет",
              flush=True)
        print("ABORT_AT0_15_EARLY_GATE", flush=True)
        sys.exit(2)

    # ---- проход: собираем label-free и метку по (док, слой, позиция)
    lbf = {L: {"d1": [], "pmax": [], "H": [], "a1": []} for L in LAYERS}
    lab = {L: [] for L in LAYERS}
    y_all = []
    for di, (dom, si, ids) in enumerate(docs):
        y = ids[1:S + 1]
        y_all.append(y)
        for L in LAYERS:
            H_ = L14.h_series(cks[L], dom, si)
            Z = (torch.from_numpy(H_) @ E.T).numpy()
            g = L14._rowgeom(Z)
            lf = label_free(Z, g)
            for k in ("d1", "pmax", "H"):
                lbf[L][k].append(lf[k].astype(np.float64))
            lbf[L]["a1"].append(g["amax"].astype(np.int64))
            lab[L].append((g["amax"] == y))
            del Z, g, lf
        if di % 8 == 0:
            print(f"# doc {di + 1}/{nd} t={time.time() - t0:.0f}s", flush=True)
    stages["pass"] = float(time.time() - t0)

    nd_eff = nd
    doc_idx = np.repeat(np.arange(nd_eff), S)

    per_layer = {}
    acc_obs = {}
    for L in LAYERS:
        d1 = np.concatenate(lbf[L]["d1"])
        pmax = np.concatenate(lbf[L]["pmax"])
        Hv = np.concatenate(lbf[L]["H"])
        _a1 = np.concatenate(lbf[L]["a1"])
        c = np.concatenate(lab[L])
        base = float(c.mean())
        acc_obs[L] = base
        scores = {"d1": d1, "pmax": pmax, "H": Hv}
        ncorrect = int(c.sum())
        testable = ncorrect >= MIN_POS

        entry = {"base_acc": _f(base), "n": int(c.size), "n_correct": ncorrect,
                 "testable": bool(testable), "tie_frac_d1": _f(np.mean(d1 == 0) if d1.size else 0.0),
                 "auc": {}, "risk_coverage": {}}
        # --- AUC + CI + нули (нули считаются и при testable=false: это описательно, в вердикт не идёт)
        groups = _doc_groups(doc_idx, nd_eff)
        perm_cache = [_perm_labels(c, groups, rng) for _ in range(B_NULL)]
        for name in SCORES:
            s = scores[name]
            a = _auc(s, c)
            lo, hi = _bootstrap_auc(s, c, groups, nd_eff, rng)
            lo_i, hi_i = _bootstrap_auc_iid(s, c, rng)     # iid-CI рядом: разница = вклад кластеризации
            # N_perm: те же перестановки меток для всех score (один нуль на слой, консистентно)
            vals_p = [_auc(s, lab_p) for lab_p in perm_cache]
            vals_s = [_auc(rng.permutation(s), c) for _ in range(B_NULL)]
            entry["auc"][name] = {
                "obs": (_f(a) if a is not None else None),
                "ci_low": (_f(lo) if lo is not None else None),
                "ci_high": (_f(hi) if hi is not None else None),
                "ci_iid_low": (_f(lo_i) if lo_i is not None else None),
                "ci_iid_high": (_f(hi_i) if hi_i is not None else None),
                "null_perm": _dist(vals_p), "null_shuf": _dist(vals_s),
                "null_perm_p95": (float(np.percentile(vals_p, 95)) if vals_p else None),
                "null_perm_p999": (float(np.percentile(vals_p, 99.9)) if vals_p else None),
            }
        # --- risk-coverage по d1 (primary)
        for q in QS:
            k = int(round(q * c.size))
            p = _prec_at_k(d1, c, k, rng)
            ni_v = _ni(p, base)
            lo, hi = _boot_prec(d1, c, groups, nd_eff, q, rng)
            lo_i, hi_i = _boot_prec_iid(d1, c, q, rng)
            # нуль покрытия — ТА ЖЕ функция _prec_at_k на случайном score (не отдельный путь)
            null = [_prec_at_k(rng.normal(size=c.size), c, k) for _ in range(B_COV)]
            entry["risk_coverage"][f"{q:g}"] = {
                "score": "d1", "coverage": q, "abstain_frac": _f(1.0 - q), "k": k,
                "prec": (_f(p) if p is not None else None),
                "err": (_f(1.0 - p) if p is not None else None),
                "lift": (_f(p / base) if (p is not None and base > 0) else None),
                "NI": (_f(ni_v) if ni_v is not None else None),
                "ci_low": (_f(lo) if lo is not None else None),
                "ci_high": (_f(hi) if hi is not None else None),
                "ci_iid_low": (_f(lo_i) if lo_i is not None else None),
                "ci_iid_high": (_f(hi_i) if hi_i is not None else None),
                "null": _dist(null),
            }
        entry["raw"] = {"d1": [[_f(v) for v in row] for row in lbf[L]["d1"]],
                        "pmax": [[_f(v) for v in row] for row in lbf[L]["pmax"]],
                        "H": [[_f(v) for v in row] for row in lbf[L]["H"]],
                        "a1": [[int(v) for v in row] for row in lbf[L]["a1"]],
                        "c": [[int(v) for v in row] for row in lab[L]]}
        per_layer[str(L)] = entry
        print(f"L{L}: base={base:.4f} n_correct={ncorrect} testable={testable} "
              f"AUC(d1)={entry['auc']['d1']['obs']} CI=[{entry['auc']['d1']['ci_low']},"
              f"{entry['auc']['d1']['ci_high']}] null_p95={entry['auc']['d1']['null_perm_p95']} "
              f"prec@0.10={entry['risk_coverage']['0.1']['prec']}", flush=True)

    # ---- стабильность a1_l против a1_23 (label-free), ОДНА статистика: AUC по ВСЕМУ пулу (R2)
    stab = {}
    if 23 in LAYERS:
        a23 = np.concatenate(lbf[23]["a1"])
        for L in LAYERS:
            if L == 23:
                continue
            al = np.concatenate(lbf[L]["a1"])
            ag = (al == a23).astype(np.float64)
            c = np.concatenate(lab[L])
            groups = _doc_groups(doc_idx, nd_eff)
            a_stab = _auc(ag, c)                       # бинарный score: тай-брейк 0.5 корректен
            lo_s, hi_s = _bootstrap_auc(ag, c, groups, nd_eff, rng)
            p_agree = float(c[ag == 1].mean()) if ag.sum() else None
            p_dis = float(c[ag == 0].mean()) if (ag == 0).sum() else None
            c23 = np.concatenate(lab[23])
            agree = (ag == 1.0)
            a_vs_c23 = _auc(ag, c23)
            stab[str(L)] = {"agree_frac": _f(ag.mean()), "n_agree": int(ag.sum()),
                            "auc_stab_vs_c23": (_f(a_vs_c23) if a_vs_c23 is not None else None),
                            "n_agree_c_l_ne_c23": int(np.sum(agree & (c != c23))),
                            "auc_stab": (_f(a_stab) if a_stab is not None else None),
                            "auc_stab_ci_low": (_f(lo_s) if lo_s is not None else None),
                            "auc_stab_ci_high": (_f(hi_s) if hi_s is not None else None),
                            "p_correct_if_agree": (_f(p_agree) if p_agree is not None else None),
                            "p_correct_if_disagree": (_f(p_dis) if p_dis is not None else None),
                            "base_acc": _f(float(c.mean())),
                            "auc_d1_same_pool": per_layer[str(L)]["auc"]["d1"]["obs"],
                            "note": ("stab пересчитывается с диска из raw.a1[l] и raw.a1[23] "
                                     "(маски согласия не дублируются)")}
            print(f"stab {L}->23: agree={ag.mean():.4f} AUC_stab={a_stab} "
                  f"P(c|agree)={p_agree} P(c|disagree)={p_dis}", flush=True)

    # ---- N3_foreign: score соседнего дока на своей метке (report-only, R6)
    for L in LAYERS:
        M = np.stack(lbf[L]["d1"], axis=0)            # [nd][S]
        foreign = np.roll(M, -1, axis=0).reshape(-1)  # док d получает score дока d+1 (mod nd)
        c = np.concatenate(lab[L])
        a_foreign = _auc(foreign, c)
        per_layer[str(L)]["N3_foreign"] = {
            "auc": (_f(a_foreign) if a_foreign is not None else None),
            "auc_own": per_layer[str(L)]["auc"]["d1"]["obs"],
            "role": ("report-only: ни один вердикт его не читает. Доки отсортированы блоками по домену "
                     "(8×chat/code/math/wiki), поэтому roll на 1 остаётся ВНУТРИ домена на 28/32 — это "
                     "«чужой док того же домена». Рядом публикуется roll на 8 (следующий домен)"),
            "auc_next_domain": (_f(_auc(np.roll(M, -8, axis=0).reshape(-1), c))
                                if _auc(np.roll(M, -8, axis=0).reshape(-1), c) is not None else None),
        }
        print(f"N3 {L}: AUC_foreign={per_layer[str(L)]['N3_foreign']['auc']} "
              f"(own={per_layer[str(L)]['N3_foreign']['auc_own']})", flush=True)

    # ---- G3: внешняя сверка acc с артефактом AT0_14
    # G3 применим только на полном прогоне: сверять acc при 2 доках/2 слоях с артефактом 32×6 нельзя
    g3 = {"ok": False, "applicable": bool(os.path.exists(REF_AT0_14) and not SMOKE), "rows": {}}
    if not g3["applicable"]:
        g3["ok"] = True
        g3["skipped"] = ("SMOKE или нет артефакта AT0_14: сверка acc не имеет смысла при другом "
                         "числе доков/слоёв")
    else:
        ref = json.load(open(REF_AT0_14))
        worst = 0.0
        for L in LAYERS:
            r = ref.get("per_layer", {}).get(str(L), {}).get("acc", {}).get("obs")
            if r is None:
                continue
            d = abs(float(r) - acc_obs[L])
            worst = max(worst, d)
            g3["rows"][str(L)] = {"at0_14": float(r), "at0_15": _f(acc_obs[L]), "abs_diff": _f(d),
                                  "n_correct_at0_15": per_layer[str(L)]["n_correct"],
                                  "n_correct_round_at0_14": int(round(float(r) * S * nd))}
        g3["max_abs_diff"] = _f(worst)
        g3["ok"] = worst <= 1e-6
    print(f"=== G3 acc vs AT0_14: max|Δ|={g3.get('max_abs_diff')} ok={g3['ok']}", flush=True)
    stages["stats"] = float(time.time() - t0)

    gates_ok = bool(sc["ok"] and g1 and g2 and g3["ok"] and g5)

    # ---- вердикты §5 ТЗ (чистая функция _decide — исполняема в тестах)
    verdicts, rules = _decide(per_layer, stab, LAYERS)

    src = {"jc": {str(L): {"path": L14.JC[L], "sha256": _sha256_file(L14.JC[L])} for L in LAYERS},
           "pool": {"path": L14.POOL, "sha256": _sha256_file(L14.POOL)},
           "embed": {"path": L14.EMBED_PATH, "key": L14.EMBED_KEY, "sha256": e_sha},
           "loader_at0_14": {"path": LOADER, "sha256": _sha256_file(LOADER)},
           "ref_at0_14": {"path": REF_AT0_14, "sha256": _sha256_file(REF_AT0_14)},
           "numpy": np.__version__, "torch": torch.__version__}
    log_path = os.environ.get("AT15_LOG", "/tmp/at0_15.log")
    g6 = {"n_sources": int(len(src)), "n_jc": int(len(src["jc"])),
          "all_sha_hex64": bool(all(len(str(src[k].get("sha256", ""))) == 64
                                    for k in ("pool", "embed", "loader_at0_14", "ref_at0_14"))),
          "jc_sha_hex64": bool(all(len(str(v.get("sha256", ""))) == 64 for v in src["jc"].values()))}
    g6["ok"] = bool(g6["all_sha_hex64"] and g6["jc_sha_hex64"] and g6["n_jc"] == len(LAYERS))
    gates_ok = bool(gates_ok and g6["ok"])
    print(f"=== G6 sources: {g6['n_sources']} ключей, jc={g6['n_jc']}, sha64={g6['all_sha_hex64']} "
          f"ok={g6['ok']}", flush=True)
    payload = {
        "experiment": "AT0_15", "machine": "at0_15", "machine_subrevision": "r1c",
        "run": {"name": os.environ.get("AT15_RUN_NAME"), "rev": "r1c"},
        "r1_note": ("r1a: label-free score (d1/pmax/H/a1) + AUC/risk-coverage/стабильность; правила §5 "
                    "зафиксированы ДО прогона; после внешнего ревью ТЗ (REVISE): V3 переписан на "
                    "AUC(stab) по всему пулу (бинарный score не имеет prec@q), V4 — только на "
                    "тестируемых слоях {18,19,22,23}, V1 — порог null p99.9, добавлены iid-CI рядом "
                    "с доковым, спектр нуля (mean/p50/p95/p99), err@q/abstain, N3_foreign (report-only), "
                    "нулевых 32-док прогонов до r1a не было"),
        "marker": "AT0_15_DONE",
        "status": (("SMOKE" if SMOKE else "ok") if gates_ok else "ABORT"),
        "smoke": bool(SMOKE), "prereg": PREREG,
        "prereg_sha256": _sha256_file(os.path.join(ROOT, PREREG)),
        "script_sha256": _sha256_file(os.path.abspath(__file__)),
        "n_docs": nd, "layers": LAYERS, "S": S, "V": V, "D": D,
        "seeds": {"bootstrap": SEED, "N_perm": SEED, "N_shuf": SEED, "pipeline": 3},
        "constants": {"B_BOOT": B_BOOT, "B_NULL": B_NULL, "B_COV": B_COV, "MIN_POS": MIN_POS,
                      "QS": QS},
        "bootstrap": {"B_auc_ci": B_BOOT, "B_null": B_NULL, "B_prec_ci": B_COV,
                      "method": "percentile", "seed": SEED, "cluster": "doc",
                      "iid_ci_also_published": True},
        "gates": {"G4_auc_selfcheck": sc, "G1_pipeline_maxdiff": _f(pipe_max), "G1_ok": bool(g1),
                  "G2_pool_fp": rebuilt, "G2_ok": bool(g2), "G3_acc_vs_at0_14": g3,
                  "G5_E_shape": [V, D], "G5_ok": bool(g5),
                  "G6_sources_check": g6, "G6_ok": bool(g6["ok"])},
        "sources": src,
        "log": {"path": log_path,
                "md5_snapshot": (_md5_file(log_path) if os.path.exists(log_path) else None),
                "note": ("md5 — снимок до финальных строк; полный md5 пишет обёртка trackio_run "
                         "в JSON-строке провенанса")},
        "stability": stab,
        "per_layer": per_layer,
        "verdicts": verdicts, "verdict_rules": rules,
        "stages": stages, "duration_s": _f(time.time() - t0),
    }
    # ---- сверка вердиктов с предыдущей ревизией машины (r1a): правки кода/быстродействия не должны
    # менять числа и метки; сверяется ФАЙЛ, а не сам себя (урок AT0_14 R8: сравнение с OUT — тавтология)
    prev, match = None, None
    if os.path.exists(REF_PREV) and not SMOKE:
        try:
            pv = json.load(open(REF_PREV)).get("verdicts") or None
            if pv:
                sub = ("V1", "V2", "V3", "V4")   # метки, не служебные поля-пояснения
                prev = pv
                match = all(pv.get(k) == verdicts.get(k) for k in sub)
                payload["verdicts_prev_r1a"] = prev
                payload["verdicts_match_r1a"] = bool(match)
                payload["prev_artifact_sha256"] = _sha256_file(REF_PREV)
        except (OSError, ValueError) as e:
            print(f"# WARN: не прочитал предыдущий артефакт: {e}", flush=True)

    if (not gates_ok) or SMOKE:
        payload["verdicts"] = {}
        dump_json_atomic(payload, OUT)
        print(f"ARTEFAKT: {OUT} (status={payload['status']}, вердиктов нет)", flush=True)
        if SMOKE and gates_ok:
            print("AT0_15_SMOKE_DONE", flush=True)
            return
        print("ABORT: гейт не пройден — вердиктов нет", flush=True)
        sys.exit(2)

    dump_json_atomic(payload, OUT)
    print("=== РЕЗУЛЬТАТ ===", flush=True)
    for L in LAYERS:
        p = per_layer[str(L)]
        print(f"L{L}: base={p['base_acc']:.4f} AUC(d1)={p['auc']['d1']['obs']} "
              f"prec@10%={p['risk_coverage']['0.1']['prec']} pr=+{p['risk_coverage']['0.1']['lift']}",
              flush=True)
    print(f"verdicts: {verdicts}", flush=True)
    print(f"ARTEFAKT: {OUT} ({time.time() - t0:.0f}s)", flush=True)
    print("AT0_15_DONE", flush=True)


if __name__ == "__main__":
    main()
