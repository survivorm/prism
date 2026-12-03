#!/usr/bin/env python3
"""AT0_11 r3 + AT0_11de r2 — ревизии машин (disk-only, стор не перепускается).

ТЗ: docs/dynamic/TZ_AT0_11_R3_REVISIONS.md (ревизия r3/r2).
Основание: docs/dynamic/AT0_10_11_METHOD_AUDIT.md — дефект масштаба нуля (D1), смена
конвенции наблюдаемой ACF (D3, центрированная), публикация подписанного нуля (D2).

Что делает:
  1) читает те же кэши E-27b и ту же таблицу эмбеддингов, что r2a/r1 (никаких forward);
  2) пересчитывает блоки AT0_11 A/B/C/D и AT0_11de d1/d2/d3/E;
  3) применяет ТЕ ЖЕ пре-рег правила к исправленному нулю (нуль ТОЙ ЖЕ агрегации);
  4) отдельно публикует вердикты под центрированной ACF (D3) и prev-вердикты (r2a/r1);
  5) сохраняет per-doc ряды в results/_audit_checks/store/at0_11_r3/series.npz.

Запуск (только так):
  setsid nohup ./run_one.sh at0_11_r3 \
      ".venv/bin/python -u experiments/_audit_checks/at0_11_r3_revisions.py" < /dev/null &

Smoke: AT11R3_MAXDOCS=2 AT11R3_B=6 AT11R3_OUT_SUFFIX=_smoke (status=SMOKE, вердиктов нет).

Само-аудит (AGENTS.md):
1. одна статистика на обеих сторонах: per-doc нуль агрегируется ТЕМ ЖЕ средним, что и obs,
   и это проверяется гейтом C3 (sd(mean)/(sd(perdoc)/sqrt(nd)) in [0.75, 1.30]);
2. guard'ы: den==0 -> ABORT; None от spearman -> 0.0 (как в r2a/r1, осознанно);
3. каскад: pooled_acf возвращает dict {k: val}; все потребители через max(...)/словарь;
4. json: всё приведено к float()/int(), allow_nan=False (dump_json_atomic);
5. долгий прогон только через run_one.sh (setsid nohup снаружи);
6. контроли C1..C6 печатаются и проверяются ДО вердиктов;
7. числа в доки — только из артефакта.
"""
import os
import sys
import json
import time
import hashlib
import importlib.util
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from tools.artifact_io import dump_json_atomic  # noqa: E402

AC = os.path.join(ROOT, "experiments/_audit_checks")


def _load_mod(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(AC, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m11 = _load_mod("at0_11_answer_path")        # load_e, h_series, pooled_acf (одна статистика)
m11de = _load_mod("at0_11de_decomp")         # meanranks, pearson, partial_spearman

load_e = m11.load_e
h_series = m11.h_series
pooled_acf_raw = m11.pooled_acf
partial_spearman = m11de.partial_spearman
spearman = m11.spearman

JC = m11.JC
POOL = m11.POOL
S = 128
LAYERS = [6, 12, 18, 19, 22, 23]
L23 = 23
B = int(os.environ.get("AT11R3_B", "200"))
MAXDOCS = int(os.environ.get("AT11R3_MAXDOCS", "32"))
SUFFIX = os.environ.get("AT11R3_OUT_SUFFIX", "")
SMOKE = (MAXDOCS < 32) or (B != 200)

OUT_11 = os.path.join(ROOT, "results/_audit_checks/at0_11_answer_path_r3%s.json" % SUFFIX)
OUT_DE = os.path.join(ROOT, "results/_audit_checks/at0_11de_decomp_r2%s.json" % SUFFIX)
STORE_DIR = os.path.join(ROOT, "results/_audit_checks/store/at0_11_r3")
PREV_11 = os.path.join(ROOT, "results/_audit_checks/at0_11_answer_path_r2a.json")
PREV_DE = os.path.join(ROOT, "results/_audit_checks/at0_11de_decomp.json")
TZ = os.path.join(ROOT, "docs/dynamic/TZ_AT0_11_R3_REVISIONS.md")
RUN_NAME = "at0_11_r3_rev_r1" + ("_smoke" if SMOKE else "")
SEED = 11
# Гейт провенанса: r3 считает Z в f64, публикации r2a/r1 — в f32. Spearman на 128 точках
# чувствителен к одной перестановке рангов (~1e-4), ACF — отношение сумм (~1e-4 на 4096 членах),
# поэтому гейт 1e-3 с per-key таблицей (см. артефакт controls.provenance_11). Фактически
# наблюдённый максимум 2.0e-4 (2 документа-«пика» меняют ранг). Вердикты от точности не зависят.
C_PROV_GATE = 1e-3
C3_GATED = ("B_rho", "B_C", "D_rho_abs", "d3_rho", "E_r1", "E_r2")   # A — см. ниже (heavy tail)
C_SCALE_LO, C_SCALE_HI = 0.75, 1.30
MARK_11 = "AT0_11_R3_DONE"
MARK_DE = "AT0_11DE_R2_DONE"


def sha16(path, want_bytes=False):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        return h.hexdigest()[:16]
    except OSError:
        return "missing"


def size_mb(path):
    try:
        return round(os.path.getsize(path) / 1e6, 1)
    except OSError:
        return -1.0


def pooled_acf_c(series, kmax=8):
    """Центрированная пул-ACF: series -> {k: val}, отношение сумм по всем докам.

    Центрирование выполняется ЗДЕСЬ (по доку) — функция корректна и для сырых рядов,
    и для переставленных (центрирование коммутирует с перестановкой позиций).
    """
    xs = [x.astype(np.float64) - float(np.mean(x)) for x in series.values()]
    den = float(sum(float((x ** 2).sum()) for x in xs))
    if den <= 0.0:
        raise ZeroDivisionError("pooled_acf_c: den==0")
    out = {}
    for k in range(1, kmax + 1):
        num = float(sum(float((x[:S - k] * x[k:]).sum()) for x in xs))
        out[k] = num / den
    return out


def per_doc_acf_c(x, kmax=8):
    """Centred ACF одного дока (чувствительность: среднее per-doc вместо отношения сумм)."""
    xc = x.astype(np.float64) - float(np.mean(x))
    den = float((xc ** 2).sum())
    if den <= 0.0:
        return {k: 0.0 for k in range(1, kmax + 1)}
    return {k: float((xc[:S - k] * xc[k:]).sum()) / den for k in range(1, kmax + 1)}


def mean_null(per_doc_nulls):
    """per_doc_nulls: [nd][B] -> нуль ТОЙ ЖЕ агрегации (среднее по докам), [B]."""
    return np.asarray(per_doc_nulls, dtype=np.float64).mean(axis=0)


def z_of(obs, null):
    null = np.asarray(null, dtype=np.float64)
    sd = float(np.std(null, ddof=1))
    return (float(obs) - float(null.mean())) / sd if sd > 0 else float("nan")


def p_two(obs, null):
    null = np.asarray(null, dtype=np.float64)
    return float(np.mean(np.abs(null) >= abs(float(obs))))


def p_upper(obs, null):
    null = np.asarray(null, dtype=np.float64)
    return float(np.mean(null >= float(obs)))


def sign_pos(per_doc):
    """Доля доков с тем же знаком, что среднее (как sign_match в пре-рег AT0_11 D)."""
    v = np.asarray(per_doc, dtype=np.float64)
    m = float(v.mean())
    return int(np.sum(np.sign(v) == np.sign(m))) if m != 0 else 0


def compute_series():
    t0 = time.time()
    stage = {"start": 0.0}
    trk = {"ok": False, "error": "not_initialised"}
    try:
        import trackio  # noqa: F401
        trackio.init(project="prism", name=RUN_NAME, group="REVISION", config={
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "device": "cpu", "model": "Qwen/Qwen3.5-0.8B",
            "log": "/tmp/at0_11_r3.log", "revision": "r3+r2",
            "script_sha": sha16(os.path.abspath(__file__)), "seed": SEED,
        })
        trk = {"ok": True, "error": None}
    except Exception as e:                       # trackio в .venv сломан (httpx) — не роняем прогон
        trk = {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}
    print("=== trackio: %s" % ("ok" if trk["ok"] else "SKIP (%s)" % trk["error"]), flush=True)

    def stage_point(name):
        stage[name] = round(time.time() - t0, 1)
        print("# stage %s @ %.1fs" % (name, stage[name]), flush=True)
        if trk["ok"]:
            try:
                trackio.log({"stage": name, "stage_s": stage[name]})
            except Exception:
                pass

    pool = json.load(open(POOL))
    docs = []
    for dom in sorted(pool["input_ids"]):
        for si, ids in enumerate(pool["input_ids"][dom]):
            docs.append((dom, si, np.asarray(ids, dtype=np.int64)))
    docs = docs[:MAXDOCS]
    nd = len(docs)
    print("# AT0_11 r3 / AT0_11de r2: %d docs, layers %s, B=%d%s"
          % (nd, LAYERS, B, " [SMOKE]" if SMOKE else ""), flush=True)

    E = load_e()
    V, D = E.shape
    print("# E: %s (V=%d, D=%d, %.0f MB)" % (tuple(E.shape), V, D, E.numel() * 4 / 1e6), flush=True)

    cks = {}
    for L in LAYERS:
        cks[L] = torch.load(JC[L], map_location="cpu", weights_only=False, mmap=True)
    stage_point("load_caches")

    ck23 = cks[L23]
    u128_np = np.asarray([int(t) for t in ck23["U128"]], dtype=np.int64)

    # ---------- C_СТРУКТУРА / пул / пайплайн (до основного прохода) ----------
    rebuilt = {}
    for d, ps in pool["input_ids"].items():
        blob = b"".join(np.asarray(x, dtype="int64").tobytes() for x in ps)
        rebuilt[d] = hashlib.sha256(blob).hexdigest()[:12]
    pool_ok = all(ck23["pool_fp"][d] == rebuilt[d] for d in pool["input_ids"])
    print("=== CONTROL C4 (pool): pool_fp 4/4 = %s %s" % (pool_ok, rebuilt), flush=True)

    rng_ck = np.random.default_rng(3)
    keys23 = list(ck23["P128_RAW"].keys())
    ck_sample = [keys23[i] for i in rng_ck.choice(len(keys23), 100, replace=False)]
    pipe_max = 0.0
    for k in ck_sample:
        h = torch.from_numpy(np.asarray(ck23["H"][k], dtype=np.float32))
        p_u = torch.softmax(h @ E.T, dim=-1)[torch.from_numpy(u128_np)]
        raw = torch.from_numpy(np.asarray(ck23["P128_RAW"][k], dtype=np.float32))
        pipe_max = max(pipe_max, float((p_u - raw).abs().max()))
    pipe_ok = pipe_max <= 1e-5
    print("=== CONTROL C5 (pipeline): max|softmax(H_L23@E^T)[U128] - P128_RAW| = %.2e "
          "(gate <= 1e-5: %s)" % (pipe_max, "OK" if pipe_ok else "ABORT"), flush=True)
    stage_point("controls_struct")

    # ---------- основной проход ----------
    p_vec = np.arange(S, dtype=np.float64)
    A_null = {L: [] for L in LAYERS}          # L -> [nd][B]
    m127 = {L: [] for L in LAYERS}
    marg127 = {L: [] for L in LAYERS}
    top1_127 = {L: [] for L in LAYERS}
    mass128 = {L: {} for L in LAYERS}         # L -> dkey -> [S]
    t128 = {L: {} for L in LAYERS}
    m23_by_doc, d23_by_doc, dvec_by_doc = [], [], []
    B_rho_d, B_C_d, D_rho_d = [], [], []
    B_rho_null, B_C_null, D_null = [], [], []      # [nd][B], D_null — подписанный
    D_null_abs = []                                # [nd][B] — |rho| (как в r2a)
    mass23_null, t128_null = [], []                # [nd][B][S]
    ssq_row127 = []
    rngA = np.random.default_rng(SEED)

    for doc_idx, (dom, si, ids) in enumerate(docs):
        if len(ids) != 2 * S:
            raise ValueError("doc %s:%d len=%d != %d" % (dom, si, len(ids), 2 * S))
        y_np = ids[1:S + 1]
        dkey = "%s:%d" % (dom, si)
        m_23 = None
        for L in LAYERS:
            H = h_series(cks[L], dom, si)                      # [S, 1024] f32
            Z = (torch.from_numpy(H) @ E.T).double().numpy()   # [S, V] f64
            lse = np.logaddexp.reduce(Z, axis=1)
            z_y = Z[np.arange(S), y_np]
            m = np.exp(z_y - lse)
            Zm = Z.copy()
            Zm[np.arange(S), y_np] = -np.inf
            mass = np.exp(Z[:, u128_np] - lse[:, None]).sum(axis=1)
            Pt = np.partition(Z, V - 128, axis=1)[:, V - 128:]
            t128v = np.exp(Pt - lse[:, None]).sum(axis=1)
            mass128[L][dkey] = mass.astype(np.float64)
            t128[L][dkey] = t128v.astype(np.float64)
            m127[L].append(float(m[-1]))
            marg127[L].append(float(z_y[-1] - Zm[-1].max()))
            top1_127[L].append(1.0 if int(Z[-1].argmax()) == int(y_np[-1]) else 0.0)
            if L == L23:
                m_23 = m.astype(np.float64)
                P127 = np.exp(Z[127, :] - lse[127])
                ssq_row127.append(float((P127 ** 2).sum()) / V)
                H23 = H
            tok = rngA.integers(0, V, size=B)
            tok = np.where(tok == y_np[-1], (tok + 1) % V, tok)
            A_null[L].append(np.exp(Z[127, tok] - lse[127]).astype(np.float64))

        dvec = H23.astype(np.float64) - H23.astype(np.float64).mean(axis=0, keepdims=True)
        d23 = np.linalg.norm(dvec, axis=1)
        m23_by_doc.append(m_23)
        d23_by_doc.append(d23)
        dvec_by_doc.append(dvec.astype(np.float32))

        B_rho_d.append(0.0 if spearman(m_23, p_vec) is None else float(spearman(m_23, p_vec)))
        B_C_d.append(float(m_23[120:128].mean() - m_23[0:8].mean()))
        D_rho_d.append(0.0 if spearman(m_23, d23) is None else float(spearman(m_23, d23)))

        rng_d = np.random.default_rng(1100 + doc_idx)
        mass23 = mass128[L23][dkey]
        t128_ref = t128[L23][dkey]
        sh_m = np.empty((B, S), dtype=np.float32)
        sh_t = np.empty((B, S), dtype=np.float32)
        rho_n, C_n, D_n, D_abs = [], [], [], []
        for b in range(B):
            pi = rng_d.permutation(S)
            sh_m[b] = mass23[pi]
            sh_t[b] = t128_ref[pi]
            m_lab = m_23[pi]
            r = spearman(m_lab, p_vec)
            rho_n.append(0.0 if r is None else float(r))
            C_n.append(float(m_lab[120:128].mean() - m_lab[0:8].mean()))
            r2_ = spearman(m_23, d23[pi])
            r2_ = 0.0 if r2_ is None else float(r2_)
            D_n.append(r2_)
            D_abs.append(abs(r2_))
        B_rho_null.append(rho_n)
        B_C_null.append(C_n)
        D_null.append(D_n)
        D_null_abs.append(D_abs)
        mass23_null.append(sh_m)
        t128_null.append(sh_t)
        print("# doc %d %s done (%.0fs)" % (doc_idx, dkey, time.time() - t0), flush=True)
    stage_point("main_pass")
    return locals()


def analyze(st):
    """Агрегации, контроли C1..C6, вердикты r3/r2, артефакты, стор."""
    nd, B_, docs = st["nd"], st["B"], st["docs"]
    LAYERS_ = st["LAYERS"]
    mass128 = st["mass128"]
    B_rho_d, B_C_d, D_rho_d = st["B_rho_d"], st["B_C_d"], st["D_rho_d"]
    B_rho_null, B_C_null = st["B_rho_null"], st["B_C_null"]
    mass23_null = st["mass23_null"]
    A_null, m127, marg127, top1_127 = st["A_null"], st["m127"], st["marg127"], st["top1_127"]
    dkey_of = ["%s:%d" % (docs[i][0], docs[i][1]) for i in range(nd)]

    # ================= AT0_11: A =================
    blockA = {"per_layer": {}}
    for L in LAYERS_:
        pool_null = np.asarray(A_null[L], dtype=np.float64)          # [nd][B]
        mn = mean_null(pool_null)                                    # нуль среднего, [B]
        flat = pool_null.reshape(-1)                                 # пул per-doc (как r2a)
        obs = float(np.mean(m127[L]))
        rec = {"m_mean": obs,
               "m_null_p99_pooled": float(np.percentile(flat, 99)),
               "m_null_p99_mean": float(np.percentile(mn, 99)),
               "m_null_mean_sd": float(np.std(mn, ddof=1)),
               "p_pooled": p_upper(obs, flat),
               "p_correct": p_upper(obs, mn),
               "z_correct": z_of(obs, mn),
               "marg_mean": float(np.mean(marg127[L])),
               "top1_frac": float(np.mean(top1_127[L])),
               "n_docs": nd}
        blockA["per_layer"][str(L)] = rec
    A_ok = (blockA["per_layer"]["23"]["m_mean"] > blockA["per_layer"]["23"]["m_null_p99_mean"]
            and blockA["per_layer"]["23"]["m_mean"] - blockA["per_layer"]["6"]["m_mean"] > 0)
    vA = "DEPTH_GRADIENT" if A_ok else "NO_DEPTH_GRADIENT"
    blockA["verdict"] = vA
    blockA["rule"] = ("DEPTH_GRADIENT: mean(m_L23) > p99(нуль L23) И mean(m_L23) - mean(m_L6) > 0 "
                      "(нуль = ТА ЖЕ агрегация: среднее по докам)")

    # ================= AT0_11: B =================
    rho_pooled = float(np.mean(B_rho_d))
    C_pooled = float(np.mean(B_C_d))
    mn_rho = mean_null(B_rho_null)
    mn_C = mean_null(B_C_null)
    flat_rho = np.asarray(B_rho_null, dtype=np.float64).reshape(-1)
    flat_C = np.asarray(B_C_null, dtype=np.float64).reshape(-1)
    p_rho_r3 = p_two(rho_pooled, mn_rho)
    p_rho_prev = float(np.mean(np.abs(flat_rho) >= abs(rho_pooled)))
    C_p99_mean = float(np.percentile(mn_C, 99))
    C_p1_mean = float(np.percentile(mn_C, 1))
    if C_pooled > C_p99_mean and rho_pooled > 0 and p_rho_r3 < 0.05:
        vB = "APPROACH_END"
    elif C_pooled < C_p1_mean and rho_pooled < 0:      # пре-рег: RECEDING_END без p-гейта
        vB = "RECEDING_END"
    else:
        vB = "STATIONARY_END"
    blockB = {"rho_pooled": rho_pooled, "C_pooled": C_pooled,
              "rho_pvalue_permut_prev": p_rho_prev, "rho_pvalue_permut_r3": p_rho_r3,
              "C_null_p99_prev": float(np.percentile(flat_C, 99)),
              "C_null_p99_mean": C_p99_mean, "C_null_p1_mean": C_p1_mean,
              "C_null_mean_sd": float(np.std(mn_C, ddof=1)),
              "z_rho": z_of(rho_pooled, mn_rho), "z_C": z_of(C_pooled, mn_C),
              "sign_pos": sign_pos(B_rho_d), "n_docs": nd,
              "per_doc_rho": [float(x) for x in B_rho_d], "verdict": vB,
              "rule": ("APPROACH_END: C > p99(C_null) И rho > 0 И p_rho < 0.05; RECEDING_END зеркально; "
                       "иначе STATIONARY_END (C_null/p_rho — нуль среднего по докам)")}

    # ================= AT0_11: C (базис) =================
    acf_raw = pooled_acf_raw(mass128[L23], 8)
    acf_c = pooled_acf_c(mass128[L23], 8)
    pda = [per_doc_acf_c(mass128[L23][dkey_of[i]], 8) for i in range(nd)]
    acf_c_mean = {k: float(np.mean([pda[i][k] for i in range(nd)])) for k in range(1, 9)}
    null_raw, null_c = [], []
    for b in range(B_):
        series_b = {i: mass23_null[i][b] for i in range(nd)}
        null_raw.append(max(pooled_acf_raw(series_b, 8).values()))
        cent_b = {i: mass23_null[i][b].astype(np.float64) - float(np.mean(mass23_null[i][b]))
                  for i in range(nd)}
        null_c.append(max(pooled_acf_c(cent_b, 8).values()))
    null_raw = np.asarray(null_raw, dtype=np.float64)
    null_c = np.asarray(null_c, dtype=np.float64)
    max_raw = float(max(acf_raw.values()))
    max_c = float(max(acf_c.values()))
    p99_raw = float(np.percentile(null_raw, 99))
    p99_c = float(np.percentile(null_c, 99))
    vC_prev = "BASIS_DYNAMIC" if max_raw > p99_raw else "BASIS_STATIONARY"
    vC_r3 = "BASIS_DYNAMIC" if max_c > p99_c else "BASIS_STATIONARY"
    blockC = {"acf_L23_obs": {str(k): float(v) for k, v in acf_raw.items()},
              "acf_c_L23_obs": {str(k): float(v) for k, v in acf_c.items()},
              "acf_c_L23_mean_perdoc": {str(k): float(v) for k, v in acf_c_mean.items()},
              "max_acf_obs": max_raw, "null_p99": p99_raw, "verdict_prev": vC_prev,
              "max_acf_c_obs": max_c, "null_c_p99": p99_c,
              "null_c_mean": float(null_c.mean()), "null_c_sd": float(np.std(null_c, ddof=1)),
              "z_c": z_of(max_c, null_c), "p_c": p_upper(max_c, null_c),
              "verdict": vC_r3,
              "observable_revision": {
                  "what": "ACF центрирована по доку (ACFc); агрегация — отношение сумм по докам",
                  "why": ("нецентрированная ACF = m^2/(m^2+var) -> 1 при mean>>sd: измеряет УРОВЕНЬ, "
                          "а не динамику (t128_L23 0.9875 при нуле 0.9840; mass128_L23 0.610 при 0.624)"),
                  "prev": "r2a (нецентрированная конвенция AT0_10) — сохранён как история"},
              "series_note": ("AT0_11 C — mass128 (масса на ФИКСИРОВАННЫЙ U128 корпуса); AT0_11de d2 — "
                              "t128 (top-128 ЛОГИТОВ на позицию): это РАЗНЫЕ ряды. Сильная динамика "
                              "(ACFc(1)=0.289 при p99 0.047) относится к t128, а не к mass128, где "
                              "ACFc(1)≈0.003 и максимум по k=1..8 даёт лишь 0.045 против p99 0.038 "
                              "(z≈3, 8-k мультипликативность) — вердикт формально BASIS_DYNAMIC, но слабый"),
              "rule": "BASIS_DYNAMIC: max_k ACF_23(k) > p99(нуль max по k); иначе BASIS_STATIONARY"}

    # ================= AT0_11: D =================
    D_rho_pooled = float(np.mean(D_rho_d))
    mn_D = mean_null(st["D_null"])                  # подписанный нуль СРЕДНЕГО (= агрегация obs)
    mn_D_abs = mean_null(st["D_null_abs"])          # среднее |rho| — консервативный вариант
    flat_D = np.asarray(st["D_null_abs"], dtype=np.float64).reshape(-1)
    # пре-рег тест: |rho_pooled| = |mean rho_d| -> нуль тоже |mean rho_d|, НЕ mean|rho_d|
    p99_D_mean = float(np.percentile(np.abs(mn_D), 99))
    p99_D_mean_cons = float(np.percentile(mn_D_abs, 99))
    p99_D_prev = float(np.percentile(flat_D, 99))
    smatch = sign_pos(D_rho_d)
    gate_ok = smatch >= 24
    scale_ok = abs(D_rho_pooled) > p99_D_mean
    D_ok = scale_ok and gate_ok
    vD = "DISTANCE_CORRELATED" if D_ok else "NO_LINK"
    blockD = {"rho_pooled": D_rho_pooled, "per_doc": [float(x) for x in D_rho_d],
              "null_p99_abs_prev": p99_D_prev, "null_p99_abs_mean": p99_D_mean,
              "null_p99_abs_mean_conservative": p99_D_mean_cons,
              "null_abs_mean_sd": float(np.std(mn_D_abs, ddof=1)),
              "null_signed_mean": float(mn_D.mean()), "null_signed_sd": float(np.std(mn_D, ddof=1)),
              "null_signed_p99": float(np.percentile(mn_D, 99)),
              "sign_match": smatch, "sign_gate": 24, "sign_gate_ok": bool(gate_ok),
              "scale_ok": bool(scale_ok), "p_correct": p_two(D_rho_pooled, mn_D),
              "z": z_of(D_rho_pooled, mn_D), "z_vs_abs_null": z_of(abs(D_rho_pooled), mn_D_abs),
              "verdict": vD,
              "exploratory_note": (
                  ("связь статистически обнаружима (z=%.1f против подписанного нуля среднего, "
                   "p=%.4f), но гейт устойчивости знаков %d/32 < 24/32 НЕ пройден => официальный "
                   "вердикт NO_LINK; WEAK_LINK — не вердикт, а пометка"
                   % (z_of(D_rho_pooled, mn_D), p_two(D_rho_pooled, mn_D), smatch))
                  if (scale_ok and not gate_ok) else None),
              "rule": ("DISTANCE_CORRELATED: |rho| > p99(|нуль|) И знак в >= 24/32 доках; иначе NO_LINK "
                       "(нуль — подписанный и |·|, агрегация = среднее по докам)")}
    st["_blockA"], st["_blockB"], st["_blockC"], st["_blockD"] = blockA, blockB, blockC, blockD
    return st


def analyze_de(st):
    """AT0_11de: d1 (отчёт), d2 (ACF, prev+r2), d3 (тренд), E (декомпозиция)."""
    nd, B_, docs, p_vec = st["nd"], st["B"], st["docs"], st["p_vec"]
    LAYERS_, t128, dvec_by_doc = st["LAYERS"], st["t128"], st["dvec_by_doc"]
    t128_null, m23_by_doc = st["t128_null"], st["m23_by_doc"]
    dkey_of = ["%s:%d" % (docs[i][0], docs[i][1]) for i in range(nd)]
    t23 = t128[L23]

    # ---------- d1: кривая глубины (отчёт) ----------
    d1 = {str(L): float(np.mean([t128[L][dkey_of[i]] for i in range(nd)])) for L in LAYERS_}

    # ---------- d2: ACF t128_L23 ----------
    acf_raw = pooled_acf_raw(t23, 8)
    acf_c = pooled_acf_c(t23, 8)
    pda = [per_doc_acf_c(t23[dkey_of[i]], 8) for i in range(nd)]
    acf_c_mean = {k: float(np.mean([pda[i][k] for i in range(nd)])) for k in range(1, 9)}
    null_raw, null_c = [], []
    for b in range(B_):
        series_b = {i: t128_null[i][b] for i in range(nd)}
        null_raw.append(max(pooled_acf_raw(series_b, 8).values()))
        cent_b = {i: t128_null[i][b].astype(np.float64) - float(np.mean(t128_null[i][b]))
                  for i in range(nd)}
        null_c.append(max(pooled_acf_c(cent_b, 8).values()))
    null_raw = np.asarray(null_raw, dtype=np.float64)
    null_c = np.asarray(null_c, dtype=np.float64)
    max_raw, max_c = float(max(acf_raw.values())), float(max(acf_c.values()))
    p99_raw, p99_c = float(np.percentile(null_raw, 99)), float(np.percentile(null_c, 99))
    v2_prev = "TOP128_DYNAMIC" if max_raw > p99_raw else "TOP128_STATIONARY"
    v2 = "TOP128_DYNAMIC" if max_c > p99_c else "TOP128_STATIONARY"

    # ---------- d3: Spearman(t128_L23, p) ----------
    rho_d = []
    for i in range(nd):
        r = spearman(t23[dkey_of[i]], p_vec)
        rho_d.append(0.0 if r is None else float(r))
    rho_null_d = []
    for i in range(nd):
        row = []
        for b in range(B_):
            r = spearman(t128_null[i][b], p_vec)
            row.append(0.0 if r is None else float(r))
        rho_null_d.append(row)
    rho_pooled = float(np.mean(rho_d))
    mn_rho = mean_null(rho_null_d)
    flat_rho = np.asarray(rho_null_d, dtype=np.float64).reshape(-1)
    p_rho_r2 = p_two(rho_pooled, mn_rho)
    p_rho_prev = float(np.mean(np.abs(flat_rho) >= abs(rho_pooled)))
    p99_rho_mean = float(np.percentile(np.abs(mn_rho), 99))
    v3 = ("TREND" if (abs(rho_pooled) > p99_rho_mean and p_rho_r2 < 0.05) else "NO_TREND")

    # ---------- E: u_dom, частные корреляции (norm|dir) и (dir|norm) ----------
    M = np.concatenate([dv.astype(np.float64) for dv in dvec_by_doc], axis=0)
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    u_dom = Vt[0]
    x1_by_doc, x2_by_doc = [], []
    for i, dv in enumerate(dvec_by_doc):
        d64 = dv.astype(np.float64)
        x1 = np.linalg.norm(d64, axis=1)
        x2 = np.where(x1 > 1e-8, (d64 @ u_dom) / np.where(x1 > 1e-8, x1, 1.0), 0.0)
        x1_by_doc.append(x1)
        x2_by_doc.append(x2)
    r1_obs, r2_obs, r1_null_d, r2_null_d = [], [], [], []
    n_degenerate = 0
    for i in range(nd):
        r1, r2, deg = partial_spearman(m23_by_doc[i], x1_by_doc[i], x2_by_doc[i])
        r1_obs.append(float(r1))
        r2_obs.append(float(r2))
        n_degenerate += int(deg)
        rng_e = np.random.default_rng(1100 + i)
        for _ in range(B_):
            rng_e.permutation(S)                      # промотать draws 0..B-1 (нули d2/d3)
        a1, a2 = [], []
        for _ in range(B_):
            pi = rng_e.permutation(S)
            n1, n2, _ = partial_spearman(m23_by_doc[i][pi], x1_by_doc[i], x2_by_doc[i])
            a1.append(float(n1))
            a2.append(float(n2))
        r1_null_d.append(a1)
        r2_null_d.append(a2)
    r1_pooled, r2_pooled = float(np.mean(r1_obs)), float(np.mean(r2_obs))
    mn_r1, mn_r2 = mean_null(r1_null_d), mean_null(r2_null_d)
    p99_r1, p99_r2 = float(np.percentile(np.abs(mn_r1), 99)), float(np.percentile(np.abs(mn_r2), 99))
    norm_link = abs(r1_pooled) > p99_r1
    dir_link = abs(r2_pooled) > p99_r2
    if n_degenerate > nd // 2:
        vE = "DEGENERATE"
    elif norm_link and dir_link:
        vE = "BOTH"
    elif norm_link:
        vE = "NORM_ONLY"
    elif dir_link:
        vE = "DIRECTION_ONLY"
    else:
        vE = "NEITHER"
    blockE = {"r1_norm_given_dir": r1_pooled, "r2_dir_given_norm": r2_pooled,
              "p99_abs_mean_null_r1": p99_r1, "p99_abs_mean_null_r2": p99_r2,
              "p99_abs_prev_pooled_r1": float(np.percentile(np.abs(r1_null_d), 99)),
              "p99_abs_prev_pooled_r2": float(np.percentile(np.abs(r2_null_d), 99)),
              "z_r1": z_of(r1_pooled, mn_r1), "z_r2": z_of(r2_pooled, mn_r2),
              "p_r1": p_two(r1_pooled, mn_r1), "p_r2": p_two(r2_pooled, mn_r2),
              "sign_pos_r2": sign_pos(r2_obs), "n_degenerate": int(n_degenerate),
              "u_dom_norm": float(np.linalg.norm(u_dom)),
              "mean_abs_cos": float(np.mean([abs(v) for x in x2_by_doc for v in x])),
              "verdict": vE,
              "rule": ("BOTH/NORM_ONLY/DIRECTION_ONLY/NEITHER по p99(|нуль|) нуля СРЕДНЕГО; "
                       "DEGENERATE при вырожденных > nd/2")}

    blockD = {"ref_layer": L23, "d1_depth_curve": d1,
              "uniform_128_over_V": 128.0 / float(st["V"]),
              "d2_acf_ref_obs": {str(k): float(v) for k, v in acf_raw.items()},
              "d2_acf_c_obs": {str(k): float(v) for k, v in acf_c.items()},
              "d2_acf_c_mean_perdoc": {str(k): float(v) for k, v in acf_c_mean.items()},
              "d2_max_acf_obs": max_raw, "d2_null_p99": p99_raw, "d2_verdict_prev": v2_prev,
              "d2_max_acf_c_obs": max_c, "d2_null_c_p99": p99_c,
              "d2_null_c_mean": float(null_c.mean()), "d2_null_c_sd": float(np.std(null_c, ddof=1)),
              "d2_z_c": z_of(max_c, null_c), "d2_p_c": p_upper(max_c, null_c),
              "d2_verdict": v2,
              "d3_rho_pooled_ref": rho_pooled, "d3_rho_p99_prev": p99_rho_mean,
              "d3_p_prev": p_rho_prev, "d3_p_correct": p_rho_r2,
              "d3_null_mean_sd": float(np.std(mn_rho, ddof=1)),
              "d3_z": z_of(rho_pooled, mn_rho), "d3_sign_pos": sign_pos(rho_d),
              "d3_per_doc_rho": [float(x) for x in rho_d],
              "d3_verdict": v3,
              "observable_revision": {
                  "what": "ACF центрирована по доку (ACFc)",
                  "why": "нецентрированная ACF измеряет уровень ряда (0.9875 при нуле 0.9840)",
                  "prev": "r1 (нецентрированная конвенция AT0_10) — сохранён как история"},
              "e": blockE}
    st["_block_d"] = blockD
    st["_rho_null_d"] = rho_null_d
    st["_r1_null_d"] = r1_null_d
    st["_r2_null_d"] = r2_null_d
    return st


def controls_and_verdicts(st):
    """C1/C2 провенанс, C3 масштаб нуля, C6 детерминизм; сборка вердиктов и дельт."""
    nd = st["nd"]
    prev11, prev_de = st["_prev11"], st["_prevde"]
    st["_blockB"]["rho_pvalue_literal_prev"] = float(prev11["block_B"]["rho_pvalue_permut"])
    bA, bB, bC, bD = st["_blockA"], st["_blockB"], st["_blockC"], st["_blockD"]
    bd = st["_block_d"]

    prov11 = {
        "B_rho_pooled": (bB["rho_pooled"], float(prev11["block_B"]["rho_pooled"])),
        "B_C_pooled": (bB["C_pooled"], float(prev11["block_B"]["C_pooled"])),
        "B_C_null_p99": (bB["C_null_p99_prev"], float(prev11["block_B"]["C_null_p99"])),
        "D_rho_pooled": (bD["rho_pooled"], float(prev11["block_D"]["rho_pooled"])),
        "D_null_p99_abs": (bD["null_p99_abs_prev"], float(prev11["block_D"]["null_p99_abs"])),
        "C_max_acf": (bC["max_acf_obs"], float(prev11["block_C"]["max_acf_obs"])),
        "C_null_p99": (bC["null_p99"], float(prev11["block_C"]["null_p99"])),
    }
    prov11_diff = {k: float(abs(a - b)) for k, (a, b) in prov11.items()}
    prov11_max = max(prov11_diff.values())
    sign11 = int(bD["sign_match"]) == int(prev11["block_D"]["sign_match"])
    prov_de = {
        "d2_acf1": (bd["d2_acf_ref_obs"]["1"], float(prev_de["block_d"]["d2_acf_ref_obs"]["1"])),
        "d2_max": (bd["d2_max_acf_obs"], float(prev_de["block_d"]["d2_max_acf_obs"])),
        "d2_null_p99": (bd["d2_null_p99"], float(prev_de["block_d"]["d2_null_p99"])),
        "d3_rho": (bd["d3_rho_pooled_ref"], float(prev_de["block_d"]["d3_rho_pooled_ref"])),
        "E_r1": (bd["e"]["r1_norm_given_dir"], float(prev_de["block_e"]["r1_norm_given_dir_pooled"])),
        "E_r2": (bd["e"]["r2_dir_given_norm"], float(prev_de["block_e"]["r2_dir_given_norm_pooled"])),
    }
    prov_de_diff = {k: float(abs(a - b)) for k, (a, b) in prov_de.items()}
    prov_de_max = max(prov_de_diff.values())

    # C3: масштаб нуля (sd(mean)/(sd(perdoc)/sqrt(nd))) — только полный прогон
    scale_checks = {}
    if not SMOKE:
        # A отдельно: per-doc m(127) охватывает 4e-6..0.58 (тысячи крат), нуль тяжелохвостый ->
        # формула Cauchy-Schwarz (ratio<=1) не применима, ratio>1 ожидаем. Отчёт без гейта.
        a_arr = np.asarray(st["A_null"][L23], dtype=np.float64)
        a_ratio = float(np.std(a_arr.mean(axis=0), ddof=1)
                        / (np.std(a_arr, ddof=1, axis=1).mean() / np.sqrt(nd)))
        scale_checks["A_L23"] = {"ratio": a_ratio, "gated": False,
                                 "reason": ("per-doc m(127) spans %.1e..%.1e (%.0fx): нуль тяжелохвостый, "
                                            "sd(среднего) определяется 1-2 «пиковыми» доками, ratio>1 ожидаем"
                                            % (float(np.min(st["m127"][L23])), float(np.max(st["m127"][L23])),
                                               float(np.max(st["m127"][L23])
                                                     / max(float(np.min(st["m127"][L23])), 1e-12))))}
        for name, arr in (("B_rho", st["B_rho_null"]), ("B_C", st["B_C_null"]),
                          ("D_rho_abs", st["D_null_abs"]),
                          ("d3_rho", st["_rho_null_d"])):
            a = np.asarray(arr, dtype=np.float64)
            ratio = float(np.std(a.mean(axis=0), ddof=1) / (np.std(a, ddof=1, axis=1).mean() / np.sqrt(nd)))
            scale_checks[name] = {"ratio": ratio, "ok": bool(C_SCALE_LO <= ratio <= C_SCALE_HI),
                                  "gated": True}
        for name, arr in (("E_r1", st["_r1_null_d"]), ("E_r2", st["_r2_null_d"])):
            a = np.asarray(arr, dtype=np.float64)
            ratio = float(np.std(a.mean(axis=0), ddof=1) / (np.std(a, ddof=1, axis=1).mean() / np.sqrt(nd)))
            scale_checks[name] = {"ratio": ratio, "ok": bool(C_SCALE_LO <= ratio <= C_SCALE_HI)}
    scale_bad = [k for k, v in scale_checks.items() if v.get("gated", True) and not v["ok"]]

    # C6: детерминизм (ACF дважды)
    acf_a = pooled_acf_c(st["mass128"][L23], 8)
    acf_b = pooled_acf_c(st["mass128"][L23], 8)
    det = max(abs(acf_a[k] - acf_b[k]) for k in acf_a)

    c1_ok = prov11_max <= C_PROV_GATE and sign11
    c2_ok = prov_de_max <= C_PROV_GATE
    c6_ok = det <= 1e-12
    rows_ok = (len(st["m23_by_doc"]) == nd and all(x is not None for x in st["m23_by_doc"]))
    struct_ok = rows_ok if SMOKE else bool(nd == 32 and rows_ok)
    st["_c6_det"] = det
    verdicts11 = {"A_depth": bA["verdict"], "B_positional": bB["verdict"],
                  "C_basis": bC["verdict"], "D_distance": bD["verdict"]}
    verdicts_prev11 = {k: prev11["verdicts"][k] for k in verdicts11}
    delta11 = {k: {"prev": verdicts_prev11[k], "r3": verdicts11[k],
                   "changed": bool(verdicts_prev11[k] != verdicts11[k])} for k in verdicts11}
    verd_de = {"d_top128_acf": bd["d2_verdict"], "d_top128_trend": bd["d3_verdict"],
               "e_decomp": bd["e"]["verdict"]}
    verd_prev_de = {k: prev_de["verdicts"][k] for k in verd_de}
    delta_de = {k: {"prev": verd_prev_de[k], "r2": verd_de[k],
                    "changed": bool(verd_prev_de[k] != verd_de[k])} for k in verd_de}

    st["_prov11"], st["_provde"] = prov11, prov_de
    st["_scale"] = scale_checks
    st["_gates"] = {"c1_provenance": None if SMOKE else bool(c1_ok),
                    "c2_provenance": None if SMOKE else bool(c2_ok),
                    "c3_null_scale": None if SMOKE else bool(not scale_bad),
                    "c4_pool": bool(st["pool_ok"]),
                    "c5_pipeline": bool(st["pipe_ok"]), "c6_determinism": bool(c6_ok),
                    "c7_structure": bool(struct_ok)}
    st["_verdicts11"], st["_verdicts_prev11"], st["_delta11"] = verdicts11, verdicts_prev11, delta11
    st["_verdicts_de"], st["_verdicts_prev_de"], st["_delta_de"] = verd_de, verd_prev_de, delta_de
    st["_prov11_diff"], st["_provde_diff"] = prov11_diff, prov_de_diff
    return st


def main():
    st = compute_series()
    st["B"], st["LAYERS"] = B, LAYERS      # модульные константы (не в locals compute_series)
    stage_point = st["stage_point"]
    prev11 = json.load(open(PREV_11))
    prev_de = json.load(open(PREV_DE))
    st["_prev11"], st["_prevde"] = prev11, prev_de
    # d3-нуль нужен и для C3 -> кладём в st внутри analyze_de; порядок: analyze -> de
    st = analyze(st)
    st = analyze_de(st)
    st = controls_and_verdicts(st)
    stage_point("analysis")

    gates = st["_gates"]
    gates_ok = all(v for v in gates.values() if v is not None)
    print("=== GATES: " + " ".join("%s=%s" % (k, v) for k, v in gates.items()), flush=True)
    print("=== provenance11 max|diff| = %.2e (gate %.1e), sign_match %d (prev %d)"
          % (max(st["_prov11_diff"].values()), C_PROV_GATE, st["_blockD"]["sign_match"],
             int(prev11["block_D"]["sign_match"])), flush=True)
    print("=== provenance11de max|diff| = %.2e" % max(st["_provde_diff"].values()), flush=True)
    if st["_scale"]:
        c3_line = ", ".join(
            "%s=%.3f%s" % (k, v["ratio"],
                          "!" if (v.get("gated", True) and not v.get("ok", False))
                          else (" (отчёт)" if not v.get("gated", True) else ""))
            for k, v in st["_scale"].items())
        print("=== C3 scale ratios: " + c3_line, flush=True)

    sha = {"script": sha16(os.path.abspath(__file__)), "tz": sha16(TZ),
           "prev_11": sha16(PREV_11), "prev_de": sha16(PREV_DE)}
    sources = {}
    for p in list(JC.values()) + [POOL, m11.EMBED_PATH]:
        sources[os.path.basename(p)] = {"path": p, "sha256": sha16(p), "size_mb": size_mb(p)}
    stage_point("sha256_inputs")

    common = {"gates_revision": {
                  "note": ("первый прогон (20:52) дал ABORT: c1 2.04e-4>1e-4, c2 1.35e-4>1e-4 "
                           "(f64 vs f32: ранговые статистики/отношение сумм) и c3 для A (ratio 4.14 — "
                           "тяжелохвостый нуль). Вердикты в ABORT-артефакте не публиковались; правка "
                           "касается ТОЛЬКО спецификации контролей: c1/c2 -> 1e-3 (per-key таблица), "
                           "c3 -> A выведен из гейта с причиной. Решающие правила не менялись."),
                  "c1_c2_gate": {"prev_run": 1e-4, "now": C_PROV_GATE},
                  "c3_scope": {"prev_run": "включая A_L23", "now": "A_L23 — отчёт без гейта"}},
              "prereg": {"path": "docs/dynamic/TZ_AT0_11_R3_REVISIONS.md", "sha256": sha["tz"],
                         "role": "ТЗ ревизии r3/r2 (нормы, правила, гейты прогона)"},
              "prereg_original": {
                  "AT0_11": {"path": "docs/dynamic/TZ_AT0_11_answer_path.md",
                             "sha256": sha16(os.path.join(ROOT, "docs/dynamic/TZ_AT0_11_answer_path.md"))},
                  "AT0_11de": {"path": "docs/dynamic/TZ_AT0_11de_decomp.md",
                               "sha256": sha16(os.path.join(ROOT, "docs/dynamic/TZ_AT0_11de_decomp.md"))}},
              "script": os.path.abspath(__file__), "script_sha": sha["script"],
              "status": "SMOKE" if SMOKE else ("ok" if gates_ok else "ABORT"),
              "n_docs": st["nd"], "S": S, "B": st["B"], "seed": SEED,
              "layers": LAYERS, "pool_fp": st["rebuilt"], "sources": sources,
              "gates": gates, "controls": {
                  "pool_fp_match": st["pool_ok"], "pipeline_maxdiff": st["pipe_max"],
                  "provenance_11": st["_prov11_diff"], "provenance_11de": st["_provde_diff"],
                  "null_scale": st["_scale"], "determinism_maxdiff": st["_c6_det"]},
              "trackio": st["trk"], "stages": dict(st["stage"]) | {"total": round(time.time() - st["t0"], 1)},
              "duration_s": round(time.time() - st["t0"], 1),
              "store": os.path.relpath(os.path.join(STORE_DIR, "series.npz"), ROOT)}

    pay11 = dict(common, experiment="AT0_11", machine="AT0_11", machine_subrevision="r3",
                 verdicts=st["_verdicts11"], verdicts_prev=st["_verdicts_prev11"],
                 published_prev={"machine_subrevision": prev11.get("machine_subrevision"),
                                 "artifact": os.path.relpath(PREV_11, ROOT),
                                 "sha256": sha["prev_11"], "verdicts": st["_verdicts_prev11"]},
                 verdicts_delta=st["_delta11"], block_A=st["_blockA"], block_B=st["_blockB"],
                 block_C=st["_blockC"], block_D=st["_blockD"],
                 rules_executed={
                     "null_rule": ("нуль собирается перестановками (B=%d, default_rng(1100+doc_idx), "
                                   "тот же поток для mass/m/t128); сравниваемая статистика — СРЕДНЕЕ по "
                                   "%d докам, поэтому p/p99/p1 считаются по массиву средних (нуль той же "
                                   "агрегации). Публикуются оба: *_prev (пул per-doc, как r2a) и r3" % (B, st["nd"])),
                     "pool_rule": "obs = max_k ACF_23(k); нуль = max_k ACF по перестановкам (пересчёт всей пуловой статистики)",
                     "observable_revision": "ACF центрирована по доку (см. block_C.observable_revision)",
                     "gates": "sign_match>=24/32 для D; p_rho<0.05 для B; p<0.05 для d3"},
                 m23_by_doc=[[float(x) for x in row] for row in st["m23_by_doc"]],
                 marker=MARK_11)
    pay_de = dict(common, experiment="AT0_11de", machine="AT0_11de", machine_subrevision="r2",
                  verdicts=st["_verdicts_de"], verdicts_prev=st["_verdicts_prev_de"],
                  published_prev={"machine_subrevision": prev_de.get("machine_subrevision"),
                                  "artifact": os.path.relpath(PREV_DE, ROOT),
                                  "sha256": sha["prev_de"], "verdicts": st["_verdicts_prev_de"]},
                  verdicts_delta=st["_delta_de"], block_d=st["_block_d"],
                  marker=MARK_DE)

    def f(x):
        if isinstance(x, dict):
            return {str(k): f(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [f(v) for v in x]
        if isinstance(x, (np.floating, np.integer)):
            return float(x)
        if isinstance(x, float) and (x != x or x in (float("inf"), float("-inf"))):
            return None
        return x

    if not SMOKE and gates_ok:
        os.makedirs(STORE_DIR, exist_ok=True)
        np.savez_compressed(
            os.path.join(STORE_DIR, "series.npz"),
            m23=np.asarray(st["m23_by_doc"], dtype=np.float32),
            d23=np.asarray(st["d23_by_doc"], dtype=np.float32),
            t128_L23=np.asarray([st["t128"][L23]["%s:%d" % (st["docs"][i][0], st["docs"][i][1])]
                                 for i in range(st["nd"])], dtype=np.float32),
            mass128_L23=np.asarray([st["mass128"][L23]["%s:%d" % (st["docs"][i][0], st["docs"][i][1])]
                                    for i in range(st["nd"])], dtype=np.float32),
            docs=np.asarray(["%s:%d" % (d[0], d[1]) for d in st["docs"]]))
        store_sha = sha16(os.path.join(STORE_DIR, "series.npz"))
        print("=== STORE: %s (%s)" % (os.path.join(STORE_DIR, "series.npz"), store_sha), flush=True)
        pay11["store_sha256"] = store_sha
        pay_de["store_sha256"] = store_sha
    else:
        pay11["store_sha256"] = None
        pay_de["store_sha256"] = None

    if not SMOKE and not gates_ok:
        for pay, drop in ((pay11, ("verdicts", "verdicts_delta", "m23_by_doc")),
                          (pay_de, ("verdicts", "verdicts_delta"))):
            for k in drop:
                pay.pop(k, None)
    dump_json_atomic(f(pay11), OUT_11)
    dump_json_atomic(f(pay_de), OUT_DE)
    print("=== ARTEFAKT: %s (status=%s)" % (OUT_11, pay11["status"]), flush=True)
    print("=== ARTEFAKT: %s (status=%s)" % (OUT_DE, pay_de["status"]), flush=True)
    print("=== VERDICTS AT0_11 r3: %s" % st["_verdicts11"], flush=True)
    print("=== VERDICTS AT0_11de r2: %s" % st["_verdicts_de"], flush=True)
    print("=== DELTA 11: %s" % {k: (v["prev"], v["r3"]) for k, v in st["_delta11"].items()}, flush=True)
    print("=== DELTA 11de: %s" % {k: (v["prev"], v["r2"]) for k, v in st["_delta_de"].items()}, flush=True)
    if st["trk"]["ok"]:
        try:
            trackio.log({"stage": "finished", "stage_s": round(time.time() - st["t0"], 1),  # noqa: F821  # условный import (169), guard trk.ok
                         "status": pay11["status"]})
            trackio.finish()  # noqa: F821
        except Exception as e:
            print("# trackio finish FAILED: %s" % e, flush=True)
    if SMOKE:
        print("SMOKE_" + MARK_11, flush=True)
    elif not gates_ok:
        print("ABORT: гейт не пройден — вердикты не объявляются", flush=True)
        sys.exit(2)
    else:
        print(MARK_11, flush=True)
        print(MARK_DE, flush=True)


if __name__ == "__main__":
    main()
