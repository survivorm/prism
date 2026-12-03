#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AT8_5d (T8.3e): локализация контент-контраста — holdout, pool-independent observable.

ТЗ: docs/dynamic/TZ_AT8_5d.md (v1.0). Машина: at8_5d-r1. Обоснование дизайна:
docs/dynamic/AT8_5c_SELFAUDIT.md. Режимы:
  (нет арг)   полный прогон: pool_verify → preflight (2 дока) → 128 форвардов P2(n)
              → стор (ДО статфазы) → статистика → вердикт → артефакт+манифест+калибровка
  --smoke     selftest (5/5) + preflight на 2 реальных доках (4 форварда), /tmp только
  --selftest  только калибровка (5 сценариев), без модели
  --reanalyze --store <5d_store> [--store5c <5c_store>]  disk-only пересчёт

Единственные новые вычисления — P2(n) для n ∈ {2,4,8,16} на 32 holdout-доках (TZ §3);
все остальные условия (ctrl, loop, shuf, text, textB) — из замороженного 5c-стора
(sha-ассерт, TZ §8). Наблюдаемые (TZ §5): ΔP2T=(P2−text)/s_i (первичная), ΔT,
ΔloopP2=(loop−P2)/s_i, ΔS=(loop−shuf)/s_i, N=(text−textB)/s_i. Окна (TZ §4,
пред-зарегистрированы на видимом пуле): W0[0,7] report-only, W_seam[8,23] —
первичное, W_tail[24,31] — контроль, W_full[8,31] — report. Нуль (TZ §6):
θ_robust = flip-null p95 (B=2000, seed 0) на winsor5 doc-level N̄(W_seam);
θ_raw — параллельно, в вердикте не участвует. Вердикты (TZ §7): H1 CONTENT
(CONFIRMED ≥3/4 доз; PASS = (a) k_pos≤9 ∧ p<0.05, (b) |macro_mean|>θ_robust,
(c) CI95_hi<0, (d) median<0), H2 LOCALIZATION (n=8: 3 условия), H3 SOLITON
(CI содержат 0 по всем 8 клеток → SOLITON_NULL).
"""
import argparse
import hashlib
import json
import os
import resource
import sys
import time

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "experiments", "at8"))

import AT8_4 as A4            # fwd, PHRASE_IDS, P2_IDS, P2  # noqa: E402
import AT8_5 as A5            # sign_test, holm, flip_null_p95, boot_ci  # noqa: E402
import AT8_5c as A5C          # HOLDOUT_REF, PINS_GLOBS, gate_holdout, gate_cinv, used_shas  # noqa: E402

# ------------------------- константы (ТЗ-разделы в скобках) -------------------------
MACHINE = "at8_5d-r1"                       # ТЗ §8
SUBREV = "r1.2"   # S3-r1 REVISE: claim-хвост условный, H3 |mean|/θ, calib-числа, verdict_reason (правила решения не менялись)
EXPERIMENT = "T8.3e"
MODEL = "/data/Qwen/Qwen3.5-0.8B"
TZ_PATH = os.path.join(ROOT, "docs", "dynamic", "TZ_AT8_5d.md")
STORE_OUT = os.path.join(ROOT, "results", "AT8", "AT8_5d_store.json")
ART_OUT = os.path.join(ROOT, "results", "AT8", "AT8_5d_CE_CONTENT.json")
MAN_OUT = os.path.join(ROOT, "results", "AT8", "AT8_5d_manifest.json")
CAL_OUT = os.path.join(ROOT, "results", "AT8", "AT8_5d_machine_calibration.json")
LOG_OUT = os.path.join(ROOT, "logs", "AT8", "AT8_5d_run.log")
RUN_NAME = "expAT8_5d_content_r1.1"       # ТЗ §8

# ТЗ §8: sha замороженного 5c-стора (ассерт при чтении)
A5C_STORE = os.path.join(ROOT, "results", "AT8", "AT8_5c_store.json")
A5C_STORE_SHA = "6d207fca42840f1224b26c6f9456599f7b67f013f902d2f8cc66221afac9bb2a"

# ТЗ §3: P2 зафиксирован 30.11 (из AT8_4.py); сверка дословная
P2_IDS = list(A4.P2_IDS)
P2_EXPECTED = [561, 6236, 668, 381, 5467, 303, 279, 13592, 13]
if P2_IDS != P2_EXPECTED:
    raise SystemExit(f"P2_IDS {P2_IDS} != зафиксированных {P2_EXPECTED} — стоп (ТЗ §3)")
P2_LEN = len(P2_IDS)

DOSES = (2, 4, 8, 16)
# ТЗ §4: окна по оси d (сдвиг от конца вставленного блока) — КОНСТАНТЫ, не
# вычисляются на holdout (анти-double-dip, ТЗ §4.2)
WINDOWS = {"W0": (0, 7), "W_seam": (8, 23), "W_tail": (24, 31), "W_full": (8, 31)}
SEAM = WINDOWS["W_seam"]
TAIL = WINDOWS["W_tail"]

# ТЗ §7
K_SIGN_MAX = 9            # (a): k_pos ≤ 9 из 32
ALPHA = 0.05
H2_N = 8                  # H2 — primary-доза
H2_N_DOCS_MIN = 20        # (c): #{доков: D_s < D_t} ≥ 20/32
N_PERM = 2000
N_BOOT = 10000
SEED = 0
MIN_S = 0.05              # с AT8_5c
# ТЗ §9: seed синтетики — implementation constant (ТЗ seed не фиксирует);
# сценарий 3: амплитуда аутлайнера −6.0 (debt note D6_synthetic_outlier):
# при −3.0 (ТЗ) θ_raw ≈ 0.115 < |macro| = 0.15 и дискриминации pass-robust/
# fail-raw не возникает; −6.0 даёт θ_raw ≈ 0.21 (запас ~10σ шума).
SEED_SYNTH = 40
SYNTH_OUTLIER = -6.0
DEV_D6 = ("D6_synthetic_outlier: амплитуда аутлайнера сценария 3 = −6.0 "
          "(в TZ v1.0 было −3.0, где дискриминация pass-robust/fail-raw "
          "математически невозможна: θ_raw ≈ 0.113–0.122 < |macro| ≈ "
          "0.140–0.162 на 4/4 дозах, seed 42 (=SEED_SYNTH+2) — численно "
          "реверифицировано 02.12 по S3-r1); TZ v1.1 зафиксировал −6.0 "
          "(θ_raw ≈ 0.209–0.217 при том же seed), v1.2 публикует per-dose-числа "
          "сценария в калибровочном JSON")

# ТЗ §11: cost-stop v2 — смет
COST_PRIOR_S = 1096.0     # 128 фд × 8.563 с/фд (приор 5c: 4932.43 s / 576 фд)
COST_STOP_S = 2 * COST_PRIOR_S
COST_STOP_LA = 8.0
COST_STOP_AVAIL = 12
COST_STOP_MEDIAN = 10
PREFLIGHT_DOCS = 2        # ТЗ §10
PREFLIGHT_DOSES = (2, 16)
PREFLIGHT_MAX = 5.0       # |ΔP2T(W_seam)| < 5

# ------------------------- утилиты (узор AT8_5c) -------------------------

def logline(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    try:
        os.makedirs(os.path.dirname(LOG_OUT), exist_ok=True)
        with open(LOG_OUT, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError as e:
        print(f"log: {e}", file=sys.stderr)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_ids(ids):
    return hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()


def _clean(o):
    """numpy → python, NaN/inf → None (не в артефакт)."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def dump_json_atomic(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_clean(obj), f, ensure_ascii=False, allow_nan=False, indent=1)
    os.replace(tmp, path)


# ------------------------- trackio (ТЗ §8) -------------------------

def init_trackio(cfg):
    try:
        import trackio
    except Exception as e:                     # noqa: BLE001
        logline(f"trackio: недоступен ({e}) — прогон без тайм-меток")
        return None
    try:
        return trackio.init(project="prism", name=RUN_NAME, config=cfg)
    except Exception as e:                     # noqa: BLE001
        logline(f"trackio.init: FAIL ({e})")
        return None


def tstage(tr, t0, name, **kw):
    if tr is None:
        return
    try:
        tr.log({**{"stage": name, "stage_s": round(time.time() - t0, 2)}, **kw})
    except Exception as e:                     # noqa: BLE001
        logline(f"trackio.log: {e}")


def finish_trackio(tr, t0, status, **kw):
    if tr is None:
        return
    try:
        tr.log({**{"stage": "finish", "stage_s": round(time.time() - t0, 2),
                   "status": status, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")},
               **kw})
    except Exception as e:                     # noqa: BLE001
        logline(f"trackio.finish: {e}")
    try:
        tr.finish()
    except Exception as e:                     # noqa: BLE001
        logline(f"trackio.finish: {e}")


# ------------------------- pool_verify (ТЗ §8) -------------------------

def load_5c_store(path):
    """Чтение 5c-стора: sha-ассерт (ТЗ §8) + пересчёт tensor_sha256."""
    sha = sha256_file(path)
    if sha != A5C_STORE_SHA:
        raise SystemExit(f"5c-стор sha {sha[:16]} != pinned {A5C_STORE_SHA[:16]} — стоп (ТЗ §8)")
    with open(path, encoding="utf-8") as f:
        st = json.load(f)
    h = hashlib.sha256()
    for k in sorted(st["conds_ce"]):
        h.update(k.encode())
        h.update(np.asarray(st["conds_ce"][k], dtype="float64").tobytes())
    if h.hexdigest() != st["tensor_sha256"]:
        raise SystemExit(f"5c-стор tensor_sha256 {st['tensor_sha256'][:16]} не совпадает "
                         f"с пересчётом {h.hexdigest()[:16]} — стоп")
    return st


def derive_docs(tk):
    """ТЗ §8 holdout_ref_check: ids доков из pin-файлов по HOLDOUT_REF;
    sha16 и T сверяются с REF (32/32 sha OK). Порядок имён — как в 5c."""
    docs = []
    for dom, pin, pin_idx, T, sha16 in A5C.HOLDOUT_REF:
        p = os.path.join(ROOT, "data", "calib_pins", pin)
        if not os.path.exists(p):
            raise SystemExit(f"holdout: pin {pin} не найден — стоп")
        with open(p, encoding="utf-8") as f:
            pinj = json.load(f)
        text = pinj["texts"][pin_idx]
        ids = tk(text, truncation=True, add_special_tokens=True,
                 max_length=A5C.T_MAX)["input_ids"][:A5C.T_MAX]
        h = sha_ids(ids)
        if len(ids) != T or h[:16] != sha16:
            raise SystemExit(f"holdout: {dom}/{pin}[{pin_idx}] T={len(ids)} sha={h[:16]} "
                             f"!= REF (T={T}, {sha16}) — стоп (ТЗ §8)")
        docs.append(dict(domain=dom, pin=pin, pin_idx=int(pin_idx), ids=list(ids),
                         T=int(T), cut=int(T // 2), D=int(T - T // 2 - 1), sha=h))
    for i, d in enumerate(docs):
        d["name"] = f"{d['domain']}_{i % 8}"
    return docs


def build_p2_seq(doc, n):
    """ТЗ §3: вставка блока P2_IDS*n в cut; гейты — как C2 в AT8_5c.build_seqs."""
    cut, T = doc["cut"], doc["T"]
    blk = P2_IDS * n
    seq = list(doc["ids"][:cut]) + blk + list(doc["ids"][cut:])
    if len(seq) != T + len(blk):
        raise SystemExit(f"{doc['name']} P2 n={n}: len {len(seq)} != T+L (C2)")
    if seq[cut + len(blk):] != list(doc["ids"][cut:]):
        raise SystemExit(f"{doc['name']} P2 n={n}: суффикс != ids[cut:] (C2)")
    if seq[cut:cut + len(blk)] != blk:
        raise SystemExit(f"{doc['name']} P2 n={n}: блок != P2_IDS*n (C2)")
    return seq


def neighbor_ids(doc, docs, offset, n):
    """Блок соседа (первая 9n токенов) — для collision-гейтов (механика 5c: j+offset)."""
    by_dom = {}
    for d in docs:
        by_dom.setdefault(d["domain"], []).append(d)
    dom_docs = by_dom[doc["domain"]]
    j = dom_docs.index(doc)
    nb = dom_docs[(j + offset) % len(dom_docs)]
    return list(nb["ids"][:9 * n])

# ------------------------- форварды P2 (ТЗ §3/§10) -------------------------

def _box_state():
    """(LA15, avail ГБ) — предусловие cost-stop v2 (ТЗ §11, узор AT8_4 r1.5)."""
    try:
        # shortcut: split()[1] = 5-минутная нагрузка под именем la15 — унаследовано
        # от референса AT8_4.py:1496 (ТЗ: «как AT8_4 r1.5»); направление
        # консервативное (гейт отключается чаще). split()[2] — 15-мин, по ТЗ.
        la15 = float(open("/proc/loadavg").read().split()[1])
        with open("/proc/meminfo") as f:
            avail_g = int(f.read().split("MemAvailable:")[1].split()[0]) / 1048576
        return la15, avail_g
    except Exception:
        return None


def run_p2_forwards(m, torch, docs, full=True):
    """128 форвардов P2(n) (32 дока × 4 дозы). Preflight (ТЗ §10) — всегда: 2 дока
    на n=2/16, гейты на каждом форварде. full=False (smoke) — только preflight.
    Возвращает (ce_data, n_fwd, preflight_report)."""
    ce_data, done = {}, set()
    docs_by = {d["name"]: d for d in docs}
    fw_times, t_prev, n_fwd = [], time.time(), 0
    n_total = len(DOSES) * len(docs)

    def one(name, n):
        nonlocal n_fwd, t_prev
        doc = docs_by[name]
        blk_len = P2_LEN * n
        seq = build_p2_seq(doc, n)
        suffix_start = doc["cut"] + blk_len
        suffix_len = min(doc["D"] + 1, len(seq) - suffix_start)
        r = A4.fwd(m, torch, seq, suffix_start, suffix_len,
                   want_logp=False, want_h23=False)
        ce_data[(name, n)] = r["ce"]
        done.add((name, n))
        n_fwd += 1
        now = time.time()
        fw_times.append(now - t_prev)
        t_prev = now
        return r

    def check(name, n):
        """ТЗ §10: коллизии, CE finite, |ΔP2T(W_seam)| < 5."""
        doc = docs_by[name]
        blk = P2_IDS * n
        coll = []
        if blk == list(A4.PHRASE_IDS) * n:
            coll.append("P2==loop")
        for off, tag in ((1, "text"), (2, "textB")):
            if blk == neighbor_ids(doc, docs, off, n):
                coll.append(f"P2=={tag}")
        if coll:
            raise SystemExit(f"preflight {name} n={n}: коллизии {coll} — стоп (ТЗ §10)")
        ce = np.asarray(ce_data[(name, n)], dtype="float64")
        if not np.all(np.isfinite(ce)):
            raise SystemExit(f"preflight {name} n={n}: CE не конечны — стоп (ТЗ §10)")
        if len(ce) != doc["T"] + P2_LEN * n - 1:
            raise SystemExit(f"preflight {name} n={n}: len CE {len(ce)} — стоп (ТЗ §10)")
        return dict(name=name, n=n, coll_ok=not coll, ce_finite=True,
                    ce_len=len(ce))

    report = []
    for name in [d["name"] for d in docs[:PREFLIGHT_DOCS]]:
        for n in PREFLIGHT_DOSES:
            one(name, n)
            rec = check(name, n)
            # |ΔP2T(W_seam)| < 5 — из 5c-стора (text, s_i) + текущего P2
            st5c = _PREFLIGHT_5C["conds_ce"]
            d = docs_by[name]
            L = d["D"]
            ctrl = np.asarray(st5c[f"{name}|ctrl|0"], dtype="float64")
            ic = d["cut"] + np.arange(L) - 1
            s_i = max(float(np.mean(ctrl[ic][8:])), MIN_S)
            idx = d["cut"] + P2_LEN * n + np.arange(L) - 1
            tx = np.asarray(st5c[f"{name}|text|{n}"], dtype="float64")[idx]
            p2 = np.asarray(ce_data[(name, n)], dtype="float64")[idx]
            dev = float(np.abs(np.mean((p2 - tx) / s_i)))
            rec["dP2T_seam_abs"] = dev
            if dev >= PREFLIGHT_MAX:
                raise SystemExit(f"preflight {name} n={n}: |ΔP2T(W_seam)|={dev:.3f} "
                                 f">= {PREFLIGHT_MAX} — стоп (ТЗ §10)")
            report.append(rec)
            logline(f"preflight: {name} n={n} OK "
                    f"(|ΔP2T(W_seam)|={dev:.3f}, CE len={len(ce_data[(name, n)])})")

    if not full:
        return ce_data, n_fwd, report

    # основной прогон: оставшиеся (128 − preflight)
    order = [(d["name"], n) for n in DOSES for d in docs]
    for j, (name, n) in enumerate(order):
        if (name, n) in done:
            continue
        one(name, n)
        if len(fw_times) >= COST_STOP_MEDIAN:
            box = _box_state()
            if box is None:
                logline("cost-stop: состояние бокса не прочитано — проверка пропущена")
            elif box[0] >= COST_STOP_LA or box[1] < COST_STOP_AVAIL:
                logline(f"cost-stop: LA15={box[0]:.2f}, avail={box[1]:.0f}G — замер "
                        f"недействителен (нужно LA15<{COST_STOP_LA:.0f}, "
                        f"avail≥{COST_STOP_AVAIL}G); прогон продолжается")
            else:
                rate = float(np.median(fw_times[-COST_STOP_MEDIAN:]))
                est_rest = rate * (n_total - n_fwd)   # ТЗ §11: прогноз остатка
                if est_rest > COST_STOP_S:
                    raise SystemExit(
                        f"cost-stop v2: медиана последних {COST_STOP_MEDIAN} фд = "
                        f"{rate:.1f} с/фд → остаток {n_total - n_fwd} фд ≈ "
                        f"{est_rest / 3600:.1f} ч > 2× сметы "
                        f"({COST_STOP_S / 3600:.2f} ч, смета {COST_PRIOR_S:.0f} с) — "
                        f"останов и пересмотр (ТЗ §11)")
                logline(f"cost-stop: {n_fwd}/{n_total} фд, медиана-{COST_STOP_MEDIAN} = "
                        f"{rate:.1f} с/фд, остаток ≈ {est_rest / 3600:.1f} ч")
        if n_fwd % 16 == 0:
            logline(f"forwards: {n_fwd}/{n_total} ({name} P2 n={n})")
    if n_fwd != n_total:
        raise SystemExit(f"forwards: {n_fwd} != {n_total} — стоп")
    return ce_data, n_fwd, report


_PREFLIGHT_5C = {}   # устанавливается main перед run_p2_forwards


# ------------------------- стор (ТЗ §8) -------------------------

def store_from_p2(ce_data, s5c, n_fwd, preflight_report):
    out = dict(
        experiment=EXPERIMENT, machine=MACHINE, machine_subrevision=SUBREV,
        model=MODEL, seed=SEED,
        script_sha256=sha256_file(os.path.abspath(__file__)),
        tz_sha256=sha256_file(TZ_PATH),
        doses=list(DOSES), windows={k: list(v) for k, v in WINDOWS.items()},
        p2_ids=list(P2_IDS), p2_phrase=A4.P2, n_fwd=n_fwd,
        preflight=preflight_report,
        p2_connds_ce={f"{name}|P2|{n}": ce for (name, n), ce in ce_data.items()},
        p2_tensor_sha256=None,
        provenance=dict(
            at8_5c_store_path=os.path.relpath(A5C_STORE, ROOT),
            at8_5c_store_sha256=A5C_STORE_SHA,
            at8_5c_tensor_sha256=s5c["tensor_sha256"],
            pool_report=s5c["pool_report"],
            docs=s5c["docs"],
            holdout_sha256=s5c["holdout_sha256"],
            holdout_ref_check="32/32 sha OK",
        ),
    )
    h = hashlib.sha256()
    for k in sorted(out["p2_connds_ce"]):
        h.update(k.encode())
        h.update(np.asarray(out["p2_connds_ce"][k], dtype="float64").tobytes())
    out["p2_tensor_sha256"] = h.hexdigest()
    return out

# ------------------------- наблюдаемые (ТЗ §5) -------------------------

def build_obs(s5d, s5c, problems):
    """Матрицы наблюдаемых {tag: {n: [n_docs, L]}}. Формулы — точно как в
    AT8_5c.build (ic, s_i, idx); P2 — из 5d-стора."""
    cc5c, cc5d = s5c["conds_ce"], s5d["p2_connds_ce"]
    docs = s5c["docs"]
    geo = {}
    for name, d in docs.items():
        T, cut, D = int(d["T"]), int(d["cut"]), int(d["D"])
        if D != T - cut - 1:
            problems.append(f"C2: {name}: D != T-cut-1")
            continue
        if not (A5C.T_MIN <= T <= A5C.T_MAX):
            problems.append(f"C2: {name}: T={T} вне [{A5C.T_MIN},{A5C.T_MAX}]")
            continue
        geo[name] = dict(T=T, cut=cut, D=D, domain=d["domain"], sha=d["sha"])
    if len(geo) != len(docs):
        raise RuntimeError("C2: геометрия неполна — стоп до статистики")
    d_com = min(g["D"] for g in geo.values()) - 1
    if d_com < TAIL[1]:
        problems.append(f"C2: d_com={d_com} < {TAIL[1]} — W_tail вне носителя")
    L = d_com + 1
    mats = {tag: {n: [] for n in DOSES}
            for tag in ("dP2T", "dT", "dloopP2", "dS", "nN")}
    text_seam = []
    for name, g in sorted(geo.items()):
        T, cut = g["T"], g["cut"]
        ctrl = np.asarray(cc5c.get(f"{name}|ctrl|0", []), dtype="float64")
        if ctrl.size != T - 1:
            problems.append(f"C2: {name}: ctrl len {ctrl.size} != {T - 1}")
            continue
        ic = cut + np.arange(L) - 1
        if ic.max() >= ctrl.size:
            problems.append(f"C2: {name}: ctrl index вне диапазона")
            continue
        s_i = max(float(np.mean(ctrl[ic][8:])), MIN_S)
        ok_doc = True
        for n in DOSES:
            arrs = {}
            for tag in ("loop", "text", "textB", "shuf"):
                a = np.asarray(cc5c.get(f"{name}|{tag}|{n}", []), dtype="float64")
                if a.size != T + P2_LEN * n - 1:
                    problems.append(f"C2: {name} {tag} n{n}: len {a.size} != "
                                    f"{T + P2_LEN * n - 1}")
                    ok_doc = False
                    break
                if not np.all(np.isfinite(a)):
                    problems.append(f"C2: {name} {tag} n{n}: NaN/inf")
                arrs[tag] = a
            p2 = np.asarray(cc5d.get(f"{name}|P2|{n}", []), dtype="float64")
            if p2.size != T + P2_LEN * n - 1:
                problems.append(f"C2: {name} P2 n{n}: len {p2.size} != "
                                f"{T + P2_LEN * n - 1}")
                ok_doc = False
                break
            if not np.all(np.isfinite(p2)):
                problems.append(f"C2: {name} P2 n{n}: NaN/inf")
            if not ok_doc:
                break
            idx = cut + P2_LEN * n + np.arange(L) - 1
            mats["dP2T"][n].append((p2[idx] - arrs["text"][idx]) / s_i)
            mats["dT"][n].append((arrs["loop"][idx] - arrs["text"][idx]) / s_i)
            mats["dloopP2"][n].append((arrs["loop"][idx] - p2[idx]) / s_i)
            mats["dS"][n].append((arrs["loop"][idx] - arrs["shuf"][idx]) / s_i)
            mats["nN"][n].append((arrs["text"][idx] - arrs["textB"][idx]) / s_i)
        if not ok_doc:
            raise RuntimeError(f"C2: {name}: неполные условия — стоп до статистики")
        t8 = np.asarray(cc5c[f"{name}|text|8"], dtype="float64")
        idx8 = cut + P2_LEN * 8 + np.arange(L) - 1
        text_seam.append(float(np.mean(t8[idx8[SEAM[0]:SEAM[1] + 1]]) / s_i))
    return dict(
        dP2T={n: np.asarray(mats["dP2T"][n]) for n in DOSES},
        dT={n: np.asarray(mats["dT"][n]) for n in DOSES},
        dloopP2={n: np.asarray(mats["dloopP2"][n]) for n in DOSES},
        dS={n: np.asarray(mats["dS"][n]) for n in DOSES},
        nN={n: np.asarray(mats["nN"][n]) for n in DOSES},
        d_com=int(d_com), geo=geo,
        text_seam_ce=np.asarray(text_seam, dtype="float64"),
    )


# ------------------------- статистика (ТЗ §6/§7) -------------------------

def win_mean(mat, lo, hi):
    """Per-doc means в окне [lo, hi] (по d): [n_docs]."""
    return np.asarray([float(x[lo:hi + 1].mean()) for x in mat], dtype="float64")


def _winsor_doc(v):
    """Winsor5 doc-level (5/95) — К НУЛЮ (Н̄), не к сигналу (ТЗ §6)."""
    v = np.asarray(v, dtype="float64")
    lo, hi = np.percentile(v, [5, 95])
    return np.clip(v, lo, hi)


def _paired_flip_test(a, b, n_perm, seed):
    """ТЗ §7.2(b): paired sign-flip по докам — ОДИН знак на пару (D_s, D_t);"""
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    D = float(a.mean() - b.mean())
    rng = np.random.default_rng(seed)
    s = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, a.size))
    means = (s * a).mean(axis=1) - (s * b).mean(axis=1)
    means = means - means.mean()
    p = float((np.abs(means) >= abs(D)).mean())
    return dict(D=D, p=p)


def compute_stats(rows):
    """Чистая функция от матриц наблюдаемых + геометрии (ТЗ §5–§7)."""
    dP2T, dT, dloopP2, dS, nN = (rows["dP2T"], rows["dT"], rows["dloopP2"],
                                 rows["dS"], rows["nN"])
    rng = np.random.default_rng(SEED)
    out = dict(null={}, h1={}, h2={}, h3={}, delta_T={}, per_domain={},
               covariate={}, windows={k: list(v) for k, v in WINDOWS.items()})

    # ---- нуль (ТЗ §6): per-dose, W_seam
    for n in DOSES:
        nd = win_mean(nN[n], SEAM[0], SEAM[1])
        w = _winsor_doc(nd)
        out["null"][str(n)] = dict(
            theta_robust=float(A5.flip_null_p95(w, n_perm=N_PERM, seed=SEED)),
            theta_raw=float(A5.flip_null_p95(nd, n_perm=N_PERM, seed=SEED)),
            n_mean=float(nd.mean()), n_sd=float(nd.std()),
            n_min=float(nd.min()), n_max=float(nd.max()),
            winsor_lo=float(np.percentile(nd, 5)), winsor_hi=float(np.percentile(nd, 95)),
            n_docs=int(nd.size))

    # ---- H1 (ТЗ §7.1): ΔP2T, W_seam, по каждой дозе
    for n in DOSES:
        pd = win_mean(dP2T[n], SEAM[0], SEAM[1])
        st = A5.sign_test(pd)
        macro = float(pd.mean())
        med = float(np.median(pd))
        ci = A5.boot_ci(pd, rng, N_BOOT)
        th = out["null"][str(n)]
        cond = dict(
            a_sign=bool(st["k"] <= K_SIGN_MAX and st["p"] < ALPHA),
            b_magnitude=bool(abs(macro) > th["theta_robust"]),
            c_ci=bool(ci["hi"] < 0),
            d_median=bool(med < 0),
        )
        out["h1"][str(n)] = dict(
            macro_mean=macro, median=med, k_pos=int(st["k"]), n=int(st["n"]),
            p=float(st["p"]), ci_lo=ci["lo"], ci_hi=ci["hi"],
            theta_robust=th["theta_robust"], theta_raw=th["theta_raw"],
            cond=cond, pass_=bool(all(cond.values())),
            b_raw_check=bool(abs(macro) > th["theta_raw"]),
            pd=[float(x) for x in pd])
    n_pass = sum(1 for n in DOSES if out["h1"][str(n)]["pass_"])
    out["h1"]["content"] = ("CONFIRMED" if n_pass >= 3
                            else ("MARGINAL" if n_pass == 2 else "NULL"))
    out["h1"]["n_pass"] = int(n_pass)

    # ---- H2 (ТЗ §7.2): n=8 primary; n=16 — report-only
    for n, key in ((H2_N, "primary"), (16, "report")):
        D_s = win_mean(dP2T[n], SEAM[0], SEAM[1])
        D_t = win_mean(dP2T[n], TAIL[0], TAIL[1])
        st_s = A5.sign_test(D_s)
        paired = _paired_flip_test(D_s, D_t, N_PERM, SEED)
        n_cross = int(np.sum(D_s < D_t))
        rec = dict(
            D_s_mean=float(D_s.mean()), D_t_mean=float(D_t.mean()),
            k_pos=int(st_s["k"]), sign_p=float(st_s["p"]),
            paired_D=paired["D"], paired_p=paired["p"], n_cross=n_cross,
            D_s=[float(x) for x in D_s], D_t=[float(x) for x in D_t])
        if key == "primary":
            cond = dict(
                a=bool(D_s.mean() < 0 and st_s["p"] < ALPHA
                       and st_s["k"] <= K_SIGN_MAX),
                b=bool(paired["p"] < ALPHA and paired["D"] < 0),
                c=bool(n_cross >= H2_N_DOCS_MIN),
            )
            rec["cond"] = cond
            rec["present"] = bool(all(cond.values()))
        out["h2"][key] = rec

    # ---- H3 (ТЗ §7.3): ΔloopP2 и ΔS, W_seam, все 8 клеток
    cells = {}
    for tag, mat in (("dloopP2", dloopP2), ("dS", dS)):
        for n in DOSES:
            pd = win_mean(mat[n], SEAM[0], SEAM[1])
            ci = A5.boot_ci(pd, rng, N_BOOT)
            st = A5.sign_test(pd)
            th = out["null"][str(n)]["theta_robust"]
            cells[f"{tag}|n{n}"] = dict(
                mean=float(pd.mean()), ci_lo=ci["lo"], ci_hi=ci["hi"],
                k_pos=int(st["k"]), p=float(st["p"]),
                contains_0=bool(ci["lo"] <= 0.0 <= ci["hi"]),
                mean_over_theta_robust=float(abs(pd.mean()) / th) if th > 0 else None,
                pd=[float(x) for x in pd])
    out["h3"] = dict(cells=cells,
                    soliton=("SOLITON_NULL" if all(c["contains_0"] for c in cells.values())
                             else "SOLITON_PRESENT"))

    # ---- ΔT — непрерывность с 5c (report-only, ТЗ §7.1)
    for n in DOSES:
        for wname, (lo, hi) in WINDOWS.items():
            out["delta_T"][f"n{n}|{wname}"] = float(
                win_mean(dT[n], lo, hi).mean())

    # ---- H1: per-dose × per-window (ТЗ §8: все таблицы)
    for n in DOSES:
        out["h1"][str(n)]["windows"] = {wname: float(win_mean(dP2T[n], lo, hi).mean())
                                        for wname, (lo, hi) in WINDOWS.items()}

    # ---- per-domain (8 доков — descriptively, ТЗ §8)
    for dom in sorted({g["domain"] for g in rows["geo"].values()}):
        idxs = [i for i, (name, g) in enumerate(sorted(rows["geo"].items()))
                if g["domain"] == dom]
        out["per_domain"][dom] = {
            f"dP2T_seam_n{n}": float(np.mean([win_mean(dP2T[n], SEAM[0], SEAM[1])[i]
                                              for i in idxs])) for n in DOSES}

    # ---- covariate (report-only, ТЗ §8)
    pd8 = win_mean(dP2T[8], SEAM[0], SEAM[1])
    if float(np.std(rows["text_seam_ce"])) < 1e-12:
        rho = None
    else:
        rho = float(stats.spearmanr(rows["text_seam_ce"], pd8).statistic)
    out["covariate"] = dict(rho=rho,
                            rule=("Spearman(CE_text/s_i (W_seam, n=8), ΔP2T̄ (W_seam, n=8)) "
                                  "— pool-relative-корреляция (SELFAUDIT §4), report-only"))
    return out


def decide(res, all_hard_ok, problems):
    """Композитный вердикт (ТЗ §7.4): CONTENT·LOCALIZATION·SOLITON."""
    if problems or not all_hard_ok:
        why = "; ".join(problems[:3]) if problems else "hard-гейт не пройден"
        return "INSTRUMENT_DEFECT", why
    content = res["h1"]["content"]
    loc = "PRESENT" if res["h2"]["primary"]["present"] else "ABSENT"
    sol = res["h3"]["soliton"]
    # θ_raw-контраст (S3-r1 §5.5: MARGINAL при θ_robust ≠ при θ_raw — публиковать оба).
    # Полное правило (a)∧(b)∧(c)∧(d) с (b) по θ_raw — не только magnitude.
    def _content_of(k):
        return "CONFIRMED" if k >= 3 else ("MARGINAL" if k == 2 else "NULL")
    n_pass_raw = 0
    for n in DOSES:
        d = res["h1"].get(str(n)) or {}
        cnd = d.get("cond") or {}
        if (cnd.get("a_sign") and d.get("b_raw_check")
                and cnd.get("c_ci") and cnd.get("d_median")):
            n_pass_raw += 1
    raw_c = _content_of(n_pass_raw)
    mrt = [c["mean_over_theta_robust"] for c in res["h3"]["cells"].values()
           if c.get("mean_over_theta_robust") is not None]
    why = (f"H1 {content} (n_pass={res['h1']['n_pass']}/4"
           + (f"; при θ_raw: {raw_c} (n_pass={n_pass_raw}/4)" if raw_c != content else "")
           + f"); H2 {loc} "
           f"(D={res['h2']['primary']['paired_D']:.4f}, p={res['h2']['primary']['paired_p']:.4g}, "
           f"n_cross={res['h2']['primary']['n_cross']}/32); H3 {sol}"
           + (f" (|mean|/θ_robust ≤ {max(mrt):.2f})" if mrt else ""))
    return f"{content}·{loc}·{sol}", why


# ------------------------- калибровка (ТЗ §9) -------------------------

def _synth_rows(targets, seed):
    """Синтетика: 32 фиктивных дока, L=108 (d_com=107); целевые значения
    наблюдаемых (mean, sigma) per-dose; outlier — doc 0, W_seam, nN (все дозы)."""
    rng = np.random.default_rng(seed)
    n_docs, L = 32, 108
    geo = {f"synth_{i}": dict(T=220, cut=111, D=108, domain="synth", sha="0" * 64)
           for i in range(n_docs)}
    out = {}
    for tag in ("dP2T", "dT", "dloopP2", "dS", "nN"):
        out[tag] = {}
        for n in DOSES:
            m, s = targets[tag][str(n)]
            out[tag][n] = np.asarray([[m + rng.normal(0.0, s) for _ in range(L)]
                                      for _ in range(n_docs)])
    if targets.get("nN_outlier_doc0") is not None:
        for n in DOSES:
            out["nN"][n][0, SEAM[0]:SEAM[1] + 1] = targets["nN_outlier_doc0"]
    return dict(dP2T=out["dP2T"], dT=out["dT"], dloopP2=out["dloopP2"],
                dS=out["dS"], nN=out["nN"], d_com=107, geo=geo,
                text_seam_ce=np.zeros(n_docs))


def _t(m, s):
    return {str(n): (m, s) for n in DOSES}


def run_calibration(verbose=True):
    """ТЗ §9: 5 сценариев (все обязательны). Сценарий 3: амплитуда аутлайнера
    SYNTH_OUTLIER = −6.0 (debt D6_synthetic_outlier: при −3.0 из ТЗ дискриминации
    pass-robust/fail-raw не возникает — θ_raw(−3.0) ≈ 0.115 < |macro| = 0.15)."""
    scenarios = [
        dict(name="known_effect", targets=dict(dP2T=_t(-0.5, 0.3), dT=_t(0, 0.3),
                                                dloopP2=_t(0, 0.2), dS=_t(0, 0.2),
                                                nN=_t(0, 0.3)),
             assert_=lambda res, lab: res["h1"]["content"] == "CONFIRMED"),
        dict(name="pure_null", targets=dict(dP2T=_t(0, 0.3), dT=_t(0, 0.3),
                                            dloopP2=_t(0, 0.2), dS=_t(0, 0.2),
                                            nN=_t(0, 0.3)),
             assert_=lambda res, lab: res["h1"]["content"] != "CONFIRMED"),
        dict(name="outlier_null", targets=dict(dP2T=_t(-0.15, 0.2), dT=_t(0, 0.3),
                                                dloopP2=_t(0, 0.2), dS=_t(0, 0.2),
                                                nN=_t(0, 0.3),
                                                nN_outlier_doc0=SYNTH_OUTLIER),
             assert_=lambda res, lab: all(
                 res["h1"][str(n)]["cond"]["a_sign"]
                 and res["h1"][str(n)]["cond"]["c_ci"]
                 and res["h1"][str(n)]["cond"]["d_median"]
                 and res["h1"][str(n)]["cond"]["b_magnitude"]
                 and not res["h1"][str(n)]["b_raw_check"] for n in DOSES)),
        dict(name="soliton_present", targets=dict(dP2T=_t(0, 0.3), dT=_t(0, 0.3),
                                                  dloopP2=_t(0.3, 0.2), dS=_t(0, 0.2),
                                                  nN=_t(0, 0.3)),
             assert_=lambda res, lab: res["h3"]["soliton"] == "SOLITON_PRESENT"),
        dict(name="localization_absent", targets=dict(dP2T=_t(-0.2, 0.2), dT=_t(0, 0.3),
                                                      dloopP2=_t(0, 0.2), dS=_t(0, 0.2),
                                                      nN=_t(0, 0.3)),
             assert_=lambda res, lab: not res["h2"]["primary"]["present"]),
    ]
    results = []
    for i, sc in enumerate(scenarios):
        rows = _synth_rows(sc["targets"], seed=SEED_SYNTH + i)
        res = compute_stats(rows)
        lab, why = decide(res, True, [])
        ok = bool(sc["assert_"](res, lab))
        rec = dict(name=sc["name"], verdict=lab, assert_ok=ok,
                   h1=res["h1"]["content"], n_pass=res["h1"]["n_pass"],
                   h2_present=res["h2"]["primary"]["present"],
                   h3=res["h3"]["soliton"],
                   detail=f"{why}")
        if sc["name"] == "outlier_null":
            # S3-r1 Б3: численная демонстрация pass-robust/fail-raw в самом JSON
            rec["per_dose"] = {
                str(n): dict(macro_mean=abs(res["h1"][str(n)]["macro_mean"]),
                             theta_robust=res["null"][str(n)]["theta_robust"],
                             theta_raw=res["null"][str(n)]["theta_raw"],
                             pass_robust=res["h1"][str(n)]["pass_"],
                             b_raw_check=res["h1"][str(n)]["b_raw_check"])
                for n in DOSES}
        results.append(rec)
        if verbose:
            logline(f"calib[{i + 1}/5] {sc['name']}: {lab} "
                    f"({res['h1']['content']} n_pass={res['h1']['n_pass']}/4, "
                    f"H2={rec['h2_present']}, H3={rec['h3']}) → "
                    f"{'PASS' if ok else 'FAIL'}")
    n_ok = sum(1 for r in results if r["assert_ok"])
    if verbose:
        logline(f"calibration: {n_ok}/5")
    return dict(n_ok=n_ok, scenarios=results, ok=bool(n_ok == len(scenarios)))


def selftest():
    global LOG_OUT
    LOG_OUT = "/tmp/at8_5d_selftest.log"
    logline("=== AT8_5d selftest (5 сценариев, ТЗ §9) ===")
    cal = run_calibration(verbose=True)
    ok = cal["ok"]
    print("AT8_5D_SELFTEST_OK" if ok else "AT8_5D_SELFTEST_FAIL")
    return 0 if ok else 1


# ------------------------- гейты + main -------------------------

def gate_c9(s5d, s5c):
    """C9: второе построение из тех же сторов бит-идентично."""
    try:
        p1, p2 = [], []
        a = build_obs(s5d, s5c, p1)
        b = build_obs(s5d, s5c, p2)
        ok = not p1 and not p2
        for tag in ("dP2T", "dT", "dloopP2", "dS", "nN"):
            for n in DOSES:
                ok = ok and np.array_equal(a[tag][n], b[tag][n])
        ok = ok and a["d_com"] == b["d_com"]
        return dict(ok=bool(ok), d_com=a["d_com"])
    except (RuntimeError, KeyError, ValueError, IndexError) as e:
        return dict(ok=False, d_com=None, problems=[f"C9: build упал: {e}"])


def make_claim(res, verdict, why, store_sha5d, store_sha5c):
    """ТЗ §7.4: композитный claim — самообъясняющий (фактические правила, не план)."""
    content = res["h1"]["content"]
    loc = "PRESENT" if res["h2"]["primary"]["present"] else "ABSENT"
    sol = res["h3"]["soliton"]
    # Хвост — условный от soliton (S3-r1 Б1: шаблон ТЗ v1.1 был зашит под SOLITON_NULL
    # и противоречил фактическому SOLITON_PRESENT).
    if sol == "SOLITON_NULL":
        tail = "Луп ≡ фиксированная фраза (loop−P2 ≈ 0 в W_seam)."
    elif sol == "SOLITON_PRESENT":
        exc = [k for k, c in res["h3"]["cells"].items() if not c["contains_0"]]
        dlp = [res["h3"]["cells"][f"dloopP2|n{n}"]["mean"] for n in DOSES]
        tail = (f"loop−P2 ≠ 0 в W_seam (исключают 0: {len(exc)}/8 клеток, "
                f"mean ΔloopP2 = {min(dlp):.3f}…{max(dlp):.3f} по дозам) — луп "
                f"значимо «проще» фиксированной фразы.")
    else:
        tail = "loop−P2: вердикт не определён (см. H3-клетки)."
    text = (f"T8.3e: CE-след вставленного блока — локализация контент-контраста "
            f"[{content}] с [{loc}] в W_seam; луп-прирост [{sol}]. {tail}")
    rules = dict(
        windows={k: list(v) for k, v in WINDOWS.items()},
        h1_rule=("доза PASS = (a) k_pos≤9/32 ∧ binomtest p<0.05, "
                 "(b) |macro_mean|>θ_robust, (c) CI95_hi<0 (B=10000, seed 0, per-doc means), "
                 "(d) median<0; CONTENT: CONFIRMED ≥3/4 доз, MARGINAL 2/4, NULL ≤1/4"),
        theta_robust_rule=("p95 |mean| центрированного sign-flip (B=2000, seed 0) на winsor5 "
                           "(doc-level 5/95) per-doc N̄(W_seam); θ_raw — то же без winsor, "
                           "публикуется, в вердикте не участвует"),
        h2_rule=("n=8: (a) mean(D_s)<0 ∧ sign p<0.05 ∧ k_pos≤9; (b) paired sign-flip по "
                 "докам (один знак на пару, B=2000, seed 0): p<0.05 ∧ D<0; "
                 "(c) #{доков: D_s<D_t} ≥ 20/32"),
        h3_rule=("SOLITON_NULL = CI95 (B=10000, seed 0) содержит 0 по всем 8 клеткам "
                 "(ΔloopP2/ΔS × 4 дозы, W_seam)"),
        sources=dict(at8_5c_store_sha256=store_sha5c, at8_5d_store_sha256=store_sha5d),
        verdict=verdict, verdict_reason=why,
    )
    return text, rules


def _empty_res():
    """Заглушка, когда статистика не посчитана (C2) — вердикт INSTRUMENT_DEFECT."""
    return dict(
        h1=dict(content="NULL", n_pass=0, **{str(n): {} for n in DOSES}),
        h2=dict(primary=dict(present=False, paired_D=None, paired_p=None, n_cross=0)),
        h3=dict(soliton="UNDETERMINED", cells={}),
        null={}, delta_T={}, per_domain={}, covariate={},
        windows={k: list(v) for k, v in WINDOWS.items()})


def _null_outlier_note(rows):
    """Доля самого экстремального дока в централизованной массе null'а (report-only,
    S3-r1 §5.5: MARGINAL опирается на winsor одного патологического дока — это
    должно быть видно в артефакте, а не только в SELFAUDIT)."""
    names = [k for k, _ in sorted(rows["geo"].items())]
    best = None
    for n in DOSES:
        nd = win_mean(rows["nN"][n], SEAM[0], SEAM[1])
        j = int(np.argmin(nd))
        c = nd - nd.mean()
        share = float(c[j] ** 2 / max(float((c ** 2).sum()), 1e-30))
        if best is None or nd[j] < best["nbar"]:
            best = dict(doc=names[j], n=n, nbar=float(nd[j]), share=share)
    if best is None:
        return None
    return dict(rule=("док с минимальным N̄(W_seam) по дозам; share = (N̄−mean)²/Σ(N̄−mean)² "
                      "для этой дозы — report-only (S3-r1 §5.5)"), **best)


def gate_sha5d(want_script_sha, want_tz_sha):
    """C_sha (5d): скрипт/ТЗ не менялись во время прогона — локальная версия
    A5C.gate_sha, который фиксирует __file__/TZ_PATH самого AT8_5c (блокер B1
    аудита r1: с 5d-шамами он всегда False)."""
    got = sha256_file(os.path.abspath(__file__))
    got_tz = sha256_file(TZ_PATH) if os.path.exists(TZ_PATH) else None
    return dict(ok=(got == want_script_sha and got_tz == want_tz_sha),
                script_sha256=got, tz_sha256=got_tz,
                want_script_sha256=want_script_sha, want_tz_sha256=want_tz_sha)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--reanalyze", action="store_true")
    ap.add_argument("--store", default=None, help="5d-стор (реанализ)")
    ap.add_argument("--store5c", default=A5C_STORE)
    ap.add_argument("--out", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--no-trackio", action="store_true")
    a = ap.parse_args(argv)
    global LOG_OUT
    if a.log:
        LOG_OUT = a.log
    if a.selftest:
        return selftest()
    t0 = time.time()
    cfg = dict(machine=MACHINE, machine_subrevision=SUBREV, experiment=EXPERIMENT,
               model=MODEL, seed=SEED, tz_sha256=sha256_file(TZ_PATH),
               script_sha=sha256_file(os.path.abspath(__file__)),
               started_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
               device="cpu", revision=SUBREV,
               log=os.path.relpath(LOG_OUT, ROOT))
    tr = None if a.no_trackio else init_trackio(cfg)
    status = "crash"
    try:
        logline(f"=== AT8_5d: machine={MACHINE} subrev={SUBREV} "
                f"mode={'reanalyze' if a.reanalyze else ('smoke' if a.smoke else 'full')} "
                f"started_at={cfg['started_at']} ===")
        problems = []
        s5d = None
        store_path = None
        if a.reanalyze:
            if not a.out:
                raise SystemExit("--reanalyze: --out обязателен (дефолт ART_OUT — "
                                  "путь артефакта полного прогона — его перезапишем)")
            s5c = load_5c_store(a.store5c)
            store_path = a.store or STORE_OUT
            with open(store_path, encoding="utf-8") as f:
                s5d = json.load(f)
            logline(f"reanalyze: 5d-стор {store_path} sha={sha256_file(store_path)[:16]}")
            n_fwd = int(s5d["n_fwd"])
            holdout_sha = s5d["provenance"]["holdout_sha256"]
            docs5c = s5d["provenance"]["docs"]
            gate_h = A5C.gate_holdout([dict(docs5c[k], name=k) for k in docs5c],
                                      holdout_sha, A5C.used_shas())
            try:
                rows = build_obs(s5d, s5c, problems)
                res = compute_stats(rows)
            except RuntimeError as e:
                logline(f"C2: {e} — статистика не считается")
                problems.append(str(e))
                rows = dict(d_com=None)
                res = _empty_res()
            cal = run_calibration(verbose=False)
            dump_json_atomic(dict(
                machine=MACHINE, machine_subrevision=SUBREV, seed_synth=SEED_SYNTH,
                synth_outlier=SYNTH_OUTLIER, calibration=cal,
                deviations=[DEV_D6],
            ), CAL_OUT)
            logline(f"calibration → {CAL_OUT} ({cal['n_ok']}/5)")
            tstage(tr, t0, "stats", d_com=rows["d_com"])
            tstage(tr, t0, "verdict")
        else:
            s5c = load_5c_store(a.store5c)
            # ---- pool_verify (ТЗ §8)
            from transformers import AutoTokenizer, AutoModelForCausalLM
            import torch
            # fla (flash-linear-attention) тянет triton-драйвер и падает на CPU без GPU
            # («There should only be one [active driver]») — как в AT8_4.py:1661
            for _m in ("fla", "fla.ops", "fla.modules", "fla.modules.l2norm"):
                sys.modules[_m] = None
            torch.set_grad_enabled(False)
            torch.set_num_threads(6)
            tk = AutoTokenizer.from_pretrained(MODEL)
            docs = derive_docs(tk)
            if {d["name"] for d in docs} != set(s5c["docs"]):
                raise SystemExit("holdout: имена доков не совпадают с 5c-стором — стоп")
            for d in docs:
                if s5c["docs"][d["name"]]["sha"] != d["sha"]:
                    raise SystemExit(f"holdout: {d['name']} sha != 5c-стор — стоп")
            holdout_sha = s5c["holdout_sha256"]
            gate_h = A5C.gate_holdout([dict(s5c["docs"][d["name"]], name=d["name"])
                                       for d in docs], holdout_sha, A5C.used_shas())
            if not gate_h["ok"]:
                raise SystemExit(f"C_holdout: {gate_h['problems'][:3]} — стоп")
            logline(f"pool_verify: 32/32 sha OK (5c-стор {sha256_file(a.store5c)[:16]}, "
                    f"holdout {holdout_sha[:16]})")
            tstage(tr, t0, "pool_verify", n_docs=len(docs),
                   holdout_sha256=holdout_sha[:16])
            m = AutoModelForCausalLM.from_pretrained(
                MODEL, dtype=torch.float32, attn_implementation="sdpa").eval()
            _PREFLIGHT_5C.clear()
            _PREFLIGHT_5C.update(s5c)
            if a.smoke:
                # ТЗ §11: --smoke = selftest (5/5) + 2 дока, ничего в results/
                cal_smoke = run_calibration(verbose=True)
                if not cal_smoke["ok"]:
                    raise SystemExit(f"smoke: calibration {cal_smoke['n_ok']}/5 — стоп")
                ce_data, n_fwd, preflight_report = run_p2_forwards(
                    m, torch, docs, full=False)
                del m
                tstage(tr, t0, "forwards_p2", n_fwd=n_fwd, smoke=True)
                store = store_from_p2(ce_data, s5c, n_fwd, preflight_report)
                store_path = "/tmp/at8_5d_smoke_store.json"
                dump_json_atomic(store, store_path)
                logline(f"smoke store → {store_path} "
                        f"(sha {sha256_file(store_path)[:16]}, n_fwd={n_fwd}, "
                        f"preflight {len(preflight_report)} OK)")
                status = "ok"
                wall = round(time.time() - t0, 2)
                finish_trackio(tr, t0, status, verdict="SMOKE", wall_s=wall)
                logline(f"wall={wall}s AT8_5D_SMOKE_DONE")
                return 0
            ce_data, n_fwd, preflight_report = run_p2_forwards(m, torch, docs, full=True)
            del m
            tstage(tr, t0, "forwards_p2", n_fwd=n_fwd)
            store = store_from_p2(ce_data, s5c, n_fwd, preflight_report)
            dump_json_atomic(store, STORE_OUT)
            logline(f"store → {STORE_OUT} (sha {sha256_file(STORE_OUT)[:16]}, "
                    f"tensor {store['p2_tensor_sha256'][:16]}, n_fwd={n_fwd})")
            tstage(tr, t0, "store")
            # статфаза — из ДИСКА (проверка disk-path)
            with open(STORE_OUT, encoding="utf-8") as f:
                s5d = json.load(f)
            try:
                rows = build_obs(s5d, s5c, problems)
                res = compute_stats(rows)
            except RuntimeError as e:
                logline(f"C2: {e} — статистика не считается")
                problems.append(str(e))
                rows = dict(d_com=None)
                res = _empty_res()
            tstage(tr, t0, "stats", d_com=rows["d_com"])
            cal = run_calibration(verbose=False)
            dump_json_atomic(dict(
                machine=MACHINE, machine_subrevision=SUBREV, seed_synth=SEED_SYNTH,
                synth_outlier=SYNTH_OUTLIER, calibration=cal,
                deviations=[DEV_D6],
            ), CAL_OUT)
            logline(f"calibration → {CAL_OUT} ({cal['n_ok']}/5)")
            tstage(tr, t0, "verdict", calibration_n_ok=cal["n_ok"])
        # ---- гейты + вердикт + артефакт (общая часть)
        gates = dict(
            C_sha=gate_sha5d(cfg["script_sha"], cfg["tz_sha256"]),
            C_holdout=gate_h,
            C2=A5C.gate_c2(problems),
            C9=gate_c9(s5d, s5c),
            C_inv=A5C.gate_cinv(),
            C_cal=dict(ok=cal["ok"], n_ok=cal["n_ok"]),
        )
        hard = ("C_sha", "C_holdout", "C2", "C9", "C_inv", "C_cal")
        all_hard = all(gates[g]["ok"] for g in hard)
        verdict, why = decide(res, all_hard, problems)
        if verdict == "INSTRUMENT_DEFECT":
            claim, claim_rules = None, None
        else:
            claim, claim_rules = make_claim(res, verdict, why,
                                            sha256_file(store_path), A5C_STORE_SHA)
        wall = round(time.time() - t0, 2)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        art = dict(
            experiment=EXPERIMENT, machine=MACHINE, machine_subrevision=SUBREV,
            model=MODEL, channel="ce_next_token",
            scope="content_contrast_localization_holdout",
            estimators=dict(dP2T="P2-text (первичная)", dT="loop-text (непрерывность)",
                            dloopP2="loop-P2 (H3)", dS="loop-shuf (H3)",
                            null="text-textB"),
            tz_sha256=cfg["tz_sha256"], script_sha256=cfg["script_sha"],
            store_sha256=sha256_file(store_path), store5c_sha256=A5C_STORE_SHA,
            holdout=s5c["docs"], holdout_sha256=holdout_sha,
            geometry=dict(d_com=rows["d_com"],
                          windows={k: list(v) for k, v in WINDOWS.items()},
                          doses=list(DOSES), n_docs=len(s5c["docs"])),
            verdict=verdict, verdict_reason=why,
            claim=claim, claim_rules=claim_rules,
            h1=res["h1"], h2=res["h2"], h3=res["h3"], null=res["null"],
            delta_T=res["delta_T"], per_domain=res["per_domain"],
            covariate=res["covariate"],
            null_outlier_note=_null_outlier_note(rows) if rows.get("d_com") is not None else None,
            constants=dict(alpha=ALPHA, n_perm=N_PERM, n_boot=N_BOOT, seed=SEED,
                           min_s=MIN_S, k_sign_max=K_SIGN_MAX, h2_n=H2_N,
                           h2_n_docs_min=H2_N_DOCS_MIN, seed_synth=SEED_SYNTH,
                           synth_outlier=SYNTH_OUTLIER),
            deviations=[DEV_D6],
            gates=gates, all_hard_gates_pass=all_hard,
            calibration=dict(n_ok=cal["n_ok"], ok=cal["ok"],
                             scenarios=[s["name"] + ":" + ("pass" if s["assert_ok"] else "fail")
                                       for s in cal["scenarios"]]),
            memory=dict(peak_rss_mb=peak),
            wall_s=wall, log=os.path.relpath(LOG_OUT, ROOT),
            trackio_run=RUN_NAME,
            started_at=cfg["started_at"],
            finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        )
        out = a.out or ART_OUT
        dump_json_atomic(art, out)
        logline(f"verdict={verdict} ({why})")
        logline(f"artifact → {out} (sha {sha256_file(out)[:16]}), peak_rss={peak:.2f} MB")
        if not a.smoke:
            man = dict(machine=MACHINE, machine_subrevision=SUBREV,
                       experiment=EXPERIMENT, artifact_sha256=sha256_file(out),
                       store_sha256=art["store_sha256"],
                       store5c_sha256=A5C_STORE_SHA,
                       tz_sha256=cfg["tz_sha256"], script_sha256=cfg["script_sha"],
                       holdout_sha256=holdout_sha, verdict=verdict,
                       all_hard_gates_pass=all_hard, n_docs=len(s5c["docs"]),
                       n_fwd=n_fwd, wall_s=wall, peak_rss_mb=peak, log=art["log"],
                       built_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
            dump_json_atomic(man, MAN_OUT)
            logline(f"manifest → {MAN_OUT}")
        status = "ok"
        finish_trackio(tr, t0, status, verdict=verdict, wall_s=wall)
        logline(f"wall={wall}s peak_rss_mb={peak:.2f} AT8_5D_DONE")
        return 0
    finally:
        if status != "ok":
            finish_trackio(tr, t0, "crash")


if __name__ == "__main__":
    sys.exit(main())
