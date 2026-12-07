#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E16s SB6 — E2 r2: полоса машинной ошибки (B_mach) на ОБЪЕКТЕ ЛИНИИ.

R1 (sb6_e2_bmach.py, r1) замерила полосу, но внешнее ревью (SB6_E2BMACH_CODE_REVIEW.md,
VERDICT: REVISE, маркер E2BMACH_REVIEW_R1_DONE) поймало FATAL F1: метрика r1 —
KL(p_F‖p_Q) с position-weighted статистикой, а линия (e16s_sb1.field_metrics) —
KL(p_Q‖p_F) с equal-doc (exp123). R2 — повтор на объекте линии + все MAJOR:

  F1  — основная метрика = определение линии: kl_line ≡ field_metrics (cand первым,
        p_F.clamp_min(1e-30), 0·log0→0); G-экв-гейт ≤1e-12 на 64 позициях против
        ИМПОРТИРОВАННОГО field_metrics; основная статистика = equal-doc (mean of
        per-doc means, как exp123). Обе ориентации и обе статистики публикуются.
  F2  — apply_fit: референс hf АРГУМЕНТОМ (не глобальный HF), единый order для обеих
        сторон; note на seed-arm'ах исправлен (см. строку f_seed).
  M1  — identity-гейт переименован в index-integrity (ловит матмул/индексы, не
        оценщика — тавтология r1 задокументирована в gate); настоящий гейт оценщика — G-экв.
  M2  — uniform-тождество: RHS независимым путём (raw exp(z−zmax)/Σexp + log(p)), ≤1e-12.
  M3  — нулевой оператор (Θ=0 ⇒ KL_line = −logV − mean_v log p_F(v), ≤1e-9, 64 поз);
        ручной float64-счётчик на синтетике (V=128, 2 позиции, двойной цикл numpy, ≤1e-14);
        ПОЛОЖИТЕЛЬНЫЙ КОНТРОЛЬ: arm deliberate_wrong_op (Θ = I + N(0,1), seed SEED+7),
        порог Δ ≥ 1e-3 nat объявлен ДО данных (100× ожидаемой полосы ~1e-5).
  M5  — threads: assert torch.get_num_threads()==n после set + threads_actual в arm +
        threads_branch_time_ratio_1v12 > 1.2 (порог до данных; r1 замерила 3.34).
  M6  — λ×3/λ÷3 исключены из полосы = РЕВИЗИЯ правила K13.1 (TZ 07.12):
        machine_subrevision='r2' + rule_deviations в артефакте.
  M7  — STOP-чек ПОСЛЕ ПЕРВОГО arm'а: t_first > 2×120 с ⇒ стоп с partial-артефактом
        (TZ §3 rev 07.12: 17 arm × ≤120 с ≈ 34 мин; итоговый бюджет 2040 с, STOP 2×).
  m1  — статус claims: ABOVE_BAND / MDE_BOUND (не «OK»); ci95 в лог.
  m2  — claims D_chord: covered_by_this_band=false (in-network машина exp118 + разность).
  m3  — claims head/total exp123: covered_by_this_band=false (readout через E_Q).
  m7  — b0=0; crash-статус через try/except/finally (atexit — только interrupted).

Каналы: measure (KL без фита, обе стороны) и fit (ridge Θ: h_Q→h_F, оценка после
применения оператора). Скоуп/seed — те же, что r1 (16 доков, 939 позиций, seed 20261207).
"""
import atexit
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

PRIS = '/home/survivor/work/prism'
sys.path.insert(0, PRIS + '/tools')
sys.path.insert(0, PRIS + '/experiments/e16')
from artifact_io import dump_json_atomic  # noqa: E402
from e16s_sb1 import field_metrics, readout_logits  # noqa: E402  (F1: определение линии импортировано, не переписано)

REVISION = 'r2'
RUN_NAME = f'sb6_e2_bmach_{REVISION}'
OUT = PRIS + f'/results/E16s/sb6_e2_bmach_{REVISION}.json'
LOG = f'/tmp/sb6_e2_bmach_{REVISION}.log'
N_DOCS_SCOPE = 16
SEED = 20261207
LAMBDA_REL = 1e-2                            # λ0 = LAMBDA_REL · trace(G)/d; объявлено ДО данных (как в r1)
CHUNK = 64
MACHINE = 'sb6_e2_bmach'
MACHINE_SUBREVISION = 'r2'                   # M6: ревизия правила (λ-исключение) — зафиксирована, а не задним числом
N_ARMS = 17                                  # 7 measure + 10 fit (включая positive control)
T_ARM_BUDGET_S = 120.0                       # TZ §3 rev 07.12: ≤120 с/arm
STOP_PER_ARM_S = 2 * T_ARM_BUDGET_S          # M7: STOP после первого arm'а
POS_CONTROL_THR = 1e-3                       # M3: Δ ≥ 1e-3 nat — ДО данных (100× ожидаемой полосы ~1e-5)
THREADS_RATIO_THR = 1.2                      # M5: t(1)/t(12) > 1.2 — ДО данных (r1: 3.34)
RERUN_THR = 1e-9                             # повтор baseline: |Δ| ≤ 1e-9 — ДО данных (детерминизм)

STORE = '/data/e16s_sb2/sb2_store_b4.pt'
ART_EXP123 = PRIS + '/results/E16s/exp123_sb6_damage_split_r2.json'
ART_EXP118 = PRIS + '/results/E16s/exp118_sb6_tb5_layer_attribution_r1.json'
SCRIPT_R1_PATH = 'experiments/e16/sb6_e2_bmach.py'

SELF = os.path.abspath(__file__)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def _git(*args):
    import subprocess
    try:
        return subprocess.run(['git', '-C', PRIS] + list(args), capture_output=True,
                              text=True, timeout=20).stdout.strip()
    except Exception:  # noqa: BLE001
        return ''


SELF_SHA = _sha256(SELF)
GIT_COMMIT = _git('rev-parse', 'HEAD')
GIT_DIRTY = bool(_git('status', '--porcelain', os.path.relpath(SELF, PRIS)))
# F3: provenance r1 — коммит, содержащий побайтовый r1-скрипт (закоммичен ДО r2)
GIT_COMMIT_R1 = _git('log', '--format=%H', '-1', '--', SCRIPT_R1_PATH)
GIT_SHA_R1 = _sha256(PRIS + '/' + SCRIPT_R1_PATH)
T0 = time.time()


def logline(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ── trackio (AGENTS: обязательный регистр; краш — не молча) ─────────────────────
RUN = None
try:
    import trackio
    RUN = trackio.init(project="prism", name=RUN_NAME, group="CPU",
                       config={"started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                               "device": "cpu", "model": "smollm2-117M (store b4)",
                               "log": LOG, "revision": REVISION, "script_sha": SELF_SHA,
                               "seed": SEED, "n_docs_scope": N_DOCS_SCOPE,
                               "omp_num_threads_env": os.environ.get('OMP_NUM_THREADS', 'unset'),
                               "machine_subrevision": MACHINE_SUBREVISION})
except Exception as e:  # noqa: BLE001
    logline(f"trackio init FAILED: {type(e).__name__}: {e} — продолжим без trackio")

_STATUS = {"v": "running"}


def _tk_finish(status):
    if _STATUS["v"] != "running":
        return
    _STATUS["v"] = status
    if RUN is None:
        return
    try:
        RUN.log({"status": status, "duration": time.time() - T0,
                 "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, step=time.time() - T0)
        RUN.finish()
    except Exception as e:  # noqa: BLE001
        print(f"trackio finish failed: {type(e).__name__}: {e}", file=sys.stderr)


def stage(name, **kw):
    if RUN is not None:
        RUN.log({"stage": name, "stage_s": round(time.time() - T0, 2), **kw}, step=time.time() - T0)


# m7: crash-статус (trackio правило 2: краш — не молча). Топ-уровневый код: неперехваченное
# исключение идёт через sys.excepthook; SIGTERM/KeyboardInterrupt — через atexit (interrupted).
_atexit_ok = {"set": False}


def _excepthook(et, ev, tb):
    _tk_finish('crash')
    sys.__excepthook__(et, ev, tb)


sys.excepthook = _excepthook
atexit.register(lambda: _tk_finish('interrupted'))


# ── числовая модель (замер r1, см. logs/E16s/numeric_float32_identity_r1.log) ──
def log_softmax64(z):
    """log_softmax в float64 ОТ float32-логитов (float32-версия ломает тождество
    на 2.3e-05 (синтетика) / 2.07e-03 (store) — источник: logs/E16s/numeric_float32_identity_r1.log)."""
    return torch.log_softmax(z.double(), -1)


def kl_both(zq, zf):
    """Обе ориентации на позицию из ОДНОЙ пары fp64-softmax'ов.
    line = KL(p_Q‖p_F) — определение ЛИНИИ (e16s_sb1.field_metrics): кандидат (Q) первым,
      p_F.clamp_min(1e-30), 0·log(0) → 0 (masked_fill по pe > 0).
    rev  = KL(p_F‖p_Q) — метрика r1 (второстепенная, НЕ линия; публикуется для сравнения)."""
    pe = torch.softmax(zq.double(), -1)
    pf = torch.softmax(zf.double(), -1)
    lq, lf = pe.log(), pf.log()
    m = pe > 0
    kl_line = (pe * (lq.masked_fill(~m, 0.0) - pf.clamp_min(1e-30).log())).sum(1)
    kl_rev = (pf * (lf - lq)).sum(1)
    return kl_line, kl_rev


def measure_kl(hq, hf, emb, order):
    """Канал measure: KL по позициям, обе ориентации. Слот j = (позиция order[j] обеих сторон)."""
    kls_l, kls_r = [], []
    for lo in range(0, len(order), CHUNK):
        idx = order[lo:lo + CHUNK]
        zq = (hq[idx].float() @ emb.T).double()
        zf = (hf[idx].float() @ emb.T).double()
        kl_l, kl_r = kl_both(zq, zf)
        kls_l.append(kl_l)
        kls_r.append(kl_r)
    return torch.cat(kls_l), torch.cat(kls_r)


def apply_fit(hq, hf, Th, emb, order):
    """Kанал fit: KL после оператора восстановления. Референс hf — АРГУМЕНТ (F2/M1),
    единый order для обеих сторон: слот j = (hq-позиция order[j], hf-позиция order[j])."""
    hh = (hq @ Th)
    kls_l, kls_r = [], []
    for lo in range(0, len(order), CHUNK):
        idx = order[lo:lo + CHUNK]
        zq = (hh[idx].float() @ emb.T).double()
        zf = (hf[idx].float() @ emb.T).double()
        kl_l, kl_r = kl_both(zq, zf)
        kls_l.append(kl_l)
        kls_r.append(kl_r)
    return torch.cat(kls_l), torch.cat(kls_r)


def fit_ridge(hq, hf, lam, solver):
    """Θ: min ‖hf − hq Θ‖² + λ‖Θ‖². G = hqᵀhq, B = hqᵀhf (d×d). solver — ветвление K13.2."""
    G = (hq.T @ hq).double()
    B = (hq.T @ hf).double()
    tr = float(torch.diagonal(G).sum())
    lam_abs = lam * tr / d
    A = G + lam_abs * torch.eye(d, dtype=G.dtype)
    if solver == 'solve':
        Th = torch.linalg.solve(A, B)
    elif solver == 'inv':
        Th = torch.linalg.inv(A) @ B
    elif solver == 'pinv':
        Th = torch.linalg.pinv(A) @ B
    else:
        raise ValueError(f"неизвестный solver {solver}")
    return Th.float(), lam_abs


def emb_fp16(emb):
    """Чтение весов как fp16: round-trip округление, арифметика остаётся fp32 (объявлено)."""
    return emb.half().float()


def h_fp16(h):
    return h.half().float()


def equal_doc_mean(k, doc_of):
    """equal-doc статистика (exp123: float(D[key].mean()) по per-doc): среднее средних по документам."""
    means = []
    for doc in range(N_DOCS_SCOPE):
        m = doc_of == doc
        means.append(float(k[m].mean()))
    return float(np.mean(means))


def pos_mean(k):
    """position-weighted (ratio-of-totals): Σ/N по позициям (статистика r1, публикуется рядом)."""
    return float(k.sum()) / float(len(k))


# ── загрузка стора и скоуп (те же, что r1) ─────────────────────────────────────
avail = int(open('/proc/meminfo').readline().split()[1]) / 1048576
assert avail >= 12, f"MemAvailable {avail:.1f} GB < 12 GB — лонч запрещён"
OMP_ENV = int(os.environ.get('OMP_NUM_THREADS', '0') or 0)

st = torch.load(STORE, map_location='cpu', weights_only=False)
E32, HF32, HQ32 = st['E_F'].float(), st['h_F'].float(), st['h_Q'].float()
del st
V, d = E32.shape
n_all = HF32.shape[0]
np.random.seed(SEED)
torch.manual_seed(SEED)

res123 = json.load(open(ART_EXP123))
npos = res123['result']['per_doc_n_pos']
assert len(npos) == 512 and sum(npos) == n_all, f"стор {n_all} != Σper_doc {sum(npos)} (docs={len(npos)})"
b0 = 0  # m7: скоуп — префикс (int(sum(npos[:0])) убран как бессмысленный идиом)
b1 = int(sum(npos[:N_DOCS_SCOPE]))
ROWS = torch.arange(b0, b1)
HF, HQ = HF32[ROWS], HQ32[ROWS]
del HF32, HQ32
DOC_OF_SCOPE = np.repeat(np.arange(N_DOCS_SCOPE), npos[:N_DOCS_SCOPE])
assert len(DOC_OF_SCOPE) == len(ROWS) and DOC_OF_SCOPE[-1] == N_DOCS_SCOPE - 1
logV = math.log(V)
logline(f"store: n_all={n_all} d={d} V={V} | скоуп {N_DOCS_SCOPE} доков ⇒ {len(ROWS)} позиций "
         f"[{b0},{b1}) | sha={SELF_SHA[:16]} commit={GIT_COMMIT[:9]} dirty={GIT_DIRTY} "
         f"r1: sha={GIT_SHA_R1[:16]} commit_r1={GIT_COMMIT_R1[:9] or 'НЕ ЗАКОММИЧЕН'}")
stage('scope_ready', n_pos=int(len(ROWS)))

# ── ГЕЙТЫ до интерпретации (M1–M3: настоящие, не тавтологические) ──────────────
g = {}
order_fwd = torch.arange(len(ROWS))
order_rev = torch.flip(order_fwd, dims=[0])
N_GATE = 64  # позиций для гейтов по определению линии (≪1 чанка arm'а; стоимость ≪1 мин)

# G-экв (F1, главный): мой line-KL обязан совпасть с ИМПОРТИРОВАННЫМ field_metrics ≤1e-12
zq0 = readout_logits(HQ[:N_GATE].float(), E32)
zf0 = readout_logits(HF[:N_GATE].float(), E32)
fm0 = field_metrics(zq0, zf0, keep_pos=True)
kl_line0, _ = kl_both(zq0, zf0)
d_eq = float(np.max(np.abs(kl_line0.cpu().numpy() - np.asarray(fm0['kl_pos']))))
g['G_equiv_line_max_abs'] = d_eq
logline(f"гейт G-экв (field_metrics, {N_GATE} поз): max|KL_mine − KL_line| = {d_eq:.3e} (порог 1e-12)")
assert d_eq <= 1e-12, f"G-экв: line-KL != определение линии ({d_eq:.3e})"

# M2: uniform-тождество НЕЗАВИСИМЫМ путём: raw exp(z−zmax)/Σexp + log(p) — не общий член
dev_u = []
for i in (0, len(ROWS) // 2, len(ROWS) - 1):
    z = (HF[i].float() @ E32.T).double()
    p = torch.exp(z - z.max())
    p = p / p.sum()
    kl_raw = float((p * (p.log() + logV)).sum())
    h_raw = float(-(p * p.log()).sum())
    dev_u.append(abs(kl_raw - (logV - h_raw)))
g['uniform_identity_indep_max_abs'] = float(max(dev_u))
logline(f"гейт uniform (raw-softmax, 3 поз): max|KL(p‖uniform) − (logV − H)| = {g['uniform_identity_indep_max_abs']:.3e} (порог 1e-12)")
assert g['uniform_identity_indep_max_abs'] <= 1e-12, f"uniform-тождество (независимый путь): {g['uniform_identity_indep_max_abs']:.3e}"

# M3a: нулевой оператор: Θ=0 ⇒ p_Q=uniform ⇒ KL_line = −logV − mean_v log p_F(v) (независимый ожидаемый ответ)
Th0 = torch.zeros(d, d)
kl_l0, _ = apply_fit(HQ[:N_GATE], HF[:N_GATE], Th0, E32, order_fwd[:N_GATE])
pf0 = torch.softmax((HF[:N_GATE].float() @ E32.T).double(), -1)
exp0 = -logV - pf0.log().mean(1)
g['zero_op_max_abs'] = float((kl_l0 - exp0).abs().max())
logline(f"гейт нулевого оператора ({N_GATE} поз): max|KL(Θ=0) − (−logV − mean log p_F)| = {g['zero_op_max_abs']:.3e} (порог 1e-9)")
assert g['zero_op_max_abs'] <= 1e-9, f"нулевой оператор: {g['zero_op_max_abs']:.3e}"

# M3b: ручной float64-счётчик (двойной цикл numpy) на синтетике — ловит дефект формулы независимо
gs = torch.Generator().manual_seed(1234)
V_s, N_s = 128, 2
zq_s = torch.randn(N_s, V_s, generator=gs)
zf_s = torch.randn(N_s, V_s, generator=gs)
mine_s = kl_both(zq_s, zf_s)[0].cpu().numpy()
ref_s = []
for i in range(N_s):
    a = zq_s[i].numpy().astype(np.float64)   # float64-референс (numpy из float32-массива — float32!)
    b = zf_s[i].numpy().astype(np.float64)
    p_q = np.exp(a - a.max())
    p_q /= p_q.sum()
    p_f = np.exp(b - b.max())
    p_f /= p_f.sum()
    p_f = np.clip(p_f, 1e-30, None)
    kl = 0.0
    for x in range(V_s):
        if p_q[x] > 0:
            kl += p_q[x] * (math.log(p_q[x]) - math.log(p_f[x]))
    ref_s.append(kl)
g['manual_synthetic_max_abs'] = float(max(abs(mine_s[i] - ref_s[i]) for i in range(N_s)))
logline(f"гейт ручной счётчик (V=128, 2 поз): max|Δ| = {g['manual_synthetic_max_abs']:.3e} (порог 1e-14)")
assert g['manual_synthetic_max_abs'] <= 1e-14, f"ручной счётчик: {g['manual_synthetic_max_abs']:.3e}"

# M1: index-integrity (бывший identity r1): hf=hq=HF, Θ=I ⇒ zq ≡ zf ⇒ KL ≡ 0.
# ЛОВИТ: матмул с I / индексы. НЕ ловит: дефект оценщика (тавтология r1 — задокументирована;
# настоящий гейт оценщика — G-экв выше).
k_id, _ = apply_fit(HF, HF, torch.eye(d), E32, order_fwd[:N_GATE])
g['index_integrity_max_abs'] = float(k_id.abs().max())
logline(f"гейт index-integrity ({N_GATE} поз): max|KL| = {g['index_integrity_max_abs']:.3e} (порог 1e-12)")
assert g['index_integrity_max_abs'] <= 1e-12, f"index-integrity: {g['index_integrity_max_abs']:.3e}"

stage('gates_ok')

# ── арм'ы ───────────────────────────────────────────────────────────────────────
arms = []
_first_t = {"t": None}


def threads_arm(nthr, fn):
    torch.set_num_threads(nthr)
    actual = torch.get_num_threads()
    assert actual == nthr, f"threads: set {nthr}, фактически {actual} (M5)"
    t = time.time()
    out = fn()
    return out, time.time() - t, actual


def add(channel, name, thr, fn, note='', order=None):
    """order — порядок позиций arm'а (для equal-doc: документ слота j = DOC_OF_SCOPE[order[j]] —
    значение в слоте j приходит с позиции order[j], а не с позиции j)."""
    (kl_l, kl_r), dt, actual = threads_arm(thr, fn)
    assert not np.isnan(pos_mean(kl_l)), f"NaN в канале {channel} arm {name}"
    doc_of = DOC_OF_SCOPE[(order if order is not None else order_fwd).numpy()]
    mn_l_ed = equal_doc_mean(kl_l, doc_of)
    mn_r_ed = equal_doc_mean(kl_r, doc_of)
    rec = {"channel": channel, "arm": name, "threads": thr, "threads_actual": actual,
           "t_s": round(dt, 2), "n_pos": int(len(kl_l)), "note": note,
           "line_equal_doc": mn_l_ed, "line_pos": pos_mean(kl_l),
           "rev_equal_doc": mn_r_ed, "rev_pos": pos_mean(kl_r),
           # r2.1 (краш r2, AGENTS п.4): измерение причины заявленного inf —
           # число позиций, где rev-KL = +inf (float64-андерфлоу p_Q = 0.0 в точках, где p_F > 0)
           "n_pos_rev_inf": int((kl_r == float('inf')).sum())}
    arms.append(rec)
    logline(f"  [{channel}] {name:<26} thr={thr:<3} line_eq_doc={mn_l_ed:.8f} line_pos={pos_mean(kl_l):.8f} "
            f"rev_eq_doc={mn_r_ed:.8f} ({dt:.1f} с)")
    stage(f"arm_{channel}_{name}", line_equal_doc=round(mn_l_ed, 8), line_pos=round(pos_mean(kl_l), 8),
          rev_equal_doc=round(mn_r_ed, 8), rev_pos=round(pos_mean(kl_r), 8), t_s=round(dt, 2))
    if _first_t["t"] is None:
        _first_t["t"] = dt
    return rec


# M7: STOP-чек после ПЕРВОГО arm'а — ДО того, как 30 мин превратятся в 60
logline("канал measure (обе ориентации; primary = line equal-doc):")
base_m = add('measure', 'baseline', 12, lambda: measure_kl(HQ, HF, E32, order_fwd), 'базовая машина', order_fwd)
if _first_t["t"] > STOP_PER_ARM_S:
    res = {"meta": {"script": os.path.relpath(SELF, PRIS), "script_sha": SELF_SHA,
                    "git_commit": GIT_COMMIT, "git_dirty_at_launch": GIT_DIRTY,
                    "machine": MACHINE, "machine_subrevision": MACHINE_SUBREVISION,
                    "revision": REVISION},
           "stop_recount": {"rule": "TZ §3 rev 07.12 + M7: t_first > 2×120 с = STOP и пересчёт, а не дотягиваем",
                            "t_first_s": round(_first_t["t"], 1), "threshold_s": STOP_PER_ARM_S,
                            "partial_arms": [a["arm"] for a in arms]},
           "status": "STOP_RECOUNT"}
    dump_json_atomic(res, OUT)
    logline(f"STOP: t_first = {_first_t['t']:.1f} с > {STOP_PER_ARM_S:.0f} с — пересчёт (M7)")
    _tk_finish('interrupted')
    print("E2_BMACH_STOP")
    sys.exit(1)

base_m_rerun = add('measure', 'baseline_rerun', 12, lambda: measure_kl(HQ, HF, E32, order_fwd), 'повтор baseline (детерминизм)', order_fwd)
seed2 = SEED + 1
perm = torch.randperm(len(ROWS), generator=torch.Generator().manual_seed(seed2))
base_m_rev = add('measure', 'doc_order_rev', 12, lambda: measure_kl(HQ, HF, E32, order_rev), 'обратный порядок (порядок суммирования)', order_rev)
base_m_seed = add('measure', 'seed_perm_rows', 12, lambda: measure_kl(HQ, HF, E32, perm),
                  'перестановка строк: порядок суммирования; пары согласованы (слот j = (perm[j], perm[j]))', perm)
t1_rec = add('measure', 'threads_1', 1, lambda: measure_kl(HQ, HF, E32, order_fwd), order=order_fwd)
# M5: живость ветки потоков — порог ДО данных (r1: 3.34)
ratio_1v12 = t1_rec['t_s'] / max(1e-9, base_m['t_s'])
g['threads_branch_time_ratio_1v12'] = round(ratio_1v12, 3)
logline(f"гейт threads: t(1)/t(12) = {ratio_1v12:.3f} (порог {THREADS_RATIO_THR}, до данных)")
assert ratio_1v12 > THREADS_RATIO_THR, f"threads-arm мёртв: ratio {ratio_1v12:.3f} ≤ {THREADS_RATIO_THR}"
base_m_4 = add('measure', 'threads_4', 4, lambda: measure_kl(HQ, HF, E32, order_fwd), order=order_fwd)
base_m_fp16 = add('measure', 'store_fp16_read', 12,
                  lambda: measure_kl(h_fp16(HQ), h_fp16(HF), emb_fp16(E32), order_fwd),
                  'fp16 round-trip: обе стороны + E', order_fwd)
torch.set_num_threads(12)

logline("канал fit (ridge Θ: h_Q→h_F; обе ориентации):")
lam0 = LAMBDA_REL
base_f = add('fit', 'solve_lam0', 12,
             lambda: apply_fit(HQ, HF, fit_ridge(HQ, HF, lam0, 'solve')[0], E32, order_fwd), order=order_fwd)
f_inv = add('fit', 'inv_lam0', 12, lambda: apply_fit(HQ, HF, fit_ridge(HQ, HF, lam0, 'inv')[0], E32, order_fwd), order=order_fwd)
f_pinv = add('fit', 'pinv_lam0', 12, lambda: apply_fit(HQ, HF, fit_ridge(HQ, HF, lam0, 'pinv')[0], E32, order_fwd), order=order_fwd)
f_lam3 = add('fit', 'solve_lam_x3', 12, lambda: apply_fit(HQ, HF, fit_ridge(HQ, HF, lam0 * 3, 'solve')[0], E32, order_fwd), order=order_fwd)
f_lamdiv = add('fit', 'solve_lam_div3', 12, lambda: apply_fit(HQ, HF, fit_ridge(HQ, HF, lam0 / 3, 'solve')[0], E32, order_fwd), order=order_fwd)
f_rev = add('fit', 'doc_order_rev', 12, lambda: apply_fit(HQ, HF, fit_ridge(HQ, HF, lam0, 'solve')[0], E32, order_rev), order=order_rev)
f_seed = add('fit', 'seed_perm_rows', 12,
             lambda: apply_fit(HQ, HF, fit_ridge(HQ[perm], HF[perm], lam0, 'solve')[0], E32, perm),
             're-фит ridge на переставленных строках (Θ инвариантен к перестановке до float-порядка) + оценка в переставленном порядке: '
             'float-noise/порядок-проба (note r1 был неверен — внешнее ревью F2)', perm)
f_fp16 = add('fit', 'store_fp16_read', 12,
             lambda: apply_fit(h_fp16(HQ), HF, fit_ridge(h_fp16(HQ), h_fp16(HF), lam0, 'solve')[0], emb_fp16(E32), order_fwd),
             'fp16 round-trip: Q-сторона и E (референс hf=HF — полный fp32; семантика задекларирована)', order_fwd)
f_t1 = add('fit', 'threads_1', 1, lambda: apply_fit(HQ, HF, fit_ridge(HQ, HF, lam0, 'solve')[0], E32, order_fwd), order=order_fwd)
torch.set_num_threads(12)

# M3: ПОЛОЖИТЕЛЬНЫЙ КОНТРОЛЬ (ось E, TZ §0 п.2): намеренно неверный оператор обязан сдвинуть
# metric НА МНОГО больше полосы. Θ = I + N(0,1) d×d, seed SEED+7. Порог ДО данных: ≥ 1e-3 nat.
gen_w = torch.Generator().manual_seed(SEED + 7)
Th_wrong = (torch.eye(d) + torch.randn(d, d, generator=gen_w)).float()
pos_ctrl = add('fit', 'deliberate_wrong_op', 12,
               lambda: apply_fit(HQ, HF, Th_wrong, E32, order_fwd),
               'positive control: Θ = I + N(0,1), seed 20261214 — обязан быть БОЛЬШИМ (не входит в полосу, '
               'CONTROL_ARMS). Ожидание (объявлено до r2-данных): rev-ориентация для неверного оператора '
               'даёт +inf (float64-андерфлоу p_Q = 0.0 в точках, где p_F > 0) — заявленный результат, '
               'публикуется строкой (meta.nonfinite_published_as_strings); гейт использует line-метрику '
               '(конечна: 19.22 nat); измерение причины: n_pos_rev_inf (r2.1)', order=order_fwd)
pos_delta = abs(pos_ctrl['line_equal_doc'] - base_f['line_equal_doc'])
g['positive_control_delta'] = pos_delta
logline(f"гейт положительный контроль: Δ = {pos_delta:.6f} nat (порог ≥ {POS_CONTROL_THR} — до данных)")
assert pos_delta >= POS_CONTROL_THR, \
    f"положительный контроль НЕ сработал: Δ = {pos_delta:.3e} < {POS_CONTROL_THR} — полоса нечувствительна"

# повтор baseline (m1/M7): детерминизм — |Δ| ≤ 1e-9
rerun_dev = abs(base_m_rerun['line_equal_doc'] - base_m['line_equal_doc'])
g['baseline_rerun_dev'] = rerun_dev
logline(f"гейт повтор baseline: |Δ| = {rerun_dev:.3e} (порог ≤ {RERUN_THR:.0e}, до данных)")
assert rerun_dev <= RERUN_THR, f"повтор baseline не детерминирован: {rerun_dev:.3e}"

# ── B_mach: max|arm − baseline| по каналам на ОБЪЕКТЕ ЛИНИИ (line equal-doc) ────
# M6: λ-arm'ы — чувствительность МЕТОДА (гиперпараметр), не шум машины: публикуются отдельно
# (ревизия K13.1, 07.12, machine_subrevision r2).
MACHINE_ARMS = {'doc_order_rev', 'seed_perm_rows', 'threads_1', 'threads_4', 'store_fp16_read',
                'inv_lam0', 'pinv_lam0', 'baseline_rerun'}
LAMBDA_ARMS = {'solve_lam_x3', 'solve_lam_div3'}
CONTROL_ARMS = {'deliberate_wrong_op'}
bm = {}
for ch, base_rec in (('measure', base_m), ('fit', base_f)):
    devs = [(a['arm'], abs(a['line_equal_doc'] - base_rec['line_equal_doc'])) for a in arms
            if a['channel'] == ch and a['arm'] in MACHINE_ARMS]
    assert devs, f"нет вооружённых возмущений в канале {ch}"
    bm[ch] = {"B_mach_nat": max(v for _, v in devs),
              "worst_arm": max(devs, key=lambda x: x[1])[0],
              "all_devs_nat": {k: v for k, v in devs},
              "baseline_line_equal_doc": base_rec['line_equal_doc'],
              "baseline_line_pos": base_rec['line_pos'],
              "baseline_rev_equal_doc": base_rec['rev_equal_doc'],
              "baseline_rev_pos": base_rec['rev_pos']}
bm['max'] = max(bm['measure']['B_mach_nat'], bm['fit']['B_mach_nat'])
assert bm['max'] > 0, "B_mach == 0 ровно ⇒ возмущения не дошли до вычисления (arm мёртв)"
lam_devs = {a['arm']: abs(a['line_equal_doc'] - base_f['line_equal_doc']) for a in arms if a['arm'] in LAMBDA_ARMS}
solver_devs = {'inv_vs_solve': abs(f_inv['line_equal_doc'] - base_f['line_equal_doc']),
               'pinv_vs_solve': abs(f_pinv['line_equal_doc'] - base_f['line_equal_doc'])}

# ── проверяемые претензии: ЧИСЛА ИЗ АРТЕФАКТОВ, порог 2·B_mach(линия) ──────────
r123 = res123['result']
a118 = json.load(open(ART_EXP118))['result']
claims = []


def claim(name, value, artifact, thr_channel, ci=None, covered=True, reason=''):
    B = bm[thr_channel]['B_mach_nat']
    claims.append({"claim": name, "value_nat": value, "artifact": os.path.basename(artifact),
                   "ci95": ci, "channel": thr_channel, "two_B_mach": 2 * B,
                   "passes_gt_2Bmach": bool(abs(value) > 2 * B),
                   # m1: «OK» читалось как вердикт значимости; это machine floor:
                   "status": "ABOVE_BAND" if abs(value) > 2 * B else "MDE_BOUND",
                   # m2/m3: объект полосы должен совпадать с объектом эффекта:
                   "covered_by_this_band": covered,
                   "coverage_reason": reason})


claim("exp123 cells[hidden]", r123['cells_nat_per_pos']['hidden']['mean_nat_per_pos'], ART_EXP123, 'measure',
      r123['cells_nat_per_pos']['hidden']['ci'], covered=True,
      reason="тот же объект: KL(Q‖F) линии, full-E readout, equal-doc, store-only CPU")
claim("exp123 cells[head]", r123['cells_nat_per_pos']['head']['mean_nat_per_pos'], ART_EXP123, 'measure',
      r123['cells_nat_per_pos']['head']['ci'], covered=False,
      reason="readout через E_Q=fake_quant(E); baseline и arm'ы — полный E (m3)")
claim("exp123 cells[total]", r123['cells_nat_per_pos']['total']['mean_nat_per_pos'], ART_EXP123, 'measure',
      r123['cells_nat_per_pos']['total']['ci'], covered=False,
      reason="total = hidden + head (E_Q); E_Q-readout не покрыт (m3)")
claim("exp123 interaction (дивиденд 2-го порядка)", r123['ceilings']['interaction']['mean'], ART_EXP123, 'measure',
      r123['ceilings']['interaction']['ci'], covered=False,
      reason="разность двух величин: полоса разности ≠ полоса одной величины (m2)")
claim("exp123 ceiling_hidden", r123['ceilings']['ceiling_hidden']['mean'], ART_EXP123, 'measure',
      r123['ceilings']['ceiling_hidden']['ci'], covered=True,
      reason="одна величина на том же объекте, что hidden")
for L in ('3', '11', '23'):
    assert L in a118['layers'], f"в exp118 нет слоя {L}"
    claim(f"exp118 D_chord ℓ={L}", a118['layers'][L]['D_chord'], ART_EXP118, 'measure',
          a118['layers'][L]['ci'], covered=False,
          reason="in-network машина exp118 (r6-чекпойнт, 35 доков, 2000 поз) + разность двух величин (m2)")

# ── цена прогона против бюджета TZ (rev 07.12: N_ARMS × ≤120 с; STOP 2×) ────────
dur = time.time() - T0
tz_band = {"tz_arm_budget_s": T_ARM_BUDGET_S, "n_arms": N_ARMS,
           "tz_total_budget_s": N_ARMS * T_ARM_BUDGET_S,
           "measured_total_s": round(dur, 1),
           "t_first_arm_s": round(_first_t["t"], 1),
           "stop_rule": "t_first > 2×arm-бюджет ⇒ STOP после первого arm'а (M7)",
           "verdict": ("IN_BAND" if dur <= N_ARMS * T_ARM_BUDGET_S else
                       ("ABOVE_2x = STOP-пересчёт" if dur > 2 * N_ARMS * T_ARM_BUDGET_S else
                        "ABOVE_BAND (> бюджета, но в пределах 2×: пересчёт, не STOP)"))}

# ── K13.3: CPU↔GPU квант на этой машине неисполним (Q-CLOSURE; как в r1) ───────
k133 = {"question": "цена расхождения квантизатора CPU↔GPU в nat",
        "status": "UNANSWERABLE",
        "tried": ["эта машина: CPU, torch 2.x, CUDA недоступна в прогоне (device='cpu')",
                  "скоуп 16 доков × arm'ы K13.1/K13.2 исполнимы — исполнены"],
        "missing_observation": "тот же скоуп на T4 (fp16/fp32) — две ревизии машины, K14.1",
        "next_step": "смена аппарата: Kaggle T4 kernel с тем же фиксированным 16-доковым скоупом",
        "budget": "1 kernel ≤ 30 мин + выгрузка JSON-артефакта"}

res = {"meta": {"script": os.path.relpath(SELF, PRIS), "script_sha": SELF_SHA,
                "git_commit": GIT_COMMIT, "git_dirty_at_launch": GIT_DIRTY,
                "script_sha_r1": GIT_SHA_R1, "git_commit_r1": GIT_COMMIT_R1 or None,
                "machine": MACHINE, "machine_subrevision": MACHINE_SUBREVISION,
                "revision": REVISION, "seed": SEED, "torch": torch.__version__,
                "omp_num_threads_env": OMP_ENV, "torch_threads_at_end": torch.get_num_threads(),
                "launched_at": time.strftime('%Y-%m-%dT%H:%M:%S'),
                "store": STORE, "V": int(V), "d": int(d), "n_pos_scope": int(len(ROWS)),
                "n_docs_scope": N_DOCS_SCOPE, "lambda_rel": LAMBDA_REL,
                "numeric_model": "logits float32 (матмодель), softmax/редукции float64",
                "fp16_arm_semantics": "measure: round-trip обеих сторон + E; fit: round-trip Q-стороны и E, референс hf=HF полный fp32",
                "metric_object": "line = KL(p_Q‖p_F) ≡ field_metrics (e16s_sb1), equal-doc (primary); rev = KL(p_F‖p_Q) — вторично",
                "duration_s": round(dur, 1)},
       "gates": g, "arms": arms,
       "B_mach": bm, "solver_devs_nat": solver_devs, "lambda_sensitivity_nat": lam_devs,
       "claims_vs_2Bmach": claims, "tz_cost_check": tz_band, "K13.3_cpu_gpu": k133,
       "rule": "эффект публикуется только при |эффект| > 2·B_mach(линия) (TZ Q13/K13 + §3 rev 07.12); "
               "иначе MDE_BOUND. 2× — конвенция TZ (machine floor), НЕ доказательство статистической "
               "значимости и НЕ включает статистический шум (CI). Полоса — lower bound по вооружённым "
               "классам возмущений, не CI.",
       "rule_deviations": [
           "K13.1 (M6, ревизия 07.12, до r2-данных): λ×3/λ÷3 = чувствительность метода (гиперпараметр), "
           "не шум машины — публикуются отдельно (lambda_sensitivity_nat), в полосу не входят",
           "M7: STOP-чек после первого arm'а (t_first > 2×120 с) — дополнение к проверке в конце",
           "M5: threads-гейт с порогом ratio > 1.2 и assert get_num_threads (до данных)",
           "M3: положительный контроль deliberate_wrong_op, порог Δ ≥ 1e-3 nat (до данных)"]}
# ── AGENTS п.4: JSON не имеет inf/nan (dump_json_atomic, allow_nan=False). Нефинитные
# значения публикуются СТРОКОЙ (явно, не молча): inf → "inf", nan → явный краш (nan — баг,
# не заявленное значение: 0/0 и т.п.).
_NONFINITE = []


def _sanitize(obj, path='res'):
    if isinstance(obj, dict):
        return {k: _sanitize(v, f"{path}.{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if math.isnan(v):
            raise AssertionError(f"nan в поле {path} — баг, не заявленное значение")
        if math.isinf(v):
            _NONFINITE.append(f"{path}=inf" if v > 0 else f"{path}=-inf")
            return "inf" if v > 0 else "-inf"
        return v
    return obj


res = _sanitize(res)
if _NONFINITE:
    logline("нефинитные значения в артефакте (заявлены строкой): " + ", ".join(_NONFINITE))
    res['meta']['nonfinite_published_as_strings'] = _NONFINITE
dump_json_atomic(res, OUT)
_tk_finish('ok')
logline(f"B_mach(линия) measure {bm['measure']['B_mach_nat']:.3e} ({bm['measure']['worst_arm']}) | "
        f"fit {bm['fit']['B_mach_nat']:.3e} ({bm['fit']['worst_arm']}) | max {bm['max']:.3e} | "
        f"2·B_mach = {2*bm['max']:.3e}")
logline(f"baseline(линия): measure eq_doc={bm['measure']['baseline_line_equal_doc']:.8f} "
        f"pos={bm['measure']['baseline_line_pos']:.8f} | fit eq_doc={bm['fit']['baseline_line_equal_doc']:.8f}")
logline(f"baseline(rev r1-метрика): measure eq_doc={bm['measure']['baseline_rev_equal_doc']:.8f} "
        f"pos={bm['measure']['baseline_rev_pos']:.8f} | fit eq_doc={bm['fit']['baseline_rev_equal_doc']:.8f}")
npass = sum(1 for c in claims if c['passes_gt_2Bmach'])
logline(f"претензий {len(claims)}, ABOVE_BAND: {npass} (covered_by_this_band: "
        f"{sum(1 for c in claims if c['covered_by_this_band'])}) | cost {dur:.0f} с ({tz_band['verdict']})")
logline(f"артефакт {OUT}")
print("E2_BMACH_DONE")
