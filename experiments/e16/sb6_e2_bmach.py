#!/usr/bin/env python3
"""E2 / Q13 — полоса машинной систематической ошибки оценщика В ЕДИНИЦАХ ОТВЕКА (nat).

Спека: docs/TZ_E16S_SB6.md, Q13 + §3 «Гейт публикации эффектов (M1)».
Выход: B_mach в nat. Правило вывода (TZ §3, K13): любой эффект обязан иметь
|эффект| > 2·B_mach, иначе статус MDE_BOUND.

Скоуп (фиксирован ДО данных): первые 16 документов стора `sb2_store_b4.pt`, все позиции.
Каналы (оба — то, что реально публикуется линией):
  measure — KL(p_F‖p_Q) по сохранённым скрытым состояниям, без каких-либо фитов;
  fit     — ridge-оператор Θ: h_Q → h_F (λ0) и KL после применения Θ.
Возмущения (K13.1): потоки 12/4/1, порядок доков (обратный), seed+перестановка строк,
  чтение стора как fp16 (round-trip округление входных тензоров), λ×3, λ÷3.
Решатели (K13.2): torch.linalg.solve | явная (G+λI)⁻¹ | SVD-pinv.
Нулевой контроль (K13.4): identity-map (Θ=I на opорном h_F) обязан дать 0 внутри полосы.
K13.3 (CPU↔GPU квант) на этой машине неисполним → публикуется UNANSWERABLE с next_step+budget
  (Q-CLOSURE: docs/METHODOLOGY_QUESTION_CLOSURE.md).

Числа проверяемых претензий читаются из артефактов линии (assert по ключам), не из прозы.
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
from artifact_io import dump_json_atomic  # noqa: E402  (self_sha в artifact_io НЕТ — проверено само-аудитом)

STORE = '/data/e16s_sb2/sb2_store_b4.pt'
NPOS_JSON = PRIS + '/results/E16s/exp123_sb6_damage_split_r2.json'
ART_EXP123 = PRIS + '/results/E16s/exp123_sb6_damage_split_r2.json'
ART_EXP118 = PRIS + '/results/E16s/exp118_sb6_tb5_layer_attribution_r1.json'

REVISION = 'r1'
RUN_NAME = f'sb6_e2_bmach_{REVISION}'        # имя с ревизией: trackio 0.45.1 делает дубль при повторе имени
OUT = PRIS + f'/results/E16s/sb6_e2_bmach_{REVISION}.json'
LOG = f'/tmp/sb6_e2_bmach_{REVISION}.log'
N_DOCS_SCOPE = 16
SEED = 20261207
LAMBDA_REL = 1e-2                            # λ0 = LAMBDA_REL · trace(G)/d; объявлено ДО данных
CHUNK = 64
MACHINE = 'sb6_e2_bmach'
MACHINE_SUBREVISION = REVISION

SELF = os.path.abspath(__file__)
# G7/P1: script_sha обязан быть ПОЛНЫМ sha256 (64 hex) + git_commit; 16-символьный невосстановим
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
T0 = time.time()


def logline(msg):
    # только stdout: run_one.sh пишет /tmp/<run_name>.log; свой файл дал бы двойную запись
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
                               "omp_num_threads_env": os.environ.get('OMP_NUM_THREADS', 'unset')})
except Exception as e:  # noqa: BLE001
    logline(f"trackio init FAILED: {type(e).__name__}: {e} — продолжим без trackio")

_TK = {"v": "running"}


def _tk_finish(status):
    if RUN is None or _TK["v"] != "running":
        return
    _TK["v"] = status
    try:
        RUN.log({"status": status, "duration": time.time() - T0,
                 "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, step=time.time() - T0)
        RUN.finish()
    except Exception as e:  # noqa: BLE001
        print(f"trackio finish failed: {type(e).__name__}: {e}", file=sys.stderr)


atexit.register(lambda: _tk_finish("interrupted"))


def stage(name, **kw):
    if RUN is not None:
        RUN.log({"stage": name, "stage_s": round(time.time() - T0, 2), **kw}, step=time.time() - T0)


# ── гейт памяти (AGENTS: одна CPU-задача, avail до лонча) ───────────────────────
avail = int(open('/proc/meminfo').readline().split()[1]) / 1048576
assert avail >= 12, f"MemAvailable {avail:.1f} GB < 12 GB — лонч запрещён"
OMP_ENV = int(os.environ.get('OMP_NUM_THREADS', '0') or 0)

st = torch.load(STORE, map_location='cpu', weights_only=False)
E32, HF32, HQ32 = st['E_F'].float(), st['h_F'].float(), st['h_Q'].float()
V, d = E32.shape
n_all = HF32.shape[0]
np.random.seed(SEED)
torch.manual_seed(SEED)

# ── скоуп: первые 16 документов, все их позиции ─────────────────────────────────
res123 = json.load(open(ART_EXP123))
npos = res123['result']['per_doc_n_pos']
assert len(npos) == 512 and sum(npos) == n_all, f"стор {n_all} != Σper_doc {sum(npos)} (docs={len(npos)})"
b0 = int(sum(npos[:0]))
b1 = int(sum(npos[:N_DOCS_SCOPE]))
ROWS = torch.arange(b0, b1)
HF, HQ = HF32[ROWS], HQ32[ROWS]
DOC_OF_SCOPE = np.repeat(np.arange(N_DOCS_SCOPE), npos[:N_DOCS_SCOPE])
assert len(DOC_OF_SCOPE) == len(ROWS) and DOC_OF_SCOPE[-1] == N_DOCS_SCOPE - 1
logV = math.log(V)
logline(f"store: n_all={n_all} d={d} V={V} | скоуп {N_DOCS_SCOPE} доков ⇒ {len(ROWS)} позиций "
        f"[{b0},{b1}) | sha={SELF_SHA[:16]} commit={GIT_COMMIT[:9]} dirty={GIT_DIRTY}")
stage('scope_ready', n_pos=int(len(ROWS)))

# ── числовая модель (замер, а не вера): тождество KL(p_F‖uniform) = log V − H ───
def log_softmax64(z):
    """log_softmax в float64 ОТ float32-логитов. float32-версия даёт |тождество| ~1.6e-03
    (сумма exp по V=248320 в float32) — поймано гейтом карты урона, см. log sb6_damagemap_r*."""
    return torch.log_softmax(z.double(), -1)


def kl_fq(hq, hf, emb, order):
    """Средний KL(p_F‖p_Q) по позициям; order — порядок индексов (порядок суммирования)."""
    kls = []
    for lo in range(0, len(order), CHUNK):
        idx = order[lo:lo + CHUNK]
        zq = (hq[idx].float() @ emb.T).double()
        zf = (hf[idx].float() @ emb.T).double()
        lq, lf = log_softmax64(zq), log_softmax64(zf)
        pf = lf.exp()
        kls.append((pf * (lf - lq)).sum(1))
    k = torch.cat(kls)
    return k


def mean_nat(k):
    """Среднее = Σ/(N) в float64; тот же оценщик, что в exp123 (ratio-of-totals по позициям)."""
    return float(k.sum()) / float(len(k))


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


def apply_fit(hq, Th, emb, order):
    """KL после применения оператора восстановления (тот же оценщик, что и для measure)."""
    hh = (hq @ Th)
    kls = []
    for lo in range(0, len(order), CHUNK):
        idx = order[lo:lo + CHUNK]
        zq = (hh[idx].float() @ emb.T).double()
        zf = (HF[idx].float() @ emb.T).double()
        lq, lf = log_softmax64(zq), log_softmax64(zf)
        kls.append((lf.exp() * (lf - lq)).sum(1))
    return torch.cat(kls)


def emb_fp16(emb):
    """Чтение весов как fp16: round-trip округление, арифметика остаётся fp32 (объявлено)."""
    return emb.half().float()


def h_fp16(h):
    return h.half().float()


# ── ГЕЙТЫ до интерпретации ──────────────────────────────────────────────────────
g = {}
order_fwd = torch.arange(len(ROWS))
order_rev = torch.flip(order_fwd, dims=[0])

# K13.4 identity-map: Θ=I на opорном h_F ⇒ KL обязан быть 0
k_id = apply_fit(HF, torch.eye(d), E32, order_fwd)
g['K13.4_identity_max_abs'] = float(k_id.abs().max())
g['K13.4_identity_mean'] = mean_nat(k_id)
# 1e-6, не 1e-8: K13.4 калибрует нуль полосы, а не проверяет бит-в-бит; фактическое значение пишется
assert g['K13.4_identity_max_abs'] < 1e-6, f"identity-map не нуль: {g['K13.4_identity_max_abs']:.2e}"
# тождество uniform — независимая перепроверка числовой модели на 3 позициях
dev_u = []
for i in (0, len(ROWS) // 2, len(ROWS) - 1):
    lf = log_softmax64((HF[i].float() @ E32.T).unsqueeze(0))
    pf = lf.exp()
    dev_u.append(abs(float((pf * (lf + logV)).sum()) - (logV + float((pf * lf).sum()))))
g['numeric_uniform_identity_max_abs'] = float(max(dev_u))
assert g['numeric_uniform_identity_max_abs'] < 1e-8, f"тождество uniform: {g['numeric_uniform_identity_max_abs']:.2e}"
logline(f"гейты: identity {g['K13.4_identity_max_abs']:.2e}  uniform {g['numeric_uniform_identity_max_abs']:.2e}")
stage('gates_ok')

# ── K13.1 + канал measure: baseline и возмущения ────────────────────────────────
def threads_arm(nthr, fn):
    torch.set_num_threads(nthr)
    t = time.time()
    out = fn()
    return out, time.time() - t


arms = []


def add(channel, name, thr, fn, note=''):
    k, dt = threads_arm(thr, fn)
    mn = mean_nat(k)
    assert not np.isnan(mn), f"NaN в канале {channel} arm {name}"
    arms.append({"channel": channel, "arm": name, "threads": thr, "mean_nat_per_pos": mn,
                 "t_s": round(dt, 2), "n_pos": int(len(k)), "note": note})
    logline(f"  [{channel}] {name:<26} thr={thr:<3} mean={mn:.8f}  ({dt:.1f} с)")
    stage(f"arm_{channel}_{name}", mean_nat=round(mn, 8), t_s=round(dt, 2))
    return mn


logline("канал measure (KL без фитов):")
base_m = add('measure', 'baseline', 12, lambda: kl_fq(HQ, HF, E32, order_fwd), 'базовая машина')
base_m_rev = add('measure', 'doc_order_rev', 12, lambda: kl_fq(HQ, HF, E32, order_rev), 'обратный порядок доков')  # noqa: F841
seed2 = SEED + 1
perm = torch.randperm(len(ROWS), generator=torch.Generator().manual_seed(seed2))
base_m_seed = add('measure', 'seed_perm_rows', 12, lambda: kl_fq(HQ, HF, E32, perm), 'seed → перестановка строк')  # noqa: F841
base_m_1 = add('measure', 'threads_1', 1, lambda: kl_fq(HQ, HF, E32, order_fwd))  # noqa: F841
base_m_4 = add('measure', 'threads_4', 4, lambda: kl_fq(HQ, HF, E32, order_fwd))  # noqa: F841
base_m_fp16 = add('measure', 'store_fp16_read', 12,
                  lambda: kl_fq(h_fp16(HQ), h_fp16(HF), emb_fp16(E32), order_fwd))  # noqa: F841
torch.set_num_threads(12)
# доказательство, что ветка потоков реально ветвится (иначе arm бесполезен)
t_heavy_ratio = (next(a['t_s'] for a in arms if a['arm'] == 'threads_1') /
                 max(1e-9, next(a['t_s'] for a in arms if a['arm'] == 'baseline')))
g['threads_branch_time_ratio_1v12'] = round(t_heavy_ratio, 3)

logline("канал fit (ridge Θ: h_Q→h_F):")
lam0 = LAMBDA_REL
base_f = add('fit', 'solve_lam0', 12, lambda: apply_fit(HQ, fit_ridge(HQ, HF, lam0, 'solve')[0], E32, order_fwd))
f_inv = add('fit', 'inv_lam0', 12, lambda: apply_fit(HQ, fit_ridge(HQ, HF, lam0, 'inv')[0], E32, order_fwd))
f_pinv = add('fit', 'pinv_lam0', 12, lambda: apply_fit(HQ, fit_ridge(HQ, HF, lam0, 'pinv')[0], E32, order_fwd))
f_lam3 = add('fit', 'solve_lam_x3', 12, lambda: apply_fit(HQ, fit_ridge(HQ, HF, lam0 * 3, 'solve')[0], E32, order_fwd))  # noqa: F841
f_lamdiv = add('fit', 'solve_lam_div3', 12, lambda: apply_fit(HQ, fit_ridge(HQ, HF, lam0 / 3, 'solve')[0], E32, order_fwd))  # noqa: F841
f_rev = add('fit', 'doc_order_rev', 12, lambda: apply_fit(HQ, fit_ridge(HQ, HF, lam0, 'solve')[0], E32, order_rev))  # noqa: F841
f_seed = add('fit', 'seed_perm_rows', 12, lambda: apply_fit(HQ, fit_ridge(HQ[perm], HF[perm], lam0, 'solve')[0], E32, perm),
             'fit и оценка на переставленных строках')  # noqa: F841
f_fp16 = add('fit', 'store_fp16_read', 12, lambda: apply_fit(h_fp16(HQ), fit_ridge(h_fp16(HQ), h_fp16(HF), lam0, 'solve')[0], emb_fp16(E32), order_fwd))  # noqa: F841
f_t1 = add('fit', 'threads_1', 1, lambda: apply_fit(HQ, fit_ridge(HQ, HF, lam0, 'solve')[0], E32, order_fwd))  # noqa: F841
torch.set_num_threads(12)

# ── B_mach: max|arm − baseline| по каналам (только возмущения машины, не λ!) ─────
# λ — это ГИПЕРПАРАМЕТР метода, а не шум машины: он входит в «правило», а не в полосу.
MACHINE_ARMS = {'doc_order_rev', 'seed_perm_rows', 'threads_1', 'threads_4', 'store_fp16_read',
                'inv_lam0', 'pinv_lam0'}
LAMBDA_ARMS = {'solve_lam_x3', 'solve_lam_div3'}
bm = {}
for ch, base in (('measure', base_m), ('fit', base_f)):
    devs = [(a['arm'], abs(a['mean_nat_per_pos'] - base)) for a in arms
            if a['channel'] == ch and a['arm'] in MACHINE_ARMS]
    assert devs, f"нет вооружённых возмущений в канале {ch}"
    bm[ch] = {"B_mach_nat": max(v for _, v in devs),
              "worst_arm": max(devs, key=lambda x: x[1])[0],
              "all_devs_nat": {k: v for k, v in devs},
              "baseline_nat": base}
bm['max'] = max(bm['measure']['B_mach_nat'], bm['fit']['B_mach_nat'])
assert bm['max'] > 0, "B_mach == 0 ровно ⇒ возмущения не дошли до вычисления (arm мёртв)"
lam_devs = {a['arm']: abs(a['mean_nat_per_pos'] - base_f) for a in arms if a['arm'] in LAMBDA_ARMS}
solver_devs = {'inv_vs_solve': abs(f_inv - base_f), 'pinv_vs_solve': abs(f_pinv - base_f)}

# ── проверяемые претензии: ЧИСЛА ИЗ АРТЕФАКТОВ (assert по ключам), порог 2·B_mach ─
r123 = res123['result']
a118 = json.load(open(ART_EXP118))['result']
claims = []


def claim(name, value, artifact, thr_channel, ci=None):
    B = bm[thr_channel]['B_mach_nat']
    claims.append({"claim": name, "value_nat": value, "artifact": os.path.basename(artifact),
                   "ci95": ci, "channel": thr_channel, "two_B_mach": 2 * B,
                   "passes_gt_2Bmach": bool(abs(value) > 2 * B),
                   "status": "OK" if abs(value) > 2 * B else "MDE_BOUND"})


for k in ('hidden', 'head', 'total'):
    claim(f"exp123 cells[{k}]", r123['cells_nat_per_pos'][k]['mean_nat_per_pos'], ART_EXP123, 'measure',
          r123['cells_nat_per_pos'][k]['ci'])
claim("exp123 interaction (дивиденд 2-го порядка)", r123['ceilings']['interaction']['mean'],
      ART_EXP123, 'measure', r123['ceilings']['interaction']['ci'])
claim("exp123 ceiling_hidden", r123['ceilings']['ceiling_hidden']['mean'], ART_EXP123, 'measure',
      r123['ceilings']['ceiling_hidden']['ci'])
for L in ('3', '11', '23'):
    assert L in a118['layers'], f"в exp118 нет слоя {L}"
    claim(f"exp118 D_chord ℓ={L}", a118['layers'][L]['D_chord'], ART_EXP118, 'measure',
          a118['layers'][L]['ci'])

# ── цена прогона против бюджета ТЗ (правило §3: расхождение >2× = STOP) ─────────
dur = time.time() - T0
t_per_doc = dur / N_DOCS_SCOPE
tz_band = {"tz_min_s": 130.0, "tz_max_s": 248.0, "measured_total_s": round(dur, 1),
           "t_per_doc_s": round(t_per_doc, 2),
           "verdict": ("IN_BAND" if 130 <= dur <= 248 else
                       ("ABOVE_2x = STOP-пересчёт" if dur > 2 * 248 else
                        "ABOVE_BAND (>248 с, но в пределах 2×: пересчёт бюджета, не STOP)" if dur > 248 else
                        "BELOW_BAND (дешевле оценки ТЗ)"))}

# ── K13.3: CPU↔GPU квант на этой машине неисполним (Q-CLOSURE) ──────────────────
k133 = {"question": "цена расхождения квантизатора CPU↔GPU в nat",
        "status": "UNANSWERABLE",
        "tried": ["эта машина: CPU, torch 2.x, CUDA недоступна в прогоне (device='cpu')",
                  "скоуп 16 доков × arm'ы K13.1/K13.2 исполнимы — исполнены"],
        "missing_observation": "тот же скоуп на T4 (fp16/fp32) — две ревизии машины, K14.1",
        "next_step": "смена аппарата: Kaggle T4 kernel с тем же фиксированным 16-доковым скоупом",
        "budget": "1 kernel ≤ 30 мин + выгрузка JSON-артефакта"}

res = {"meta": {"script": os.path.relpath(SELF, PRIS), "script_sha": SELF_SHA,
                "git_commit": GIT_COMMIT, "git_dirty_at_launch": GIT_DIRTY,
                "machine": MACHINE, "machine_subrevision": MACHINE_SUBREVISION,
                "revision": REVISION, "seed": SEED, "torch": torch.__version__,
                "omp_num_threads_env": OMP_ENV, "torch_threads_at_end": torch.get_num_threads(),
                "launched_at": time.strftime('%Y-%m-%dT%H:%M:%S'),
                "store": STORE, "V": int(V), "d": int(d), "n_pos_scope": int(len(ROWS)),
                "n_docs_scope": N_DOCS_SCOPE, "lambda_rel": LAMBDA_REL,
                "numeric_model": "logits float32 (матмодль), log_softmax и редукции float64",
                "fp16_arm_semantics": "round-trip округление h и E к fp16, арифметика fp32",
                "duration_s": round(dur, 1)},
       "gates": g, "arms": arms,
       "B_mach": bm, "solver_devs_nat": solver_devs, "lambda_sensitivity_nat": lam_devs,
       "claims_vs_2Bmach": claims, "tz_cost_check": tz_band, "K13.3_cpu_gpu": k133,
       "rule": "эффект публикуется только при |эффект| > 2·B_mach (TZ Q13/K13); иначе MDE_BOUND"}
dump_json_atomic(res, OUT)
_tk_finish('ok')
logline(f"B_mach measure {bm['measure']['B_mach_nat']:.3e} ({bm['measure']['worst_arm']}) | "
        f"fit {bm['fit']['B_mach_nat']:.3e} ({bm['fit']['worst_arm']}) | max {bm['max']:.3e} | "
        f"2·B_mach = {2*bm['max']:.3e}")
npass = sum(1 for c in claims if c['passes_gt_2Bmach'])
logline(f"претензий {len(claims)}, проходят порог 2·B_mach: {npass} | cost {dur:.0f} с ({tz_band['verdict']})")
logline(f"артефакт {OUT}")
print("E2_BMACH_DONE")
