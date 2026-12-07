"""SB6 TB7c-damagemap: КАРТА УРОНА ПО ПОЗИЦИЯМ (нужно для «обратной задачи» направления генерации).

Вопрос, который он закрывает, один: урон от квантизации пути по позициям — равномерен или
сконцентрирован, и ПРЕДСКАЗУЕМ ЛИ ОН ИЗ СОСТОЯНИЯ h, которое есть у декодера в момент выбора
токена. Это necessary condition всей идеи «направить генерацию»:
  * урон непредсказуем из h ⇒ направлять нечем (UNANSWERABLE по данной наблюдаемой);
  * предсказуем ⇒ здесь же считается oracle-верх выигрыша (идеальный селектор плохих позиций).

Метрика урона на позицию — KL(p_F ‖ p_Q) full-vocab (не top-k: показано, что top-4 опора видит
только 60 % урона). Наблюдаемые состояния (ревью MAJOR 5, 07.12): ОСНОВНОЙ канал — Q-side
(H(p_Q), margin(z_Q), p_max(p_Q), h_Q) — декодер на inference = квантованная модель, и по
блокеру §11 прокси обязан считаться БЕЗ эталона F; ВТОРИЧНЫЙ канал — F-side
(H(p_F), margin(z_F), p_max(p_F), h_F) — сценарий FP-parallel/fallback (F-состояние доступно
только при параллельном прогоне FP-модели), публикуется как сравнение, не как основной ответ.
Гейты обязаны пройти до любых чисел в отчёте.

Провенанс: /data/e16s_sb2/sb2_store_b4.pt (h_F, h_Q, E_F), n_pos из
results/E16s/exp123_sb6_damage_split_r2.json.

Ревизии: r5.1 — фикс краша (30748 vs 3075: hQ/hF индексировались POS'ом); r5.2 — правки по
внешнему ревью (SB6_R5_REVIEW.md, VERDICT: REVISE): seed-расписание null по TZ §14.5 буквально
(20261207+k, k=0..49, на оба канала), eps_floor в repro-сверке (116→117 полей), λ-подпись на
скалярных каналах, оговорка CI по Q-side скалярному R², провенанс-блок на r5.1, явный
excluded_sections (meta/gates) в repro. Метрики/KL/стор в обоих ревизиях не менялись.
"""
import subprocess
import sys, os, time, math, json, atexit, hashlib
import numpy as np
import torch

SELF_DIR = os.path.dirname(os.path.abspath(__file__))
PRIS = os.path.dirname(os.path.dirname(SELF_DIR))   # experiments/_audit_checks/x.py → корень репо (гейт G2)
sys.path.insert(0, PRIS)
sys.path.insert(0, PRIS + '/experiments/e16')
from tools.artifact_io import dump_json_atomic  # noqa: E402

try:
    import trackio
except Exception:  # noqa: BLE001
    trackio = None

STORE = '/data/e16s_sb2/sb2_store_b4.pt'
NPOS_JSON = PRIS + '/results/E16s/exp123_sb6_damage_split_r2.json'
SELF = os.path.abspath(__file__)
def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def _git(*args):
    try:
        return subprocess.run(['git', '-C', PRIS] + list(args), capture_output=True,
                              text=True, timeout=20).stdout.strip()
    except Exception:  # noqa: BLE001
        return ''


SELF_SHA = _sha256(SELF)
GIT_COMMIT = _git('rev-parse', 'HEAD')
GIT_DIRTY = bool(_git('status', '--porcelain', os.path.relpath(SELF, PRIS)))
REVISION, STRIDE, DEV = 'r5.2', 10, 'cpu'
OUT = PRIS + f'/results/E16s/sb6_damage_map_{REVISION}.json'
EPS_FLOOR = 1e-8   # пол p_Q для ограниненного KL_ε; объявлен ДО данных
T0 = time.time()
RUN_NAME = f'sb6_damagemap_probe_{REVISION}'   # имя с ревизией: trackio 0.45.1 делает дубль при повторном init тем же именем


def logline(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


RUN = None
try:
    RUN = trackio.init(project="prism", name=RUN_NAME, group="CPU",
                       config={"started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                               "device": DEV, "model": "store:e16s_sb2_b4",
                               "log": f"/tmp/sb6_damagemap_{REVISION}.log", "revision": REVISION,
                               "script_sha": SELF_SHA, "seed": 0, "stride": STRIDE,
                               "note": "карта урона по позициям + предсказуемость урона из h"})
    RUN.log({"started": 1.0}, step=0.0)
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


def stage(name):
    if RUN is not None:
        RUN.log({"stage": name, "stage_s": time.time() - T0}, step=time.time() - T0)


# ── гейт памяти (AGENTS: одна CPU-задача, avail до лонча) ───────────────────────
avail = int(open('/proc/meminfo').readline().split()[1]) / 1048576
assert avail >= 12, f"MemAvailable {avail:.1f} GB < 12 GB"
torch.set_num_threads(6)

st = torch.load(STORE, map_location='cpu', weights_only=False)
E, hF, hQ = st['E_F'], st['h_F'], st['h_Q']
V, d = E.shape
n = hF.shape[0]
npos = json.load(open(NPOS_JSON))['result']['per_doc_n_pos']
assert sum(npos) == n, f"n_pos стора {n} != сумме per_doc {sum(npos)}"
bounds = np.cumsum(npos)
logV = math.log(V)
logline(f"store: n={n} d={d} V={V} docs={len(npos)} sha(script)={SELF_SHA}")
stage('store_loaded')

POS = torch.arange(0, n, STRIDE)
doc_of = np.searchsorted(bounds, POS.numpy().astype(np.int64), side='left')
logline(f"выборка: каждый {STRIDE}-й ⇒ {len(POS)} позиций ({100*len(POS)/n:.1f} % корпуса)")

KL, RKL, ENT, PMAX, MARG, MATCH, TV, HEL, KLE = [], [], [], [], [], [], [], [], []
ENT_Q, PMAX_Q, MARG_Q = [], [], []
for lo in range(0, len(POS), 64):
    idx = POS[lo:lo + 64]
    zf = hF[idx].float() @ E.T
    zq = hQ[idx].float() @ E.T
    # нормировка Σp=1 держится только до округления ЛОГИТОВ: r2 (float64-редукции) дал то же 2.07e-03,
    # значит виноват float32 log_softmax, а не суммирование ⇒ log_softmax считаем в float64 ОТ float32-логитов
    lf = torch.log_softmax(zf.double(), -1)
    lq = torch.log_softmax(zq.double(), -1)
    pf = lf.exp(); pq = lq.exp()
    KL.append((pf * (lf - lq)).sum(1))
    RKL.append((pq * (lq - lf)).sum(1))
    # ограниненные двойники (integrand KL не ограничен: одна позиция с p_Q≈0 тонировала бы среднее)
    TV.append((pf - pq).abs().sum(1) * 0.5)
    HEL.append(1.0 - (pf.sqrt() * pq.sqrt()).sum(1))
    KLE.append((pf * (lf - torch.clamp(pq, min=EPS_FLOOR).log())).sum(1))
    ENT.append(-(pf * lf).sum(1))
    PMAX.append(pf.max(1).values)
    top2 = torch.topk(zf, 2, dim=-1).values
    MARG.append((top2[:, 0] - top2[:, 1]).double())   # маржа в натах (логиты = log-отношение)
    # Q-side (основной канал, MAJOR 5): состояние, которое реально есть у декодера на inference
    ENT_Q.append(-(pq * lq).sum(1))
    PMAX_Q.append(pq.max(1).values)
    top2q = torch.topk(zq, 2, dim=-1).values
    MARG_Q.append((top2q[:, 0] - top2q[:, 1]).double())
    MATCH.append((zf.argmax(-1) == zq.argmax(-1)).double())
    del zf, zq, lf, lq, pf
kl = torch.cat(KL).numpy(); rkl = torch.cat(RKL).numpy(); ent = torch.cat(ENT).numpy()
tv = torch.cat(TV).numpy(); hel = torch.cat(HEL).numpy(); kle = torch.cat(KLE).numpy()
pmax = torch.cat(PMAX).numpy(); marg = torch.cat(MARG).numpy(); match = torch.cat(MATCH).numpy()
ent_q = torch.cat(ENT_Q).numpy(); pmax_q = torch.cat(PMAX_Q).numpy(); marg_q = torch.cat(MARG_Q).numpy()
logline(f"проход готов: {len(kl)} поз ({time.time()-T0:.0f} с)")
stage('per_position_metrics')

# ── ГЕЙТЫ (до интерпретации) ────────────────────────────────────────────────────
g = {}
g['kl_min'] = float(kl.min())
assert g['kl_min'] > -1e-5, f"KL отрицателен ({g['kl_min']:.2e}) — машинка KL сломана"
g['kl_nan'] = int(np.isnan(kl).sum() + np.isnan(ent).sum())
assert g['kl_nan'] == 0, "NaN в метриках"
g['ent_range'] = [float(ent.min()), float(ent.max())]
assert 0.0 <= ent.min() and ent.max() <= logV + 1e-4, f"энтропия вне [0, log V={logV:.4f}]"
# U: тождество KL(p_F‖uniform) = log V − H(p_F) НЕЗАВИСИМЫМ путём (raw exp(z−zmax)/Σexp + log(p)).
# Логарифмический путь (p·(lf+logV)).sum() vs (logV + p·lf).sum() тавтологичен: разность ≡ logV·(Σp−1)
# (поймано внешним ревью E2BMACH M2) — raw-путь независим.
# r4-гейт «средняя энтропия ≈ константа» убран (ревью MINOR 10: источник константы в репо
# отсутствует, допуск ±18 % — гейт мёртв; живого кода с ней нет).
sel = torch.arange(0, len(POS), max(1, len(POS) // 8))[:8]
dev_u = []
for i in sel.tolist():
    z = (hF[POS[i]].float() @ E.T).double()
    p = torch.exp(z - z.max())
    p = p / p.sum()
    kl_uni = float((p * (p.log() + logV)).sum())
    H_direct = float(-(p * p.log()).sum())
    dev_u.append(abs(kl_uni - (logV - H_direct)))
g['gate_uniform_max_abs_err'] = float(max(dev_u)) if dev_u else float('nan')
assert g['gate_uniform_max_abs_err'] < 1e-12, f"тождество uniform (независимый путь): {g['gate_uniform_max_abs_err']:.2e}"
g['gate_top1_match'] = float(match.mean())
assert 0.0 < g['gate_top1_match'] < 1.0, "top1-совпадение тривиально — выборка или машинка подозрительны"
logline(f"гейты: KLmin={g['kl_min']:.2e} uniform_err={g['gate_uniform_max_abs_err']:.1e} "
        f"H∈[{ent.min():.3f},{ent.max():.3f}] top1match={g['gate_top1_match']:.4f}")
stage('gates_ok')


def gini(x):
    y = np.sort(x); m = len(y)
    return float((2 * np.arange(1, m + 1) - m - 1).dot(y) / (m * y.sum()))


def spear(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


tot = kl.sum()
srt = np.sort(kl)[::-1]
conc = {f"top{p}_share": float(srt[:max(1, int(len(kl) * p / 100))].sum() / tot) for p in (1, 5, 10, 25, 50)}
dec = []
qs = np.quantile(ent, np.linspace(0, 1, 11))
binid = np.clip(np.digitize(ent, qs[1:-1]), 0, 9)   # точное разбиение без дыр/дублей
for i in range(10):
    m = binid == i
    dec.append({"H_bin": [round(float(qs[i]), 4), round(float(qs[i + 1]), 4)], "n": int(m.sum()),
                "mean_kl": round(float(kl[m].mean()), 5), "share_of_damage": round(float(kl[m].sum() / tot), 4),
                "top1_match": round(float(match[m].mean()), 4)})
assert abs(sum(x["share_of_damage"] for x in dec) - 1.0) < 1e-3, "децили не покрывают урон"
assert sum(x["n"] for x in dec) == len(kl), "децили теряют позиции"
logline(f"концентрация: Gini={gini(kl):.4f} top10%={conc['top10_share']:.3f} "
        f"top1%={conc['top1_share']:.3f} | корр(H,kl)={spear(ent, kl):+.4f}")
stage('concentration')

# ── предсказуемость урона из СОСТОЯНИЯ (MAJOR 5: Q-side — основной канал) ──────────────
docv = doc_of.astype(np.int64)
uniq = np.unique(docv)
hold = set(uniq[len(uniq) // 10 * 9:].tolist())          # последние 10 % доков — held-out
# оговорка (MINOR 12): eval-доки — последние 51 по порядку стора (детерминированно, не случайно):
# R² условен на это подмножество; если порядок стора коррелирует с тяжестью — это смещение, не шум
tr = np.array([dv not in hold for dv in docv]); ev = ~tr


def fit_pred(build):
    Xt, Xe = build(tr), build(ev)
    lam = 1e-8 * np.trace(Xt.T @ Xt) / Xt.shape[1]   # численный guard (практически OLS); предобъявлен ДО данных
    beta = np.linalg.solve(Xt.T @ Xt + lam * np.eye(Xt.shape[1]), Xt.T @ kl[tr])
    pe = Xe @ beta
    ss = ((kl[ev] - kl[tr].mean()) ** 2).sum()
    return (float(1 - ((kl[ev] - pe) ** 2).sum() / ss), float(np.abs(kl[ev] - pe).mean()),
            beta, float(kl[tr].mean()), float(lam))


def feats(x):
    return np.stack([np.ones_like(x), x, x ** 2], 1)   # используется _r2_fixed (bootstrap)


def B_ent(m):
    return np.stack([np.ones_like(ent[m]), ent[m], ent[m] ** 2], 1)


def B_all(m):
    f = [np.ones(int(m.sum())), ent[m], ent[m] ** 2, marg[m], marg[m] ** 2, np.log(pmax[m] + 1e-12)]
    return np.stack(f, 1)


def B_ent_q(m):
    return np.stack([np.ones_like(ent_q[m]), ent_q[m], ent_q[m] ** 2], 1)


def B_all_q(m):
    f = [np.ones(int(m.sum())), ent_q[m], ent_q[m] ** 2, marg_q[m], marg_q[m] ** 2, np.log(pmax_q[m] + 1e-12)]
    return np.stack(f, 1)


_pe, _pall = fit_pred(B_ent), fit_pred(B_all)
_pe_q, _pall_q = fit_pred(B_ent_q), fit_pred(B_all_q)

# ── урон из ВЕКТОРА СОСТОЯНИЯ: h_Q — основной (reference-free, §11), h_F — сравнение ─
# r5.1 (краш r5: 30748 vs 3075): hQ/hF — ВЕСЬ стор; kl/ent — stride-10 выборка (POS).
# Индексируем POS'ом — порядок строк совпадает с порядком kl (kl считался по POS по порядку).
Xq = np.concatenate([np.ones((len(kl), 1)), hQ[POS].numpy().astype(np.float64)], axis=1)
Xf = np.concatenate([np.ones((len(kl), 1)), hF[POS].numpy().astype(np.float64)], axis=1)

# λ предобъявлен ДО данных: 1e-2 — доля trace(G)/p, конвенциональная средняя регуляризация
# при p≈0.38·n; слабее (1e-6) ⇒ переобучение на размерности (поймано смоуком на синтетике:
# модель хуже перемешанного null). Чувствительность по 1e-3/1e-1 — НЕ для вердикта.
N_NULL = 50  # перестановок на канал (ревью MAJOR 6: ≥50; TZ §14.5: 50×2 канала)


def ridge_fit(X, lam_rel=1e-2):
    Xt, Xe = X[tr], X[ev]
    G = Xt.T @ Xt
    lam = lam_rel * float(np.trace(G)) / Xt.shape[1]
    beta = np.linalg.solve(G + lam * np.eye(Xt.shape[1]), Xt.T @ kl[tr])
    pe = Xe @ beta
    ss = float(((kl[ev] - kl[tr].mean()) ** 2).sum())
    return float(1 - float(((kl[ev] - pe) ** 2).sum()) / ss), float(np.abs(kl[ev] - pe).mean())


def null_dist_r2(X, n_null=N_NULL, seed_base=20261207):
    """Null-распределение (MAJOR 6): n_null перестановок строк относительно kl (фиксируемые
    seed'ы), R² на каждую. НЕ один draw с критерием «≤0»: R²_null = 0 ± SE, и «≤0» — не
    гарантированное свойство корректной null-машины. Метрика — превышение R²_real над
    q99(null); assert — до публикации чисел.

    Seed-расписание — буквально TZ §14.5 п.4 (r5.2, ревью A2): перестановка k — seed
    seed_base + k, k=0..49, ОДНОИНАКОВО на оба канала. (r5.1: одна лента default_rng(20261207) —
    перестановка k зависела от перестановок 0..k−1; отклонение от TZ не было объявлено как
    machine_subrevision.)"""
    ytr, yev = kl[tr], kl[ev]
    vals = []
    for _k in range(n_null):
        rng_k = np.random.default_rng(seed_base + _k)
        perm = rng_k.permutation(len(kl))
        Xp = X[perm]
        Xt_n, Xe_n = Xp[tr], Xp[ev]
        G = Xt_n.T @ Xt_n
        lam = 1e-2 * float(np.trace(G)) / Xt_n.shape[1]
        beta = np.linalg.solve(G + lam * np.eye(Xt_n.shape[1]), Xt_n.T @ ytr)
        pe = Xe_n @ beta
        ss = float(((yev - ytr.mean()) ** 2).sum())
        vals.append(float(1 - float(((yev - pe) ** 2).sum()) / ss))
    return np.array(vals)


def channel_report(X, label):
    """Канал скрытого состояния: ridge + λ-чувствительность + null-распределение + assert."""
    r2, mae = ridge_fit(X)
    lam_sens = {}
    for _lr in (1e-3, 1e-1):
        _r, _m = ridge_fit(X, lam_rel=_lr)
        lam_sens[f"lam_rel_{_lr:g}"] = {"r2_heldout": round(_r, 4), "mae": round(_m, 5), "for_verdict": False}
    logline(f"null-распределение {label}: {N_NULL} перестановок")
    t_null = time.time()
    null = null_dist_r2(X)
    null_s = round(time.time() - t_null, 1)
    q99 = float(np.quantile(null, 0.99))
    excess = float(r2 - q99)
    rank = int((null <= r2).sum())
    p_val = round((len(null) - rank + 1) / (len(null) + 1), 4)
    ok = bool(r2 > q99)
    logline(f"{label}: R²_real={r2:.4f} q99(null)={q99:.4f} excess={excess:+.4f} "
            f"rank={rank}/{len(null)} p={p_val} ({null_s:.0f} с) → {'PASS' if ok else 'FAIL'}")
    assert ok, (f"{label}: R²_real {r2:.4f} ≤ q99(null) {q99:.4f} — сигнал на уровне перестановочного "
                f"шума; вопрос остаётся NOT_RESOLVED (числа в логе)")
    return {"r2_heldout": round(r2, 4), "mae": round(mae, 5), "lam_rel": 1e-2, "n_features": X.shape[1],
            "lam_sensitivity_not_for_verdict": lam_sens,
            "null_distribution": {"n": N_NULL, "seed_schedule": "20261207+k, k=0..49 (TZ §14.5 п.4 буквально; на оба канала одинаково)",
                                  "q99": round(q99, 4),
                                  "excess_over_q99": round(excess, 4), "rank": rank, "p": p_val,
                                  "null_s": null_s,
                                  "rule": "assert R²_real > q99(null) — ДО публикации (MAJOR 6); "
                                          "критерий «≤0» отозван (не гарантированное свойство null-машины)"}}


_pred_q = channel_report(Xq, "h_Q (основной)")
_pred_f = channel_report(Xf, "h_F (сравнение)")

pred = {"n_train": int(tr.sum()), "n_eval": int(ev.sum()),
        "eval_docs_note": "последние 51 по порядку стора (детерминированно) — R² условен на это подмножество",
        "scenario": "primary = Q-side (декодер на inference = квантованная модель, reference-free по §11); "
                    "F-side = сценарий FP-parallel/fallback (F-состояние — только при параллельном FP-прогоне)",
        "Q_side_primary": {"H_q_only": {"r2_heldout": round(_pe_q[0], 4), "mae": round(_pe_q[1], 5),
                                        "lam": float(f"{_pe_q[4]:.6e}")},
                           "H_q_margin_q_pmax_q": {"r2_heldout": round(_pall_q[0], 4), "mae": round(_pall_q[1], 5),
                                                   "lam": float(f"{_pall_q[4]:.6e}")},
                           "hidden_state_hQ_1024": _pred_q},
        "F_side_fp_parallel": {"H_only": {"r2_heldout": round(_pe[0], 4), "mae": round(_pe[1], 5),
                                          "lam": float(f"{_pe[4]:.6e}")},
                               "H_margin_pmax": {"r2_heldout": round(_pall[0], 4), "mae": round(_pall[1], 5),
                                                 "lam": float(f"{_pall[4]:.6e}")},
                               "hidden_state_hF_1024": _pred_f},
        "rule": "fit на train-доках, оценка на held-out доках; R² против среднего train"}
# r4-совместимость: плоские алиасы полей r4 (для repro-сверки и доков)
pred["H_only"] = pred["F_side_fp_parallel"]["H_only"]
pred["H_margin_pmax"] = pred["F_side_fp_parallel"]["H_margin_pmax"]
pred["hidden_state_hF_1024"] = _pred_f
pred["hidden_state_note"] = ("held-out по ДОКАМ (последние 51, детерминированно); null-контроль — распределение "
                             "50 перестановок, assert R²_real > q99(null) (MAJOR 6); Q-side — основной канал (MAJOR 5)")

# oracle-верх: идеальный селектор, убираем худшие x % позиций
orc = {}
for x in (10, 25, 50):
    k = int(len(kl) * x / 100)
    orc[f"drop_worst_{x}pct"] = {"mean_kl_kept": round(float(np.sort(kl)[:len(kl) - k].mean()), 5),
                                 "reduction": round(float(1 - np.sort(kl)[:len(kl) - k].mean() / kl.mean()), 4),
                                 "H_shift_nat": round(float(ent[np.argsort(kl)[:len(kl) - k]].mean() - ent.mean()), 4),
                                 "pmax_shift": round(float(pmax[np.argsort(kl)[:len(kl) - k]].mean() - pmax.mean()), 4)}
lag = {}
for L in (1, 2, 3):
    a, b = [], []
    for dd in np.unique(docv)[:200]:
        v = kl[docv == dd]
        if len(v) > L + 2:
            a.append(v[:-L] - v.mean()); b.append(v[L:] - v.mean())
    lag[f"autocorr_lag{L}"] = round(float(np.corrcoef(np.concatenate(a), np.concatenate(b))[0, 1]), 4)

# ── cluster-bootstrap по ДОКУМЕНТАМ: CI на ключевые статистики (TZ §14.5 п.2) ─────────
# Единица бутстрапа — документ, не позиция: позиции внутри дока не независимы (TB4).
rng = np.random.default_rng(20261207)
B_BOOT = 400
uniq_list = list(uniq)
pos_by_doc = [np.flatnonzero(docv == d) for d in uniq_list]
ev_pos_by_doc = [pos_by_doc[i] for i, d in enumerate(uniq_list) if d in hold]
assert sum(len(v) for v in pos_by_doc) == len(kl) and len(ev_pos_by_doc) >= 8, "бутстрап не на чём"


def boot(stat, pools=None):
    pools = pools or pos_by_doc
    m = len(pools)
    vals = []
    for _ in range(B_BOOT):
        idx = np.concatenate([pools[j] for j in rng.integers(0, m, m)])
        v = stat(idx)
        if v is not None and np.isfinite(v):
            vals.append(v)
    assert len(vals) >= B_BOOT // 2, f"бутстрап выбросил больше половины повторок ({len(vals)}/{B_BOOT})"
    return [round(float(np.quantile(vals, 0.025)), 6), round(float(np.quantile(vals, 0.975)), 6)]


def _share(idx, p):
    k = np.sort(kl[idx])[::-1]
    return float(k[:max(1, int(len(k) * p))].sum() / k.sum())


def _red(idx, p):
    k = np.sort(kl[idx])
    keep = k[:len(k) - max(1, int(len(k) * p))]
    return float(1 - keep.mean() / kl[idx].mean()) if kl[idx].mean() > 0 else None


def _r2_fixed(idx):
    X = feats(ent[idx]) @ _pe[2]
    ss = float(((kl[idx] - _pe[3]) ** 2).sum())
    return float(1 - float(((kl[idx] - X) ** 2).sum()) / ss) if ss > 0 else None


ci_cluster = {"B": B_BOOT, "unit": "document (cluster)", "seed": 20261207,
              "mean_kl": boot(lambda i: float(kl[i].mean())),
              "median_kl": boot(lambda i: float(np.median(kl[i]))),
              "gini_kl": boot(lambda i: gini(kl[i])),
              "top1_share": boot(lambda i: _share(i, 0.01)),
              "top10_share": boot(lambda i: _share(i, 0.10)),
              "top25_share": boot(lambda i: _share(i, 0.25)),
              "oracle_drop10_reduction": boot(lambda i: _red(i, 0.10)),
              "spearman_H_kl": boot(lambda i: spear(ent[i], kl[i])),
              "R2_H_only_model_fixed_eval_docs": boot(_r2_fixed, ev_pos_by_doc),
              "note_R2_CI": "CI при ФИКСИРОВАННОЙ модели (фит не переподгоняется в повторке): "
                            "это разброс held-out оценки по документам, а не полная CI модели",
              "note_cluster_ci": "Покрытие (MINOR 12): разброс по ДОКУМЕНТАМ внутри 512 доков. "
                                 "НЕ покрывает: машинную ошибку (B_mach — после E2 r2), stride-10-подвыборку "
                                 "внутри документов, генерализацию за пределы 512 доков, неопределённость "
                                 "коэффициентов ridge (beta фиксирован), R² h-каналов (в r6, если число "
                                 "станет результатом), Q-side скалярные R² (primary-канал: H_q_only и "
                                 "H_q_margin_q_pmax_q — CI только на F-side H_only при фиксированной модели); "
                                 "eval-доки = последние 51 по порядку стора (детерминированно)"}

# ── воспроизводимость: та же машина, тот же код, другой процесс (сверка с r4) ──────
# MINOR 11: ВСЕ summary-поля + concentration + correlations + oracle + R² + deciles; допуск —
# половина градации хранения r4 (0.49 → 0.005, 0.2591 → 5e-5), а не единый 1e-4 (хрупкость против
# 2-знакового хранения). Это воспроизводимость, НЕ проверка правильности: common-mode дефекты
# r4/r5 (одно определение KL, один стор, одна выборка) не ловятся.
R4 = PRIS + '/results/E16s/sb6_damage_map_r4.json'
repro = {"ref": os.path.basename(R4), "available": os.path.exists(R4),
         "what": "воспроизводимость (тот же код/стор/выборка), не проверка правильности; common-mode не ловится",
         "tolerance_rule": "половина градации хранения r4 (parse_float=str → число знаков после точки)"}


def _storage_tol(v):
    s = v if isinstance(v, str) else repr(v)
    if 'e-' in s or 'E-' in s:
        mant, exp = s.lower().split('e-')
        d = int(exp) + (len(mant.split('.')[1]) if '.' in mant else 0)
        return 0.5 * 10.0 ** (-d)
    if '.' in s:
        d = len(s.split('.')[1])
        return 0.5 * 10.0 ** (-d) if d > 0 else 0.5
    return 0.5


def _cmp_repro(ref, cur, path, out):
    if isinstance(ref, dict):
        for k, v in ref.items():
            p2 = f"{path}.{k}" if path else k
            if k in cur:
                _cmp_repro(v, cur[k], p2, out)
    elif isinstance(ref, list):
        if not isinstance(cur, list) or len(ref) != len(cur):
            out["skipped"].append(path + ":len")
        else:
            for i2, (rv, cv) in enumerate(zip(ref, cur)):
                _cmp_repro(rv, cv, f"{path}[{i2}]", out)
    elif isinstance(ref, bool):
        out["skipped"].append(path)
    elif isinstance(ref, (int, float, str)):
        if isinstance(cur, str):
            out["skipped"].append(path)
        else:
            try:
                ref_num = float(ref)   # ref может быть str из parse_float=str — это число
            except (TypeError, ValueError):
                out["skipped"].append(path)   # не-числовая строка (напр. "rule")
            else:
                tol = _storage_tol(ref)
                dd = abs(float(cur) - ref_num)
                if dd > tol:
                    out["violations"].append({"path": path, "r4": ref, "r5": float(cur), "tol": tol})
                else:
                    out["compared"][path] = round(dd, 8)


res_summary_cur = {"mean_kl": round(float(kl.mean()), 5), "median_kl": round(float(np.median(kl)), 5),
                   "p90_kl": round(float(np.quantile(kl, 0.9)), 5), "p99_kl": round(float(np.quantile(kl, 0.99)), 5),
                   "mean_reverse_kl": round(float(rkl.mean()), 5),
                   "mean_tv": round(float(tv.mean()), 6), "mean_hellinger2": round(float(hel.mean()), 6),
                   "mean_kl_eps": round(float(kle.mean()), 5), "eps_floor": EPS_FLOOR,
                   "worst_position_share": round(float(kl.max() / tot), 4),
                   "trimmed_mean_drop_worst_1pct": round(float(np.sort(kl)[:-max(1, len(kl) // 100)].mean()), 5),
                   "bounded_vs_unbounded_ratio": round(float(kl.mean() / max(kle.mean(), 1e-12)), 4),
                   "mean_H": round(float(ent.mean()), 5), "mean_margin": round(float(marg.mean()), 4),
                   "top1_match": round(float(match.mean()), 4), "gini_kl": round(gini(kl), 4)}
res_corr_cur = {"spearman_H_kl": round(spear(ent, kl), 4),
                "spearman_margin_kl": round(spear(marg, kl), 4),
                "spearman_pmax_kl": round(spear(pmax, kl), 4),
                "spearman_H_margin": round(spear(ent, marg), 4), **lag}
res_dec_cur = [round(float(x), 6) for x in np.quantile(kl, np.linspace(0, 1, 11))]

if repro["available"]:
    r4j = json.load(open(R4), parse_float=str)
    cur_full = {"summary": res_summary_cur, "concentration": conc, "correlations": res_corr_cur,
                "oracle_selector_bound": orc, "by_entropy_decile": dec, "deciles_kl": res_dec_cur,
                "predictability": {"n_train": int(tr.sum()), "n_eval": int(ev.sum()),
                                   "H_only": pred["H_only"], "H_margin_pmax": pred["H_margin_pmax"],
                                   "hidden_state_hF_1024": {"r2_heldout": pred["hidden_state_hF_1024"]["r2_heldout"],
                                                            "mae": pred["hidden_state_hF_1024"]["mae"]}}}
    out = {"compared": {}, "violations": [], "skipped": []}
    for sec in ("summary", "concentration", "correlations", "oracle_selector_bound",
                "by_entropy_decile", "deciles_kl", "predictability"):
        if sec in r4j:
            _cmp_repro(r4j[sec], cur_full[sec], sec, out)
    repro["excluded_sections"] = {
        "meta": (f"wall_s — wall-time прогона (среда), не поле данных: r4={r4j['meta'].get('wall_s')}, "
                f"cur={round(time.time() - T0, 1)} (r4 шёл под большей нагрузкой)"),
        "gates": (f"межпрогоный float-шум (порядок редукций fp32-matmul): r4 uniform_err="
                  f"{float(r4j['gates'].get('gate_uniform_max_abs_err')):.2e}, cur={g['gate_uniform_max_abs_err']:.2e}; "
                  f"оба ≪ порога 1e-12 — не расхождение данных"),
    }
    repro["n_compared"] = len(out["compared"])
    repro["n_skipped_nonnumeric"] = len(out["skipped"])
    repro["max_abs_diff"] = round(max(out["compared"].values()), 8) if out["compared"] else None
    repro["violations"] = out["violations"]
    repro["per_stat_sample"] = dict(list(out["compared"].items())[:10])
    assert out["compared"], "repro: ни одно поле не сверилось — структура r4 изменилась?"
    assert not out["violations"], f"r5 не сходится с r4: {out['violations'][:5]}"
    logline(f"воспроизводимость {REVISION} vs r4: {repro['n_compared']} полей, max|Δ| = {repro['max_abs_diff']:.2e} "
            f"(допуск по хранению r4; пропущено не-числовых: {repro['n_skipped_nonnumeric']})")

res = {"meta": {"script": os.path.relpath(SELF, PRIS), "script_sha": SELF_SHA, "git_commit": GIT_COMMIT,
                             "git_dirty_at_launch": GIT_DIRTY, "revision": REVISION,
                             "provenance": {"r5_1_executed_script_sha": "c8d974af5a9b908ae08a4be9c947afde896885c89278b00e553f07a6dc414c95",
                                            "r5_1_legitimized_commit": "81c299e7c469d632ac6f652cef4173f94873ce72",
                                            "r5_1_artifact": "results/E16s/sb6_damage_map_r5.json",
                                            "r5_2_change": "только правки по внешнему ревью (TZ §14.5 seed-расписание буквально, "
                                                             "eps_floor в repro, λ-подпись, оговорка CI, провенанс); метрики/KL/стор не менялись; "
                                                             "стор не перепускается (AGENTS п.10)"},
                "store": STORE, "stride": STRIDE, "n_positions": int(len(kl)), "n_docs": int(len(uniq)),
                "logV": round(logV, 5), "wall_s": round(time.time() - T0, 1),
                "metric": "KL(p_F||p_Q) full-vocab, hidden-quant, fp head (основная; reverse KL(p_Q||p_F) = "
                          "ориентация линии — публикуется рядом, вопрос о хвосте инвариантен к ориентации)",
                "scenario": "Q-side observable — основной (декодер = квантованная модель, reference-free §11); "
                            "F-side — FP-parallel/fallback (MAJOR 5)"},
       "gates": g, "ci95_cluster": ci_cluster, "repro_vs_r4": repro,
       "summary": {"mean_kl": round(float(kl.mean()), 5), "median_kl": round(float(np.median(kl)), 5),
                   "p90_kl": round(float(np.quantile(kl, 0.9)), 5), "p99_kl": round(float(np.quantile(kl, 0.99)), 5),
                   "mean_reverse_kl": round(float(rkl.mean()), 5),
                   "mean_tv": round(float(tv.mean()), 6), "mean_hellinger2": round(float(hel.mean()), 6),
                   "mean_kl_eps": round(float(kle.mean()), 5), "eps_floor": EPS_FLOOR,
                   "worst_position_share": round(float(kl.max() / tot), 4),
                   "trimmed_mean_drop_worst_1pct": round(float(np.sort(kl)[:-max(1, len(kl) // 100)].mean()), 5),
                   "bounded_vs_unbounded_ratio": round(float(kl.mean() / max(kle.mean(), 1e-12)), 4),
                   "mean_H": round(float(ent.mean()), 5), "mean_margin": round(float(marg.mean()), 4),
                   "top1_match": round(float(match.mean()), 4), "gini_kl": round(gini(kl), 4)},
       "concentration": conc, "by_entropy_decile": dec,
       "correlations": {"spearman_H_kl": round(spear(ent, kl), 4),
                        "spearman_margin_kl": round(spear(marg, kl), 4),
                        "spearman_pmax_kl": round(spear(pmax, kl), 4),
                        "spearman_H_margin": round(spear(ent, marg), 4), **lag},
       "predictability": pred, "oracle_selector_bound": orc,
       "deciles_kl": [round(float(x), 6) for x in np.quantile(kl, np.linspace(0, 1, 11))]}
dump_json_atomic(res, OUT)
logline(f"артефакт {OUT}  mean KL {res['summary']['mean_kl']}  Gini {res['summary']['gini_kl']}")
print(json.dumps({"summary": res["summary"], "conc": conc, "corr": res["correlations"],
                  "pred_Q": pred["Q_side_primary"], "pred_F": pred["F_side_fp_parallel"],
                  "oracle": orc}, ensure_ascii=False)[:1600], flush=True)
_tk_finish("ok")
print("DAMAGEMAP_DONE")
