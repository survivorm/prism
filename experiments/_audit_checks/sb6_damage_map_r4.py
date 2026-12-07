"""SB6 TB7c-damagemap: КАРТА УРОНА ПО ПОЗИЦИЯМ (нужно для «обратной задачи» направления генерации).

Вопрос, который он закрывает, один: урон от квантизации пути по позициям — равномерен или
сконцентрирован, и ПРЕДСКАЗУЕМ ЛИ ОН ИЗ СОСТОЯНИЯ h, которое есть у декодера в момент выбора
токена. Это necessary condition всей идеи «направить генерацию»:
  * урон непредсказуем из h ⇒ направлять нечем (UNANSWERABLE по данной наблюдаемой);
  * предсказуем ⇒ здесь же считается oracle-верх выигрыша (идеальный селектор плохих позиций).

Метрика урона на позицию — KL(p_F ‖ p_Q) full-vocab (не top-k: показано, что top-4 опора видит
только 60 % урона). Наблюдаемые состояния: энтропия H(p_F), маржа top1−top2 в натах, p_max,
совпадение argmax. Гейты обязаны пройти до любых чисел в отчёте.

Провенанс: /data/e16s_sb2/sb2_store_b4.pt (h_F, h_Q, E_F), n_pos из
results/E16s/exp123_sb6_damage_split_r2.json.
"""
import sys, os, time, math, json, atexit, hashlib
import numpy as np
import torch

PRIS = '/home/survivor/work/prism'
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
SELF_SHA = hashlib.sha256(open(SELF, 'rb').read()).hexdigest()[:16]
REVISION, STRIDE, DEV = 'r4', 10, 'cpu'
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
    MATCH.append((zf.argmax(-1) == zq.argmax(-1)).double())
    del zf, zq, lf, lq, pf
g_zabs = []
kl = torch.cat(KL).numpy(); rkl = torch.cat(RKL).numpy(); ent = torch.cat(ENT).numpy()
tv = torch.cat(TV).numpy(); hel = torch.cat(HEL).numpy(); kle = torch.cat(KLE).numpy()
pmax = torch.cat(PMAX).numpy(); marg = torch.cat(MARG).numpy(); match = torch.cat(MATCH).numpy()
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
# U: независимое тождество KL(p_F‖uniform) = log V − H(p_F), пересчитано «в лоб»
sel = torch.arange(0, len(POS), max(1, len(POS) // 8))[:8]
dev_u = []
for i in sel.tolist():
    zf = (hF[POS[i]].float() @ E.T).unsqueeze(0)
    lf = torch.log_softmax(zf.double(), -1); pf = lf.exp()
    kl_uni = float((pf * (lf + logV)).sum())          # log(1/V) = −log V
    H_direct = float(-(pf * lf).sum())
    dev_u.append(abs(kl_uni - (logV - H_direct)))
g['gate_uniform_max_abs_err'] = float(max(dev_u)) if dev_u else float('nan')
assert g['gate_uniform_max_abs_err'] < 1e-8, f"тождество uniform не прошло: {g['gate_uniform_max_abs_err']:.2e}"
assert abs(float(ent.mean()) - 3.3694) < 0.6, f"H в выборке {float(ent.mean()):.4f} далеко от корпусного 3.3694"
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

# ── предсказуемость урона из СОСТОЯНИЯ (то, что видит декодер) ──────────────────
docv = doc_of.astype(np.int64)
uniq = np.unique(docv)
hold = set(uniq[len(uniq) // 10 * 9:].tolist())          # последние 10 % доков — held-out
tr = np.array([dv not in hold for dv in docv]); ev = ~tr


def feats(x):
    return np.stack([np.ones_like(x), x, x ** 2], 1)


def fit_pred(build):
    Xt, Xe = build(tr), build(ev)
    lam = 1e-8 * np.trace(Xt.T @ Xt) / Xt.shape[1]
    beta = np.linalg.solve(Xt.T @ Xt + lam * np.eye(Xt.shape[1]), Xt.T @ kl[tr])
    pe = Xe @ beta
    ss = ((kl[ev] - kl[tr].mean()) ** 2).sum()
    return float(1 - ((kl[ev] - pe) ** 2).sum() / ss), float(np.abs(kl[ev] - pe).mean())


def B_ent(m): return feats(ent[m])
def B_all(m):
    f = [np.ones(int(m.sum())), ent[m], ent[m] ** 2, marg[m], marg[m] ** 2, np.log(pmax[m] + 1e-12)]
    return np.stack(f, 1)


pred = {"n_train": int(tr.sum()), "n_eval": int(ev.sum()),
        "H_only": {"r2_heldout": round(fit_pred(B_ent)[0], 4), "mae": round(fit_pred(B_ent)[1], 5)},
        "H_margin_pmax": {"r2_heldout": round(fit_pred(B_all)[0], 4),
                          "mae": round(fit_pred(B_all)[1], 5)}}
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

res = {"meta": {"script": os.path.relpath(SELF, PRIS), "script_sha16": SELF_SHA, "revision": REVISION,
                "store": STORE, "stride": STRIDE, "n_positions": int(len(kl)), "n_docs": int(len(uniq)),
                "logV": round(logV, 5), "wall_s": round(time.time() - T0, 1),
                "metric": "KL(p_F||p_Q) full-vocab, hidden-quant, fp head"},
       "gates": g,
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
                  "pred": pred, "oracle": orc}, ensure_ascii=False)[:1600], flush=True)
_tk_finish("ok")
print("DAMAGEMAP_DONE")
