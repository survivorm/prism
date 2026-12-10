#!/usr/bin/env python3
"""Holdout-probe (AGENTS п.15): кандидат rn=0.119 с discovery-набора против 174 НОВЫХ документов.
Данные: уже сохранённые npz прогона dig_r2b (0 новых прогонов, п.14).
Discovery-индексы, ИСКЛЮЧАЕМЫЕ из holdout: {14,37,3,21} (dig calib/test) + {44,51} (mesh/inj3).
Сплит: отсортированные holdout-индексы, чётные позиции -> CAL, нечётные -> TST. Вердикт-правила
(до данных): rn_holdout >= 0.05 И cos_doc медиана > 0.5 => CANDIDATE_ALIVE (тогда точный прогон);
rn < 0.02 => CONFIRMED_DEAD; иначе GRAY."""
import json, sys, time
import numpy as np
t0 = time.time(); N = 1024; EXCL = {14, 37, 3, 21, 44, 51}
def top_basis(X): return np.linalg.svd(X, full_matrices=True)[2][:64]
# ---- GATES (п.11d) до данных ----
rng = np.random.default_rng(7)
V0 = np.linalg.qr(rng.normal(size=(N, 2)))[0]
Xw = rng.normal(scale=0.01, size=(400, N)) + rng.normal(size=(400, 2)) @ V0.T * 100
B = top_basis(Xw - Xw.mean(0))
assert np.sum((B @ V0[:, 0]) ** 2) > 0.999 and np.sum((B @ V0[:, 1]) ** 2) > 0.999, 'G1 planted'
assert np.abs(B @ B.T - np.eye(64)).max() < 1e-8, 'G2 ortho'
Qc, _ = np.linalg.qr(rng.normal(size=(N, 64)))
assert Qc.shape == (N, 64) and np.abs(Qc.T @ Qc - np.eye(64)).max() < 1e-8, 'G3 null basis'
# инволюция: перестановка строк X не меняет топ-подпространение (доля энергии того же X в базисе)
Xp = Xw[np.random.default_rng(1).permutation(400)]
sp = float(np.sum((Xw @ top_basis(Xp - Xp.mean(0)).T) ** 2) / np.sum(Xw ** 2))
sr = float(np.sum((Xw @ B.T) ** 2) / np.sum(Xw ** 2))
assert abs(sp - sr) < 1e-6, 'G4 perm-invariance %.6f vs %.6f' % (sp, sr)
print('GATES_OK t=%.0f' % (time.time() - t0), flush=True)
# ---- данные ----
z = np.load('/tmp/dig_r2b/F.npz'); Ls = z['L']; ND = len(Ls)
zd = np.load('/tmp/dig_r2b/D_4_12.npz')
trajF = {i: z['tr%d' % i] for i in range(ND)}; slF = {i: z['sl%d' % i] for i in range(ND)}
dtr = {i: zd['tr%d' % i] for i in range(ND)}; dsl = {i: zd['sl%d' % i] for i in range(ND)}
H = [i for i in range(ND) if i not in EXCL]
CAL = [i for j, i in enumerate(sorted(H)) if j % 2 == 0]; TST = [i for j, i in enumerate(sorted(H)) if j % 2]
out = []
def emit(k, *ls):
    for l in ls: out.append((k, l)); print('@@LINE', k, '|', l, flush=True)
emit('SPLIT', 'holdout=%d cal=%d tst=%d (excl %s); строк cal=%d tst=%d' % (
    len(H), len(CAL), len(TST), sorted(EXCL), sum(slF[i].shape[0] for i in CAL), sum(slF[i].shape[0] for i in TST)))
# ---- C2 bias transfer ----
Dcal = np.concatenate([dsl[i].astype(np.float64) for i in CAL])
b = Dcal.mean(0)
Dtest = np.concatenate([dsl[i].astype(np.float64) for i in TST])
rn = float(1 - np.mean(np.sum((Dtest - b) ** 2, 1)) / np.mean(np.sum(Dtest ** 2, 1)))
cosd = [float(dsl[i].astype(np.float64).mean(0) @ b / (np.linalg.norm(dsl[i].mean(0)) * np.linalg.norm(b) + 1e-30)) for i in TST]
u = np.random.default_rng(42).normal(size=N); u = u / np.linalg.norm(u) * np.linalg.norm(b)
rn_null = float(1 - np.mean(np.sum((Dtest - u) ** 2, 1)) / np.mean(np.sum(Dtest ** 2, 1)))
cosd.sort(); med = cosd[len(cosd) // 2]
emit('C2', 'obs: rn=%.4f rn_null(same-norm random)=%.4f cos_doc: med=%.4f q1=%.4f q3=%.4f' % (
    rn, rn_null, med, cosd[len(cosd) // 4], cosd[3 * len(cosd) // 4]),
     'rule: rn>=0.05 & med>0.5 -> ALIVE | rn<0.02 -> DEAD | else GRAY')
# ---- C1 basis transfer (исправленный) ----
Xcal = np.concatenate([slF[i].astype(np.float64) for i in CAL]); Xc = Xcal - Xcal.mean(0)
V = top_basis(Xc)
Xt = np.concatenate([slF[i].astype(np.float64) for i in TST])
fX = float(np.sum((Xt @ V.T) ** 2) / np.sum(Xt ** 2)); fD = float(np.sum((Dtest @ V.T) ** 2) / np.sum(Dtest ** 2))
assert Qc.shape == (N, 64)
fXr = float(np.sum((Xt @ Qc) ** 2) / np.sum(Xt ** 2)); fDr = float(np.sum((Dtest @ Qc) ** 2) / np.sum(Dtest ** 2))  # базис СТОЛБЦАМИ: X@Qc
emit('C1', 'M_cal=%d>=1024: %s; obs fX=%.4f fD=%.4f S=%.3f | null fX=%.4f fD=%.4f S=%.3f' % (
    Xcal.shape[0], Xcal.shape[0] >= 1024, fX, fD, (1 - fD) / (1 - fX), fXr, fDr, (1 - fDr) / (1 - fXr)))
# ---- C3 ----
def spearman(a, c):
    ra = np.argsort(np.argsort(a)); rc = np.argsort(np.argsort(c))
    return float(np.corrcoef(ra, rc)[0, 1])
sigD = Dcal.std(0); sigX = Xcal.std(0)
rho = spearman(np.log1p(sigD), np.log1p(sigX))
t64 = np.argsort(sigX)[-64:]
Dt2 = np.concatenate([dsl[i].astype(np.float64) for i in TST])
fracD = float((Dt2[:, t64] ** 2).sum() / (Dt2 ** 2).sum())
emit('C3', 'obs: rho=%.4f fracD=%.4f (null 0.0625, x%.2f)' % (rho, fracD, fracD / 0.0625))
# ---- C4 (детерминированный подмножество 20 доков, кроп minL) ----
sub = [TST[k] for k in np.random.default_rng(0).choice(len(TST), 20, replace=False)]
Lt = min(dtr[i].shape[0] for i in sub)
if Lt < 8: emit('C4', 'minL=%d<8 — кроп непригоден, метрика пропущена' % Lt)
else:
    Xt4 = np.stack([trajF[i][:Lt] for i in sub]); Dt4 = np.stack([dtr[i][:Lt] for i in sub])
    FX = np.fft.fft(Xt4.astype(np.float64), axis=1); FD = np.fft.fft(Dt4.astype(np.float64), axis=1)
    m = np.zeros((1, 24, 1)); m[0, :3, 0] = 1.0
    rs = float(1 - np.mean(np.abs(FX * m) ** 2) / np.mean(np.abs(FX) ** 2))
    rn4 = float(1 - np.mean(np.abs(FD * m) ** 2) / np.mean(np.abs(FD) ** 2))
    S4 = rn4 / max(rs, 1e-30)
    emit('C4', 'n20 minL=%d: rs=%.4f rn=%.4f S=%.3f | rule S>=3 alive | S<1 dead' % (Lt, rs, rn4, S4))
v = 'CANDIDATE_ALIVE' if (rn >= 0.05 and med > 0.5) else ('CONFIRMED_DEAD' if rn < 0.02 else 'GRAY')
emit('VERDICT', 'C2 на 174 holdout: %s (rn=%.4f med_cos=%.4f); discovery-кандидат 0.119 %s' % (
    v, rn, med, 'ПОДТВЕРЖДЁН' if v == 'CANDIDATE_ALIVE' else 'не подтверждён'))
json.dump(out, open('/tmp/dig_r2b/holdout.json', 'w'))
print('HOLDOUT_PROBE_DONE t=%.0f' % (time.time() - t0), flush=True)
