#!/usr/bin/env python3
"""BIAS-NLL: interventions-check на holdout-документах (AGENTS п.15, п.14: disk-only, 0 форвардов).
Гипотеза: у кванта (bits=4,blk=12) в финальном hidden (post-norm) есть переносимый конст. сдвиг b
(подтверждено: rn=0.232, cos=0.81 на 87 новых доках). Вопрос: переходит ли rn в ПОЛЬЗУ задаче.
Машина: logits(h)=h@W^T (head tied to embed_tokens), h_fp из F.npz, h_q=h_fp-dsl из D_4_12.npz.
b = mean(dsl) по строкам CAL (87 holdout-доков, тот же сплит, что и probe); correction q_c = q + b.
Метрики по позициям t (teacher forcing, target=ids[t+1]): agree@1 против argmax(logits_fp); NLL(target).
Правила вердикта (ДО данных):
 AGREE_YES: mean d_agree_c>=+0.005 И sign-test p<0.05 И |mean d_agree_u|<=0.002 (u=рандом той же нормы);
 NLL_YES:   mean d_nll_c<=-0.005 nat И sign p<0.05 И |mean d_nll_u|<=0.002;
 YES_INTERVENTION = оба; PARTIAL_AGREE_ONLY / PARTIAL_NLL_ONLY иначе; иначе NO.
Порог 0.005 = effect-size гейт (пол ~0.045 у сырых метрик, AGENTS п.1)."""
import json, math, time
import numpy as np
from safetensors import safe_open
from transformers import AutoTokenizer
MP = '/data/Qwen/Qwen3.5-0.8B'; N = 1024; EXCL = {14, 37, 3, 21, 44, 51}; BLK = 256
t0 = time.time()
def logsm(x):
    m = x.max(-1, keepdims=True)
    e = np.exp(x - m)
    return (x - m) - np.log(e.sum(-1, keepdims=True))
# ---------- GATES (п.11d), до реальных данных ----------
rng = np.random.default_rng(7)
Wg = rng.normal(size=(500, 8))
hg = rng.normal(size=(11, 8)); z = np.zeros_like(hg)
lg = hg @ Wg.T; l0 = logsm(hg @ Wg.T); l1 = logsm((hg + z) @ Wg.T)
assert np.abs(l0 - l1).max() == 0.0, 'G1 dsl=0 != тождество'
x = rng.normal(size=(7, 500))
assert np.abs(logsm(x + 3.7) - logsm(x)).max() < 1e-9, 'G2 constant shift'
assert np.argmax(x, -1).tolist() == np.argmax(x + 3.7, -1).tolist(), 'G2b argmax shift'
wr = rng.normal(size=(300, 8)); wb = wr @ rng.normal(size=8)
assert np.linalg.norm(wb) > 0, 'G3 bias->logits вырожден'
print('GATES_OK t=%.0f' % (time.time() - t0), flush=True)
# ---------- данные ----------
d = json.load(open('data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json'))
texts = d['texts'][:180]
zF = np.load('/tmp/dig_r2b/F.npz'); zD = np.load('/tmp/dig_r2b/D_4_12.npz'); ND = len(zF['L'])
slF = {i: zF['sl%d' % i] for i in range(ND)}; dsl = {i: zD['sl%d' % i] for i in range(ND)}
H = [i for i in range(ND) if i not in EXCL]
CAL = [i for j, i in enumerate(sorted(H)) if j % 2 == 0]; TST = [i for j, i in enumerate(sorted(H)) if j % 2]
Dcal = np.concatenate([dsl[i].astype(np.float64) for i in CAL]); b = Dcal.mean(0)
u = rng.normal(size=N); u = u / np.linalg.norm(u) * np.linalg.norm(b)
del Dcal
SF = '/data/Qwen/Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors'
with safe_open(SF, framework='pt') as f:
    W = f.get_tensor([k for k in f.keys() if 'embed_tokens' in k][0]).float().numpy()
V = W.shape[0]
wb = b @ W.T; wu = u @ W.T
print('@@LINE setup | V=%d ||b||=%.3f ||wb||=%.3f split cal=%d tst=%d t=%.0f' % (V, np.linalg.norm(b), np.linalg.norm(wb), len(CAL), len(TST), time.time() - t0), flush=True)
tok = AutoTokenizer.from_pretrained(MP)
rows = []
for n, i in enumerate(TST):
    ids = tok(texts[i], add_special_tokens=False)['input_ids']
    Lc = min(slF[i].shape[0], dsl[i].shape[0], len(ids) - 1)
    if Lc < 4: rows.append(None); continue
    h = slF[i][:Lc].astype(np.float32); dd = dsl[i][:Lc].astype(np.float32); tgt = np.array(ids[1:Lc + 1])
    aq = ac = au = ar = 0; nq = nc = nu = nr = 0.0
    for s in range(0, Lc, BLK):
        e = min(s + BLK, Lc)
        lf = h[s:e] @ W.T; lq = lf - dd[s:e] @ W.T
        lc = lq + wb; lu = lq + wu
        ref = lf.argmax(-1)
        aq += int((lq.argmax(-1) == ref).sum()); ac += int((lc.argmax(-1) == ref).sum())
        au += int((lu.argmax(-1) == ref).sum()); ar += e - s
        t_ = tgt[s:e]
        nq += float(-logsm(lq)[np.arange(e - s), t_].sum()); nc += float(-logsm(lc)[np.arange(e - s), t_].sum())
        nu += float(-logsm(lu)[np.arange(e - s), t_].sum()); nr += float(-logsm(lf)[np.arange(e - s), t_].sum())
    rows.append(dict(i=i, L=Lc, ag=aq / ar, ac=ac / ar, au=au / ar, nll_q=nq / ar, nll_c=nc / ar, nll_u=nu / ar, nll_f=nr / ar))
    if n % 20 == 0: print('  doc %d/%d t=%.0f' % (n, len(TST), time.time() - t0), flush=True)
rows = [r for r in rows if r]
R = {k: np.array([r[k] for r in rows]) for k in rows[0]}
def sign_p(x):
    k = int((x > 0).sum()); n = len(x)
    if k == 0 or k == n: return 2.0 ** -(n - 1)
    m, sd = n / 2, math.sqrt(n) / 2
    return min(1.0, 2 * 0.5 * math.erfc(abs(k - m) / (sd * math.sqrt(2))))
da_c = R['ac'] - R['ag']; da_u = R['au'] - R['ag']
dn_c = R['nll_c'] - R['nll_q']; dn_u = R['nll_u'] - R['nll_q']
A = dict(mean_da_c=float(da_c.mean()), win_agree=float((da_c > 0).mean()), p_agree=sign_p(da_c), mean_da_u=float(da_u.mean()),
         mean_dn_c=float(dn_c.mean()), win_nll=float((dn_c < 0).mean()), p_nll=sign_p(dn_c), mean_dn_u=float(dn_u.mean()),
         base_agree=float(R['ag'].mean()), base_nll_q=float(R['nll_q'].mean()), base_nll_f=float(R['nll_f'].mean()), ndocs=len(rows))
AGREE_YES = A['mean_da_c'] >= 0.005 and A['p_agree'] < 0.05 and abs(A['mean_da_u']) <= 0.002
NLL_YES = A['mean_dn_c'] <= -0.005 and A['p_nll'] < 0.05 and abs(A['mean_dn_u']) <= 0.002
A['verdict'] = 'YES_INTERVENTION' if (AGREE_YES and NLL_YES) else ('PARTIAL_AGREE_ONLY' if AGREE_YES else ('PARTIAL_NLL_ONLY' if NLL_YES else 'NO'))
print('@@LINE AGREE | base=%.4f d_c=%+.4f (win=%.2f p=%.1e) d_null=%+.4f' % (A['base_agree'], A['mean_da_c'], A['win_agree'], A['p_agree'], A['mean_da_u']), flush=True)
print('@@LINE NLL   | q=%.4f fp=%.4f d_c=%+.4f nat (win=%.2f p=%.1e) d_null=%+.4f' % (A['base_nll_q'], A['base_nll_f'], A['mean_dn_c'], A['win_nll'], A['p_nll'], A['mean_dn_u']), flush=True)
print('@@LINE VERDICT | %s' % A['verdict'], flush=True)
json.dump(A, open('/tmp/bias_nll_holdout.json', 'w'), indent=1)
print('BIAS_NLL_DONE t=%.0f' % (time.time() - t0), flush=True)
