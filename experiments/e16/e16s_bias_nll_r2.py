#!/usr/bin/env python3
"""BIAS-NLL r2 (machine_subrevision='r2-relative-gate.f1', AGENTS п.10).
Тот же пайплайн, что r1 (bias_nll_holdout_r1.json, вердикт NO опубликован и не отменяется),
НОВЫЙ вердикт-слой: относителный гейт против null той же нормы, по каждой ДОКЕ:
  gain_agree_i = (ac_i - ag_i) - (au_i - ag_i) = ac_i - au_i
  gain_nll_i   = (nll_c_i - nll_q_i) - (nll_u_i - nll_q_i) = nll_c_i - nll_u_i
Правило ДО данных:
  REL_AGREE_YES: mean gain_agree >= +0.005 И sign-test p < 0.05;
  REL_NLL_YES:   mean gain_nll   <= -0.005 И sign-test p < 0.05;
  REL_YES_INTERVENTION = оба; REL_PARTIAL_{AGREE,NLL}_ONLY иначе; иначе REL_NO.
Обоснование смены (в публичном доке, не здесь): абсолютный null-гейт r1 |mean d_u|<=0.002 недостижим
ни для какого nonzero-нормного сдвига (сдвиг norm||b|| по построению двигает метрику); относительный
гейт сравнивает НАПРАВЛЕНИЕ b против случайного направления при равной энергии. Оба вердикта
(r1 absolute, r2 relative) остаются опубликованными; машина версионируется.
r1-дефект, который r2 лечит технически: rows не сохранялись -> пересчёт требовал бы прогона; r2 пишет
rows в артефакт (disk-only реанализы будущего больше не требуют ре-прогона).
Метрики/данные/сплит/сид — идентичны r1 (F.npz, D_4_12.npz, CAL=чётные из H, EXCL, seed=7)."""
import json, math, time, subprocess, hashlib, os, sys
import numpy as np
from safetensors import safe_open
from transformers import AutoTokenizer
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from tools.artifact_io import dump_json_atomic

MP = '/data/Qwen/Qwen3.5-0.8B'; N = 1024; EXCL = {14, 37, 3, 21, 44, 51}; BLK = 256
SEED = 7; PEAK_GB = 3.2; MIN_AVAIL_GB = 10.0
SCRIPT = os.path.abspath(__file__)
OUT = 'results/E16s/bias_nll_holdout_r2.json'
t0 = time.time()

def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()

def avail_gb():
    for l in open('/proc/meminfo'):
        if l.startswith('MemAvailable'):
            return int(l.split()[1]) / 1e6
    return 0.0

def logsm(x):
    m = x.max(-1, keepdims=True)
    e = np.exp(x - m)
    return (x - m) - np.log(e.sum(-1, keepdims=True))

# ---------- GATES (п.11d), до данных ----------
rng = np.random.default_rng(SEED)
hg = rng.normal(size=(11, 8)); Wg = rng.normal(size=(500, 8))
assert np.abs(logsm(hg @ Wg.T) - logsm((hg + np.zeros_like(hg)) @ Wg.T)).max() == 0.0, 'G1 тождество'
x = rng.normal(size=(7, 500))
assert np.abs(logsm(x + 3.7) - logsm(x)).max() < 1e-9, 'G2 constant shift'
assert np.argmax(x, -1).tolist() == np.argmax(x + 3.7, -1).tolist(), 'G2b argmax'
# G4 (новая, r2): gain-тождество (ac-ag)-(au-ag) == ac-au на игрушечных рядах
r_g = [dict(ag=0.5, ac=0.6, au=0.4), dict(ag=0.9, ac=0.85, au=0.95)]
g1 = np.array([(r['ac'] - r['ag']) - (r['au'] - r['ag']) for r in r_g])
g2 = np.array([r['ac'] - r['au'] for r in r_g])
assert np.abs(g1 - g2).max() == 0.0 and np.allclose(g2, [0.2, -0.1]), 'G4 gain identity'
print('GATES_OK t=%.0f' % (time.time() - t0), flush=True)

# ---------- пик RAM до загрузки (п.13) ----------
av = avail_gb()
print('@@LINE MEM | avail=%.1fG peak_est=%.1fG' % (av, PEAK_GB), flush=True)
if av < MIN_AVAIL_GB:
    print('FATAL avail %.1f < %.1f' % (av, MIN_AVAIL_GB), flush=True); sys.exit(2)

# ---------- trackio ----------
tr = None
try:
    import trackio
    tr = trackio.init(project='prism', name='exp16s_bias_nll_r2f', group='CPU', config=dict(
        device='cpu', model=MP, revision='r2', script_sha=sha256(SCRIPT), seed=SEED,
        started_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        log=os.environ.get('RUN_ONE_LOG', ''), machine='bias_nll', machine_subrevision='r2-relative-gate.f1'))
except Exception as e:
    print('trackio off:', e, flush=True)

def stage(name, **kw):
    if tr is None: return
    try:
        tr.log(dict(stage=name, stage_s=round(time.time() - t0, 1), step=time.time() - t0, **kw))
    except Exception as e:
        print('trackio log off:', e, flush=True)

status = 'crash'
try:
    stage('setup_start')
    d = json.load(open('data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json'))
    texts = d['texts'][:180]
    zF = np.load('/tmp/dig_r2b/F.npz'); zD = np.load('/tmp/dig_r2b/D_4_12.npz'); ND = len(zF['L'])
    slF = {i: zF['sl%d' % i] for i in range(ND)}; dsl = {i: zD['sl%d' % i] for i in range(ND)}
    H = [i for i in range(ND) if i not in EXCL]
    CAL = [i for j, i in enumerate(sorted(H)) if j % 2 == 0]; TST = [i for j, i in enumerate(sorted(H)) if j % 2]
    Dcal = np.concatenate([dsl[i].astype(np.float64) for i in CAL]); b = Dcal.mean(0); del Dcal
    SF = '/data/Qwen/Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors'
    with safe_open(SF, framework='pt') as f:
        W = f.get_tensor([k for k in f.keys() if 'embed_tokens' in k][0]).float().numpy()
    V = W.shape[0]; wb = b @ W.T
    u = rng.normal(size=N); u = u / np.linalg.norm(u) * np.linalg.norm(b); wu = u @ W.T
    print('@@LINE setup | V=%d ||b||=%.3f cal=%d tst=%d t=%.0f' % (V, np.linalg.norm(b), len(CAL), len(TST), time.time() - t0), flush=True)
    stage('setup_done', V=int(V))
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
        rows.append(dict(i=int(i), L=int(Lc), ag=float(aq / ar), ac=float(ac / ar), au=float(au / ar),
                         nll_q=float(nq / ar), nll_c=float(nc / ar), nll_u=float(nu / ar), nll_f=float(nr / ar)))
        if n % 20 == 0: print('  doc %d/%d t=%.0f' % (n, len(TST), time.time() - t0), flush=True)
    rows = [r for r in rows if r]
    stage('docs_done', ndocs=len(rows))
    R = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    def sign_p(x):
        k = int((x > 0).sum()); n = len(x)
        if k == 0 or k == n: return 2.0 ** -(n - 1)
        m, sd = n / 2, math.sqrt(n) / 2
        return min(1.0, 2 * 0.5 * math.erfc(abs(k - m) / (sd * math.sqrt(2))))
    def se(x): return float(x.std(ddof=1) / math.sqrt(len(x)))
    ga = R['ac'] - R['au']; gn = R['nll_c'] - R['nll_u']
    da_c = R['ac'] - R['ag']; dn_c = R['nll_c'] - R['nll_q']
    A = dict(mean_gain_agree=float(ga.mean()), se_gain_agree=se(ga), win_agree=float((ga > 0).mean()), p_gain_agree=sign_p(ga),
             mean_gain_nll=float(gn.mean()), se_gain_nll=se(gn), win_nll=float((gn < 0).mean()), p_gain_nll=sign_p(gn),
             mean_da_c=float(da_c.mean()), mean_dn_c=float(dn_c.mean()),
             base_agree=float(R['ag'].mean()), base_nll_q=float(R['nll_q'].mean()), base_nll_f=float(R['nll_f'].mean()), ndocs=len(rows))
    REL_AG = A['mean_gain_agree'] >= 0.005 and A['p_gain_agree'] < 0.05
    REL_NL = A['mean_gain_nll'] <= -0.005 and A['p_gain_nll'] < 0.05
    A['verdict_r2'] = ('REL_YES_INTERVENTION' if (REL_AG and REL_NL) else
                       ('REL_PARTIAL_AGREE_ONLY' if REL_AG else
                        ('REL_PARTIAL_NLL_ONLY' if REL_NL else 'REL_NO')))
    try:
        A['verdict_r1_ref'] = json.load(open('results/E16s/bias_nll_holdout_r1.json')).get('verdict')
    except Exception:
        A['verdict_r1_ref'] = 'unreadable'
    print('@@LINE REL-AGREE | gain=%+.4f +-%.4f (win=%.2f p=%.1e)' % (A['mean_gain_agree'], A['se_gain_agree'], A['win_agree'], A['p_gain_agree']), flush=True)
    print('@@LINE REL-NLL   | gain=%+.4f +-%.4f nat (win=%.2f p=%.1e)' % (A['mean_gain_nll'], A['se_gain_nll'], A['win_nll'], A['p_gain_nll']), flush=True)
    print('@@LINE VERDICT r2 | %s (r1=%s)' % (A['verdict_r2'], A['verdict_r1_ref']), flush=True)
    stage('verdict', verdict=A['verdict_r2'])
    gc = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    art = dict(protocol='bias_nll r2 relative-gate', machine='bias_nll', machine_subrevision='r2-relative-gate.f1',
               meta=dict(script=os.path.relpath(SCRIPT), script_sha=sha256(SCRIPT), git_commit=gc,
                         seed=SEED, peak_est_gb=PEAK_GB, started_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())),
               aggregate=A, rows=rows)
    dump_json_atomic(art, OUT)  # сигнатура (obj, path); r2-crash 10.12: был обратный порядок
    print('@@LINE WROTE | %s' % OUT, flush=True)
    status = 'ok'
finally:
    rss = 0.0
    try:
        rss = float(open('/proc/self/status').read().split('VmRSS:')[1].split()[0]) / 1e6
    except Exception:
        pass
    if tr is not None:
        try:
            tr.log(dict(stage='finish', stage_s=round(time.time() - t0, 1), step=time.time() - t0,
                        status=status, finished_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                        peak_rss_gb=round(rss, 2)))
            tr.finish()
        except Exception:
            pass
    print('@@LINE RSS | peak_rss_gb=%.2f status=%s' % (rss, status), flush=True)
    print('BIAS_NLL_R2_DONE' if status == 'ok' else 'BIAS_NLL_R2_CRASH', flush=True)
