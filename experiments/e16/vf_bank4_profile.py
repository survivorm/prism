#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vf_bank4_profile.py — fp-профиль кандидата банка v4-simple (Qwen3.5-0.8B, CPU, greedy).

Цель (указание оператора 13.12): банк v3 для 0.8B оказался нерешаем (fp acc 0.4675);
сделан банк v4-simple (60 задач: выбор из двух / да-нет / одно слово). ДО freeze и ДО
Kaggle-рана нужно дешёво (п.14) узнать, решает ли его fp на той же модели/машинерии.

ЭТО НЕ ЭКСПЕРИМЕНТ-ВЕРДИКТ: интерпретаций нет, только профиль. Freeze банка — отдельным
шагом после просмотра каждого неверного ответа руками (не молча отбрасывать!).

Провенанс: scoring-функции — exec ТОЧНЫХ фрагментов из vf_gen_r6_t4.py (не копия!).
peak: fp32-веса 0.8B ~3.2G + чанков нет -> PEAK_EST_GB=5.0; гейт avail до загрузки.
trackio: exp42_vf_bank4_profile_r1, step=wall-с, config c sha, finally->status.
"""
import argparse, ast, hashlib, json, math, os, re, sys, time, zlib

P = argparse.ArgumentParser()
P.add_argument('--model', default='/data/Qwen/Qwen3.5-0.8B')
P.add_argument('--bank', default='data/vfacet/bank_v5_oneshot.json')
P.add_argument('--out', default='results/E16s/vf_bank4_profile.json')
P.add_argument('--src', default='experiments/e16/vf_gen_r6_t4.py',
               help='откуда exec-ить scoring-функции (точное соответствие r6-машине)')
P.add_argument('--max-new', type=int, default=12)
P.add_argument('--metric', default='last', choices=['last','first'],
               help='first = первая линия ответа в континуации (one-shot банки); r6-машинное = last')
A = P.parse_args()

RUN_NAME = 'exp42_vf_bank4_profile_r1'
PEAK_EST_GB = 5.0
TIO = None
try:
    import trackio
    _trackio = trackio
except Exception as E:  # трек — не причина падать
    _trackio = None
    print('@@LINE TRACKIO_OFF | %s' % E, flush=True)

_t0 = time.time()
ART = {'kind': 'vf_bank4_profile', 'run': RUN_NAME,
       'meta': {'started_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                'model': A.model, 'bank': A.bank, 'max_new': A.max_new,
                'scoring': 'exec точных функций из %s' % os.path.basename(A.src),
                'script': os.path.abspath(__file__),
                'script_sha': hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest(),
                'src_sha': hashlib.sha256(open(A.src, 'rb').read()).hexdigest()}}


def sha8(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()[:8]


def avail_gb():
    for l in open('/proc/meminfo'):
        if l.startswith('MemAvailable'):
            return int(l.split()[1]) / 1048576.0
    return 0.0


def dump(tag):
    ART['meta']['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    ART['meta']['duration_s'] = round(time.time() - _t0, 1)
    ART['meta']['tag'] = tag
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
        import artifact_io
        artifact_io.dump_json_atomic(ART, A.out)
    except Exception as E:
        print('@@LINE DUMP_FAIL | %s' % E, flush=True)
    if TIO is not None:
        try:
            TIO.log({'t': round(time.time() - _t0, 1), 'duration_s': round(time.time() - _t0, 1),
                     'status': 'crash' if 'FATAL' in tag else 'ok'})
            TIO.finish()
        except Exception:
            pass


def fatal(msg, code=2):
    print('@@LINE FATAL | %s' % msg, flush=True)
    dump('FATAL: ' + msg)
    sys.exit(code)


# ---------- гейт памяти ДО загрузки (п.13) ----------
av = avail_gb()
print('@@LINE MEM | avail=%.1fG need=%.1fG' % (av, PEAK_EST_GB + 3.0), flush=True)
if av < PEAK_EST_GB + 3.0:
    fatal('avail %.1fG < need %.1fG (peak+резерв)' % (av, PEAK_EST_GB + 3.0))

if _trackio is not None:
    try:
        TIO = _trackio.init(project='prism', name=RUN_NAME, group='CPU', config={
            'started_at': ART['meta']['started_at'], 'device': 'cpu', 'model': A.model,
            'bank': A.bank, 'bank_sha': sha8(A.bank), 'src_sha': ART['meta']['src_sha'],
            'script_sha': ART['meta']['script_sha'][:16], 'max_new': A.max_new})
        TIO.log({'t': 0.0, 'stage': 'init'})
    except Exception as E:
        print('@@LINE TRACKIO_INIT_FAIL | %s' % E, flush=True)
        TIO = None

# ---------- exec ТОЧНЫХ scoring-функций из r6-машины ----------
src = open(A.src, encoding='utf-8').read()
tree = ast.parse(src)
need = {'fold', 'answer_line', 'extract', 'score', 'looped'}
picked, consts = [], []
for n in tree.body:
    if isinstance(n, ast.FunctionDef) and n.name in need:
        picked.append(ast.get_source_segment(src, n))
    if isinstance(n, ast.Assign):
        for t in n.targets:
            if isinstance(t, ast.Name) and t.id in ('ANCHOR', 'NUM_RE'):
                consts.append(ast.get_source_segment(src, n))
assert set(need) == {ast.parse(p).body[0].name for p in picked}, 'scoring-функции не найдены все'
NS = {'re': re, 'math': math}
exec('\n'.join(consts + picked), NS)
score, looped, extract = NS['score'], NS['looped'], NS['extract']
fold_x, NUM_RE_X = NS['fold'], NS['NUM_RE']
print('@@LINE SCORING_EXEC | fns=%s consts=%s' % (sorted(need), [c.split('=')[0].strip() for c in consts]), flush=True)

# ---------- банк ----------
try:
    b = json.load(open(A.bank, encoding='utf-8'))
except Exception as E:
    fatal('банк не читается: %s' % E)
items = b['items'] if isinstance(b, dict) else b
# prompt собираем из q по шаблону v3, если поля нет (машина читает it['prompt'])
EX = (b.get('example') or '') if isinstance(b, dict) else ''
TMPL = (b.get('template') or 'Вопрос: {q}\nОтвет:') if isinstance(b, dict) else 'Вопрос: {q}\nОтвет:'
for it in items:
    if 'prompt' not in it:
        it['prompt'] = EX + TMPL.format(q=it['q'])
ART['meta']['prompt_mode'] = ('oneshot' if EX else 'zero') + '|' + TMPL.replace('\n', '\\n')
assert all(('q' in it and 'gold' in it and 'gtype' in it and 'prompt' in it) for it in items), 'схема банка неполная'
ART['meta']['bank_kind'] = b.get('kind') if isinstance(b, dict) else 'list'
ART['meta']['bank_n'] = len(items)
ART['meta']['bank_sha'] = sha8(A.bank)
print('@@LINE BANK | n=%d kind=%r sha=%s' % (len(items), ART['meta']['bank_kind'], ART['meta']['bank_sha']), flush=True)

# ---------- модель ----------
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
print('@@LINE LOAD_BEGIN | %s' % A.model, flush=True)
tk = AutoTokenizer.from_pretrained(A.model)
m = AutoModelForCausalLM.from_pretrained(A.model, torch_dtype=torch.float32)
m.eval()
def peak_rss_gb():
    # Anaconda-python без os.getrusage (проверено) — читаем /proc/self/status VmHWM
    try:
        for l in open('/proc/self/status'):
            if l.startswith('VmHWM'):
                return int(l.split()[1]) / 1048576.0
    except Exception:
        pass
    return -1.0
print('@@LINE LOAD_END | t=%.0fs peak_rss=%.1fG' % (time.time() - _t0, peak_rss_gb()), flush=True)

# F8: детерминизм на первом предмете
it0 = items[0]
def gen(it):
    ids = tk(it['prompt'], return_tensors='pt')['input_ids']
    with torch.no_grad():
        out = m.generate(ids, max_new_tokens=A.max_new, do_sample=False)
    return tk.decode(out[0], skip_special_tokens=True), len(out[0]) - len(ids[0]), tk.decode(out[0][ids.shape[1]:], skip_special_tokens=True)

d1, _n, _c = gen(it0)
d2, _n, _c = gen(it0)
f8 = d1 == d2
print('@@LINE F8 | equal=%s' % f8, flush=True)
if not f8:
    ART['f8'] = False
    fatal('greedy не детерминирован — профиль невалиден', 3)
ART['f8'] = True

# ---------- профиль ----------
rows = []
for k, it in enumerate(items):
    t1 = time.time()
    txt, n_new, cont = gen(it)
    ok, ferr = score(txt, it['gold'], it['gtype'])
    # first-anchor (кандидатное правило r7): первая строка континуации, если она не якорь —
    # ищем первый 'ответ:' в континуации
    cf = None
    ls = [l.strip() for l in cont.splitlines() if l.strip()]
    if ls:
        if not ls[0].lower().startswith(('ответ', 'answer')):
            cf = ls[0]
        else:
            cf = re.sub(r'^ответ\s*[:.]\s*', '', ls[0], flags=re.I)
    ok_f = False
    if cf:
        if it['gtype'] == 'num':
            nums = re.findall(NUM_RE_X, cf)
            ok_f = bool(nums) and nums[-1] == str(it['gold'])
        else:
            ok_f = fold_x(cf) == fold_x(it['gold']) or fold_x(it['gold']) in fold_x(cf)
    lp = looped(txt)
    trunc = n_new >= A.max_new
    ans = extract(txt)
    rows.append({'i': it['i'], 'facet': it.get('facet'), 'gold': it['gold'], 'ok': bool(ok), 'ok_first': bool(ok_f), 'cont': cont[:120],
                 'trunc': bool(trunc), 'loop': bool(lp), 'ferr': bool(ferr), 'ans': ans,
                 'text': txt, 't_s': round(time.time() - t1, 1)})
    if not ok:
        print('@@LINE MISS | %2d g=%r ans=%r tr=%s lp=%s' % (it['i'], str(it['gold'])[:20], str(ans)[:24], trunc, lp), flush=True)
    if TIO is not None and (k + 1) % 5 == 0:
        TIO.log({'t': round(time.time() - _t0, 1), 'done': k + 1, 'ok_so_far': sum(1 for r in rows if r['ok'])})

n = len(rows)
nok = sum(1 for r in rows if r['ok'] and not r['trunc'] and not r['loop'])
acc = nok / n
nok_f = sum(1 for r in rows if r['ok_first'])
acc_f = nok_f / n
ART['acc_first_anchor'] = acc_f
print('@@LINE FIRST_ANCHOR | acc_first=%.4f (%d/%d) vs last=%.4f — правило r7 выбирается по этим числам' % (acc_f, nok_f, n, acc), flush=True)
fac = {}
for r in rows:
    a, b2 = fac.setdefault(r['facet'], [0, 0])
    fac[r['facet']][0] += 1
    fac[r['facet']][1] += 1 if r['ok'] and not r['trunc'] and not r['loop'] else 0
ART['rows'] = rows
ART['acc'] = acc
ART['by_facet'] = {f: '%d/%d' % (v[1], v[0]) for f, v in sorted(fac.items())}
ART['n_trunc'] = sum(1 for r in rows if r['trunc'])
ART['n_loop'] = sum(1 for r in rows if r['loop'])
ART['meta']['peak_rss_gb'] = round(peak_rss_gb(), 2)
ART['meta']['peak_est_gb'] = PEAK_EST_GB
if A.metric == 'first':
    # первичная метрика one-shot-банка: ok_first (trunc/loop не скипаем: при max_new=12 он норма)
    acc = acc_f; nok = nok_f
    ART['acc'] = acc
print('@@LINE PROFILE | metric=%s acc=%.4f (%d/%d) trunc=%d loop=%d | %s' % (
    A.metric, acc, nok, n, ART['n_trunc'], ART['n_loop'], ART['by_facet']), flush=True)
print('@@LINE VERDICT_HINT | %s (freeze решается НЕ по порогу автоматически — ручной просмотр MISS)' % (
    'acc>=0.80: кандидат годен как есть' if acc >= 0.80 else
    'acc<0.80: просмотреть MISS и упростить/починить формулировки'), flush=True)
dump('ok')
print('@@LINE BANK4_PROFILE_DONE | out=%s acc=%.4f' % (A.out, acc), flush=True)
