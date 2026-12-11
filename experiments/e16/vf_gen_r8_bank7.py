#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vf_gen_r8_bank7.py — машина vf-gen-r8-bank7 (TZ ADDENDUM r8 + r8.1 + r8.2, docs/TZ_V_FACET.md).

Вопрос оператора (13.12): куда будут флиповать q2/q4 (b2blk128/b4blk128) на bank_v7 (51
fp-решаемых предметов) и совпадает ли направление флипов с fp-сид-флипами (temp=0.7, seeds
1..3, 18 нестабильных предметов — prereg-список в TZ).

Машина:
- генератор /data/Qwen/Qwen3.5-0.8B fp32 CPU (та же, на которой измерялись fp-флипы);
- карты fp / b4blk128 / b2blk128 — fake_quant RTN дословно r6 (exec из vf_gen_r6_t4.py);
- генерация greedy, MAX_NEW=64; trunc/loop => предмет НЕВЕРНЫЙ на карте (F2-наследие);
- извлечение P1-правило DOSЛОВНО (exec p1_answer из vf_bank4_profile.py, TZ r8.1 P2-2);
- скоринг извлечённого слова — r6 score() на строке «Ответ: <слово>» (как p1-ветка профиля);
- NLL-2 канал: teacher-forced mean-token NLL gold и fp-сид-ответов на prompt'е (18 предметов).

Провенанс: script_sha + git_commit + bank_sha256 + seeds_artifact_sha256 + machine +
machine_subrevision + peak_est/peak_rss в артефакт. Trackio: exp16s_vf_gen_r8_bank7-r1.
"""
import argparse
import ast
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict

import torch   # P1-2: ДО exec_fns (fake_quant из r6 ссылается на torch в своём NS)

_t0 = time.time()

P = argparse.ArgumentParser()
P.add_argument('--bank', default='data/vfacet/bank_v7_simple.json')
P.add_argument('--seeds-artifact', default='results/E16s/vf_bank7_seeds_profile.json')
P.add_argument('--out', default='results/E16s/vf_gen_r8_bank7.json')
P.add_argument('--model', default='/data/Qwen/Qwen3.5-0.8B')
P.add_argument('--src-r6', default='experiments/e16/vf_gen_r6_t4.py',
               help='откуда exec-ить kвант-машину + скоринг (дословно r6)')
P.add_argument('--src-profile', default='experiments/e16/vf_bank4_profile.py',
               help='откуда exec-ить p1_answer (дословно профиль-скрипт)')
P.add_argument('--limit', type=int, default=0, help='>0: только первые N предметов (смок)')
A = P.parse_args()
if A.limit and A.out == 'results/E16s/vf_gen_r8_bank7.json':
    A.out = '/tmp/vf_r8_smoke_%d.json' % A.limit   # P2-2: смок не перезаписывает артефакт полного рана

# ---------------- фиксированные константы (TZ r8/r8.1/r8.2) ----------------
BANK_SHA256 = '14777d887e5b64cc082082a87a19bd37bb2ff5dbe81b18223b155bb18b568191'
SEEDS_ART_SHA256 = '8ea8586a4c3c7fb33e2cedf95fd47f76a9810e02797001657cb3ea125302e113'
MACHINE = 'vf-gen-r8-bank7'
MACHINE_SUBREV = ('r8.2: PEAK_GB=8.5 (модель fp32 3.3G + orig-копия квантуемых весов ~3.2G + '
                  'overhead ~1.5G + батчи ~0.5G), гейт avail>=10.5G; r8-оценка 5.0 была неверной '
                  '(set_card r6 держит orig — вторая копия, факт из кода машины r6). '
                  'r8.3: stage H HIDMET — метрики ошибок (rel_l2 D_prompt/D_cont + '
                  'margin-flip-rate) на 207 траекториях, описательный, не гейт (TZ r8.3). '
                  'r8.5: correct:=ok в P1-режиме (замер 51/51 trunc=True в seeds-профиле: модель '
                  'не останавливается в one-shot-формате; F2-правило trunc=>неверно вырождалось '
                  'в 0 на fp — TZ r8.5, п.11e)')
RUN_NAME = 'exp16s_vf_gen_r8_bank7-r1'
if A.limit:
    RUN_NAME += '-smoke'   # смок не загрязняет trackio-имя полного рана (G7)
MAX_NEW = 64
GROUP = 128
CARDS = ('fp', 'b4blk128', 'b2blk128')
CARD_BITS = {'b4blk128': 4, 'b2blk128': 2}
PEAK_GB = 8.5
MIN_AVAIL_GB = 10.5
UNSTABLE_18 = [7, 8, 10, 14, 20, 21, 22, 29, 31, 32, 33, 38, 40, 43, 46, 47, 48, 51]

SCRIPT_SHA = hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
try:
    import subprocess as _sp
    GIT_COMMIT = _sp.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True,
                         cwd=os.getcwd()).stdout.strip() or 'no-git'
except Exception:
    GIT_COMMIT = 'no-git'

ART = {'kind': 'vf_gen_r8_bank7', 'machine': MACHINE, 'run': RUN_NAME,
       'meta': {'script': os.path.abspath(__file__), 'script_sha': SCRIPT_SHA,
                'git_commit': GIT_COMMIT,
                'started_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                'model': A.model, 'device': 'cpu', 'seeds': 'none (greedy)',  # P3-7
                'src_r6': A.src_r6, 'src_r6_sha': hashlib.sha256(open(A.src_r6, 'rb').read()).hexdigest(),
                'src_profile': A.src_profile,
                'src_profile_sha': hashlib.sha256(open(A.src_profile, 'rb').read()).hexdigest(),
                'bank': A.bank, 'bank_sha256': BANK_SHA256,
                'seeds_artifact': A.seeds_artifact, 'seeds_artifact_sha256': SEEDS_ART_SHA256,
                'max_new': MAX_NEW, 'cards': list(CARDS), 'group': GROUP,
                'machine_subrevision': MACHINE_SUBREV,
                'peak_est_gb': PEAK_GB, 'min_avail_gb': MIN_AVAIL_GB,
                'extraction_spec': 'P1: exec p1_answer из %s (дословно, TZ r8.1 P2-2); '
                                   'скоринг score(«Ответ: <слово>», gold, gtype) — exec из %s' % (
                                       os.path.basename(A.src_profile), os.path.basename(A.src_r6)),
                'note': ('r8 = r6-машина кванта на bank_v7; rndnorm_b2 вне скоупа (TZ r8); '
                         'судья не используется (однословные/числовые ответы); '
                         'NLL-2 = peer-диагностика оси A, не второй канал Р-правила. '
                         'NLL-2 кандидаты: дедупликация (seed-ответ == gold по fold или уже в списке '
                         'исключается) => <=4 вариантов на предмет (P3-3). '
                         'fla-трюк sys.modules[fla]=None НЕ использовался: CPU-generate работает '
                         'без него в этой версии transformers (seeds-профиль гонялся без него) (P3-5)')}}

TIO = None   # P2-4: ДО memory-гейта (fatal() -> dump() ссылается на TIO)


def sha256_file(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def avail_gb():
    for l in open('/proc/meminfo'):
        if l.startswith('MemAvailable'):
            return int(l.split()[1]) / 1048576.0
    return 0.0


def peak_rss_gb():
    try:
        for l in open('/proc/self/status'):
            if l.startswith('VmHWM'):
                return int(l.split()[1]) / 1048576.0
    except Exception:
        pass
    return -1.0


def dump(tag):
    ART['meta']['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    ART['meta']['duration_s'] = round(time.time() - _t0, 1)
    ART['meta']['tag'] = tag
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
        import artifact_io
        artifact_io.dump_json_atomic(ART, A.out)
    except Exception as E:
        print('@@LINE DUMP_FAIL | %r' % E, flush=True)
        ART['meta']['dump_fail'] = repr(E)   # P3-6: сбой дампа видим в артефакте/логе
    if TIO is not None:
        try:
            TIO.log({'t': round(time.time() - _t0, 1), 'stage': tag,
                     'status': 'crash' if 'FATAL' in tag else 'ok'})
        except Exception:
            pass


def fatal(msg, code=2):
    print('@@LINE FATAL | %s' % msg, flush=True)
    dump('FATAL: ' + msg)
    sys.exit(code)


# ---------------- гейт памяти ДО загрузки (п.13, TZ r8.2) ----------------
av = avail_gb()
print('@@LINE MEM | avail=%.1fG gate=%.1fG' % (av, MIN_AVAIL_GB), flush=True)
if av < MIN_AVAIL_GB:
    fatal('avail %.1fG < гейт %.1fG (PEAK_GB=%.1f + резерв)' % (av, MIN_AVAIL_GB, PEAK_GB))

# ---------------- trackio (отказ trackio не убивает прогон) ----------------
try:
    import trackio
    try:
        TIO = trackio.init(project='prism', name=RUN_NAME, group='CPU', config={
            'started_at': ART['meta']['started_at'], 'device': 'cpu', 'model': A.model,
            'bank': A.bank, 'bank_sha': BANK_SHA256[:16], 'machine': MACHINE,
            'script_sha': SCRIPT_SHA[:16], 'max_new': MAX_NEW, 'revision': 'r1'})
        TIO.log({'t': 0.0, 'stage': 'init'})
    except Exception as E:
        print('@@LINE TRACKIO_INIT_FAIL | %s' % E, flush=True)
        TIO = None
except Exception as E:
    print('@@LINE TRACKIO_OFF | %s' % E, flush=True)

# ---------------- exec ТОЧНЫХ функций (TZ r8 P2-2: exec, не копия) ----------------
def exec_fns(src_path, funcs, consts):
    src = open(src_path, encoding='utf-8').read()
    tree = ast.parse(src)
    picked, picked_c = [], []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in funcs:
            picked.append(ast.get_source_segment(src, n))
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name) and t.id in consts:
                    picked_c.append(ast.get_source_segment(src, n))
    NS = {'re': re, 'math': math, 'torch': torch}   # P1-2: torch в NS (fake_quant)
    exec('\n'.join(picked_c + picked), NS)
    return NS

NS6 = exec_fns(A.src_r6, {'fold', 'answer_line', 'extract', 'score', 'looped',
                          'fake_quant', 'quant_targets'}, {'ANCHOR', 'NUM_RE', 'GROUP'})
fold_x, score_x, looped_x = NS6['fold'], NS6['score'], NS6['looped']
fake_quant_x, quant_targets_x = NS6['fake_quant'], NS6['quant_targets']
print('@@LINE SCORING_EXEC_R6 | fns=7 consts=%s src_sha=%s' % (   # P3-2: 7 функций, не 8
    ['ANCHOR', 'NUM_RE', 'GROUP'], ART['meta']['src_r6_sha'][:16]), flush=True)

NSP = exec_fns(A.src_profile, {'p1_answer'}, {'BOLD_RE', 'THINK_RE', 'PUNCT'})
p1_answer = NSP['p1_answer']
print('@@LINE P1_EXEC | p1_answer from %s src_sha=%s' % (
    os.path.basename(A.src_profile), ART['meta']['src_profile_sha'][:16]), flush=True)

# ---------------- G-P1: known-answer гейт p1_answer (9 случаев, все ИЗМЕРЕННЫЕ) ----------------
# источники: (1-3) /tmp/v6_smoke3.json rows i=1..3 (модель печатает теги think/\/think БЕЗ
# пайпов — hex 3c 74 68 69 6e 6b 3e, замер 13.12); (4-6,9) results/E16s/vf_bank7_seeds_profile.json
# rows (i=1 s0, i=4 s0, i=33 s3); (7-8) синтетические границы правила.
P1_CASES = [
    ('\n\n<think>\n\n</think>\n\n**Птица**\n\n(Птица летает, но не', 'Птица'),   # v6_smoke3 i=1: теги+жирный
    ('\n\n<think>\n\n</think>\n\n**Урок**\n\n(Пояснение: В загадке упомина', 'Урок'),  # v6_smoke3 i=2: метка-жирный
    ('\n\n<think>\n\n</think>\n\nСобаки лают, Никак не достанут.\n(', 'Собаки'),  # v6_smoke3 i=3: без жирного
    (' 7\nВопрос: Сколько дней в неделе?', '7'),                           # seeds i=1 s0: число
    (' да\nВопрос: Снег белый: да', 'да'),                                  # seeds i=6 s0: да/нет (P3-8: было i=4)
    (' не день\nВопрос: Слово наоборот к «', 'не'),                         # seeds i=33 s3: много-слово => первое (ограничение правила, зафиксировано)
    ('6\nПояснение: ...', '6'),                                             # число + метка
    ('снежинка-льдинка кружит', 'снежинка-льдинка'),                         # дефис сохраняется (PUNCT включает '-')
    ('', ''),                                                                # пусто => пусто
]
n_p1 = 0
for raw, exp in P1_CASES:
    got = p1_answer(raw)
    assert got == exp, 'G-P1 FAIL: p1_answer(%r)=%r ожидалось %r' % (raw[:40], got, exp)
    n_p1 += 1
print('@@LINE G-P1 | %d/%d known-answer cases pass' % (n_p1, len(P1_CASES)), flush=True)

# ---------------- G-EXT/FQ: known-answer гейты r6 (копия блока без судейских) ----------------
n_g = 0
_g = [
    (score_x('Ответ: 8', '8', 'num') == (True, False), 'G-ext num'),
    (score_x('Рассуждение.\nОтвет: Париж', 'Париж', 'str') == (True, False), 'G-ext str'),
    (score_x('Рассуждение Ответ: 8', '8', 'num') == (False, True), 'G-ext F2 якорь не в начале строки'),
    (score_x('Думаю, восемь\nОтвет: восемь', '8', 'num') == (False, False), 'G-ext слово != число'),
    (score_x('Всё сложно', '8', 'num') == (False, True), 'G-ext F2 нет якоря'),
    (score_x('Ответ: -2', '-2', 'num') == (True, False), 'G-ext F3 знак'),
    (score_x('Ответ: -2', '2', 'num') == (False, False), 'G-ext F3 -2 != 2'),
    (score_x('Ответ: H2O', 'h2o', 'str') == (True, False), 'G-ext F7 lower'),
    (score_x('Ответ: Лёд', 'лёд', 'str') == (True, False), 'G-fold заглавная'),
    (score_x('Ответ: лед', 'лёд', 'str') == (True, False), 'G-fold ans без ё'),
    (score_x('Ответ: лёд', 'лед', 'str') == (True, False), 'G-fold gold без ё'),
    (looped_x('Это ответ.\nОтвет: тень') is False, 'G-loop норма'),
    (looped_x('Ответ: Ответ: Ответ: Ответ: х') is True, 'G-loop якорный спам'),
    (looped_x('Ход рассуждений.\n' + 'Ответ: 56\n' * 10) is True, 'G-loop строка-повтор'),
]
for ok, name in _g:
    assert ok, name
    n_g += 1
wq = fake_quant_x(torch.arange(256, dtype=torch.float32).reshape(2, 128) - 128, 2, 128)
assert wq.shape == (2, 128), 'G-fq форма'
assert float(wq.abs().max()) <= 128.0 + 1e-4, 'G-fq |wq|<=max|x|'
assert wq[0].unique().numel() <= 7, 'G-fq уровни b=2'
assert not torch.equal(wq, fake_quant_x(torch.arange(256, dtype=torch.float32).reshape(2, 128) - 128, 4, 128)), 'G-fq b=2 != b=4'
try:
    fake_quant_x(torch.zeros(4, 4), 1, 128)
    raise AssertionError('G-fq bits=1 должен упасть')
except AssertionError:
    n_g += 1
print('@@LINE GATES_OK | %d gates (score/loop/fq) + %d P1 before any numbers t=%.0fs' % (
    n_g, n_p1, time.time() - _t0), flush=True)

# ---------------- банк + sha-гейт ----------------
if sha256_file(A.bank) != BANK_SHA256:
    fatal('G-BANK: sha256 банка %s != фиксированного %s' % (sha256_file(A.bank)[:16], BANK_SHA256[:16]))
b = json.load(open(A.bank, encoding='utf-8'))
items = b['items']
if A.limit:
    items = items[:A.limit]
for it in items:
    assert 'prompt' in it and 'gold' in it and 'gtype' in it, 'схема банка неполная: %s' % sorted(it.keys())
ART['meta']['bank_n'] = len(items)
ART['meta']['bank_kind'] = b.get('kind')
print('@@LINE G-BANK | sha=%s n=%d kind=%s' % (BANK_SHA256[:16], len(items), b.get('kind')), flush=True)

# ---------------- seeds-артефакт + sha-гейт + нестабильные ----------------
if sha256_file(A.seeds_artifact) != SEEDS_ART_SHA256:
    fatal('G-SEEDS: sha256 seeds-артефакта != фиксированного')
sart = json.load(open(A.seeds_artifact, encoding='utf-8'))
seed_ans = defaultdict(dict)   # i -> {seed: ans}
seed_okf = defaultdict(dict)
for r in sart['rows']:
    seed_ans[r['i']][r['seed']] = r.get('ans') or ''
    seed_okf[r['i']][r['seed']] = bool(r.get('ok_first'))
unstable = sorted(i for i in seed_okf if any(not seed_okf[i][s] for s in (0, 1, 2, 3)))
assert unstable == UNSTABLE_18, ('G-SEEDS: вычисленные нестабильные %s != prereg-списка %s'
                                 % (unstable, UNSTABLE_18))
print('@@LINE G-SEEDS | sha=%s нестабильных=%d (==prereg 18)' % (SEEDS_ART_SHA256[:16], len(unstable)), flush=True)
ART['unstable_18'] = {str(i): {'gold': '',
                               'answers': {str(s): seed_ans[i].get(s, '') for s in (0, 1, 2, 3)}}
                      for i in UNSTABLE_18}
for it in items:
    if it['i'] in seed_ans and str(it['i']) in ART['unstable_18']:
        ART['unstable_18'][str(it['i'])]['gold'] = it['gold']

# ---------------- модель ----------------
from transformers import AutoModelForCausalLM, AutoTokenizer
print('@@LINE LOAD_BEGIN | %s' % A.model, flush=True)
tk = AutoTokenizer.from_pretrained(A.model)
m = AutoModelForCausalLM.from_pretrained(A.model, torch_dtype=torch.float32)
m.eval()
print('@@LINE LOAD_END | t=%.0fs peak_rss=%.1fG' % (time.time() - _t0, peak_rss_gb()), flush=True)

qtargets = quant_targets_x(m)
orig = {name: p.detach().clone() for name, p in qtargets}
print('@@LINE ORIG_COPY | params=%d peak_rss=%.1fG' % (len(orig), peak_rss_gb()), flush=True)

# токенизируем prompt'ы один раз (P1-3: ДО run_k_gates — K-гейты используют it['_pids'])
for it in items:
    it['_pids'] = tk(it['prompt'])['input_ids']


def set_card(card):
    with torch.no_grad():
        for name, p in qtargets:
            if card == 'fp':
                p.data.copy_(orig[name])
            else:
                p.data.copy_(fake_quant_x(orig[name], CARD_BITS[card], GROUP))


def backbone(ids_list):
    """Один форвард: backbone last_hidden_state (тот же слой, что r6 hidden_pass/mesh-линия)
    + lm_head logits (TZ r8.3)."""
    ids = torch.tensor([ids_list])
    with torch.no_grad():
        trunk = m.model(input_ids=ids, attention_mask=torch.ones(1, len(ids_list),
                        dtype=torch.long), use_cache=False)
    h = trunk.last_hidden_state[0].float()
    lv = m.lm_head(h)
    return h, lv


def backbone_h(ids_list):
    """Только hidden (без logits в памяти): кэш базы ~20MB против ~3GB с logits
    (vocab 151936 x 207 траекторий — поймано само-аудитом ДО запуска, п.13)."""
    ids = torch.tensor([ids_list])
    with torch.no_grad():
        trunk = m.model(input_ids=ids, attention_mask=torch.ones(1, len(ids_list),
                        dtype=torch.long), use_cache=False)
    return trunk.last_hidden_state[0].float()


def seg_metrics(H0, ARGMAX0, Hq, Lq, n_p):
    """(D_prompt, D_cont, FR_prompt, FR_cont) по позициям; cont пусто => None (K3, без NaN).
    P1-5: базовый argmax (ARGMAX0) передаётся из FP-СОСТОЯНИЯ — lm_head входит в
    quant_targets (tie_word_embeddings=True, config.json), и L0, посчитанный после
    set_card(q), был бы квантованным head — не logits_fp из TZ r8.3."""
    rel = torch.norm(Hq - H0, dim=1) / (torch.norm(H0, dim=1) + 1e-12)
    flip = (ARGMAX0 != Lq.argmax(dim=1)).float()
    n = len(rel)
    D_p = float(rel[:n_p].mean()) if n_p else None
    D_c = float(rel[n_p:].mean()) if n > n_p else None
    FR_p = float(flip[:n_p].mean()) if n_p else None
    FR_c = float(flip[n_p:].mean()) if n > n_p else None
    return D_p, D_c, FR_p, FR_c


# ---------------- K-гейты known-answer (TZ r8.3, п.11d; ДО данных) ----------------
def run_k_gates():
    it0 = items[0]
    probe = list(it0['_pids']) + tk.encode(' 7', add_special_tokens=False)   # encode() -> list ids
    set_card('b2blk128')
    H1, L1 = backbone(probe)
    H2, L2 = backbone(probe)
    maxd = float((H1 - H2).abs().max())
    flip_same = float((L1.argmax(dim=1) != L2.argmax(dim=1)).float().mean())
    assert maxd == 0.0, 'K1 FAIL: двойной форвард в одном состоянии не идентичен: %r' % maxd
    assert flip_same == 0.0, 'K1 FAIL: flip-rate на идентичных logits != 0: %r' % flip_same
    D_p, D_c, FR_p, FR_c = seg_metrics(H1, L1.argmax(dim=1), H1.clone(), L1.clone(), len(it0['_pids']))
    assert (D_p is None or abs(D_p) < 1e-12) and (FR_p is None or FR_p == 0.0), 'K2 FAIL: D(self)!=0'
    D_p2, D_c2, FR_p2, FR_c2 = seg_metrics(H1, L1.argmax(dim=1), H1, L1, len(H1))   # n_p == len => cont пуст
    assert D_c2 is None and FR_c2 is None, 'K3 FAIL: пустой cont должен дать None, не NaN'
    set_card('fp')
    print('@@LINE G-K | K1/K2/K3 pass (maxd=%r flip_same=%r)' % (maxd, flip_same), flush=True)
    return 3


run_k_gates()


def gen_item(it):
    ids = torch.tensor([it['_pids']])
    with torch.no_grad():
        out = m.generate(ids, max_new_tokens=MAX_NEW, do_sample=False)
    out_ids = out[0].tolist()   # НАТИВНЫЕ ids (TZ r8.3: без re-encode для fp_g/b4_g/b2_g)
    full = tk.decode(out[0], skip_special_tokens=True)
    n_new = len(out_ids) - len(it['_pids'])
    cont = tk.decode(out[0][len(it['_pids']):], skip_special_tokens=True)
    return full, cont, out_ids, n_new >= MAX_NEW


def nll_of(ans_str, pids):
    """Teacher-forced mean-token NLL (ПОЛОЖИТЕЛЬНАЯ величина: −mean log-prob) строки ans_str,
    conditioned on pids (TZ r8 NLL-2). Пустая строка => None."""
    if not ans_str:
        return None
    aids = tk(ans_str, add_special_tokens=False)['input_ids']
    if not aids:
        return None
    ids = torch.tensor([list(pids) + list(aids)])
    with torch.no_grad():
        out = m(input_ids=ids, use_cache=False)
    lv = out.logits[0].float()
    lp = torch.log_softmax(lv[:-1], dim=-1)
    Pn = len(pids)
    k = len(aids)
    rows = torch.arange(Pn - 1, Pn + k - 1)
    gids = torch.tensor(aids)
    # P1-4: lp[rows, gids] — поэлементно (j-я позиция, j-й токен). Прежний паттерн
    # lp[rows].gather(1, gids.unsqueeze(0)) брал ТОЛЬКО первую строку (верифицировано
    # численно: −0.2077 vs 0.0197 на синтетике) — тот же дефектный паттерн в r6 gold_nll
    # опубликован как ограничение r6-NLL-канала (TZ r8.4).
    sc = float(lp[rows, gids].sum())
    return round(-sc / k, 6)


# ---------------- F8: детерминизм greedy (двойная генерация предмета i=1) ----------------
set_card('fp')
it0 = items[0]
d1, c1, ids1, t1 = gen_item(it0)
d2, c2, ids2, t2 = gen_item(it0)
f8 = (d1 == d2) and (ids1 == ids2)
print('@@LINE F8 | item=%d equal=%s (%.1fs)' % (it0['i'], f8, time.time() - _t0), flush=True)
ART['f8_determinism_ok'] = bool(f8)
if not f8:
    fatal('F8: greedy не детерминирован — ран невалиден (TZ r8)')

rows = []          # per-item per-card
gens = {}          # card -> {i: {ans, ok, trunc, loop, text}}


def score_row(it, cont, full):
    p1a = p1_answer(cont)
    ok, ferr = score_x('Ответ: ' + p1a, it['gold'], it['gtype'])
    lp = looped_x(full)
    return p1a, bool(ok), bool(lp), bool(ferr)


def run_card(card):
    set_card(card)
    gens[card] = {}
    t_c = time.time()
    for k, it in enumerate(items):
        full, cont, out_ids, trunc = gen_item(it)
        ans, ok, lp, ferr = score_row(it, cont, full)
        # TZ r8.5 (замер 51/51 trunc в seeds-профиле): в P1-режиме correct := ok;
        # trunc/loop — свойство формата (модель не останавливается), публикуются, но
        # на correct не влияют. Пустое извлечение (ans='') даёт ok=False автоматически.
        correct = bool(ok)
        gens[card][it['i']] = {'ans': ans, 'ok': bool(ok), 'correct': bool(correct),
                               'trunc': bool(trunc), 'loop': bool(lp), 'ferr': bool(ferr),
                               'cont': cont[:200], 'text': full, 'ids': out_ids}
        rows.append({'i': it['i'], 'card': card, 'gold': it['gold'], 'gtype': it['gtype'],
                     'ans': ans, 'ok': bool(ok), 'correct': bool(correct),
                     'trunc': bool(trunc), 'loop': bool(lp)})
        if (k + 1) % 10 == 0:
            print('@@LINE CARD %s | %d/%d %.0fs' % (card, k + 1, len(items), time.time() - t_c), flush=True)
    n_ok = sum(1 for x in gens[card].values() if x['correct'])
    n_tr = sum(1 for x in gens[card].values() if x['trunc'])
    n_lp = sum(1 for x in gens[card].values() if x['loop'])
    print('@@LINE CARD_DONE %s | correct=%d/%d trunc=%d loop=%d %.0fs peak_rss=%.1fG' % (
        card, n_ok, len(items), n_tr, n_lp, time.time() - t_c, peak_rss_gb()), flush=True)
    # NLL-2 для этой карты (TZ r8): 18 нестабильных, кандидаты = gold + fp-сид-ответы
    nll2 = {}
    for i in UNSTABLE_18:
        if not any(x['i'] == i for x in items):
            continue   # смок (--limit): предмет не в подвыборке
        it = [x for x in items if x['i'] == i][0]
        gold = it['gold']
        cands = [gold]
        for s in (1, 2, 3):
            sa = seed_ans[i].get(s, '')
            if sa and sa not in cands and fold_x(sa) != fold_x(gold):
                cands.append(sa)
        nll2[str(i)] = {}
        for c in cands:
            nll2[str(i)][c] = nll_of(c, it['_pids'])
    ART['nll2'] = ART.get('nll2', {})
    ART['nll2'][card] = nll2
    print('@@LINE NLL2 %s | %d предметов done' % (card, len(nll2)), flush=True)
    ART['rows'] = rows
    ART['gens'] = gens
    dump('card %s done' % card)
    if TIO is not None:
        try:
            TIO.log({'t': round(time.time() - _t0, 1), 'stage': 'card_%s' % card,
                     'correct': n_ok, 'n': len(items)})
        except Exception:
            pass


# ---------------- прогон карт (порядок: fp -> b4 -> b2; fp на исходных весах) ----------------
for card in CARDS:
    run_card(card)

# ---------------- STAGE H: метрики ошибок на траекториях (TZ r8.3, описательный) ----------------
item_by_i = {it['i']: it for it in items}
trajs = []   # (key, ids_list, n_p)
for it in items:
    trajs.append(('fp_g:%d' % it['i'], gens['fp'][it['i']]['ids'], len(it['_pids'])))
    trajs.append(('b4_g:%d' % it['i'], gens['b4blk128'][it['i']]['ids'], len(it['_pids'])))
    trajs.append(('b2_g:%d' % it['i'], gens['b2blk128'][it['i']]['ids'], len(it['_pids'])))
for i in UNSTABLE_18:
    if i not in item_by_i:
        continue   # смок (--limit): предмет не в подвыборке
    it = item_by_i[i]
    for s in (1, 2, 3):
        row = [r for r in sart['rows'] if r['i'] == i and r['seed'] == s][0]
        full_toks = tk.encode(row['text'], add_special_tokens=False)   # encode() -> list ids
        trajs.append(('fp_s%d:%d' % (s, i), full_toks, len(it['_pids'])))
ART['hidmet'] = {'n_trajs': len(trajs),
                 'note': ('fp_g/b4_g/b2_g — нативные token-IDs; fp_s{1,2,3} — реконструированы из '
                          'ТЕКСТА seeds-артефакта (rows[].text): возможный токенизационный дрейф '
                          'при re-encode (честность оси A, TZ r8.3)')}
print('@@LINE HIDMET_BUILD | trajs=%d (%d per-item x 3 карты-источника + %d fp_seed на %d нестабильных)' % (
    len(trajs), len(items), len(trajs) - 3 * len(items),
    len([i for i in UNSTABLE_18 if i in item_by_i])), flush=True)

set_card('fp')
base_cache = {}
base_argmax = {}   # P1-5: fp-argmax кэшируется в FP-СОСТОЯНИИ (lm_head квантуется in-place)
for key, ids_list, n_p in trajs:
    H0 = backbone_h(ids_list)
    base_cache[key] = H0
    with torch.no_grad():
        base_argmax[key] = m.lm_head(H0).argmax(dim=1)
print('@@LINE HIDMET_BASE | fp-базовый кэш hidden %d траекторий (~20MB, без logits — п.13; '
      'fp-argmax кэширован в fp-состоянии — P1-5)' % len(trajs), flush=True)

hidmet_cross = {}
for q in ('b4blk128', 'b2blk128'):
    set_card(q)
    with torch.no_grad():
        for key, ids_list, n_p in trajs:
            Hq = backbone_h(ids_list)
            H0 = base_cache[key]
            Lq = m.lm_head(Hq)
            D_p, D_c, FR_p, FR_c = seg_metrics(H0, base_argmax[key], Hq, Lq, n_p)
            hidmet_cross.setdefault(key, {})[q] = {
                'D_prompt': None if D_p is None else round(D_p, 6),
                'D_cont': None if D_c is None else round(D_c, 6),
                'FR_prompt': None if FR_p is None else round(FR_p, 4),
                'FR_cont': None if FR_c is None else round(FR_c, 4),
                'n_cont': len(ids_list) - n_p}
    set_card('fp')
    print('@@LINE HIDMET_CARD %s | done' % q, flush=True)
if TIO is not None:
    try:
        TIO.log({'t': round(time.time() - _t0, 1), 'stage': 'hidmet', 'n_trajs': len(trajs)})
    except Exception:
        pass
ART['hidmet']['cross'] = hidmet_cross


def q_stats(vals):
    """медиана + [Q1,Q3] (без интерполяции: нижняя/верхняя четверть медианами половин)."""
    if not vals:
        return None
    vs = sorted(vals)
    n = len(vs)
    med = vs[n // 2] if n % 2 else (vs[n // 2 - 1] + vs[n // 2]) / 2.0
    lo = vs[:n // 2]
    hi = vs[(n + 1) // 2:]
    q1 = (lo[len(lo) // 2 - 1] + lo[len(lo) // 2]) / 2.0 if len(lo) % 2 == 0 and lo else (lo[len(lo) // 2] if lo else None)
    q3 = (hi[len(hi) // 2 - 1] + hi[len(hi) // 2]) / 2.0 if len(hi) % 2 == 0 and hi else (hi[len(hi) // 2] if hi else None)
    return {'median': round(med, 6), 'q1': None if q1 is None else round(q1, 6),
            'q3': None if q3 is None else round(q3, 6), 'n': n}


# первичный срез: источник fp_greedy, per item per card
prim = {}
for it in items:
    prim[str(it['i'])] = {}
    for q in ('b4blk128', 'b2blk128'):
        d = hidmet_cross['fp_g:%d' % it['i']][q]
        prim[str(it['i'])][q] = d
ART['hidmet']['primary_fp_greedy'] = prim

# ---------------- анализ (disk-only из строк) ----------------
all_i = [it['i'] for it in items]
S_fp = [i for i in all_i if gens['fp'][i]['correct']]
ART['n_s_fp'] = len(S_fp)
# P2-3: G-FP-info метка (TZ r8) + Q-CLOSURE power-проверка
if len(S_fp) < 20:
    ART['power_status'] = ('UNANSWERABLE(power): |S_fp|=%d < 20; next_step = банк 100 предметов, '
                           'budget = 1 прогон (Q-CLOSURE TZ r8)' % len(S_fp))
    print('@@LINE POWER | %s' % ART['power_status'], flush=True)
elif len(S_fp) < 45:
    ART['meta']['fp_degraded_label'] = 'fp-деградация на CPU-ране (|S_fp|<45, TZ r8 G-FP-info)'
    print('@@LINE G-FP-INFO | %s' % ART['meta']['fp_degraded_label'], flush=True)
# P2-1: популяция Q2-FLIP-AGREE (flip_i по TZ r8 требует i∈S_fp)
ART['meta']['Q2_population'] = ('Q2-FLIP-AGREE считается на 18 нестабильных ∩ S_fp '
                                '(определение flip_i(q) = i∈S_fp ∧ неверно на q; при fp=51/51 '
                                'замере популяция совпадает с 18)')


def binom_p_upper(k, n):
    """P(X >= k), X ~ Binom(n, 0.5) — F5 sign-test."""
    return sum(math.comb(n, j) for j in range(k, n + 1)) / (2.0 ** n)


verdicts = {}
for q in ('b4blk128', 'b2blk128'):
    n_break = sum(1 for i in S_fp if not gens[q][i]['correct'])
    p = binom_p_upper(n_break, len(S_fp))
    verdicts['Q1_' + q] = {'n_break': n_break, 'n_s_fp': len(S_fp), 'binom_p': round(p, 6),
                           'rule': 'F5: sign-test H0=b2 бросает монетку на fp-верных; p<0.05 = YES'}

# Q2-FLIP-AGREE (TZ r8/r8.1): только предметы, где fp верен и карта НЕВЕРНА
agree_stats = {}
for q in ('b4blk128', 'b2blk128'):
    st = {'AGREE': 0, 'QUANT_ONLY': 0, 'items': {}, 'n_flips_on_unstable': 0,
          'n_correct_on_unstable': 0}
    for i in UNSTABLE_18:
        if i not in S_fp:
            continue
        gq = gens[q][i]
        if gq['correct']:
            st['n_correct_on_unstable'] += 1
            continue
        st['n_flips_on_unstable'] += 1
        ans_q = gq['ans']
        seedset = {fold_x(seed_ans[i][s]) for s in (1, 2, 3) if seed_ans[i].get(s, '')}
        if ans_q == '':
            cat = 'QUANT_ONLY'   # r8.1 P2-3: пустое извлечение явно QUANT_ONLY
        elif fold_x(ans_q) in seedset:
            cat = 'AGREE'
        else:
            cat = 'QUANT_ONLY'
        st[cat] += 1
        st['items'][str(i)] = {'ans_q': ans_q, 'cat': cat,
                               'fp_seed_answers': {str(s): seed_ans[i].get(s, '') for s in (0, 1, 2, 3)}}
    agree_stats[q] = st
verdicts['Q2_FLIP_AGREE'] = agree_stats
verdicts['Q2_FLIP_AGREE_status'] = ('SINGLE_METHOD-описательно (одна ось A: текст генерации; '
                                    'NLL-2 = peer-диагностика того же форварда, не второй канал). '
                                    'YES/NO-вердикт «совпадает ли направление» НЕ выносится — '
                                    'ответ = распределение категорий AGREE/QUANT_ONLY (TZ r8.1 P2-4).')

ART['verdicts'] = verdicts

# ---------------- HIDMET: группы + peer-каналы AUC (TZ r8.3; описательно, не гейт) ----------------

def auc_mw(scores, labels):
    """Mann-Whitney AUC со средними рангами на связках; None если чистый класс."""
    pairs = [(sc, lab) for sc, lab in zip(scores, labels) if sc is not None]
    n_pos = sum(1 for _, l in pairs if l == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None, n_pos, n_neg
    sp = sorted(pairs, key=lambda x: x[0])
    R = 0.0
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1][0] == sp[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            if sp[k][1] == 1:
                R += avg_rank
        i = j + 1
    return (R - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg), n_pos, n_neg


SEED_PERM = 20261213


def perm_test(obs, scores, labels, nperm=10000):
    pairs = [(sc, lab) for sc, lab in zip(scores, labels) if sc is not None]
    lab0 = [l for _, l in pairs]
    sc0 = [s for s, _ in pairs]
    obs_dev = abs(obs - 0.5)
    rng = random.Random(SEED_PERM)
    cnt = 0
    for _ in range(nperm):
        lab2 = lab0[:]
        rng.shuffle(lab2)
        a, _, _ = auc_mw(sc0, lab2)
        if a is not None and abs(a - 0.5) >= obs_dev:
            cnt += 1
    return cnt / nperm


stable_i = [i for i in all_i if i not in UNSTABLE_18]
unstable_i = [i for i in all_i if i in UNSTABLE_18]
break_b2_i = [i for i in S_fp if not gens['b2blk128'][i]['correct']]
break_b4_i = [i for i in S_fp if not gens['b4blk128'][i]['correct']]


def vals_of(ids, q, metric, source='fp_g'):
    out = []
    for i in ids:
        d = hidmet_cross.get('%s:%d' % (source, i), {}).get(q, {}).get(metric)
        if d is not None:
            out.append(d)
    return out


hid_groups = {}
rest_b2 = [i for i in S_fp if i not in break_b2_i]   # P3-9: вынесено из цикла по метрикам
rest_b4 = [i for i in S_fp if i not in break_b4_i]
for q in ('b4blk128', 'b2blk128'):
    hid_groups[q] = {}
    for metric in ('D_prompt', 'D_cont', 'FR_prompt', 'FR_cont'):
        hid_groups[q]['stable33_vs_unstable18_%s' % metric] = {
            'stable33': q_stats(vals_of(stable_i, q, metric)),
            'unstable18': q_stats(vals_of(unstable_i, q, metric))}
        hid_groups[q]['break_vs_rest_%s' % metric] = {
            ('break_b2' if q == 'b2blk128' else 'break_b4'): q_stats(vals_of(break_b2_i if q == 'b2blk128' else break_b4_i, q, metric)),
            'rest_S_fp': q_stats(vals_of(rest_b2 if q == 'b2blk128' else rest_b4, q, metric))}
    # D на СОБСТВЕННОЙ ошибочной траектории (source = генерация этой же карты)
    # P1-6: ключи trajs — 'b4_g:%d'/'b2_g:%d' (не '%s_g' с полным именем карты)
    pref = {'b4blk128': 'b4_g', 'b2blk128': 'b2_g'}[q]
    own = [hidmet_cross.get('%s:%d' % (pref, i), {}).get(q, {}).get('D_cont')
           for i in all_i if hidmet_cross.get('%s:%d' % (pref, i), {}).get(q, {}).get('D_cont') is not None]
    own_wrong = [d for i, d in ((i, hidmet_cross.get('%s:%d' % (pref, i), {}).get(q, {}).get('D_cont')) for i in all_i)
                 if d is not None and not gens[q][i]['correct']]
    own_right = [d for i, d in ((i, hidmet_cross.get('%s:%d' % (pref, i), {}).get(q, {}).get('D_cont')) for i in all_i)
                 if d is not None and gens[q][i]['correct']]
    hid_groups[q]['own_traj_D_cont'] = {'all': q_stats(own), 'on_wrong': q_stats(own_wrong),
                                        'on_right': q_stats(own_right)}
ART['hidmet']['groups'] = hid_groups

# Peer-каналы AUC (ОДИН readout-семейство, TZ r8.3: НЕ гейт, статус SINGLE_METHOD-описательно)
peer = {}
for q, break_i in (('b2blk128', break_b2_i), ('b4blk128', break_b4_i)):
    scores = [prim[str(i)][q]['D_cont'] for i in S_fp]
    labels = [1 if i in break_i else 0 for i in S_fp]
    a, n_pos, n_neg = auc_mw(scores, labels)
    entry = {'n_pos': n_pos, 'n_neg': n_neg, 'auc': None if a is None else round(a, 4), 'p': None}
    if a is not None and n_pos >= 5 and n_neg >= 5:
        entry['p'] = round(perm_test(a, scores, labels), 6)
    elif a is not None:
        entry['null_reason'] = 'power: n_pos=%d n_neg=%d < 5' % (n_pos, n_neg)
    peer['AUC_break_%s' % q] = entry
    scores_u = [prim[str(i)][q]['D_cont'] for i in all_i]
    labels_u = [1 if i in UNSTABLE_18 else 0 for i in all_i]
    au, npo, nne = auc_mw(scores_u, labels_u)
    entry2 = {'n_pos': npo, 'n_neg': nne, 'auc': None if au is None else round(au, 4), 'p': None}
    if au is not None and npo >= 5 and nne >= 5:
        entry2['p'] = round(perm_test(au, scores_u, labels_u), 6)
    peer['AUC_unstable18_%s' % q] = entry2
peer['seed_perm'] = SEED_PERM
peer['status'] = ('SINGLE_METHOD-описательно: один readout-семейство (тот же форвард, ось A). '
                  'Альтернатива 1 (длина/рамп) — тест: D_prompt vs D_cont отдельно (в таблице). '
                  'Альтернатива 2 (трудность предмета) — тест: сопоставление с bank_v6 НЕ сделано '
                  '(next_step, если эффект есть). Механизм не утверждается.')
ART['hidmet']['peer_auc'] = peer
print('@@LINE HIDMET_GROUPS | stable33/unstable18/break-таблицы + own-traj в артефакт', flush=True)
for q in ('b2blk128', 'b4blk128'):
    e = peer['AUC_break_%s' % q]
    print('@@LINE HIDMET_AUC | %s -> break: AUC=%s p=%s (n_pos=%d n_neg=%d)' % (
        q, e['auc'], e['p'], e['n_pos'], e['n_neg']), flush=True)
    e2 = peer['AUC_unstable18_%s' % q]
    print('@@LINE HIDMET_AUC | %s -> unstable18: AUC=%s p=%s (n_pos=%d n_neg=%d)' % (
        q, e2['auc'], e2['p'], e2['n_pos'], e2['n_neg']), flush=True)

ART['meta']['peak_rss_gb'] = round(peak_rss_gb(), 1)
dump('final')
print('@@LINE VERDICT | S_fp=%d | b4 break=%s p=%s | b2 break=%s p=%s' % (
    len(S_fp),
    verdicts['Q1_b4blk128']['n_break'], verdicts['Q1_b4blk128']['binom_p'],
    verdicts['Q1_b2blk128']['n_break'], verdicts['Q1_b2blk128']['binom_p']), flush=True)
print('@@LINE AGREE | b4: AGREE=%d QUANT_ONLY=%d (из %d флипов на 18) | b2: AGREE=%d QUANT_ONLY=%d (из %d флипов)' % (
    agree_stats['b4blk128']['AGREE'], agree_stats['b4blk128']['QUANT_ONLY'],
    agree_stats['b4blk128']['n_flips_on_unstable'],
    agree_stats['b2blk128']['AGREE'], agree_stats['b2blk128']['QUANT_ONLY'],
    agree_stats['b2blk128']['n_flips_on_unstable']), flush=True)
print('BANK7_R8_DONE | out=%s' % A.out, flush=True)
if TIO is not None:
    try:
        TIO.log({'t': round(time.time() - _t0, 1), 'stage': 'finished', 'status': 'ok'})
        TIO.finish()
    except Exception:
        pass
