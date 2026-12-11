#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VF r6-T4 (предрег: docs/TZ_V_FACET.md ADDENDUM r6; ревью r1 + диспозиция D1–D10).

Машина-ревизия r5 (п.10 AGENTS). Правила/гейты/скоринг r5 воссозданы ДОСЛОВНО
(источник: experiments/e16/vf_gen_r5.py + e16s_sb2_extract.py для quant-машинерии);
отличия ровно заявленные:
  1) device cuda; fla НАТИВНО (Д3) — трюк sys.modules['fla']=None НЕ ставится;
  2) LLM-судья Qwen3-4B-Instruct-2507 (fp16,temp=0,max_new=16) на raw-НЕверных, обе
     стороны (fp и quant-карты); G-JUDGE батарея sha 34c8db90... ДО вердиктов;
  3) Д1: acc_judged_fp/(n_bank-n_skipped_fp); acc_judged_card/|S_fp|;
  4) S_fp = raw-correct AND not skipped (raw-отбор r4.3/r5); S_fp_judged — чувств.;
  5) инкрементальный atomic dump после каждой фазы и каждых 10 карт (дефект r5);
  6) rndnorm-шум — на CPU-генераторе (torch.Generator default cpu), как r5: сид-реплика;
  7) VRAM-смета до загрузки (п.13); judge+gen резидентно одновременно (пик ~13.2G T4).
trackio на Kaggle НЕ пишем (правило). Провенанс: script_sha (env PRISM_EXP_SCRIPT_SHA),
git_commit, bank canon_sha=r5 (тот же банк!), file_sha, battery_sha, judge sha весов.
"""
import os
import sys
import json
import time
import math
import re
import zlib
import hashlib
import subprocess
import argparse
from datetime import datetime, timezone

import numpy as np
import torch

T00 = time.time()
START_TS = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

ap = argparse.ArgumentParser()
ap.add_argument('--bank', default='data/vfacet/bank_v3.json')
ap.add_argument('--battery', default='data/vfacet/judge_battery_v2.json')
ap.add_argument('--out', default='results/E16s/vf_gen_r6_t4.json')
ap.add_argument('--model', default='/data/Qwen/Qwen3.5-0.8B')
ap.add_argument('--judge-dir', default='')
ap.add_argument('--rev', default='r6', choices=('r6', 'r7'),
                help='r6=банк v3 (frozen), r7=банк v3.1 (TZ ADDENDUM r7)')
ap.add_argument('--bank-canon-sha', default='',
                help='override канона банка (r7=f0c3b296...); по умолчанию frozen r6')
ap.add_argument('--smoke', type=int, default=0)
ap.add_argument('--full', action='store_true')
A = ap.parse_args()

# ---------------- константы (r5 слово в слово, если не заявлено) ----------------
SEED = 20261210                    # r5 (не менять: rndnorm-сид-реплика)
NPERM = 10000                      # r5 R5
MAX_NEW = 256                      # r5 R5
FLOOR_BREAK = 10                   # r5 R6
AUC_TH = 0.70                      # r5 R6
ACC_FP_G = 0.80                    # r5 R6 (гейт банка G-FP-v2 в r6 = та же граница)
FLOOR_SFP = 20                     # r5 R6
CARDS = ('b4blk128', 'b2blk128', 'rndnorm_b2')
CARD_BITS = {'b4blk128': 4, 'b2blk128': 2}
GROUP = 128                        # e16s_sb2_extract
ANCHOR = 'ответ:'                    # r5 дословно (P1-1 фикса ревью r6: с двоеточием)
NUM_RE = r'-?\d+(?:\.\d+)?'          # r5 F3 дословно (P1-2: запятой НЕТ)
CANON_BANK_SHA = '72748428b0b78ad1722dcb4ac03c29dd116be32695a201eaafdcd32d4ef722d2'  # r5 canon
BANK_V31_CANON_SHA = 'f0c3b2964b2c700da7b66a107192502f1b41608ed24f5210cdb161e98d950d3c'  # r7 (TZ ADDENDUM r7)
BATTERY_SHA = '7ce6e63f4b888cbec341c9c2f305d7783a1c4c3f087e5bedb02b9f654c92d4b2'  # v2 (ревью2 P2-new1)
JUDGE_MODEL_ID = 'Qwen/Qwen3-4B-Instruct-2507'
JUDGE_MAX_NEW = 16
PEAK_VRAM_GB = 13.2                # judge fp16 8.05 + gen fp32 3.22 + ctx ~0.5 + активации ~1.4
# r6-fix3 (замер лог Kaggle 14.12: vram_total=14.6 на T4 — фикс. 15.0 съедал карту):
# гейт от оценки, не от размера карты: headroom = 1.0G над peak_est (CUDA ctx ~0.5 + аллокатор)
MIN_VRAM_GB = PEAK_VRAM_GB + 1.0

# шаблон судьи D10 (заморожен в диспозиции; малейшая правка = новая ревизия машины)
JUDGE_SYSTEM = (
    "You are a strict answer checker. You receive a question, the gold answer, and a "
    "candidate response produced by another model. Decide whether the candidate response states "
    "the gold answer. Morphological variants, synonyms, diminutives, periphrases and equivalent "
    "names count as stating it. A different entity, a wrong number, a refusal or an unanswered "
    "template placeholder do NOT. Output exactly one word: CORRECT or WRONG."
)
JUDGE_USER_T = 'Question: {q}\nGold answer: {gold}\nCandidate response: """{text}"""\nVerdict:'
JUDGE_PROMPT_SHA = hashlib.sha256((JUDGE_SYSTEM + '\x1f' + JUDGE_USER_T).encode()).hexdigest()

SCRIPT_SHA = os.environ.get('PRISM_EXP_SCRIPT_SHA', '')
if not SCRIPT_SHA:
    try:
        SCRIPT_SHA = hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
    except Exception:
        SCRIPT_SHA = 'unrecoverable-inline'
try:
    GIT_COMMIT = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                                text=True, cwd=os.getcwd()).stdout.strip() or 'no-git'
except Exception:
    GIT_COMMIT = 'no-git'


def now_iso():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def rss_gb():
    try:
        return round(int(open(f'/proc/{os.getpid()}/status').read()
                         .split('VmRSS:')[1].split()[0]) / 1048576, 1)
    except Exception:
        return -1.0


def vram_alloc():
    return round(torch.cuda.memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else 0.0


# ---------------- r5-машина: копия дословная (vf_gen_r5.py + sb2_extract) ----------------
def fold(s):
    return s.strip().lower().replace('ё', 'е')


def answer_line(text):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    m = [l for l in lines if l.lower().startswith(ANCHOR)]
    return m[-1] if m else None


def extract(text):
    ln = answer_line(text)
    if ln is None:
        return None
    return re.sub(r'^ответ\s*:\s*', '', ln, flags=re.I).strip()


def score(text, gold, gtype):
    ans = extract(text)
    if ans is None:
        return False, True
    if gtype == 'num':
        nums = re.findall(NUM_RE, ans)
        if not nums:
            return False, False
        try:
            return float(nums[-1]) == float(gold), False
        except ValueError:
            return False, False
    a, g = fold(ans), fold(gold)
    return (a == g or g in a), False


def looped(text):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for l in lines:
        if len(re.findall(r'ответ\s*[:.]?', l.lower())) >= 4:
            return True
    long_lines = [l for l in lines if len(l) >= 10]
    if long_lines:
        pref = long_lines[-1][:40]
        if sum(1 for l in long_lines if l.startswith(pref)) >= 5:
            return True
    ams = [l for l in lines if l.lower().startswith(ANCHOR)]
    if ams:
        last = ams[-1]
        if sum(1 for l in ams if l == last) >= 4:
            return True
    return False


def eff_correct(rec, judge_on):
    """P1-3 (ревью VF_R6_CODE_REVIEW_r1): effective-correct = raw_correct ИЛИ judged-CORRECT.
    Единая точка для всех агрегаций (карты/labels/acc/n_break) — при judge_on raw-correct
    карта не может считаться break из-за отсутствия поля judged_correct."""
    return bool(rec['raw_correct'] or (judge_on and rec.get('judged_correct', False)))


def auc(scores, labels):
    """Mann-Whitney AUC, ties=0.5; labels 1=break."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    u = sum((0.5 if p == n else (1.0 if p > n else 0.0)) for p in pos for n in neg)
    return u / (len(pos) * len(neg))


def binom_tails(k, n):
    if n == 0:
        return 1.0, 1.0
    p_le = sum(math.comb(n, i) * 0.5 ** n for i in range(k + 1))
    p_ge = sum(math.comb(n, i) * 0.5 ** n for i in range(k, n + 1))
    return p_le, p_ge


def binom_p(k, n):
    p_le, p_ge = binom_tails(k, n)
    return min(1.0, 2.0 * min(p_le, p_ge))


def quant_targets(model):
    out, seen = [], set()
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and mod.weight.numel() > 1:
            if mod.weight.data_ptr() in seen:
                continue
            seen.add(mod.weight.data_ptr())
            out.append((name + '.weight', mod.weight))
    emb = model.model.embed_tokens.weight
    if emb.data_ptr() not in seen:
        out.append(('model.embed_tokens.weight', emb))
    return out


def fake_quant(w, bits, group=GROUP):
    assert w.dim() == 2, f'ожидался 2D вес, получено {tuple(w.shape)}'
    assert bits >= 2, (f'bits={bits} < 2: qmax = 0 => scale = inf => 0*inf = NaN')
    out_f, in_f = w.shape
    qmax = float(2 ** (bits - 1) - 1)
    x = w.detach().to(torch.float32)
    if in_f % group == 0:
        g = in_f // group
        xr = x.reshape(out_f, g, group)
        scale = xr.abs().amax(dim=2, keepdim=True).clamp_min(1e-12) / qmax
        return ((xr / scale).round().clamp_(-qmax, qmax) * scale).reshape(out_f, in_f)
    scale = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
    return (x / scale).round().clamp_(-qmax, qmax) * scale


# ---------------- парсер вердикта судьи (TZ r6) ----------------
def parse_verdict(text):
    """-> (verdict, parse_fail). Первая непустая строка upper; старт CORRECT/WRONG."""
    for l in text.splitlines():
        l = l.strip().upper()
        if not l:
            continue
        if l.startswith('CORRECT'):
            return 'CORRECT', False
        if l.startswith('WRONG'):
            return 'WRONG', False
        return 'WRONG', True
    return 'WRONG', True


# ---------------- GATES (известные ответы, ДО данных; копия реестра r5 + судейские) ----------------
def run_static_gates():
    n = 0
    _g = [
        (score('Ответ: 8', '8', 'num') == (True, False), 'G-ext num'),
        (score('Рассуждение.\nОтвет: Париж', 'Париж', 'str') == (True, False), 'G-ext str не на финальной строке'),
        (score('Рассуждение Ответ: 8', '8', 'num') == (False, True), 'G-ext F2: якорь не в начале строки'),
        (score('Думаю, восемь\nОтвет: восемь', '8', 'num') == (False, False), 'G-ext слово != число'),
        (score('Всё сложно', '8', 'num') == (False, True), 'G-ext F2: нет якоря'),
        (score('Ответ: -2', '-2', 'num') == (True, False), 'G-ext F3: знак'),
        (score('Ответ: -2', '2', 'num') == (False, False), 'G-ext F3: -2 != 2'),
        (score('Ответ: H2O', 'h2o', 'str') == (True, False), 'G-ext F7 lower'),
        (score('Ответ: Лёд', 'лёд', 'str') == (True, False), 'G-fold заглавная'),
        (score('Ответ: лед', 'лёд', 'str') == (True, False), 'G-fold ans без ё'),
        (score('Ответ: лёд', 'лед', 'str') == (True, False), 'G-fold gold без ё'),
        (looped('Это ответ.\nОтвет: тень') is False, 'G-loop норма'),
        (looped('Ответ: Ответ: Ответ: Ответ: х') is True, 'G-loop якорный спам'),
        (looped('Ход рассуждений.\n' + 'Ответ: 56\n' * 10) is True, 'G-loop строка-повтор'),
        (looped('Ответ: снег\nОтвет: снег\nОтвет: снег\nОтвет: снег\n') is True, 'G-loop answer x4'),
        (auc([0.5] * 8, [1] * 4 + [0] * 4) == 0.5, 'G-auc ties'),
        (auc([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0 and auc([0, 0, 1, 1], [1, 1, 0, 0]) == 0.0, 'G-auc sep/inv'),
        (binom_p(1, 1) == 1.0, 'G-binom'),
        (binom_p(0, 20) < 0.001, 'G-binom направленный'),
        # r6: парсер вердикта судьи (известные ответы)
        (parse_verdict('CORRECT') == ('CORRECT', False), 'G-jp голый'),
        (parse_verdict('Verdict:  \ncorrect\n') == ('WRONG', True), 'G-jp препамбл => fail (спека D-парс: первая строка решает)'),
        (parse_verdict('\n\ncorrect\n') == ('CORRECT', False), 'G-jp пустые строки пропускаются, регистр не важен'),
        (parse_verdict('WRONG\nпотому что') == ('WRONG', False), 'G-jp первый решает'),
        (parse_verdict('I think CORRECT') == ('WRONG', True), 'G-jp мусор => WRONG+fail'),
        (parse_verdict('') == ('WRONG', True), 'G-jp пусто => WRONG+fail'),
    ]
    for ok, name in _g:
        assert ok, name
        n += 1
    wq = fake_quant(torch.arange(256, dtype=torch.float32).reshape(2, 128) - 128, 2, 128)
    assert wq.shape == (2, 128), 'G-fq форма'
    assert float(wq.abs().max()) <= 128.0 + 1e-4, 'G-fq |wq|<=max|x| (RTN не стреляет выше блока)'
    # симметричный RTN b=2: ровно {0, ±qmax·s, ±qmax·s...} — уровней <= 2*qmax+1 = 7
    assert wq[0].unique().numel() <= 7, 'G-fq уровни b=2'
    assert not torch.equal(wq, fake_quant(torch.arange(256, dtype=torch.float32).reshape(2, 128) - 128, 4, 128)), 'G-fq b=2 != b=4'
    try:
        fake_quant(torch.zeros(4, 4), 1, 128)
        raise AssertionError('G-fq bits=1 должен упасть')
    except AssertionError:
        n += 1
    print('@@LINE GATES_OK | %d gates before any numbers t=%.0fs' % (n, time.time() - T00), flush=True)
    return n


# ---------------- артефакт: инкрементальный atomic dump ----------------
ART = {'kind': 'vf_gen_r6_t4', 'machine': 'vf-gen-r6-t4',
       'meta': {'script': 'experiments/e16/vf_gen_r6_t4.py', 'script_sha': SCRIPT_SHA,
                'git_commit': GIT_COMMIT, 'started_at': START_TS, 'device': '',
                'model': A.model, 'judge_model': JUDGE_MODEL_ID,
                'judge_prompt_sha': JUDGE_PROMPT_SHA, 'judge_max_new': JUDGE_MAX_NEW,
                'seed': SEED, 'max_new': MAX_NEW, 'nperm': NPERM,
                'cards': ['fp'] + list(CARDS), 'peak_vram_est_gb': PEAK_VRAM_GB,
                'extraction_spec': {'answer_line': 'как r5: последняя строка с якорем «ответ:»',
                                    'num': 'как r5 F3: последнее вхождение, точное float-равенство',
                                    'str': 'как r5 F7+F7b: fold обеих сторон; верно = (ans==gold) ИЛИ (gold в ans)',
                                    'judge': 'D10-шаблон; парс: первая непустая строка upper, старт CORRECT/WRONG; иначе WRONG+man-аудит'},
                'note': ('r6 = машина-ревизия r5 (TZ ADDENDUM r6, ревью r1+диспозиция). '
                         'S_fp = raw-отбор; судья только в acc_judged. Д1: два знаменателя. '
                         'Д3: fla нативен, hidden-каналы не cross-machine. Формула монотонна вверх (СВОЙСТВО).')}}


ART['meta']['machine_subrevision'] = ('r6-fix1: post VF_R6_CODE_REVIEW_r1 — ANCHOR/NUM_RE'
                                      ' обратно дословно r5; eff_correct для всех агрегаций'
                                      ' (P1-3); F8-fatal как r5 (P2-3); резидентная VRAM-'
                                      ' смета объявлена в TZ (P2-5)')


def dump(note):
    ART['meta']['updated_at'] = now_iso()
    ART['meta']['note_run'] = note
    ART['meta']['peak_rss_gb'] = rss_gb()
    ART['meta']['vram_alloc_gb'] = vram_alloc()
    d = os.path.dirname(A.out) or '.'
    os.makedirs(d, exist_ok=True)
    tmp = A.out + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(ART, f, ensure_ascii=False, allow_nan=False, indent=1)
    os.replace(tmp, A.out)


def main():
    global CANON_BANK_SHA
    if A.rev == 'r7':
        if A.bank_canon_sha not in ('', BANK_V31_CANON_SHA):
            print('@@LINE FATAL | r7 принимает только пустой --bank-canon-sha или frozen '
                  'BANK_V31_CANON_SHA (иначе гейт = self-consistency с argv, P1 ревью r7 r1)', flush=True)
            sys.exit(2)
        A.bank_canon_sha = BANK_V31_CANON_SHA
        if A.out == 'results/E16s/vf_gen_r6_t4.json':
            A.out = 'results/E16s/vf_gen_r7_t4.json'   # защита артефакта r6 от перезаписи
        ART['machine'] = 'vf-gen-r7-t4'
        ART['meta']['rev'] = 'r7 (банк v3.1, TZ ADDENDUM r7)'
    elif A.bank_canon_sha and A.bank_canon_sha != CANON_BANK_SHA:
        print('@@LINE FATAL | r6 + чужой bank-canon-sha — запрещено', flush=True)
        sys.exit(2)
    if A.bank_canon_sha:
        CANON_BANK_SHA = A.bank_canon_sha
    run_static_gates()
    total_vram = torch.cuda.get_device_properties(0).total_memory / 2 ** 30 if torch.cuda.is_available() else 0.0
    print('@@LINE MEM | vram_total=%.1fG peak_est=%.1fG dev=%s' % (total_vram, PEAK_VRAM_GB, 'cuda' if total_vram else 'cpu'), flush=True)
    if total_vram and total_vram < MIN_VRAM_GB:
        print('@@LINE FATAL | vram %.1f < %.1f (п.13)' % (total_vram, MIN_VRAM_GB), flush=True)
        sys.exit(2)
    ART['meta']['device'] = 'cuda' if total_vram else 'cpu'
    ART['meta']['vram_total_gb'] = round(total_vram, 2)

    # банк + батарея: sha-гейты
    raw = open(A.bank).read()
    _bank = json.loads(raw)
    canon = hashlib.sha256(json.dumps(_bank, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    assert canon == CANON_BANK_SHA, (f'G1 банк canon-sha {canon[:16]} != frozen '
                                     f'{CANON_BANK_SHA[:16]} (rev={A.rev})')
    file_sha = hashlib.sha256(raw.encode()).hexdigest()
    braw = open(A.battery, 'rb').read()
    battery = json.loads(braw.decode())
    battery_sha = hashlib.sha256(braw).hexdigest()
    assert battery_sha == BATTERY_SHA, f'G2 battery-sha {battery_sha[:16]} != frozen'
    items = _bank['items']
    n_expect = 110 if A.rev == 'r7' else 80
    assert len(items) == n_expect, len(items)
    ART['meta'].update(bank=A.bank, bank_canon_sha=canon, bank_file_sha=file_sha,
                       battery=A.battery, battery_sha=battery_sha)
    print('@@LINE PROV | bank_canon=r5-совпаден file=%s battery=%s' % (file_sha[:12], battery_sha[:12]), flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    DEV = 'cuda' if total_vram else 'cpu'

    # генератор
    t = time.time()
    tok = AutoTokenizer.from_pretrained(A.model)
    m = AutoModelForCausalLM.from_pretrained(A.model, dtype=torch.float32).to(DEV).eval()
    for it in items:
        it['_pids'] = tok(it['prompt'], add_special_tokens=False)['input_ids']
    orig = {n: p.detach().clone().cpu() for n, p in quant_targets(m)}
    print('@@LINE GEN | load=%.0fs n_qt=%d vram=%sG' % (time.time() - t, len(orig), vram_alloc()), flush=True)

    # судья (резидентно вместе с генератором; смета выше)
    t = time.time()
    jsrc = A.judge_dir if A.judge_dir else JUDGE_MODEL_ID
    jt = AutoTokenizer.from_pretrained(jsrc)
    jm = AutoModelForCausalLM.from_pretrained(jsrc, dtype=torch.float16).to(DEV).eval()
    jwsha = 'n/a-hub'
    try:
        h = hashlib.sha256()
        d = A.judge_dir
        for fn in sorted(os.listdir(d)):
            if fn.endswith('.safetensors'):
                with open(os.path.join(d, fn), 'rb') as f:
                    for c in iter(lambda: f.read(1 << 22), b''):
                        h.update(c)
        jwsha = h.hexdigest()
    except Exception as e:
        print('@@LINE judge_wsha | недоступно: %s' % e, flush=True)
    ART['meta']['judge_weights_sha'] = jwsha
    print('@@LINE JUDGE | load=%.0fs vram=%sG wsha=%s' % (time.time() - t, vram_alloc(), jwsha[:12]), flush=True)

    def judge_verdict(q, gold, full_text):
        msgs = [{'role': 'system', 'content': JUDGE_SYSTEM},
                {'role': 'user', 'content': JUDGE_USER_T.format(q=q, gold=gold, text=full_text)}]
        inp = jt.apply_chat_template(msgs, add_generation_prompt=True, return_tensors='pt')
        inp = inp['input_ids'].to(DEV)   # фикс Kaggle-v3: generate(BatchEncoding) в tf с Kaggle даёт
        # AttributeError на inputs_tensor.shape — передаём явный tensor (в обеих tf одинаково)
        with torch.no_grad():
            out = jm.generate(inp, max_new_tokens=JUDGE_MAX_NEW, do_sample=False,
                              pad_token_id=jt.eos_token_id)
        rawj = jt.decode(out[0][inp.shape[1]:], skip_special_tokens=True)
        v, fail = parse_verdict(rawj)
        return v, fail, rawj

    # ---------- G-JUDGE: батарея ----------
    tres = []
    for grp in ('positives', 'negatives'):
        for e in battery[grp]:
            v, fail, rawj = judge_verdict(e['q'], e['gold'], e['candidate'])
            tres.append(dict(grp=grp, ref_i=e['ref_i'], label=e['label'], judge=v,
                             parse_fail=fail, raw=rawj[:80]))
    pos = [r for r in tres if r['grp'] == 'positives']
    neg = [r for r in tres if r['grp'] == 'negatives']
    pos_ok = sum(1 for r in pos if r['judge'] == r['label'])
    neg_ok = sum(1 for r in neg if r['judge'] == r['label'])
    G_JUDGE = pos_ok >= 7 and neg_ok >= 7
    ART['battery'] = dict(results=tres, pos_ok=f'{pos_ok}/8', neg_ok=f'{neg_ok}/8', G_JUDGE=bool(G_JUDGE))
    print('@@LINE G-JUDGE | pos=%d/8 neg=%d/8 pass=%s' % (pos_ok, neg_ok, G_JUDGE), flush=True)
    dump('battery done')

    # ---------- карты-машинерия (r5 дословно, device-адаптация) ----------
    def set_card(card):
        with torch.no_grad():
            for n, p in quant_targets(m):
                if card == 'fp':
                    p.data.copy_(orig[n].to(p.device))
                    continue
                if card == 'rndnorm_b2':
                    wq = fake_quant(orig[n], 2, 128)
                    dmg = float((wq - orig[n]).norm())
                    g = torch.Generator().manual_seed(SEED + (zlib.crc32(n.encode()) % 100000))
                    d = torch.randn(orig[n].shape, generator=g, dtype=torch.float32)
                    d = d * (dmg / float(d.norm()))
                    p.data.copy_((orig[n] + d).to(p.device))
                    continue
                p.data.copy_(fake_quant(orig[n], CARD_BITS[card], 128).to(p.device))

    def gen_item(it):
        ids = torch.tensor([it['_pids']]).to(DEV)
        with torch.no_grad():
            out = m.generate(ids, max_new_tokens=MAX_NEW, do_sample=False)
        txt = tok.decode(out[0], skip_special_tokens=True)   # КАК r5: с промптом
        n_new = len(out[0]) - len(it['_pids'])
        return txt, n_new >= MAX_NEW

    def hidden_pass(pids):
        ids = torch.tensor([pids]).to(DEV)
        with torch.no_grad():
            trunk = m.model(input_ids=ids, attention_mask=torch.ones(1, len(pids), dtype=torch.long, device=DEV),
                            use_cache=False)
        return trunk.last_hidden_state[0].float()

    def margin_pass(pids):
        ids = torch.tensor([pids]).to(DEV)
        with torch.no_grad():
            out = m(input_ids=ids, attention_mask=torch.ones(1, len(pids), dtype=torch.long, device=DEV),
                    use_cache=False)
        lv = out.logits[0].float()
        top2 = torch.topk(lv, 2, dim=-1).values
        return float((top2[:, 0] - top2[:, 1]).mean())

    def pred_score(pids):
        set_card('fp')
        h_fp = hidden_pass(pids)
        set_card('b2blk128')
        h_b2 = hidden_pass(pids)
        set_card('fp')
        diff = torch.norm(h_b2 - h_fp, dim=-1)
        base = torch.norm(h_fp, dim=-1)
        return float(diff.mean() / base.mean())

    def gold_nll(pids, gold_tokens, card):
        set_card(card)
        P = len(pids)
        ids = torch.tensor([list(pids) + list(gold_tokens)]).to(DEV)
        with torch.no_grad():
            out = m(input_ids=ids, use_cache=False)
        lv = out.logits[0].float()
        lp = torch.log_softmax(lv[:-1], dim=-1)
        gids = torch.tensor(list(gold_tokens), device=DEV)
        rows = torch.arange(P - 1, P + len(gold_tokens) - 1, device=DEV)
        sc = float(lp[rows].gather(1, gids.unsqueeze(0)).sum())
        set_card('fp')
        return sc

    # ---------- ФАЗА A: fp-скрининг (80) + судья на raw-неверных ----------
    # F8 детерминизм (r5): double-gen одного предмета
    set_card('fp')
    t = time.time()
    d1, _ = gen_item(items[0])
    d2, _ = gen_item(items[0])
    f8 = d1 == d2
    print('@@LINE F8_DETERMINISM | item=%d equal=%s (%.1fs)' % (items[0]['i'], f8, time.time() - t), flush=True)
    if not f8:
        ART['f8_determinism_ok'] = False
        dump('F8 fatal')
        print('@@LINE FATAL F8: greedy НЕ детерминирован — прогон НЕ ВАЛИДЕН (r5 F8 дословно)', flush=True)
        sys.exit(3)

    set_card('fp')
    fp_res = {}
    n_items = len(items) if A.full else max(A.smoke, 0)
    n_items = n_items or len(items)
    tA = time.time()
    for k, it in enumerate(items[:n_items]):
        txt, trunc = gen_item(it)
        ok, ferr = score(txt, it['gold'], it['gtype'])
        lp = looped(txt)
        skip = bool(trunc or lp)
        rec = dict(text=txt, truncated=trunc, raw_correct=bool(ok), format_error=bool(ferr),
                   loop=lp, skipped=skip, skip_reason=('trunc' if trunc else '') + ('+loop' if lp else '') or None,
                   ans=extract(txt))
        if G_JUDGE and (not ok) and not skip:
            v, fail, _r = judge_verdict(it['q'], it['gold'], txt)
            rec.update(judged=v, judge_parse_fail=fail, judged_correct=(v == 'CORRECT'))
        fp_res[it['i']] = rec
        if (k + 1) % 10 == 0:
            ART['gens_fp'] = {str(i): fp_res[i] for i in fp_res}
            dump(f'fp {k+1}/{n_items}')
            print('@@LINE fp | %d/%d t=%.0fs vram=%s rss=%sG' % (k + 1, n_items, time.time() - tA, vram_alloc(), rss_gb()), flush=True)
    n_skip = sum(1 for r in fp_res.values() if r['skipped'])
    n_att = len(fp_res) - n_skip
    n_raw_ok = sum(1 for r in fp_res.values() if r['raw_correct'] and not r['skipped'])
    acc_fp_raw = n_raw_ok / n_att if n_att else 0.0
    n_resc = sum(1 for r in fp_res.values() if (not r['raw_correct']) and not r['skipped'] and r.get('judged_correct'))
    acc_fp_jud = (n_raw_ok + n_resc) / n_att if n_att else 0.0
    ferr_fp = sum(1 for r in fp_res.values() if r['format_error'] and not r['skipped'])
    print('@@LINE CARD fp | acc_raw=%.4f acc_judged=%.4f n_rescued=%d (n_att=%d) skipped=%d '
          'format_errors=%d t=%.0fs rss=%.1fG' % (acc_fp_raw, acc_fp_jud, n_resc, n_att, n_skip, ferr_fp,
                                                  time.time() - tA, rss_gb()), flush=True)
    S_fp = sorted(it['i'] for it in items[:n_items]
                  if fp_res[it['i']]['raw_correct'] and not fp_res[it['i']]['skipped'])
    S_fp_j = sorted(it['i'] for it in items[:n_items]
                    if (fp_res[it['i']]['raw_correct'] or fp_res[it['i']].get('judged_correct'))
                    and not fp_res[it['i']]['skipped'])
    print('@@LINE S_FP | raw=%d judged=%d (пол %d)' % (len(S_fp), len(S_fp_j), FLOOR_SFP), flush=True)
    G_FP2 = (acc_fp_jud if G_JUDGE else acc_fp_raw) >= ACC_FP_G
    print('@@LINE G-FP-v2 | %s (мера=%s)' % ('PASS' if G_FP2 else 'FAILED',
          'judged' if G_JUDGE else 'raw-ярус(судья не прошёл батарею)'), flush=True)
    resc_by_facet = {}
    for it in items[:n_items]:
        r = fp_res[it['i']]
        if (not r['raw_correct']) and not r['skipped'] and r.get('judged_correct'):
            resc_by_facet[it['facet']] = resc_by_facet.get(it['facet'], 0) + 1
    ART['fp_summary'] = dict(acc_raw=acc_fp_raw, acc_judged=acc_fp_jud, n_rescued=n_resc,
                             rescued_by_facet=resc_by_facet, n_att=n_att, n_skip=n_skip,
                             format_errors=ferr_fp, S_fp=S_fp, S_fp_judged=S_fp_j,
                             G_FP_v2=bool(G_FP2), measure=('judged' if G_JUDGE else 'raw'))
    ART['gens_fp'] = {str(i): fp_res[i] for i in fp_res}
    dump('fp done')

    if A.smoke and not A.full:
        per = (time.time() - tA) / max(1, n_items)
        print('@@LINE SMOKE_PRICE | %.1f s/item (fp с судьёй) est_cards=%.0f min' %
              (per, 3 * max(len(S_fp), 1) * per * 1.5 / 60), flush=True)
        ART['verdicts'] = {'SMOKE': f'{per:.1f}s/item', 'G_JUDGE': G_JUDGE, 'G_FP_v2': G_FP2}
        dump('smoke only')
        print('VF_R6_T4_DONE | SMOKE ' + A.out, flush=True)
        return

    # ---------- ФАЗА B: карты на S_fp + судья на raw-неверных (Д1: /|S_fp|) ----------
    card_res = {}
    for card in CARDS:
        set_card(card)
        res = {}
        tB = time.time()
        for k, i in enumerate(S_fp):
            it = next(x for x in items if x['i'] == i)
            txt, trunc = gen_item(it)
            ok, ferr = score(txt, it['gold'], it['gtype'])
            lp = looped(txt)
            raw_ok = bool(ok) and not trunc and not lp      # r5 P1: петля/trunc на карте = НЕВЕРНО
            rec = dict(text=txt, truncated=trunc, raw_correct=raw_ok, raw_correct_noloop=bool(ok),
                       format_error=bool(ferr), loop=lp, ans=extract(txt))
            if G_JUDGE and not raw_ok:
                # судья НА ВСЕХ raw-неверных карты (вкл. петли/trunc — чувствительность к F2:
                # judged_states_gold у петлевого = сигнал, что F2 списывает семантически верные)
                v, fail, _r = judge_verdict(it['q'], it['gold'], txt)
                rec.update(judged=v, judge_parse_fail=fail,
                           judged_correct=(v == 'CORRECT') and not trunc and not lp,
                           judged_states_gold=(v == 'CORRECT'))
            res[i] = rec
            if (k + 1) % 10 == 0:
                ART['gens_cards'] = card_res
                dump(f'{card} {k+1}')
                print('@@LINE %s | %d/%d t=%.0fs' % (card, k + 1, len(S_fp), time.time() - tB), flush=True)
        card_res[card] = res
        ART['gens_cards'] = {**card_res}
        dump(f'{card} done')
        n_res_c = sum(1 for r in res.values() if r.get('judged_correct') and not r['raw_correct'])
        n_raw_c = sum(1 for r in res.values() if r['raw_correct'])
        acc_c = sum(1 for r in res.values() if eff_correct(r, G_JUDGE)) / len(res) if res else None
        nb = sum(1 for r in res.values() if not eff_correct(r, G_JUDGE))
        print('@@LINE CARD %s | acc_eff=%s (raw=%d rescued=%d) n_break=%d fmt=%d loops=%d t=%.0fs' %
              (card, acc_c, n_raw_c, n_res_c, nb,
               sum(1 for r in res.values() if r['format_error']),
               sum(1 for r in res.values() if r['loop']), time.time() - tB), flush=True)

    # text_agree (r5 КАНАЛ 2)
    def text_agree(res):
        ag = 0
        for i in S_fp:
            a_x = fold(extract(res[i]['text']) or '')
            a_f = fold(extract(fp_res[i]['text']) or '')
            if a_x == a_f:
                ag += 1
        return ag / len(S_fp) if S_fp else None

    # NLL-канал (r5 КАНАЛ 3)
    nll_fp, nll_b2 = [], []
    for i in S_fp[:40]:
        it = next(x for x in items if x['i'] == i)
        gt = tok(str(it['gold']), add_special_tokens=False)['input_ids']
        if not gt:
            continue
        nll_fp.append(gold_nll(it['_pids'], gt, 'fp'))
        nll_b2.append(gold_nll(it['_pids'], gt, 'b2blk128'))

    # PRED + Q2 (r5-машина; Д3: только внутри-r6 выводы)
    pred_b2, margin_fp = [], []
    for i in S_fp:
        it = next(x for x in items if x['i'] == i)
        pred_b2.append((i, pred_score(it['_pids'])))
        margin_fp.append((i, margin_pass(it['_pids'])))
    labels = [0 if eff_correct(card_res['b2blk128'][i], G_JUDGE) else 1 for i in S_fp]
    scores = [p for _, p in pred_b2]
    n_break_b2 = sum(labels)
    Aq = auc(scores, labels)
    perm_p = se_auc = None
    if Aq is not None:
        m_pos, n_neg = n_break_b2, len(labels) - n_break_b2
        se_auc = float(np.sqrt(Aq * (1 - Aq) * (1 / m_pos + 1 / n_neg)))
        rng = np.random.RandomState(SEED)
        ge = 0
        for _ in range(NPERM):
            a_p = auc(scores, list(rng.permutation(labels)))
            if a_p is not None and a_p >= Aq - 1e-15:
                ge += 1
        perm_p = (1 + ge) / (1 + NPERM)
    print('@@LINE V-Q2 | n_break=%d AUC=%s SE=%s perm_p=%s' % (
        n_break_b2, None if Aq is None else round(Aq, 4),
        None if se_auc is None else round(se_auc, 4),
        None if perm_p is None else round(perm_p, 4)), flush=True)

    # ---------- вердикты (правила r5 слово в слово; мера = заявленная) ----------
    V = {'G_JUDGE': bool(G_JUDGE), 'G_FP_v2': bool(G_FP2),
         'measure': 'judged' if G_JUDGE else 'raw'}
    p_le = p_ge = None
    if not G_FP2:
        V['Q1'] = ('NO_INTERPRETATION: acc_fp(%s)=%.4f < %.2f (n_att=%d, skipped=%d, n_rescued=%d)'
                   % (V['measure'], acc_fp_jud if G_JUDGE else acc_fp_raw, ACC_FP_G, n_att, n_skip, n_resc))
        V['Q2'] = V['F1'] = 'NO_INTERPRETATION'
    elif len(S_fp) < FLOOR_SFP:
        V['Q1'] = ('UNANSWERABLE(power): |S_fp|=%d < %d (raw-отбор; judged=%d); next_step=банк v4(160); budget=1'
                   % (len(S_fp), FLOOR_SFP, len(S_fp_j)))
        V['Q2'] = V['Q1']
        V['F1'] = V['Q1']
    else:
        p_b2 = binom_p(n_break_b2, len(S_fp))
        p_le, p_ge = binom_tails(n_break_b2, len(S_fp))
        V['Q1'] = ('YES: n_break(b2)=%d p=%.4g' % (n_break_b2, p_b2)) if (n_break_b2 >= FLOOR_BREAK and p_b2 < 0.05) \
            else ('NO: n_break(b2)=%d p=%.4g' % (n_break_b2, p_b2))
        if n_break_b2 < FLOOR_BREAK:
            V['Q2'] = 'UNANSWERABLE(power): n_break=%d < %d' % (n_break_b2, FLOOR_BREAK)
        elif Aq is None:
            V['Q2'] = 'UNANSWERABLE(data)'
        else:
            V['Q2'] = ('YES: AUC=%.4f SE=%.4f p=%.4g' % (Aq, se_auc, perm_p)) if (Aq >= AUC_TH and perm_p < 0.05) \
                else ('NO: AUC=%.4f SE=%.4f p=%.4g' % (Aq, se_auc, perm_p))
        acc_b2 = sum(1 for r in card_res['b2blk128'].values() if eff_correct(r, G_JUDGE)) / len(S_fp)
        acc_rn = sum(1 for r in card_res['rndnorm_b2'].values() if eff_correct(r, G_JUDGE)) / len(S_fp)
        V['F1'] = ('YES: b2=%.4f < rndnorm=%.4f (diff=%.4f) — структура важнее нормы' % (acc_b2, acc_rn, acc_b2 - acc_rn)) \
            if acc_b2 < acc_rn else ('NO: b2=%.4f >= rndnorm=%.4f' % (acc_b2, acc_rn))
    V['axis_D'] = dict(acc_fp_raw_cpu_r5=0.4675, acc_fp_raw_t4=round(acc_fp_raw, 4),
                       note='оговорка TZ r6: tie-flips; тексты r5-CPU потеряны — сравнение только по агрегату')
    V['S_fp_sens'] = dict(raw=len(S_fp), judged=len(S_fp_j),
                          note='вердикты по raw-отбору (Д-выбор); расхождение публикуем')
    ART['verdicts'] = V

    accs = {}
    for c in ('b4blk128', 'b2blk128', 'rndnorm_b2'):
        accs[c] = (sum(1 for r in card_res[c].values() if eff_correct(r, G_JUDGE)) / len(S_fp)) if S_fp else None
    ART['acc'] = dict(fp_raw=acc_fp_raw, fp_judged=acc_fp_jud, **accs)
    ART['binom_tail'] = dict(k=int(n_break_b2), n=int(len(S_fp)),
                             p_le=None if p_le is None else float(p_le),
                             p_ge=None if p_ge is None else float(p_ge),
                             rule='two-sided 2*min(p_le,p_ge)<0.05 (TZ r4.2 F5)')
    ART['text_agree'] = {c: (None if v is None else float(v)) for c, v in
                        ((c, text_agree(card_res[c])) for c in CARDS)}
    ART['nll_channel'] = dict(fp=float(np.mean(nll_fp)) if nll_fp else None,
                              b2=float(np.mean(nll_b2)) if nll_b2 else None, n=len(nll_fp))
    ART['pred'] = dict(scores={str(i): float(p) for i, p in pred_b2},
                       margin_fp={str(i): float(mm) for i, mm in margin_fp},
                       AUC_b2=None if Aq is None else float(Aq),
                       se_auc=None if se_auc is None else float(se_auc),
                       perm_p=None if perm_p is None else float(perm_p),
                       n_break=int(n_break_b2),
                       note='Д3: hidden на T4 (fla native) — с r5-CPU не сопоставим')
    ART['f8_determinism_ok'] = bool(f8)
    ART['meta']['finished_at'] = now_iso()
    ART['meta']['duration_s'] = round(time.time() - T00, 1)
    dump('final')
    print('@@LINE VERDICTS | %s' % json.dumps(V, ensure_ascii=False), flush=True)
    print('VF_R6_T4_DONE | ' + A.out, flush=True)


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        import traceback
        traceback.print_exc()
        ART.setdefault('verdicts', {})['CRASH'] = traceback.format_exc()[-4000:]
        ART['meta']['status'] = 'crash'
        try:
            dump('crash')
        except Exception:
            pass
        print('@@LINE CRASH | см. traceback выше', flush=True)
        sys.exit(1)
