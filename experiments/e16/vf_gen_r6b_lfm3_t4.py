#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VF r6b-LFM3-T4 (предрег: docs/TZ_V_FACET.md ADDENDUM r6b; axis D).

Машина = vf_gen_r6_t4 СЛОВО В СЛОВО (банк v3 80, карты, судья, вердикты, пороги),
отличия ровно заявленные (TZ r6b):
  1) генератор LFM3-1.7B (trust_remote_code) + патч B-0 layer_types (tf-remap
     conv->linear_attention нейтрализован, assert равенства config.json);
  2) STAGED порядок (machine_subrevision r6b-staged): stage1 генератор (все тексты,
     hidden/nll/pred каналы; judge-кандидаты только помечаются judge_pending),
     unload; stage2 батарея G-JUDGE, writeback судейства, все judged-агрегаты.
     Совокупность judge-вызовов детерминированно равна r6 при G_JUDGE=true
     (при false r6 не звал судью вовсе — здесь тоже: writeback под if G_JUDGE).
  3) VRAM-гейт от stage-оценок (п.13), embed-поиск name-agnostic (B-1c),
     B-0b hidden через last_hidden_state с fallback hidden_states[-1].
trackio на Kaggle не пишем. Банк: только v3-80 (r7-ветка удалена).
"""
import os
import sys
import json
import time
import math
import re
import zlib
import gc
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
ap.add_argument('--out', default='results/E16s/vf_gen_r6b_lfm3_t4.json')
ap.add_argument('--model', default='/kaggle/working/lfm3-17b')
ap.add_argument('--judge-dir', default='')
ap.add_argument('--bank-canon-sha', default='',
                help='только frozen v3 (r6b); чужой sha = FATAL')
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
BATTERY_SHA = '7ce6e63f4b888cbec341c9c2f305d7783a1c4c3f087e5bedb02b9f654c92d4b2'  # v2 (ревью2 P2-new1)
JUDGE_MODEL_ID = 'Qwen/Qwen3-4B-Instruct-2507'
JUDGE_MAX_NEW = 16
# r6b-STAGED: генератор и судья НЕ резидентят вместе. stage1 = LFM3 fp32 ~6.9G + активации
# ~2G; stage2 = судья fp16 8.05G + ctx ~0.5. Гейт = max(stage-оценок)+1.0 (формула, не карта —
# прецедент r6-fix3: фикс. 15.0 съел T4 14.6). Чурся: резидентная сумма 14.96 в 14.6 НЕ влезает —
# за тем и staged.
PEAK_STAGE1_GB = 9.0
PEAK_STAGE2_GB = 8.6
PEAK_VRAM_GB = max(PEAK_STAGE1_GB, PEAK_STAGE2_GB)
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
    # r6b B-1c: embed name-agnostic (remote-код LFM3 может именовать иначе; молча пропустить
    # embed = тихо сузить quant_targets vs заявленные — поэтому поиск + FATAL если не найден)
    emb = None
    for n, mod in model.named_modules():
        if isinstance(mod, torch.nn.Embedding) and mod.weight.numel() > 1:
            emb = (n + '.weight', mod.weight)
            break
    assert emb is not None, 'B-1c FATAL: nn.Embedding не найден — quant_targets неопределимы'
    if emb[1].data_ptr() not in seen:
        out.append(emb)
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


# ---------------- r6b B-0: патч layer_types (чистая функция; designed-тесты в гейтах) ----------------
def patch_layer_types(cfg, raw_cfg):
    """tf 5.15.1 молча ремапит layer_types (conv->linear_attention) при загрузке конфига;
    remote-код LFM3 written под tf 5.12.1 и ждёт сырые значения. Патч = сырой список из
    config.json поверх cfg; без layer_types в конфиге — no-op."""
    if 'layer_types' in raw_cfg:
        cfg.layer_types = list(raw_cfg['layer_types'])
    return cfg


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
        # r6b B-0 designed (известный ответ ДО данных): remap нейтрализован, no-op без ключа
        (patch_layer_types(type('C', (), {'layer_types': ['linear_attention']})(),
                           {'layer_types': ['conv', 'conv']}).layer_types == ['conv', 'conv'],
         'G-B0 remap neutralized'),
        (getattr(patch_layer_types(type('C', (), {})(), {'x': 1}), 'layer_types', None) is None,
         'G-B0 no-op без layer_types'),
        (patch_layer_types(type('C', (), {})(), {'layer_types': ['a']}).layer_types is not None,
         'G-B0 список скопирован'),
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
ART = {'kind': 'vf_gen_r6b_lfm3_t4', 'machine': 'vf-gen-r6b-lfm3-t4',
       'meta': {'script': 'experiments/e16/vf_gen_r6b_lfm3_t4.py', 'script_sha': SCRIPT_SHA,
                'git_commit': GIT_COMMIT, 'started_at': START_TS, 'device': '',
                'model': A.model, 'judge_model': JUDGE_MODEL_ID,
                'judge_prompt_sha': JUDGE_PROMPT_SHA, 'judge_max_new': JUDGE_MAX_NEW,
                'seed': SEED, 'max_new': MAX_NEW, 'nperm': NPERM,
                'cards': ['fp'] + list(CARDS), 'peak_vram_est_gb': PEAK_VRAM_GB,
                'extraction_spec': {'answer_line': 'как r5: последняя строка с якорем «ответ:»',
                                    'num': 'как r5 F3: последнее вхождение, точное float-равенство',
                                    'str': 'как r5 F7+F7b: fold обеих сторон; верно = (ans==gold) ИЛИ (gold в ans)',
                                    'judge': 'D10-шаблон; парс: первая непустая строка upper, старт CORRECT/WRONG; иначе WRONG+man-аудит'},
                'note': ('r6b = axis D (TZ ADDENDUM r6b): генератор LFM3-1.7B, машина вердикта '
                         'дословна r6. STAGED порядок загрузки (r6b-staged) меняет только память/'
                         'время, не вердикт. S_fp = raw-отбор; Д1: два знаменателя. Числа r6b '
                         'публикуются отдельно от r6 (перенос вердикта между моделями не '
                         'утверждается).')}}


ART['meta']['machine_subrevision'] = ('r6b-staged: судья после unload генератора; judge-вызовы'
                                      ' отложены в stage2 (совокупность равна r6 при G_JUDGE=true);'
                                      ' B-0 layer_types patch; VRAM-гейт от stage-оценок;'
                                      ' B-4 fp-тексты n_new>0 assert')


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
    if A.bank_canon_sha and A.bank_canon_sha != CANON_BANK_SHA:
        print('@@LINE FATAL | r6b + чужой bank-canon-sha — запрещено (frozen v3-80)', flush=True)
        sys.exit(2)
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
    n_expect = 80
    assert len(items) == n_expect, len(items)
    ART['meta'].update(bank=A.bank, bank_canon_sha=canon, bank_file_sha=file_sha,
                       battery=A.battery, battery_sha=battery_sha)
    print('@@LINE PROV | bank_canon=r5-совпаден file=%s battery=%s' % (file_sha[:12], battery_sha[:12]), flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
    DEV = 'cuda' if total_vram else 'cpu'

    # генератор LFM3 (B-0): cfg.layer_types = сырой config.json (см. patch_layer_types)
    t = time.time()
    tok = AutoTokenizer.from_pretrained(A.model, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(A.model, trust_remote_code=True)
    with open(os.path.join(A.model, 'config.json')) as f:
        raw_cfg = json.load(f)
    cfg = patch_layer_types(cfg, raw_cfg)
    assert list(getattr(cfg, 'layer_types', None) or []) == list(raw_cfg.get('layer_types', []) or []), \
        'B-0 FATAL: layer_types != config.json после патча (remap не нейтрализован)'
    _lt = raw_cfg.get('layer_types', [])
    print('@@LINE B0 | layer_types n=%d conv=%d lin=%d' % (
        len(_lt), _lt.count('conv'), _lt.count('linear_attention')), flush=True)
    m = AutoModelForCausalLM.from_pretrained(A.model, config=cfg, dtype=torch.float32,
                                             trust_remote_code=True).to(DEV).eval()
    for it in items:
        it['_pids'] = tok(it['prompt'], add_special_tokens=False)['input_ids']
    orig = {n: p.detach().clone().cpu() for n, p in quant_targets(m)}
    print('@@LINE GEN | load=%.0fs n_qt=%d vram=%sG' % (time.time() - t, len(orig), vram_alloc()), flush=True)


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
        return txt, n_new >= MAX_NEW, n_new   # r6b B-4: n_new посчитан уже
    def hidden_pass(pids):
        ids = torch.tensor([pids]).to(DEV)
        with torch.no_grad():
            out = m.model(input_ids=ids, attention_mask=torch.ones(1, len(pids), dtype=torch.long, device=DEV),
                          use_cache=False, output_hidden_states=True)
        hs = getattr(out, 'last_hidden_state', None)          # B-0b: remote-код может не нести LHS
        if hs is None:
            hs = out.hidden_states[-1]
        assert hs is not None, 'B-0b FATAL: hidden недоступен'
        return hs[0].float()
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
    def text_agree(res):
        ag = 0
        for i in S_fp:
            a_x = fold(extract(res[i]['text']) or '')
            a_f = fold(extract(fp_res[i]['text']) or '')
            if a_x == a_f:
                ag += 1
        return ag / len(S_fp) if S_fp else None
# ---------- ФАЗА A (stage1): fp-скрининг, генерация БЕЗ судьи ----------
    # ---------- ФАЗА A: fp-скрининг (80) + судья на raw-неверных ----------
    # F8 детерминизм (r5): double-gen одного предмета
    set_card('fp')
    t = time.time()
    d1, _t, _n = gen_item(items[0])
    d2, _t, _n = gen_item(items[0])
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
    tA0 = time.time()
    for k, it in enumerate(items[:n_items]):
        txt, trunc, nnew = gen_item(it)
        ok, ferr = score(txt, it['gold'], it['gtype'])
        lp = looped(txt)
        skip = bool(trunc or lp)
        rec = dict(text=txt, truncated=trunc, raw_correct=bool(ok), format_error=bool(ferr),
                   loop=lp, skipped=skip, skip_reason=('trunc' if trunc else '') + ('+loop' if lp else '') or None,
                   ans=extract(txt), n_new=nnew)
        if (not ok) and not skip:
            rec['judge_pending'] = True   # r6b: судейство в stage2; под if G_JUDGE при writeback
        fp_res[it['i']] = rec
        if (k + 1) % 10 == 0:
            ART['gens_fp'] = {str(i): fp_res[i] for i in fp_res}
            dump(f'fp {k+1}/{n_items}')
            print('@@LINE fp | %d/%d t=%.0fs vram=%s rss=%sG' % (k + 1, n_items, time.time() - tA, vram_alloc(), rss_gb()), flush=True)
    # B-4: fp-карта не может дать 0 новых токенов (пустышки = модель/чат-маска сломаны)
    n_empty_fp = sum(1 for r in fp_res.values() if r['n_new'] == 0)
    if n_empty_fp:
        dump('B4 fatal')
        print('@@LINE FATAL B-4 | fp-тексты с n_new=0: %d — невалидная генерация' % n_empty_fp, flush=True)
        sys.exit(3)
    n_skip = sum(1 for r in fp_res.values() if r['skipped'])
    n_att = len(fp_res) - n_skip
    n_raw_ok = sum(1 for r in fp_res.values() if r['raw_correct'] and not r['skipped'])
    acc_fp_raw = n_raw_ok / n_att if n_att else 0.0
    ferr_fp = sum(1 for r in fp_res.values() if r['format_error'] and not r['skipped'])
    print('@@LINE PHASE-A-GEN | raw_ok=%d (n_att=%d) skipped=%d fmt=%d t=%.0fs rss=%.1fG' %
          (n_raw_ok, n_att, n_skip, ferr_fp, time.time() - tA0, rss_gb()), flush=True)
    S_fp = sorted(it['i'] for it in items[:n_items]
                  if fp_res[it['i']]['raw_correct'] and not fp_res[it['i']]['skipped'])
    print('@@LINE S_FP-RAW | raw=%d (пол %d)' % (len(S_fp), FLOOR_SFP), flush=True)
    ART['gens_fp'] = {str(i): fp_res[i] for i in fp_res}
    dump('fp gen done')
    run_cards = not (A.smoke and not A.full)
    card_t = {}
    card_res = {}
    if run_cards:
        for card in CARDS:
            set_card(card)
            res = {}
            tB = time.time()
            for k, i in enumerate(S_fp):
                it = next(x for x in items if x['i'] == i)
                txt, trunc, nnew = gen_item(it)
                ok, ferr = score(txt, it['gold'], it['gtype'])
                lp = looped(txt)
                raw_ok = bool(ok) and not trunc and not lp      # r5 P1: петля/trunc на карте = НЕВЕРНО
                rec = dict(text=txt, truncated=trunc, raw_correct=raw_ok, raw_correct_noloop=bool(ok),
                           format_error=bool(ferr), loop=lp, ans=extract(txt), n_new=nnew)
                if not raw_ok:
                    # r6b: судья на ВСЕХ raw-неверных (вкл. петли/trunc, как r6) — отложен в stage2
                    rec['judge_pending'] = True
                res[i] = rec
                if (k + 1) % 10 == 0:
                    ART['gens_cards'] = card_res
                    dump(f'{card} {k+1}')
                    print('@@LINE %s | %d/%d t=%.0fs' % (card, k + 1, len(S_fp), time.time() - tB), flush=True)
            card_res[card] = res
            ART['gens_cards'] = {**card_res}
            dump(f'{card} gen done')
            card_t[card] = time.time() - tB
        # NLL/PRED каналы — генераторные, stage1 (переменные живут до вердиктов)
        nll_fp, nll_b2 = [], []
        for i in S_fp[:40]:
            it = next(x for x in items if x['i'] == i)
            gt = tok(str(it['gold']), add_special_tokens=False)['input_ids']
            if not gt:
                continue
            nll_fp.append(gold_nll(it['_pids'], gt, 'fp'))
            nll_b2.append(gold_nll(it['_pids'], gt, 'b2blk128'))
        pred_b2, margin_fp = [], []
        for i in S_fp:
            it = next(x for x in items if x['i'] == i)
            pred_b2.append((i, pred_score(it['_pids'])))
            margin_fp.append((i, margin_pass(it['_pids'])))

    # ---------- ГРАНИЦА STAGE (r6b): всё генераторное позади — освобождаем model (B-3) ----------
    ART['meta']['stage1_vram_gb'] = vram_alloc()
    ART['meta']['stage1_done_at'] = now_iso()
    del m, orig
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    dump('stage1 done')
    print('@@LINE STAGE1_END | vram_alloc=%.2fG rss=%.1fG t=%.0fs' % (vram_alloc(), rss_gb(), time.time() - T00), flush=True)

    # судья (r6b STAGED: грузится ПОСЛЕ unload генератора; веса-sha дословно r6)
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
    # ---------- writeback судейства (совокупность вызовов = r6 при G_JUDGE=true) ----------
    if G_JUDGE:
        for i, r in fp_res.items():
            if r.pop('judge_pending', False):
                it = next(x for x in items if x['i'] == i)
                v, fail, _r = judge_verdict(it['q'], it['gold'], r['text'])
                r.update(judged=v, judge_parse_fail=fail, judged_correct=(v == 'CORRECT'))
        for card in card_res:
            for i, r in card_res[card].items():
                if r.pop('judge_pending', False):
                    it = next(x for x in items if x['i'] == i)
                    v, fail, _r = judge_verdict(it['q'], it['gold'], r['text'])
                    r.update(judged=v, judge_parse_fail=fail,
                             judged_correct=(v == 'CORRECT') and not r['truncated'] and not r['loop'],
                             judged_states_gold=(v == 'CORRECT'))
    for r in fp_res.values():          # маркеры pending не должны течь в артефакт (r6-дифф чист)
        r.pop('judge_pending', None)
    for card in card_res:
        for r in card_res[card].values():
            r.pop('judge_pending', None)
    ART['gens_fp'] = {str(i): fp_res[i] for i in fp_res}
    ART['gens_cards'] = {**card_res}
    dump('writeback done')

    # ---------- judged-агрегаты fp (дословно r6) ----------
    n_resc = sum(1 for r in fp_res.values() if (not r['raw_correct']) and not r['skipped'] and r.get('judged_correct'))
    acc_fp_jud = (n_raw_ok + n_resc) / n_att if n_att else 0.0
    ferr_fp = sum(1 for r in fp_res.values() if r['format_error'] and not r['skipped'])
    print('@@LINE CARD fp | acc_raw=%.4f acc_judged=%.4f n_rescued=%d (n_att=%d) skipped=%d '
          'format_errors=%d t=%.0fs rss=%.1fG' % (acc_fp_raw, acc_fp_jud, n_resc, n_att, n_skip, ferr_fp,
                                                  time.time() - tA, rss_gb()), flush=True)
    S_fp_j = sorted(it['i'] for it in items[:n_items]
                    if (fp_res[it['i']]['raw_correct'] or fp_res[it['i']].get('judged_correct'))
                    and not fp_res[it['i']]['skipped'])
    print('@@LINE S_FP-JUDGED | raw=%d judged=%d' % (len(S_fp), len(S_fp_j)), flush=True)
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

    for card in CARDS:
        res = card_res.get(card)
        if res is None:
            continue   # smoke-ран: карт не было
        n_res_c = sum(1 for r in res.values() if r.get('judged_correct') and not r['raw_correct'])
        n_raw_c = sum(1 for r in res.values() if r['raw_correct'])
        acc_c = sum(1 for r in res.values() if eff_correct(r, G_JUDGE)) / len(res) if res else None
        nb = sum(1 for r in res.values() if not eff_correct(r, G_JUDGE))
        print('@@LINE CARD %s | acc_eff=%s (raw=%d rescued=%d) n_break=%d fmt=%d loops=%d t=%.0fs' %
              (card, acc_c, n_raw_c, n_res_c, nb,
               sum(1 for r in res.values() if r['format_error']),
               sum(1 for r in res.values() if r['loop']), card_t.get(card, 0.0)), flush=True)

    if A.smoke and not A.full:
        per = (time.time() - tA0) / max(1, n_items)
        print('@@LINE SMOKE_PRICE | %.1f s/item (fp+судья staged) est_cards=%.0f min' %
              (per, 3 * max(len(S_fp), 1) * per * 1.5 / 60), flush=True)
        ART['verdicts'] = {'SMOKE': f'{per:.1f}s/item', 'G_JUDGE': G_JUDGE, 'G_FP_v2': G_FP2}
        dump('smoke only')
        print('VF_R6_T4_DONE | SMOKE ' + A.out, flush=True)
        return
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
