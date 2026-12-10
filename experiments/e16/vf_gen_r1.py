#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""VF GEN r1 — docs/TZ_V_FACET.md (r4 + r4.1 + r4.2). Генеративный пилот: ЛЁГКИЕ предметы
(школьная математика/факты/Python/язык), модель пишет пошаговое решение, финальная
строка "Answer: X". Машина (пререг r4.2):
  Карты: fp / b4blk128 / b2blk128 (ПЕРВИЧНАЯ) / rndnorm_b2 (magnitude-matched контроль, F1).
  Квант: whole-model fake_quant(w, bits, group=128) из e16s_sb2_extract (тот же шаг, что пилот r2).
  rndnorm_b2: гауссов шум, per-matrix Frobenius-норма = ||W_q(b2)-W||_F (F1: та же норма, что b2).
  Генерация: greedy (do_sample=False), max_new_tokens=512 (TZ r4.3 R1; было 128 — ограничивающий),
      add_special_tokens=False. Остановка — EOS.
  F2: НЕТ строки, начинающейся "Answer:" (включая обрезание) -> предмет НЕВЕРНЫЙ на карте
      + format_errors публикуется по картам.
  F3: число = regex `-?\d+(?:\.\d+)?`, ПОСЛЕДНЕЕ вхождение в Answer-строке, точное float-равенство.
  F7: строка: lower+trim к ОБЕИМ сторонам; верно = (ans == gold) ИЛИ (gold in ans).
  F8: детерминизм greedy проверяется замером в думе (один предмет дважды на fp, бит-в-бит).
  F4: PRED покрывает ущерб в hidden prompt'а; отрицательный Q2 не исключает decoding-stage-канал.
  Фильтр: S_fp = предметы, решённые fp32 (зафиксирован ОДИН раз; все карты видят те же предметы).
CPU-квант машины (TZ r4.1): Qwen3.5 — гибрид с линейным вниманием; generate() без обвязки
идёт в fla/Triton и падает на CPU ("0 active drivers"). sys.modules['fla'] = None ДО импорта
transformers -> чистый PyTorch-фолбэк (тот же приём, что vf_pilot_r1.py).
GATES (известные ответы, ДО данных): банк-канон-sha; экстракция на эталонных текстах;
AUC(сепар.=1, инверт.=0, ties=0.5). Identity PRED(fp,fp)=0 — структурно (одинаковый
тензор -> норма разности 0, замер неинформативен).
Вердикты (ДО данных):
  Q1: b2 деградирует на лёгких предметах? — n_break(b2)>=10 (power-floor) + точный binom p.
  Q2: PRED(b2) предсказывает gen_break(b2)? — AUC>=0.70 И permutation p<0.05 (10k, сид в артефакте).
  n_break(b2)<10 -> Q2=UNANSWERABLE(power), next_step=банк 100 предметов, budget=1 прогон.
Провенанс: script/script_sha/git_commit/bank_sha/seed; trackio exp16s_vf_gen_r4-r2 (TZ r4.3 R4).
Пик RAM: модель 3.3G + клон весов ~2.6G + буферы генерации, PEAK_GB=10, MEM-gate avail>=12G ДО загрузки."""
import sys, json, time, os, subprocess, hashlib, math
from pathlib import Path

sys.modules['fla'] = None   # CPU-квант машины TZ r4.1: форс чистого PyTorch-пути linear attention

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'experiments/e16'))
from tools.artifact_io import dump_json_atomic
from e16s_sb2_extract import quant_targets, fake_quant

MP = '/data/Qwen/Qwen3.5-0.8B'
BANK = ROOT / 'data/vfacet/bank_v2.json'
BANK_SHA = 'b2c818b073a17826903a4d89a0c97d5684f345fd33df3f49ecd53bd463532f8f'
OUT = ROOT / 'results/E16s/vf_gen_r1.json'
SEED = 20261210; PEAK_GB = 10.0; MIN_AVAIL = 12.0
MAX_NEW = 512; NPERM = 10000   # TZ r4.3 R1: 128 был ограничивающим (замер 189 токенов на «17+25»)
FLOOR_BREAK = 10; AUC_TH = 0.70; ACC_FP_G = 0.80
CARDS = ('b4blk128', 'b2blk128', 'rndnorm_b2')   # fp считается первым, отдельно (F1: rndnorm_b2)
CARD_BITS = {'b4blk128': 4, 'b2blk128': 2}
SCRIPT = os.path.abspath(__file__)
t0 = time.time()
np.random.seed(SEED)


def sha256(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def avail_gb():
    for l in open('/proc/meminfo'):
        if l.startswith('MemAvailable'):
            return int(l.split()[1]) / 1e6
    return 0.0


def rss_gb():
    return int(open('/proc/%d/statm' % os.getpid()).read().split()[1]) * 4 / 1048576.0


# ---------------- экстракция (TZ r4.2 спецификация; F2/F3/F7) ----------------
import re
NUM_RE = r'-?\d+(?:\.\d+)?'   # F3: regex зафиксирован ДОСЛОВНО в TZ r4.2 F3

def answer_line(text):
    """F2: последняя строка, начинающаяся "answer:" (regardless позиции); None если нет."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    m = [l for l in lines if l.lower().startswith("answer:")]
    return m[-1] if m else None


def extract(text):
    """-> извлечённая строка или None (format error, F2)."""
    ln = answer_line(text)
    if ln is None:
        return None
    body = re.sub(r'^answer:\s*', '', ln, flags=re.I)
    return body.strip()


def score(text, gold, gtype):
    """-> (correct: bool, format_error: bool). F2: нет Answer-строки = неверно + флаг."""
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
    a, g = ans.lower(), gold.lower()      # F7: lower+trim к обеим сторонам
    return (a == g or g in a), False


# ---------------- GATES (известные ответы, ДО данных) ----------------
_bank = json.load(open(BANK))
canon = hashlib.sha256(json.dumps(_bank, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
assert canon == BANK_SHA, 'G1 банк-sha %s != %s' % (canon[:16], BANK_SHA[:16])
assert score("Answer: 42", "42", "num") == (True, False), 'G-ext num эталон (F2: строка начинается с Answer:)'
assert score("Step one. Reasoning...\nAnswer: Paris", "Paris", "str") == (True, False), 'G-ext str эталон (Answer-строка не финальной)'
assert score("Step one: reasoning here. Answer: 42", "42", "num") == (False, True), 'G-ext F2: Answer: не в начале строки = format error'
assert score("I think it is seven\nAnswer: seven", "7", "num") == (False, False), 'G-ext "seven" != 7 (нет числа)'
assert score("The answer is wrong", "42", "num") == (False, True), 'G-ext F2: нет Answer-строки = format error'
assert score("Answer: cities", "cities", "str") == (True, False), 'G-ext str match'
assert score("Answer: city", "cities", "str") == (False, False), 'G-ext str: gold не в ans'
assert score("Answer: -2", "-2", "num") == (True, False), 'G-ext F3: знак числа подхватывается'
assert score("Answer: -2", "2", "num") == (False, False), 'G-ext F3: -2 != 2'
assert score("Answer: H2O", "H2O", "str") == (True, False), 'G-ext F7: lower к обеим сторонам'
assert score("Answer: False", "False", "str") == (True, False), 'G-ext F7: False gold'


def auc(scores, labels):
    """Mann-Whitney AUC, ties=0.5; labels 1=break."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    u = sum((0.5 if p == n else (1.0 if p > n else 0.0)) for p in pos for n in neg)
    return u / (len(pos) * len(neg))


assert auc([0.5] * 8, [1] * 4 + [0] * 4) == 0.5, 'G-auc ties'
assert auc([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0 and auc([0, 0, 1, 1], [1, 1, 0, 0]) == 0.0, 'G-auc sep/inv'


def binom_tails(k, n):
    """(P(X<=k), P(X>=k)), X~Bin(n, 0.5). n=0 -> (1.0, 1.0)."""
    if n == 0:
        return 1.0, 1.0
    p_le = sum(math.comb(n, i) * 0.5 ** n for i in range(k + 1))
    p_ge = sum(math.comb(n, i) * 0.5 ** n for i in range(k, n + 1))
    return p_le, p_ge


def binom_p(k, n):
    """Двусторонний точный: 2*min(P(X<=k), P(X>=k)), n — число fp-решённых на b2."""
    p_le, p_ge = binom_tails(k, n)
    return min(1.0, 2.0 * min(p_le, p_ge))


assert binom_p(1, 1) == 1.0, 'G-binom'
assert binom_p(0, 20) < 0.001, 'G-binom направленный'
print('@@LINE GATES_OK | %d gates before any numbers t=%.0fs' % (15, time.time() - t0), flush=True)

av = avail_gb()
print('@@LINE MEM | avail=%.1fG peak_est=%.1fG' % (av, PEAK_GB), flush=True)
if av < MIN_AVAIL:
    print('FATAL avail %.1f < %.1f' % (av, MIN_AVAIL), flush=True); sys.exit(2)

tr = None
try:
    import trackio
    tr = trackio.init(project='prism', name='exp16s_vf_gen_r4-r2', group='CPU', config=dict(
        device='cpu', model=MP, revision='r2-trackiofix', script_sha=sha256(SCRIPT), seed=SEED,
        bank_sha=BANK_SHA[:16], started_at=time.strftime('%Y-%m-%dT%H:%M:%S'),
        note='r4 = ран с крашем tr.log_metrics (без артефакта); r2 = фикс API'))
except Exception as e:
    print('@@LINE trackio off | %s' % e, flush=True)

import zlib
from transformers import AutoTokenizer, AutoModelForCausalLM

t_load = time.time()
tok = AutoTokenizer.from_pretrained(MP)
m = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.float32).eval()
torch.set_num_threads(os.cpu_count() or 8)
print('@@LINE model | load=%.1fs t=%.0fs' % (time.time() - t_load, time.time() - t0), flush=True)

items = _bank['items']
assert len(items) == 80, len(items)
for it in items:
    it['_pids'] = tok(it['prompt'], add_special_tokens=False)['input_ids']

orig = {}
for n, p in quant_targets(m):
    orig[n] = p.detach().clone()


def set_card(card):
    with torch.no_grad():
        for n, p in quant_targets(m):
            if card == 'fp':
                p.data.copy_(orig[n]); continue
            if card == 'rndnorm_b2':   # F1: magnitude-matched (норма = b2-урон, не b4)
                wq = fake_quant(orig[n], 2, 128)
                dmg = float((wq - orig[n]).norm())
                g = torch.Generator().manual_seed(SEED + (zlib.crc32(n.encode()) % 100000))
                d = torch.randn(orig[n].shape, generator=g, dtype=torch.float32)
                d = d * (dmg / float(d.norm()))
                p.data.copy_(orig[n] + d); continue
            p.data.copy_(fake_quant(orig[n], CARD_BITS[card], 128))


def gen_item(it):
    with torch.no_grad():
        out = m.generate(torch.tensor([it['_pids']]), max_new_tokens=MAX_NEW,
                         do_sample=False)
    txt = tok.decode(out[0], skip_special_tokens=True)
    n_new = len(out[0]) - len(it['_pids'])
    truncated = n_new >= MAX_NEW
    return txt, truncated


def hidden_pass(pids):
    """Teacher-forced trunk: post-norm last_hidden_state (то же, что pilot m.model(...))."""
    with torch.no_grad():
        trunk = m.model(input_ids=torch.tensor([pids]),
                        attention_mask=torch.ones(1, len(pids), dtype=torch.long),
                        use_cache=False)
    return trunk.last_hidden_state[0].float()


def margin_pass(pids):
    """mean top1-top2 logit-margin по позициям prompt'а (из logits, как в пилоте)."""
    with torch.no_grad():
        out = m(input_ids=torch.tensor([pids]),
                attention_mask=torch.ones(1, len(pids), dtype=torch.long),
                use_cache=False)
    lv = out.logits[0].float()
    top2 = torch.topk(lv, 2, dim=-1).values
    return float((top2[:, 0] - top2[:, 1]).mean())


def pred_score(pids):
    """PRED_i (r3 §R1'): mean_t ||h_b2(t)-h_fp(t)|| / mean_t ||h_fp(t)|| — per-position норма разности."""
    set_card('fp')
    h_fp = hidden_pass(pids)
    set_card('b2blk128')
    h_b2 = hidden_pass(pids)
    set_card('fp')
    diff = torch.norm(h_b2 - h_fp, dim=-1)
    base = torch.norm(h_fp, dim=-1)
    return float(diff.mean() / base.mean())


# ================= ШАГ 0: дым 3 предмета × 4 карты (цена + форма генераций) =================
set_card('fp')
items_sorted = sorted(items, key=lambda x: (x['facet'], x['i']))
smoke = [items_sorted[0], items_sorted[20], items_sorted[60]]   # по первому предмету с каждого из трёх фасетов (алфавит: CODE_0/KNOW_0/MATH_0)

# F8: детерминизм greedy — замером, не утверждением (TZ r4.2 F8)
t1 = time.time(); txt_d1, _ = gen_item(smoke[0])
txt_d2, _ = gen_item(smoke[0])
det_ok = txt_d1 == txt_d2
det_sec = time.time() - t1
print('@@LINE F8_DETERMINISM | double-gen item=%d equal=%s (%.1fs)' % (smoke[0]['i'], det_ok, det_sec), flush=True)
if not det_ok:
    print('FATAL F8: greedy НЕ детерминирован в этом окружении — прогон НЕ ВАЛИДЕН (TZ r4.2 F8)', flush=True)
    if tr:
        try:
            tr.log({'status': 'F8_fatal', 'step': time.time() - t0}); tr.finish()
        except Exception:
            pass
    dump_json_atomic(dict(meta=dict(script='experiments/e16/vf_gen_r1.py',
                                              script_sha=sha256(SCRIPT),
                                              git_commit=subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=str(ROOT)).stdout.strip(),
                                              status='F8_fatal_nondeterministic'),
                                    gens=dict(first=txt_d1, second=txt_d2)), str(OUT))
    sys.exit(3)

t_smoke = time.time()
smoke_rows = []
for card in ('fp',) + CARDS:
    set_card(card)
    for it in smoke:
        t1 = time.time()
        txt, trunc = gen_item(it)
        dt = time.time() - t1
        ok, ferr = score(txt, it['gold'], it['gtype'])
        ans = extract(txt) or ''
        smoke_rows.append((card, it['i'], it['facet'], dt, ok, ferr, trunc, ans[:40]))
        print('@@LINE SMOKE | %s item=%d %-4s %.1fs correct=%s fmt_err=%s trunc=%s | %r'
              % (card, it['i'], it['facet'], dt, ok, ferr, trunc, ans[:40]), flush=True)
sec_item = (time.time() - t_smoke) / (3 * 4)
est_h = (80 + 3 * 70) * sec_item / 3600.0   # оценка без PRED/NLL (~10-15% занижение, C2)
print('@@LINE SMOKE_PRICE | %.1f s/item est_full=%.1fh (при |S_fp|~70)' % (sec_item, est_h), flush=True)

# ================= ФАЗА A: fp на всех 80 =================
set_card('fp')
fp_res = {}
tA = time.time()
for k, it in enumerate(items):
    txt, trunc = gen_item(it)
    ok, ferr = score(txt, it['gold'], it['gtype'])
    fp_res[it['i']] = dict(text=txt, truncated=trunc, correct=bool(ok),
                           format_error=bool(ferr), ans=extract(txt))
    if (k + 1) % 10 == 0:
        print('@@LINE fp | %d/80 t=%.0fs' % (k + 1, time.time() - t0), flush=True)
    if tr:
        try:
            tr.log({'stage_fp_item': k + 1, 'step': time.time() - t0})
        except Exception as e:
            print('trackio log off:', e, flush=True)
acc_fp = sum(fp_res[i]['correct'] for i in fp_res) / len(fp_res)
ferr_fp = sum(1 for i in fp_res if fp_res[i]['format_error'])
print('@@LINE CARD fp | acc=%.4f format_errors=%d t=%.0fs rss=%.1fG'
      % (acc_fp, ferr_fp, time.time() - tA, rss_gb()), flush=True)
if tr:
    try:
        tr.log({'card': 'fp', 'acc': acc_fp, 'stage': 'fp', 'step': time.time() - t0})
    except Exception as e:
        print('trackio log off:', e, flush=True)

G_FP = acc_fp >= ACC_FP_G
if not G_FP:
    print('@@LINE G-FP FAILED | acc_fp=%.4f < %.2f -> банк v2 слишком трудный, интерпретация запрещена (TZ r4)'
          % (acc_fp, ACC_FP_G), flush=True)
S_fp = [it['i'] for it in items if fp_res[it['i']]['correct']]

# ================= ФАЗА B: карты на S_fp (ОДНИ И ТЕЖЕ предметы, что fp) =================
card_res = {}
for card in CARDS:
    set_card(card)
    res = {}
    tB = time.time()
    for k, i in enumerate(S_fp):
        it = next(x for x in items if x['i'] == i)
        txt, trunc = gen_item(it)
        ok, ferr = score(txt, it['gold'], it['gtype'])
        res[i] = dict(text=txt, truncated=trunc, correct=bool(ok),
                      format_error=bool(ferr), ans=extract(txt))
        if (k + 1) % 10 == 0:
            print('@@LINE %s | %d/%d t=%.0fs' % (card, k + 1, len(S_fp), time.time() - t0), flush=True)
    acc_c = sum(1 for i in res if res[i]['correct']) / len(res) if res else None
    n_break = sum(1 for i in res if not res[i]['correct'])   # S_fp: fp все верны
    ferr_c = sum(1 for i in res if res[i]['format_error'])
    print('@@LINE CARD %s | acc=%.4f n_break=%d format_errors=%d t=%.0fs rss=%.1fG'
          % (card, acc_c if acc_c is not None else float('nan'), n_break, ferr_c,
             time.time() - tB, rss_gb()), flush=True)
    if tr:
        try:
            tr.log({'card': card, 'acc': acc_c, 'n_break': n_break, 'format_errors': ferr_c,
                    'stage': card, 'step': time.time() - t0})
        except Exception as e:
            print('trackio log off:', e, flush=True)
    card_res[card] = res

card_b4 = card_res['b4blk128']; card_b2 = card_res['b2blk128']; card_rn = card_res['rndnorm_b2']

# ================= КАНАЛ 2: text-agree (совпадение Answer-строки с fp) =================
def text_agree(res):
    agree = 0
    for i in S_fp:
        a_x = (extract(res[i]['text']) or '').lower()
        a_f = (extract(fp_res[i]['text']) or '').lower()
        if a_x == a_f:
            agree += 1
    return agree / len(S_fp) if S_fp else None


# ================= КАНАЛ 3: teacher-forced NLL gold (fp vs b2, на S_fp) =================
def gold_nll(pids, gold_tokens, card):
    """SUM logprob gold-токенов после prompt (как score_alts в пилоте, позиционное)."""
    set_card(card)
    P = len(pids)
    ids = torch.tensor([pids + list(gold_tokens)])
    am = torch.ones(1, len(ids[0]), dtype=torch.long)
    with torch.no_grad():
        out = m(input_ids=ids, attention_mask=am, use_cache=False)
    lv = out.logits[0].float()                       # (T, V); lv[k] -> распределение на позиции k+1
    lp = torch.log_softmax(lv[:-1], dim=-1)          # (T-1, V)
    gids = torch.tensor(list(gold_tokens))
    rows = torch.arange(P - 1, P + len(gids) - 1)    # gold_i сидит на позиции P+i, предсказывается lv[P+i-1]
    sc = float(lp[rows].gather(1, gids.unsqueeze(0)).sum())
    set_card('fp')
    return sc


nll_fp, nll_b2 = [], []
for i in S_fp[:40]:   # 40 предметов — достаточно для сравнения средних (SE ~1/sqrt(40))
    it = next(x for x in items if x['i'] == i)
    gt = tok(str(it['gold']), add_special_tokens=False)['input_ids']
    if not gt:
        continue
    nll_fp.append(gold_nll(it['_pids'], gt, 'fp'))
    nll_b2.append(gold_nll(it['_pids'], gt, 'b2blk128'))
mean_nll_fp = float(np.mean(nll_fp)) if nll_fp else None   # R1 (VF_GEN_CODE_REVIEW_r1): S_fp=∅ -> NaN ломает dump
mean_nll_b2 = float(np.mean(nll_b2)) if nll_b2 else None
print('@@LINE NLL | fp=%s b2=%s n=%d' % (
    None if mean_nll_fp is None else '%.3f' % mean_nll_fp,
    None if mean_nll_b2 is None else '%.3f' % mean_nll_b2, len(nll_fp)), flush=True)

# ================= PRED(b2) -> AUC на gen_break(b2) =================
set_card('fp')
pred_b2, margin_fp = [], []
for i in S_fp:
    it = next(x for x in items if x['i'] == i)
    p = pred_score(it['_pids'])
    pred_b2.append((i, p))
    mfp = margin_pass(it['_pids'])   # fp-карта (pred_score восстанавливает fp в конце)
    margin_fp.append((i, mfp))
    if tr:
        try:
            tr.log({'stage_pred_item': i, 'step': time.time() - t0})
        except Exception as e:
            print('trackio log off:', e, flush=True)
print('@@LINE PRED | done %d items t=%.0fs' % (len(pred_b2), time.time() - t0), flush=True)

labels = [0 if card_b2[i]['correct'] else 1 for i in S_fp]
scores = [p for i, p in pred_b2]
n_break_b2 = sum(labels)
A = auc(scores, labels) if n_break_b2 > 0 and n_break_b2 < len(labels) else None
perm_p = None; se_auc = None
if A is not None:
    m_pos, n_neg = n_break_b2, len(labels) - n_break_b2
    se_auc = float(np.sqrt(A * (1 - A) * (1 / m_pos + 1 / n_neg)))
    obs = A
    rng = np.random.RandomState(SEED)
    ge = 0
    for _ in range(NPERM):
        perm = rng.permutation(labels)
        a_p = auc(scores, list(perm))
        if a_p is not None and a_p >= obs - 1e-15:
            ge += 1
    perm_p = (1 + ge) / (1 + NPERM)
print('@@LINE V-F2 | n_break=%d AUC=%s SE=%s perm_p=%s (AUC_TH=%.2f)' %
      (n_break_b2, None if A is None else round(A, 4),
       None if se_auc is None else round(se_auc, 4),
       None if perm_p is None else round(perm_p, 4), AUC_TH), flush=True)

# ================= ВЕРДИКТЫ (правила из docstring, исполняются ниже) =================
V = {}
p_b2_le = p_b2_ge = None   # задаются в ветке G_FP=True (артефакт binom_tail)
if not G_FP:
    V['Q1'] = 'NO_INTERPRETATION: acc_fp < 0.80, банк v2 слишком трудный'
    V['Q2'] = 'NO_INTERPRETATION'
else:
    p_b2 = binom_p(n_break_b2, len(S_fp))   # H0: b2 бросает монетку на fp-решённых (F5: binomial/sign)
    p_b2_le, p_b2_ge = binom_tails(n_break_b2, len(S_fp))   # R2 (VF_GEN_CODE_REVIEW_r1): публикация направления хвоста (правило не меняется: двусторонний, TZ F5)
    V['Q1'] = ('YES: n_break(b2)=%d binom/sign p=%.4g' % (n_break_b2, p_b2)) if (n_break_b2 >= FLOOR_BREAK and p_b2 < 0.05) \
        else ('NO: n_break(b2)=%d binom/sign p=%.4g' % (n_break_b2, p_b2))
    if n_break_b2 < FLOOR_BREAK:
        V['Q2'] = 'UNANSWERABLE(power): n_break=%d < %d; next_step=банк 100 предметов; budget=1 прогон' % (n_break_b2, FLOOR_BREAK)
    elif A is None:
        V['Q2'] = 'UNANSWERABLE(data)'
    else:
        V['Q2'] = ('YES: AUC=%.4f SE=%.4f p=%.4g' % (A, se_auc, perm_p)) if (A >= AUC_TH and perm_p < 0.05) \
            else ('NO: AUC=%.4f SE=%.4f p=%.4g' % (A, se_auc, perm_p))
        V['Q2_note'] = ('F4 (TZ r4.2): PRED покрывает ущерб в hidden-состояниях prompt\u2019а; '
                        'отрицательный Q2 не исключает decoding-stage-канал; next_step = '
                        'PRED-вариант на hidden собственной генерации, budget = 1 допрогон')
print('@@LINE VERDICTS | %s' % json.dumps(V, ensure_ascii=False), flush=True)

artifact = dict(
    meta=dict(script='experiments/e16/vf_gen_r1.py', script_sha=sha256(SCRIPT),
              git_commit=subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=str(ROOT)).stdout.strip(),
              seed=SEED, bank_sha=canon, bank=str(BANK), machine='vf-gen-r4.3',
              cards=['fp'] + list(CARDS), max_new_tokens=MAX_NEW, nperm=NPERM,
              extraction_spec=dict(
                  answer_line='последняя строка генерации, начинающаяся "answer:" (регистр не важен); '
                               'F2: если такой строки НЕТ (включая обрезание) -> предмет НЕВЕРНЫЙ + format_error',
                  num=r'F3 regex `-?\d+(?:\.\d+)?`, ПОСЛЕДНЕЕ вхождение, точное float-равенство с gold',
                  str='F7: lower+trim к обеим сторонам; верно = (ans==gold) ИЛИ (gold в ans)'),
              started_at=time.strftime('%Y-%m-%dT%H:%M:%S'),
              finished_at=time.strftime('%Y-%m-%dT%H:%M:%S'),
              note=('TZ r4.3 R5 (ограничение F8): F8-самопроверка = double-gen ОДНОГО предмета внутри рана (equal=True). ' +
                    'Межпроцессная неопределённость greedy на CPU НЕ исключена этим тестом (замер 10.12: процесс ' +
                    'ран-1 достиг Answer: 42 за <=128 токенов на MATH i=0, два свежих процесса - нет, ответ на токене 189; ' +
                    'logs /tmp/vf_gen_r1.log vs /tmp/vf_det_check.log). На сравнение карт в рамках ОДНОГО рана не влияет ' +
                    '(все карты в одном процессе).')),
    gates=dict(g_fp=bool(G_FP), acc_fp_gate=ACC_FP_G, bank_sha_ok=True,
               smoke_sec_item=float(sec_item), f8_determinism_ok=True),
    acc=dict(fp=float(acc_fp),
             b4blk128=float(sum(1 for i in card_b4 if card_b4[i]['correct']) / len(S_fp)) if S_fp else None,
             b2blk128=float(sum(1 for i in card_b2 if card_b2[i]['correct']) / len(S_fp)) if S_fp else None,
             rndnorm_b2=float(sum(1 for i in card_rn if card_rn[i]['correct']) / len(S_fp)) if S_fp else None),
    format_errors=dict(fp=int(ferr_fp),
                       b4blk128=int(sum(1 for i in card_b4 if card_b4[i]['format_error'])),
                       b2blk128=int(sum(1 for i in card_b2 if card_b2[i]['format_error'])),
                       rndnorm_b2=int(sum(1 for i in card_rn if card_rn[i]['format_error']))),
    S_fp=S_fp,
    n_break=dict(b4blk128=int(sum(1 for i in card_b4 if not card_b4[i]['correct'])),
                 b2blk128=int(n_break_b2),
                 rndnorm_b2=int(sum(1 for i in card_rn if not card_rn[i]['correct']))),
    binom_tail=dict(k=int(n_break_b2), n=int(len(S_fp)),
                    p_le=None if p_b2_le is None else float(p_b2_le),
                    p_ge=None if p_b2_ge is None else float(p_b2_ge),
                    tail=None if p_b2_le is None else ('lower' if p_b2_le <= p_b2_ge else 'upper'),
                    rule='two-sided 2*min(p_le,p_ge)<0.05 (TZ r4.2 F5); lower-tail = break\u2019ов МЕНЬШЕ, чем у монетки'),
    text_agree=dict(b4blk128=text_agree(card_b4), b2blk128=text_agree(card_b2),
                    rndnorm_b2=text_agree(card_rn)),
    nll_channel=dict(fp=mean_nll_fp, b2=mean_nll_b2, n=int(len(nll_fp)),
                     note='sum logprob gold-токенов после prompt, fp vs b2, первые 40 S_fp'),
    pred=dict(scores={str(i): p for i, p in pred_b2},
              margin_fp={str(i): m for i, m in margin_fp},
              AUC_b2=None if A is None else float(A),
              se_auc=None if se_auc is None else float(se_auc),
              perm_p=None if perm_p is None else float(perm_p),
              n_break=int(n_break_b2)),
    verdicts=V,
    gens=dict(fp={str(i): fp_res[i] for i in fp_res},
              b4blk128={str(i): card_b4[i] for i in card_b4},
              b2blk128={str(i): card_b2[i] for i in card_b2},
              rndnorm_b2={str(i): card_rn[i] for i in card_rn}),
    smoke=[dict(card=c, i=i, facet=fc, sec=s, correct=k, format_error=fe, truncated=t, ans=a)
           for c, i, fc, s, k, fe, t, a in smoke_rows],
)


def finish(status):
    artifact['meta']['status'] = status
    artifact['meta']['duration_s'] = int(time.time() - t0)
    artifact['meta']['peak_rss_gb'] = round(rss_gb(), 2)
    dump_json_atomic(artifact, str(OUT))
    print('@@LINE FINAL | status=%s t=%.0fs rss=%.1fG' % (status, time.time() - t0, rss_gb()), flush=True)
    print('VF_GEN_R1_DONE | %s' % OUT, flush=True)
    if tr:
        try:
            tr.log({'status': status, 'step': time.time() - t0})
            tr.finish()
        except Exception:
            pass


try:
    finish('ok')
except Exception:
    import traceback
    traceback.print_exc()
    finish('crash')
    sys.exit(1)
