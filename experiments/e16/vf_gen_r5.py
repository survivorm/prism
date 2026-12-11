#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""VF GEN r5 — docs/TZ_V_FACET.md r5 (ОТМЕНЯЕТ r1-r4.3 по перечисленному в r5).
Банк v3 (RU, KNOW/RIDD/CODE/LANG x20, MATH убран полностью). Модель (пререг r5):
  R2. RU-якорь «Ответ:»: answer_line = последняя строка, начинающаяся «ответ:» (регистр не важен).
      F2 сохранён: нет такой строки -> предмет НЕВЕРНЫЙ + format_error (на QUANT-картах;
      на fp — см. skip).
  R3. SKIP-политика (решение оператора: «зацикливание без ответа = вопрос слишком сложный»):
      на fp32 петля ИЛИ trunc по MAX_NEW => SKIPPED (НЕ «неверно»), исключается из
      знаменателя G-FP: acc_fp = |S_fp| / (n_bank - n_skipped_fp); skip перекрывает correct
      (дегенеративная генерация не может быть базой сравнения, даже если «угадала»).
      На QUANT-картах skip НЕТ: петля/trunc = НЕВЕРНО (F2) — fp-генерация была чистой,
      поломку внёс квант. Петли карт публикуются диагностикой (card_loops).
  R4. F7b: складка ё->е обеим сторонам str-сравнения.
  R5. MAX_NEW=256 (здоровые direct-генерации 9-30 токенов, замер /tmp/vf_v3_probe.log;
      потолок режет только лупы, они skip).
  R6. Power-пол: |S_fp|>=20, иначе Q1/Q2 = UNANSWERABLE(power), next_step=банк v4 (160),
      budget=1 прогон.
  Карты/контроль/статистика БЕЗ ИЗМЕНЕНИЙ от r4.3: fp / b4blk128 / b2blk128 (первичная) /
  rndnorm_b2 (magnitude-matched, F1); F3 num-regex последний вход, точное float-равенство;
  F5 двусторонний точный binom (публикация p_le/p_ge и направления); F8 double-gen в думе;
  Q2: AUC>=0.70 И permutation p<0.05 (10k, сид в артефакте); PRED = mean_t ||h_b2-h_fp|| /
  mean_t ||h_fp|| (per-position); NLL-канал fp vs b2 на первых 40 S_fp; text-agree канал.
  Формат промпта direct (без «пошагово») — по замеру direct 3/8 vs step 2/8+2 trunc.
CPU-квант машины: sys.modules['fla']=None до transformers -> чистый PyTorch (как r1).
GATES (известные ответы, ДО данных): банк-sha; экстракция RU-якорь (верно/неверно/нет
якоря/число/знак/lower); ё-складка в обе стороны; луп-детектор (норма=False, якорный
спам=True, «Ответ: 56»x10=True); AUC(1/0/ties); binom(1,1)=1, (0,20)<0.001.
Вердикты (ДО данных): Q1: n_break(b2)>=10 И p<0.05 -> YES, иначе NO;
  G_FP=False -> NO_INTERPRETATION; |S_fp|<20 -> UNANSWERABLE(power).
Провенанс: script/script_sha/git_commit/bank_sha/seed; trackio exp16s_vf_gen_r5.
Пик RAM ~ модель 3.3G + клон 2.6G + буферы; PEAK_GB=10; MEM-gate avail>=12G ДО загрузки.
LANG-предметы = вынужденный выбор из двух (шанс 0.5) — учитывать при чтении acc."""
import sys, json, time, os, subprocess, hashlib, math, re
from pathlib import Path

sys.modules['fla'] = None   # CPU-квант машины TZ r4.1: форс чистого PyTorch-пути linear attention

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'experiments/e16'))
from tools.artifact_io import dump_json_atomic
from e16s_sb2_extract import quant_targets, fake_quant

MP = '/data/Qwen/Qwen3.5-0.8B'
BANK = ROOT / 'data/vfacet/bank_v3.json'
BANK_SHA = '72748428b0b78ad1722dcb4ac03c29dd116be32695a201eaafdcd32d4ef722d2'
OUT = ROOT / 'results/E16s/vf_gen_r5.json'
SEED = 20261210; PEAK_GB = 10.0; MIN_AVAIL = 12.0
MAX_NEW = 256; NPERM = 10000          # TZ r5 R5 (в r4.3 было 512)
FLOOR_BREAK = 10; AUC_TH = 0.70; ACC_FP_G = 0.80; FLOOR_SFP = 20   # r5 R6
CARDS = ('b4blk128', 'b2blk128', 'rndnorm_b2')
CARD_BITS = {'b4blk128': 4, 'b2blk128': 2}
SCRIPT = os.path.abspath(__file__)
t0 = time.time()
START_TS = time.strftime('%Y-%m-%dT%H:%M:%S')   # фикс провенанс-бага r4.3 (started_at==finished_at)
np.random.seed(SEED)


def sha256(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def avail_gb():
    for l in open('/proc/meminfo'):
        if l.startswith('MemAvailable'):
            return int(l.split()[1]) / 1e6
    return 0.0


def rss_gb():
    return int(open('/proc/%d/statm' % os.getpid()).read().split()[1]) * 4 / 1048576.0


# ---------------- экстракция (TZ r5: RU-якорь + F7b ё-складка) ----------------
NUM_RE = r'-?\d+(?:\.\d+)?'   # F3: regex зафиксирован ДОСЛОВНО (TZ r4.2 F3, без изменений)
ANCHOR = 'ответ:'

def fold(s):
    """F7b (r5 R4): lower+trim + складка ё->е; обе стороны сравнения."""
    return s.strip().lower().replace('ё', 'е')


def answer_line(text):
    """R2: последняя строка, начинающаяся «ответ:»; None если нет."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    m = [l for l in lines if l.lower().startswith(ANCHOR)]
    return m[-1] if m else None


def extract(text):
    ln = answer_line(text)
    if ln is None:
        return None
    return re.sub(r'^ответ\s*:\s*', '', ln, flags=re.I).strip()


def score(text, gold, gtype):
    """-> (correct, format_error). F2: нет «Ответ:»-строки = неверно + флаг."""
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
    a, g = fold(ans), fold(gold)          # F7+F7b
    return (a == g or g in a), False


def looped(text):
    """R3 детектор петли. Три канала (все = петля):
    (a) в ОДНОЙ строке якорь «ответ» повторён >=4 раз («Ответ: Ответ: Ответ: ...»);
    (b) одна и та же строка (len>=10, по префиксу 40) повторена >=5 раз («Ответ: 56» x80);
    (c) одна и та же Answer-строка (ненормированно) >=4 раза (ловит и «Ответ: X» покороче)."""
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


# ---------------- GATES (известные ответы, ДО данных) ----------------
_bank = json.load(open(BANK))
canon = hashlib.sha256(json.dumps(_bank, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
assert canon == BANK_SHA, 'G1 банк-sha %s != %s' % (canon[:16], BANK_SHA[:16])
n_gate = 1
_g = [
    # RU-якорь, эталоны скоринга (известные ответы)
    (score("Ответ: 8", "8", "num") == (True, False), 'G-ext num'),
    (score("Рассуждение.\nОтвет: Париж", "Париж", "str") == (True, False), 'G-ext str не на финальной строке'),
    (score("Рассуждение Ответ: 8", "8", "num") == (False, True), 'G-ext F2: якорь не в начале строки'),
    (score("Думаю, восемь\nОтвет: восемь", "8", "num") == (False, False), 'G-ext слово != число'),
    (score("Всё сложно", "8", "num") == (False, True), 'G-ext F2: нет якоря'),
    (score("Ответ: -2", "-2", "num") == (True, False), 'G-ext F3: знак'),
    (score("Ответ: -2", "2", "num") == (False, False), 'G-ext F3: -2 != 2'),
    (score("Ответ: H2O", "h2o", "str") == (True, False), 'G-ext F7 lower'),
    # F7b ё-складка в ОБЕ стороны
    (score("Ответ: Лёд", "лёд", "str") == (True, False), 'G-fold заглавная'),
    (score("Ответ: лед", "лёд", "str") == (True, False), 'G-fold ans без ё'),
    (score("Ответ: лёд", "лед", "str") == (True, False), 'G-fold gold без ё'),
    # луп-детектор (известные ответы)
    (looped("Это ответ.\nОтвет: тень") is False, 'G-loop норма'),
    (looped("Ответ: Ответ: Ответ: Ответ: х") is True, 'G-loop якорный спам'),
    (looped("Ход рассуждений.\n" + "Ответ: 56\n" * 10) is True, 'G-loop строка-повтор'),
    (looped("Ответ: снег\nОтвет: снег\nОтвет: снег\nОтвет: снег\n") is True, 'G-loop answer x4'),
]
for ok, name in _g:
    assert ok, name
n_gate += len(_g)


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
n_gate += 2


def binom_tails(k, n):
    """(P(X<=k), P(X>=k)), X~Bin(n, 0.5). n=0 -> (1.0, 1.0)."""
    if n == 0:
        return 1.0, 1.0
    p_le = sum(math.comb(n, i) * 0.5 ** n for i in range(k + 1))
    p_ge = sum(math.comb(n, i) * 0.5 ** n for i in range(k, n + 1))
    return p_le, p_ge


def binom_p(k, n):
    p_le, p_ge = binom_tails(k, n)
    return min(1.0, 2.0 * min(p_le, p_ge))


assert binom_p(1, 1) == 1.0, 'G-binom'
assert binom_p(0, 20) < 0.001, 'G-binom направленный'
n_gate += 2
print('@@LINE GATES_OK | %d gates before any numbers t=%.0fs' % (n_gate, time.time() - t0), flush=True)

av = avail_gb()
print('@@LINE MEM | avail=%.1fG peak_est=%.1fG' % (av, PEAK_GB), flush=True)
if av < MIN_AVAIL:
    print('FATAL avail %.1f < %.1f' % (av, MIN_AVAIL), flush=True); sys.exit(2)

tr = None
try:
    import trackio
    tr = trackio.init(project='prism', name='exp16s_vf_gen_r5', group='CPU', config=dict(
        device='cpu', model=MP, revision='r5', script_sha=sha256(SCRIPT), seed=SEED,
        bank_sha=BANK_SHA[:16], started_at=START_TS))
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
            if card == 'rndnorm_b2':   # F1: magnitude-matched (норма = b2-урон)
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
    with torch.no_grad():
        trunk = m.model(input_ids=torch.tensor([pids]),
                        attention_mask=torch.ones(1, len(pids), dtype=torch.long),
                        use_cache=False)
    return trunk.last_hidden_state[0].float()


def margin_pass(pids):
    with torch.no_grad():
        out = m(input_ids=torch.tensor([pids]),
                attention_mask=torch.ones(1, len(pids), dtype=torch.long),
                use_cache=False)
    lv = out.logits[0].float()
    top2 = torch.topk(lv, 2, dim=-1).values
    return float((top2[:, 0] - top2[:, 1]).mean())


def pred_score(pids):
    """PRED_i (r3 §R1'): mean_t ||h_b2(t)-h_fp(t)|| / mean_t ||h_fp(t)||."""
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
smoke = [items_sorted[0], items_sorted[20], items_sorted[60]]

# F8: детерминизм greedy — замером (TZ r4.2 F8; ограничение r4.3 R5 публикуется в meta.note)
t1 = time.time(); txt_d1, _ = gen_item(smoke[0])
txt_d2, _ = gen_item(smoke[0])
det_ok = txt_d1 == txt_d2
print('@@LINE F8_DETERMINISM | double-gen item=%d equal=%s (%.1fs)' % (smoke[0]['i'], det_ok, time.time() - t1), flush=True)
if not det_ok:
    print('FATAL F8: greedy НЕ детерминирован — прогон НЕ ВАЛИДЕН (TZ r4.2 F8)', flush=True)
    if tr:
        try:
            tr.log({'status': 'F8_fatal', 'step': time.time() - t0}); tr.finish()
        except Exception:
            pass
    dump_json_atomic(dict(meta=dict(script='experiments/e16/vf_gen_r5.py', script_sha=sha256(SCRIPT),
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
        lp = looped(txt)
        ans = extract(txt) or ''
        smoke_rows.append((card, it['i'], it['facet'], dt, ok, ferr, trunc, lp, ans[:40]))
        print('@@LINE SMOKE | %s item=%d %-4s %.1fs correct=%s fmt_err=%s trunc=%s loop=%s | %r'
              % (card, it['i'], it['facet'], dt, ok, ferr, trunc, lp, ans[:40]), flush=True)
sec_item = (time.time() - t_smoke) / (3 * 4)
est_h = (80 + 3 * 45) * sec_item / 3600.0   # |S_fp|~45 (после скипов), без PRED/NLL
print('@@LINE SMOKE_PRICE | %.1f s/item est_full=%.1fh (при |S_fp|~45)' % (sec_item, est_h), flush=True)

# ================= ФАЗА A: fp на всех 80 = скрининг банка (r5 R3) =================
set_card('fp')
fp_res = {}
tA = time.time()
for k, it in enumerate(items):
    txt, trunc = gen_item(it)
    ok, ferr = score(txt, it['gold'], it['gtype'])
    lp = looped(txt)
    skip = bool(trunc or lp)          # r5 R3: skip перекрывает correct
    reason = ('trunc' if trunc else '') + ('+loop' if lp else '')
    fp_res[it['i']] = dict(text=txt, truncated=trunc, correct=bool(ok),
                           format_error=bool(ferr), loop=lp, skipped=skip,
                           skip_reason=reason.lstrip('+') or None,
                           ans=extract(txt))
    if (k + 1) % 10 == 0:
        print('@@LINE fp | %d/80 t=%.0fs' % (k + 1, time.time() - t0), flush=True)
    if tr:
        try:
            tr.log({'stage_fp_item': k + 1, 'step': time.time() - t0})
        except Exception as e:
            print('trackio log off:', e, flush=True)
n_skip = sum(1 for i in fp_res if fp_res[i]['skipped'])
n_att = len(fp_res) - n_skip
# r5 R3: acc_fp = |S_fp|/(n_bank-n_skipped): и числитель, и знаменатель только по NOT-skipped
# (иначе skipped-correct — «угадал в петле» — попал бы в числитель при исключённом знаменателе).
acc_fp = (sum(1 for i in fp_res if fp_res[i]['correct'] and not fp_res[i]['skipped']) / n_att) if n_att else 0.0
ferr_fp = sum(1 for i in fp_res if fp_res[i]['format_error'] and not fp_res[i]['skipped'])
print('@@LINE CARD fp | acc=%.4f (n_att=%d) skipped=%d format_errors=%d t=%.0fs rss=%.1fG'
      % (acc_fp, n_att, n_skip, ferr_fp, time.time() - tA, rss_gb()), flush=True)
if tr:
    try:
        tr.log({'card': 'fp', 'acc': acc_fp, 'n_skipped': n_skip, 'stage': 'fp', 'step': time.time() - t0})
    except Exception as e:
        print('trackio log off:', e, flush=True)

G_FP = acc_fp >= ACC_FP_G
if not G_FP:
    print('@@LINE G-FP FAILED | acc_fp=%.4f < %.2f на attempted — банк v3 труден и для знания'
          % (acc_fp, ACC_FP_G), flush=True)
S_fp = [it['i'] for it in items if fp_res[it['i']]['correct'] and not fp_res[it['i']]['skipped']]
print('@@LINE S_FP | |S_fp|=%d (пол %d)' % (len(S_fp), FLOOR_SFP), flush=True)

# ================= ФАЗА B: карты на S_fp (те же предметы; skip не применяется, F2) ==========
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
        # P1 VF_R5_CODE_REVIEW_r1: TZ R3 «на QUANT-картах петля/trunc = НЕВЕРНО» —
        # score() петли не видит (petля с верным ответом давала correct=True).
        # raw_correct публикуется для sensitivity-канала (R9).
        res[i] = dict(text=txt, truncated=trunc,
                      correct=bool(ok) and not trunc and not lp,
                      raw_correct=bool(ok),
                      format_error=bool(ferr), loop=lp, ans=extract(txt))
        if (k + 1) % 10 == 0:
            print('@@LINE %s | %d/%d t=%.0fs' % (card, k + 1, len(S_fp), time.time() - t0), flush=True)
    acc_c = sum(1 for i in res if res[i]['correct']) / len(res) if res else None
    n_break = sum(1 for i in res if not res[i]['correct'])
    ferr_c = sum(1 for i in res if res[i]['format_error'])
    loop_c = sum(1 for i in res if res[i]['loop'])
    print('@@LINE CARD %s | acc=%s n_break=%d format_errors=%d loops=%d t=%.0fs rss=%.1fG'
          % (card, 'nan' if acc_c is None else '%.4f' % acc_c, n_break, ferr_c, loop_c,
             time.time() - tB, rss_gb()), flush=True)
    if tr:
        try:
            tr.log({'card': card, 'acc': acc_c, 'n_break': n_break, 'format_errors': ferr_c,
                    'stage': card, 'step': time.time() - t0})
        except Exception as e:
            print('trackio log off:', e, flush=True)
    card_res[card] = res

card_b4 = card_res['b4blk128']; card_b2 = card_res['b2blk128']; card_rn = card_res['rndnorm_b2']


# ================= КАНАЛ 2: text-agree =================
def text_agree(res):
    agree = 0
    for i in S_fp:
        a_x = fold(extract(res[i]['text']) or '')
        a_f = fold(extract(fp_res[i]['text']) or '')
        if a_x == a_f:
            agree += 1
    return agree / len(S_fp) if S_fp else None


# ================= КАНАЛ 3: teacher-forced NLL gold (fp vs b2, на первых 40 S_fp) ==========
def gold_nll(pids, gold_tokens, card):
    set_card(card)
    P = len(pids)
    ids = torch.tensor([pids + list(gold_tokens)])
    am = torch.ones(1, len(ids[0]), dtype=torch.long)
    with torch.no_grad():
        out = m(input_ids=ids, attention_mask=am, use_cache=False)
    lv = out.logits[0].float()
    lp = torch.log_softmax(lv[:-1], dim=-1)
    gids = torch.tensor(list(gold_tokens))
    rows = torch.arange(P - 1, P + len(gids) - 1)
    sc = float(lp[rows].gather(1, gids.unsqueeze(0)).sum())
    set_card('fp')
    return sc


nll_fp, nll_b2 = [], []
for i in S_fp[:40]:
    it = next(x for x in items if x['i'] == i)
    gt = tok(str(it['gold']), add_special_tokens=False)['input_ids']
    if not gt:
        continue
    nll_fp.append(gold_nll(it['_pids'], gt, 'fp'))
    nll_b2.append(gold_nll(it['_pids'], gt, 'b2blk128'))
mean_nll_fp = float(np.mean(nll_fp)) if nll_fp else None
mean_nll_b2 = float(np.mean(nll_b2)) if nll_b2 else None
print('@@LINE NLL | fp=%s b2=%s n=%d' % (
    None if mean_nll_fp is None else '%.3f' % mean_nll_fp,
    None if mean_nll_b2 is None else '%.3f' % mean_nll_b2, len(nll_fp)), flush=True)

# ================= PRED(b2) -> AUC на gen_break(b2) =================
set_card('fp')
pred_b2, margin_fp = [], []
for i in S_fp:
    it = next(x for x in items if x['i'] == i)
    pred_b2.append((i, pred_score(it['_pids'])))
    margin_fp.append((i, margin_pass(it['_pids'])))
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

# ================= ВЕРДИКТЫ (правила зафиксированы ДО данных) =================
V = {}
p_b2_le = p_b2_ge = None
if not G_FP:
    V['Q1'] = 'NO_INTERPRETATION: acc_fp=%.4f < %.2f на attempted (n_att=%d, skipped=%d)' % (acc_fp, ACC_FP_G, n_att, n_skip)
    V['Q2'] = 'NO_INTERPRETATION'
elif len(S_fp) < FLOOR_SFP:
    V['Q1'] = 'UNANSWERABLE(power): |S_fp|=%d < %d (r5 R6); next_step=банк v4 (160 предметов); budget=1 прогон' % (len(S_fp), FLOOR_SFP)
    V['Q2'] = V['Q1']
else:
    p_b2 = binom_p(n_break_b2, len(S_fp))
    p_b2_le, p_b2_ge = binom_tails(n_break_b2, len(S_fp))
    V['Q1'] = ('YES: n_break(b2)=%d binom/sign p=%.4g' % (n_break_b2, p_b2)) if (n_break_b2 >= FLOOR_BREAK and p_b2 < 0.05) \
        else ('NO: n_break(b2)=%d binom/sign p=%.4g' % (n_break_b2, p_b2))
    if n_break_b2 < FLOOR_BREAK:
        V['Q2'] = 'UNANSWERABLE(power): n_break=%d < %d; next_step=банк v4; budget=1 прогон' % (n_break_b2, FLOOR_BREAK)
    elif A is None:
        V['Q2'] = 'UNANSWERABLE(data)'
    else:
        V['Q2'] = ('YES: AUC=%.4f SE=%.4f p=%.4g' % (A, se_auc, perm_p)) if (A >= AUC_TH and perm_p < 0.05) \
            else ('NO: AUC=%.4f SE=%.4f p=%.4g' % (A, se_auc, perm_p))
        V['Q2_note'] = ('F4 (TZ r4.2): PRED покрывает ущерб в hidden prompt\u2019а; '
                        'отрицательный Q2 не исключает decoding-stage-канал; next_step = '
                        'PRED-вариант на hidden собственной генерации, budget = 1 допрогон')
print('@@LINE VERDICTS | %s' % json.dumps(V, ensure_ascii=False), flush=True)

artifact = dict(
    meta=dict(script='experiments/e16/vf_gen_r5.py', script_sha=sha256(SCRIPT),
              git_commit=subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=str(ROOT)).stdout.strip(),
              seed=SEED, bank_sha=canon, bank=str(BANK), machine='vf-gen-r5',
              cards=['fp'] + list(CARDS), max_new_tokens=MAX_NEW, nperm=NPERM,
              extraction_spec=dict(
                  answer_line='R2: последняя строка генерации, начинающаяся «ответ:» (регистр не важен); '
                              'F2 (на QUANT-картах): нет строки -> НЕВЕРНЫЙ + format_error',
                  num=r'F3 regex `-?\d+(?:\.\d+)?`, ПОСЛЕДНЕЕ вхождение, точное float-равенство',
                  str='F7+F7b: lower+trim+складка ё->е к обеим сторонам; верно = (ans==gold) ИЛИ (gold в ans)',
                  skip='R3: на fp петля ИЛИ trunc => SKIPPED (в знаменатель acc_fp не входит, '
                       'skip перекрывает correct); на QUANT-картах петля/trunc = неверно (F2)'),
              started_at=START_TS,
              finished_at=time.strftime('%Y-%m-%dT%H:%M:%S'),
              note=('TZ r4.3 R5 (ограничение F8): double-gen проверяет ВНУТРИРАННЫЙ детерминизм; '
                    'межпроцессная неопределённость greedy на CPU не исключена, но на сравнение '
                    'карт в одном ране не влияет. LANG-предметы = вынужденный выбор из двух (шанс 0.5).')),
    gates=dict(g_fp=bool(G_FP), acc_fp_gate=ACC_FP_G, floor_sfp=FLOOR_SFP, sfp_ok=bool(len(S_fp) >= FLOOR_SFP),
               bank_sha_ok=True, smoke_sec_item=float(sec_item), f8_determinism_ok=True),
    acc=dict(fp=float(acc_fp),
             b4blk128=float(sum(1 for i in card_b4 if card_b4[i]['correct']) / len(S_fp)) if S_fp else None,
             b2blk128=float(sum(1 for i in card_b2 if card_b2[i]['correct']) / len(S_fp)) if S_fp else None,
             rndnorm_b2=float(sum(1 for i in card_rn if card_rn[i]['correct']) / len(S_fp)) if S_fp else None),
    format_errors=dict(fp=int(ferr_fp),
                       b4blk128=int(sum(1 for i in card_b4 if card_b4[i]['format_error'])),
                       b2blk128=int(sum(1 for i in card_b2 if card_b2[i]['format_error'])),
                       rndnorm_b2=int(sum(1 for i in card_rn if card_rn[i]['format_error']))),
    card_loops=dict(b4blk128=int(sum(1 for i in card_b4 if card_b4[i]['loop'])),
                    b2blk128=int(sum(1 for i in card_b2 if card_b2[i]['loop'])),
                    rndnorm_b2=int(sum(1 for i in card_rn if card_rn[i]['loop']))),
    fp_screening=dict(n_bank=80, n_skipped=int(n_skip), n_attempted=int(n_att),
                      skipped={str(i): fp_res[i]['skip_reason'] for i in fp_res if fp_res[i]['skipped']}),
    S_fp=S_fp,
    n_break=dict(b4blk128=int(sum(1 for i in card_b4 if not card_b4[i]['correct'])),
                 b2blk128=int(n_break_b2),
                 rndnorm_b2=int(sum(1 for i in card_rn if not card_rn[i]['correct']))),
    binom_tail=dict(k=int(n_break_b2), n=int(len(S_fp)),
                    p_le=None if p_b2_le is None else float(p_b2_le),
                    p_ge=None if p_b2_ge is None else float(p_b2_ge),
                    tail=None if p_b2_le is None else ('lower' if p_b2_le <= p_b2_ge else 'upper'),
                    rule='two-sided 2*min(p_le,p_ge)<0.05 (TZ r4.2 F5); lower-tail = break-ов МЕНЬШЕ, чем у монетки'),
    text_agree=dict(b4blk128=text_agree(card_b4), b2blk128=text_agree(card_b2),
                    rndnorm_b2=text_agree(card_rn)),
    nll_channel=dict(fp=mean_nll_fp, b2=mean_nll_b2, n=int(len(nll_fp)),
                     note='sum logprob gold-токенов после prompt, fp vs b2, первые 40 S_fp'),
    pred=dict(scores={str(i): p for i, p in pred_b2},
              margin_fp={str(i): mm for i, mm in margin_fp},
              AUC_b2=None if A is None else float(A),
              se_auc=None if se_auc is None else float(se_auc),
              perm_p=None if perm_p is None else float(perm_p),
              n_break=int(n_break_b2)),
    verdicts=V,
    gens=dict(fp={str(i): fp_res[i] for i in fp_res},
              b4blk128={str(i): card_b4[i] for i in card_b4},
              b2blk128={str(i): card_b2[i] for i in card_b2},
              rndnorm_b2={str(i): card_rn[i] for i in card_rn}),
    smoke=[dict(card=c, i=i, facet=fc, sec=s, correct=k, format_error=fe, truncated=t, loop=lp, ans=a)
           for c, i, fc, s, k, fe, t, lp, a in smoke_rows],
)


def finish(status):
    artifact['meta']['status'] = status
    artifact['meta']['duration_s'] = int(time.time() - t0)
    artifact['meta']['peak_rss_gb'] = round(rss_gb(), 2)
    dump_json_atomic(artifact, str(OUT))
    print('@@LINE FINAL | status=%s t=%.0fs rss=%.1fG' % (status, time.time() - t0, rss_gb()), flush=True)
    print('VF_GEN_R5_DONE | %s' % OUT, flush=True)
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
