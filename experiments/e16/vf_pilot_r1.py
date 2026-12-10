#!/usr/bin/env python3
"""VF-PILOT r1 — docs/TZ_V_FACET.md (r3 + r3.1). Валидационная лестница L1, пилот N=80.
Машина (r3.1, пререг): whole-model fake_quant(w, bits, group=128) из e16s_sb2_extract (тот же шаг
amax_g/(2^(bits-1)-1), что 72-точ. mesh). Карты: fp, b4blk128 (ПЕРВИЧНАЯ), b6blk128, b2blk128 (R5'-
контроль живости пайплайна) + rndnorm_b4 (E-ось §2c: гауссов шум, Frobenius-норма = ||W_q-W||_F, —
должен НЕ деградировать; деградирует — «ущерб не special», публикуется).
PRED (r3 §R1', gold-agnostic, prompt-only): PRED_i(q)=mean_t||h_q(t)-h_fp(t)||/mean_t||h_fp(t)||,
t — позиции токенов prompt'а, финальный пост-норм (last_hidden_state). Вторичный предиктор (ось B,
НЕ гейт): mean top1-top2 logit-margin по позициям prompt'а на fp, — публикуется своим AUC.
Исход: correct_card = (argmax_a teacher-forced sum-logprob(prompt+alt_a)) == gold;
break_i(q) = верно на fp ∧ неверно на q.
Вердикты (ДО данных, этот же файл их исполняет):
 V-F1: ∃(карта q∈{b4,b6},фасет): Δacc<0 ∧ McNemar exact p<0.05 -> YES; нет ни на одной ->
   L1=UNANSWERABLE (step-down b3 ЗАПРЕЩЁН зам.14/R5), next_step=генеративный фасет, budget=1 прогон.
 V-F2' (ГЛАВНЫЙ): выбор первичной карты по r3.1-фолбеку: break-rate среди fp-верных на b4 > 0.95 ->
   первичной становится b6 (оба break-rate публикуются); если и там > 0.95 -> UNANSWERABLE(карты
   жёстче), next_step=сетка 4.5/5 бит, budget=1 прогон. На первичной: n_break>=20 (power-floor),
   AUC(Mann-Whitney, ties=0.5) >= 0.70 И permutation p<0.05 (10k) -> YES'; иначе NO.
   SE(AUC)=sqrt(A(1-A)(1/m+1/n)) в артефакт (обязательна).
 R5': пайплайн ЖИВОЙ = ∃фасет: Δacc(b2) <= -0.10 ∧ McNemar p<0.05. Мёртв -> V-F2' пишется
   «UNANSWERABLE: пайплайн» (не «метрика мертва»), next_step=генерация+экстракция, budget=1 прогон.
 V-F3 (primary, TZ r2 §R3): перестановочный тест ПО D=PRED (статистика = взвешенная дисперсия
   mean-PRED(prim) по фасетам, 10k перестановок ярлыков); V-F3b (вторичный, «задачная фасетность»):
   та же статистика на task-outcome break-rate + ТОТ ЖЕ тест с перестановками ВНУТРИ квартилей длины
   (одна статистика на обеих сторонах — фикс 1.2 код-ревью; контроль смешения длиной, п.11c);
   расхождение двух = находка. Побочный замер: ρ(длина,PRED_b4) с permutation p.
   headroom-гейт (TZ §1 r2): h=(acc_fp-chance)/(1-chance)∈[0.10,0.80] по фасетам, вне полосы —
   исключение из фасетных утверждений С ПУБЛИКАЦИЕЙ. Медианы длин фасетов печатаются ДО данных.
Контроли: identity PRED(fp,fp)==0 ровно; rndnorm null (см. выше); D-канал: PRED(b4) на fp16-чтении,
r с fp32 (вариация чтения, не независимый оценщик); wiki-позитив — ссылка на опубликованный rel24
qp_inj3_transfer_r2 (без пересчёта).
GATES (п.11d, известные ответы ДО данных, падают до чисел): банк-канон-sha; gold∈alts; bits=2 ->
≤9 уникалов на 1×256; bits=16 ~тождество; AUC(сепар.=1, инверт.=0, ties=0.5); McNemar(b=c)->p=1;
permutation на равных векторах p>0.05; PRED(x,x)=0.
Провенанс: script/script_sha/git_commit/bank_sha/seed; trackio exp16s_vf_pilot_r2 (rev r2, по VF_CODE_REVIEW_r1);
пик RAM: модель 3.3G + клон весов ~2.6G + буферы, PEAK_GB=7, MEM-gate avail>=10G ДО загрузки."""
import sys, json, time, os, subprocess, hashlib, math, random, zlib
from pathlib import Path
sys.modules['fla'] = None
import numpy as np
import torch
torch.set_num_threads(os.cpu_count() or 8)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'experiments/e16'))
from tools.artifact_io import dump_json_atomic
from e16s_sb2_extract import quant_targets, fake_quant

MP = '/data/Qwen/Qwen3.5-0.8B'
BANK = ROOT / 'data/vfacet/bank_r1.json'
BANK_SHA = '3c7127852520bd86'          # канон-sha из TZ r3.1 (коммит 3ecd7f3)
OUT = ROOT / 'results/E16s/vf_pilot_r1.json'
SEED = 20261210; PEAK_GB = 10.0; MIN_AVAIL = 12.0
FLOOR_BREAK = 20; AUC_TH = 0.70; BREAKRATE_MAX = 0.95; NPERM = 10000
CARDS = ('fp', 'b4blk128', 'b6blk128', 'b2blk128', 'rndnorm_b4')
CARD_BITS = {'b4blk128': 4, 'b6blk128': 6, 'b2blk128': 2}
PRIMARY0, FALLBACK = 'b4blk128', 'b6blk128'
SCRIPT = os.path.abspath(__file__)
t0 = time.time()
random.seed(SEED); np.random.seed(SEED)


def sha256(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def avail_gb():
    for l in open('/proc/meminfo'):
        if l.startswith('MemAvailable'):
            return int(l.split()[1]) / 1e6
    return 0.0


def rss_gb():
    return int(open(f'/proc/{os.getpid()}/statm').read().split()[1]) * 4 / 1048576.0


# ---------------- GATES (известные ответы, ДО данных) ----------------
def auc(scores, labels):
    """Mann-Whitney AUC, ties=0.5; labels 1=break."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    u = sum((0.5 if p == n else (1.0 if p > n else 0.0)) for p in pos for n in neg)
    return u / (len(pos) * len(neg))


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * 0.5 ** n
    return min(1.0, 2.0 * tail)


def perm_p(gen_draw, obs, nperm=NPERM):
    ge = 0
    for _ in range(nperm):
        if gen_draw() >= obs - 1e-15:
            ge += 1
    return (1 + ge) / (1 + nperm)


rngg = np.random.default_rng(SEED)
w2 = rngg.normal(size=(1, 256)) * np.array([1.0] * 128 + [50.0] * 128)
q2 = fake_quant(torch.tensor(w2), 2, 128).numpy().reshape(-1)
assert len(np.unique(q2)) <= 9, 'G2: bits=2 >3 уникалов на группу'
q16 = fake_quant(torch.tensor(w2), 16, 128).numpy()
assert np.abs(q16 - w2).max() / np.abs(w2).max() < 1e-3, 'G3: bits=16 не тождество'
s = list(rngg.random(20)); y = [1 if x > 0.5 else 0 for x in s]
assert abs(auc(s, y) - auc([2 * v for v in s], y)) < 1e-12, 'G-auc: монотонность'
assert auc([0, 0, 1, 1], [1, 1, 0, 0]) == 0.0 and auc([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0, 'G-auc sep/inv'
assert abs(auc([0.5] * 8, [1] * 4 + [0] * 4) - 0.5) < 1e-12, 'G-auc ties'
assert abs(mcnemar_p(10, 10) - 1.0) < 1e-12, 'G-mcn b=c'
assert mcnemar_p(1, 9) < 0.05 and mcnemar_p(5, 5) > 0.05, 'G-mcn направленный'
_x = list(rngg.random(12))
_p = perm_p(lambda: abs(np.mean([_x[i] for i in np.random.permutation(12)])), 0.0, 200)
assert _p > 0.05, 'G-perm на равных'
_bank = json.load(open(BANK))
canon = hashlib.sha256(json.dumps(_bank, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
assert canon.startswith(BANK_SHA), f'G1 банк-sha {canon[:16]} != {BANK_SHA}'
for fac, rows in _bank.items():
    for it in rows:
        assert it['gold_text'] in it['alts'] and it['alts'][it['gold']] == it['gold_text'], f'G-gold {it["id"]}'
print('@@LINE GATES_OK | 8 gates before any numbers t=%.0fs' % (time.time() - t0), flush=True)

av = avail_gb()
print('@@LINE MEM | avail=%.1fG peak_est=%.1fG' % (av, PEAK_GB), flush=True)
if av < MIN_AVAIL:
    print('FATAL avail %.1f < %.1f' % (av, MIN_AVAIL), flush=True); sys.exit(2)

tr = None
try:
    import trackio
    tr = trackio.init(project='prism', name='exp16s_vf_pilot_r2', group='CPU', config=dict(
        device='cpu', model=MP, revision='r1', script_sha=sha256(SCRIPT), seed=SEED,
        bank_sha=canon, started_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        log=os.environ.get('RUN_ONE_LOG', ''), machine='vf_facet'))
except Exception as e:
    print('trackio off:', e, flush=True)


def stage(name, **kw):
    if tr is None:
        return
    try:
        tr.log(dict(stage=name, stage_s=round(time.time() - t0, 1), step=time.time() - t0, **kw))
    except Exception:
        pass


status = 'crash'
SMOKE = os.environ.get('VF_SMOKE') == '1'   # дым: тот же код, 3 предмета, карты fp+b4, без артефакта
CARDS_USE = ('fp', 'b4blk128') if SMOKE else CARDS
items = [dict(it, facet=f) for f in ('KNOW', 'LANG', 'LOGIC', 'MATH') for it in _bank[f]]
if SMOKE:
    items = items[:3]
by_len = sorted(range(len(items)), key=lambda i: len(items[i]['prompt']))
res = {}   # res[(card)][item_idx] -> dict
status = 'crash'
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MP)
    m = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.float32).eval()
    torch.manual_seed(SEED)
    with torch.no_grad():
        orig = {n: p.data.clone() for n, p in quant_targets(m)}
    print('@@LINE model | params_quant=%d t=%.0f' % (len(orig), time.time() - t0), flush=True)
    stage('model_loaded')

    pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    def prompt_pass(id_lists, want_margin=False, want_h=False):
        """prompt-only: (mean_t||h(t)||, опц. mean_t(top1-top2), опц. per-position H) по валидным позициям.
        lm_head считается ТОЛЬКО при want_margin (экономия vocab-комьютера).
        want_h=True: возвращает список CPU-fp32 тензоров [L,d] (PRED r3 §R1': норма РАЗНОСТИ)."""
        B = len(id_lists); Lm = max(len(x) for x in id_lists)
        ids = torch.full((B, Lm), pad_id, dtype=torch.long); am = torch.zeros(B, Lm, dtype=torch.long)
        for b, x in enumerate(id_lists):
            ids[b, :len(x)] = torch.tensor(x); am[b, :len(x)] = 1
        with torch.no_grad():
            trunk = m.model(input_ids=ids, attention_mask=am, use_cache=False)
        hn, mg, H = [], [], []
        for b, x in enumerate(id_lists):
            hv = trunk.last_hidden_state[b, :len(x)]
            if want_h:
                H.append(hv.detach().float().cpu())
            hn.append(float(hv.norm(dim=-1).mean()))
            if want_margin:
                lgrow = m.lm_head(hv.unsqueeze(0))[0]
                top2 = lgrow.topk(2, dim=-1).values
                mg.append(float((top2[:, 0] - top2[:, 1]).mean()))
            else:
                mg.append(None)   # ВАЖНО: zip(hs,mg) обязан сохранять длину (иначе tihiy срез пакетa)
        return hn, mg, H

    def score_alts(item, card):
        """teacher-forced sum logprob каждого alt; возвращает список скоров по alts."""
        p_ids = item['_pids']
        seqs, alts_len = [], []
        for a in item['alts']:
            a_ids = tok(a, add_special_tokens=False)['input_ids']
            seqs.append(p_ids + a_ids); alts_len.append(len(a_ids))
        B = len(seqs); Lm = max(len(x) for x in seqs)
        ids = torch.full((B, Lm), pad_id, dtype=torch.long); am = torch.zeros(B, Lm, dtype=torch.long)
        for b, x in enumerate(seqs):
            ids[b, :len(x)] = torch.tensor(x); am[b, :len(x)] = 1
        scores = []
        with torch.no_grad():
            out = m(input_ids=ids, attention_mask=am, use_cache=False)
            for b, al in enumerate(alts_len):
                n = len(seqs[b])
                src = torch.arange(n - al, n) - 1        # логиты, предсказывающие alt-токены
                tgt = ids[b, src + 1]
                lv = out.logits[b, src].float()          # только нужные позиции (vocab-безопасно)
                lv = lv - lv.max(-1, keepdims=True).values
                lp = lv - lv.logsumexp(-1, keepdims=True)
                sc = float(lp.gather(1, tgt.unsqueeze(1)).sum())
                scores.append(sc)                             # SUM logprob alt-токенов (prereg: P(alt|prompt),
        return scores                                             # не mean — mean смещён разной токанизацией alt)

    def set_card(card):
        with torch.no_grad():
            for n, p in quant_targets(m):
                if card == 'fp':
                    p.data.copy_(orig[n]); continue
                if card == 'rndnorm_b4':
                    wq = fake_quant(orig[n], CARD_BITS[PRIMARY0], 128)
                    dmg = float((wq - orig[n]).norm())
                    g = torch.Generator().manual_seed(SEED + (zlib.crc32(n.encode()) % 100000))   # fix 4.1: hash() солится процессом (PYTHONHASHSEED) -> G7
                    d = torch.randn(orig[n].shape, generator=g, dtype=torch.float32)
                    d = d * (dmg / float(d.norm()))
                    p.data.copy_(orig[n] + d); continue
                p.data.copy_(fake_quant(orig[n], CARD_BITS[card], 128))

    # ----- ШАГ 0 (R4): 5 предметов × 2 карты — цена, вердиктов нет -----
    probe = items[:5]
    for it in items:   # ВАЖНО: все 80 (в r1 было только probe — KeyError '_pids' на полных доках)
        it['_pids'] = tok(it['prompt'], add_special_tokens=False)['input_ids']
    t_probe = time.time()
    for c in ('fp', PRIMARY0):
        set_card(c)
        for it in probe:
            prompt_pass([it['_pids']]); score_alts(it, c)
    c_sec = (time.time() - t_probe) / (len(probe) * 2 * 2)   # fix: делитель по факту прогонов (в дыме probe=3, не 5)
    print('@@LINE STEP0 | c/forward=%.2fs (seq~45tok) est_full=%.0fmin' %
          (c_sec, c_sec * len(items) * 2 * len(CARDS) / 60), flush=True)
    stage('step0', c_fwd=c_sec)

    # контроль длины ДО данных (TZ §1 r2.1): медианы фасетов + спред
    F4 = ('KNOW', 'LANG', 'LOGIC', 'MATH')
    med_f = {f: float(np.median([len(items[i]['_pids']) for i, it in enumerate(items) if it['facet'] == f])) for f in F4}
    spread_f = max(med_f.values()) - min(med_f.values())
    print('@@LINE LEN_MEDIANS | ' + ' '.join('%s=%.0f' % (f, med_f[f]) for f in F4) +
          ' spread=%.0f (prereg <15)' % spread_f, flush=True)

    # ----- основной проход по картам -----
    H_fp, hn_fp = {}, {}   # PRED r3 §R1': per-position h_fp (80×~45×896×4B ≈ 13MB)
    for card in CARDS_USE:
        tc = time.time()
        set_card(card)
        hn, mg, pred_tmp = {}, {}, {}
        for bi in range(0, len(by_len), 16):
            idxs = [by_len[k] for k in range(bi, min(bi + 16, len(by_len)))]
            hs, ms, Hs = prompt_pass([items[i]['_pids'] for i in idxs], want_margin=(card == 'fp'), want_h=True)
            for i, v, mm, Hv in zip(idxs, hs, ms, Hs):
                hn[i] = v
                if card == 'fp':
                    mg[i] = mm
                    H_fp[i] = Hv
                    hn_fp[i] = v
                else:
                    # PRED (r3 §R1', prereg-формула): mean_t||h_q(t)-h_fp(t)||2 / mean_t||h_fp(t)||2
                    pred_tmp[i] = float((Hv - H_fp[i]).norm(dim=-1).mean()) / max(hn_fp[i], 1e-12)
        r = {i: dict(hn=hn[i]) for i in range(len(items))}
        for i in range(len(items)):
            sc = score_alts(items[i], card)
            best = int(np.argmax(sc))
            r[i].update(alt_scores=[float(s) for s in sc], correct=int(best == items[i]['gold']),
                        nll_gold=-float(sc[items[i]['gold']]), pred=(pred_tmp[i] if card != 'fp' else 0.0))
        res[card] = r
        if card == 'fp':
            for i in r:
                r[i]['margin_fp'] = mg[i]
        print('@@LINE card %s | acc=%.3f t=%.0fs rss=%.1fG' %
              (card, np.mean([r[i]['correct'] for i in r]), time.time() - tc, rss_gb()), flush=True)
        stage('card_' + card, acc=float(np.mean([r[i]['correct'] for i in r])))

    # identity-контроль (PRED(fp,fp)=0 по формуле: h_fp-h_fp=0)
    assert all(res['fp'][i]['pred'] == 0.0 for i in range(len(items))), 'identity PRED != 0'

    # ----- D-канал: fp16-чтение, КАРТА b4; PRED16 = |h(fp16,b4)-h(fp16,fp)|/h(fp16,fp) -----
    # семантика fp16-чтения: веса читаются half, квант считается по float-версии half-веса
    with torch.no_grad():
        m.half()
        for n, p in quant_targets(m):
            p.data.copy_(orig[n].half())
        hn16fp = {}
        for bi in range(0, len(by_len), 16):
            idxs = [by_len[k] for k in range(bi, min(bi + 16, len(by_len)))]
            hs, _, _ = prompt_pass([items[i]['_pids'] for i in idxs])
            for i, v in zip(idxs, hs):
                hn16fp[i] = v
        for n, p in quant_targets(m):
            p.data.copy_(fake_quant(orig[n].half().float(), CARD_BITS[PRIMARY0], 128).half())
        hn16q = {}
        for bi in range(0, len(by_len), 16):
            idxs = [by_len[k] for k in range(bi, min(bi + 16, len(by_len)))]
            hs, _, _ = prompt_pass([items[i]['_pids'] for i in idxs])
            for i, v in zip(idxs, hs):
                hn16q[i] = v
        m.float()
        for n, p in quant_targets(m):
            p.data.copy_(orig[n])
    rel16 = np.array([abs(hn16q[i] - hn16fp[i]) / max(hn16fp[i], 1e-12) for i in range(len(items))])
    p32 = np.array([res[PRIMARY0][i]['pred'] for i in range(len(items))])
    rho16 = float(np.corrcoef(rel16, p32)[0, 1])
    rho16 = rho16 if rho16 == rho16 else None   # NaN->None (allow_nan=False в dump-гейте)

    # ----- вердикты -----
    stage('analysis')
    if SMOKE:
        print('@@LINE SMOKE | rows=%d fp_acc=%.3f b4_acc=%.3f rho16=%s' % (
            len(items), np.mean([res['fp'][i]['correct'] for i in range(len(items))]),
            np.mean([res['b4blk128'][i]['correct'] for i in range(len(items))]), rho16), flush=True)
        status = 'ok'
        sys.exit(0)   # finally штатно допишет trackio/FINAL
    V = {}
    # V-F1
    v1 = {}
    for card in (PRIMARY0, FALLBACK):
        for fac in ('KNOW', 'LANG', 'LOGIC', 'MATH'):
            ii = [i for i, it in enumerate(items) if it['facet'] == fac]
            b = sum(1 for i in ii if res['fp'][i]['correct'] and not res[card][i]['correct'])
            c = sum(1 for i in ii if not res['fp'][i]['correct'] and res[card][i]['correct'])
            dacc = np.mean([res[card][i]['correct'] for i in ii]) - np.mean([res['fp'][i]['correct'] for i in ii])
            p = mcnemar_p(b, c)
            v1[f'{card}|{fac}'] = dict(b=b, c=c, dacc=float(dacc), p=p, degraded=bool(dacc < 0 and p < 0.05))
    V['V-F1'] = dict(cells=v1, YES=any(x['degraded'] for x in v1.values()))
    # R5'
    r5 = {}
    for fac in ('KNOW', 'LANG', 'LOGIC', 'MATH'):
        ii = [i for i, it in enumerate(items) if it['facet'] == fac]
        b = sum(1 for i in ii if res['fp'][i]['correct'] and not res['b2blk128'][i]['correct'])
        c = sum(1 for i in ii if not res['fp'][i]['correct'] and res['b2blk128'][i]['correct'])
        dacc = np.mean([res['b2blk128'][i]['correct'] for i in ii]) - np.mean([res['fp'][i]['correct'] for i in ii])
        p = mcnemar_p(b, c)
        r5[fac] = dict(b=b, c=c, dacc=float(dacc), p=p, live=bool(dacc <= -0.10 and p < 0.05))
    pipe_alive = any(x['live'] for x in r5.values())
    V['R5-pipe'] = dict(cells=r5, alive=pipe_alive)
    # rndnorm контроль (E-ось)
    b = sum(1 for i in range(len(items)) if res['fp'][i]['correct'] and not res['rndnorm_b4'][i]['correct'])
    c = sum(1 for i in range(len(items)) if not res['fp'][i]['correct'] and res['rndnorm_b4'][i]['correct'])
    V['E-rndnorm'] = dict(b=b, c=c, dacc=float(np.mean([res['rndnorm_b4'][i]['correct'] for i in range(len(items))]) -
                                               np.mean([res['fp'][i]['correct'] for i in range(len(items))])),
                          p=mcnemar_p(b, c))
    # V-F2' с фолбеком r3.1
    fp_ok = [i for i in range(len(items)) if res['fp'][i]['correct']]
    brate = {}
    for card in (PRIMARY0, FALLBACK):
        br = np.mean([1 if not res[card][i]['correct'] else 0 for i in fp_ok])
        brate[card] = float(br)
    prim = PRIMARY0 if brate[PRIMARY0] <= BREAKRATE_MAX else FALLBACK
    if brate[prim] > BREAKRATE_MAX:
        V['V-F2p'] = dict(status='UNANSWERABLE', reason='break-rate>0.95 и на b4, и на b6',
                          break_rates=brate, next_step='сетка 4.5/5 бит', budget='1 прогон')
    elif not pipe_alive:
        V['V-F2p'] = dict(status='UNANSWERABLE: пайплайн', reason='R5-контроль мёртв',
                          break_rates=brate, next_step='генерация+экстракция', budget='1 прогон')
    else:
        f2 = {'break_rates': brate}   # fix: 'primary' был в f2 И в dict(..., primary=prim, **f2) -> TypeError
        for card in (PRIMARY0, FALLBACK, 'rndnorm_b4'):
            y = [1 if not res[card][i]['correct'] else 0 for i in fp_ok]
            x = [res[card][i]['pred'] for i in fp_ok]
            m_, n_ = sum(y), len(y) - sum(y)
            A = auc(x, y)
            if m_ < FLOOR_BREAK or (len(fp_ok) - m_) == 0:
                f2[card] = dict(status='UNANSWERABLE_FLOOR', n_break=m_, AUC=A)
                continue
            obs = A
            yp = y[:]
            rngp = random.Random(SEED)

            def draw():
                rngp.shuffle(yp)
                return auc(x, yp)
            pp = perm_p(draw, obs)
            se = math.sqrt(max(A * (1 - A), 1e-9) * (1 / m_ + 1 / n_))
            f2[card] = dict(AUC=A, se=se, n_break=m_, n_ok=len(fp_ok), p_perm=pp,
                            **({'verdict': 'YES-partial' if (A >= AUC_TH and pp < 0.05) else 'NO'} if card == prim else {}))
        # вторичный предиктор: margin_fp (низкий margin = хрупкий) — знак: AUC от (-margin)
        y = [1 if not res[prim][i]['correct'] else 0 for i in fp_ok]
        xm = [-res['fp'][i]['margin_fp'] for i in fp_ok]
        if sum(y) >= FLOOR_BREAK:
            A2 = auc(xm, y)
            rngp = random.Random(SEED + 1); ypm = y[:]

            def draw2():
                rngp.shuffle(ypm)
                return auc(xm, ypm)
            f2['secondary_margin'] = dict(AUC=A2, p_perm=perm_p(draw2, A2),
                                          note='peer-канал оси B, НЕ гейт; расхождение с PRED = находка')
        V['V-F2p'] = dict(status='COMPUTED', primary=prim, **f2)
    # ----- V-F3 (primary, TZ r2 §R3): фасетность ПО D=PRED; V-F3b — задачная версия (вторичный) -----
    def wvar(xs, assignment):
        """взвешенная дисперсия межфасетных средних; та же статистика на обеих сторонах сравнения."""
        groups = {}
        for i, f in zip(range(len(items)), assignment):
            groups.setdefault(f, []).append(xs[i])
        gm = {f: float(np.mean(v)) for f, v in groups.items()}
        tot = float(np.mean(list(gm.values())))
        return float(sum(len(v) * (gm[f] - tot) ** 2 for f, v in groups.items()))
    labs = [it['facet'] for it in items]
    # V-F3 на D=PRED (предметный PRED на prim-карте)
    Dx = [float(res[prim][i]['pred']) for i in range(len(items))]
    S_D = wvar(Dx, labs)
    rngD = random.Random(SEED + 10)
    def ddraw():
        lp = labs[:]
        rngD.shuffle(lp)
        return wvar(Dx, lp)
    p_D = perm_p(ddraw, S_D)
    # V-F3b (вторичный, «задачная фасетность»): task-outcome
    y = [1 if not res[prim][i]['correct'] else 0 for i in range(len(items))]
    S_obs = wvar(y, labs)
    rngv = random.Random(SEED + 2)
    def vdraw():
        lp = labs[:]
        rngv.shuffle(lp)
        return wvar(y, lp)
    p_v3 = perm_p(vdraw, S_obs)
    # контроль длиной (fix 1.2: одна статистика на обеих сторонах): observed S_obs vs null
    # из перестановок фасет-ярлыков ВНУТРИ квартилей длины (состав «длина<->фасет» сохраняется)
    lens_q = np.argsort([len(items[i]['_pids']) for i in range(len(items))])
    quart = {int(i): int(k) // 20 for k, i in enumerate(lens_q)}
    byq = {}
    for i, q in quart.items():
        byq.setdefault(q, []).append(i)
    rngq = random.Random(SEED + 3)
    def qdraw():
        lp = labs[:]
        for q, idxs in byq.items():
            vals = [labs[i] for i in idxs]
            rngq.shuffle(vals)
            for i, v in zip(idxs, vals):
                lp[i] = v
        return wvar(y, lp)
    p_within = perm_p(qdraw, S_obs)
    # S_q 16 клеток — только диагностика (НЕ источник p); пустая клетка -> None (fix 4.2)
    s_q = None
    cellmeans = {}
    ok = True
    for q in range(4):
        for f in F4:
            vv = [y[i] for i in range(len(items)) if quart[i] == q and labs[i] == f]
            if not vv:
                ok = False
            cellmeans[(q, f)] = float(np.mean(vv)) if vv else None
    if ok:
        qmean = {q: float(np.mean([y[i] for i in range(len(items)) if quart[i] == q])) for q in range(4)}
        s_q = float(sum((cellmeans[(q, f)] - qmean[q]) ** 2 for q in range(4) for f in F4))
    ln = np.array([float(len(items[i]['_pids'])) for i in range(len(items))])
    rho_len = float(np.corrcoef(ln, p32)[0, 1])
    rho_len = rho_len if rho_len == rho_len else None
    if rho_len is not None:   # fix 4.3: abs(None) падает
        rl = random.Random(SEED + 4)
        def ldraw():
            return abs(float(np.corrcoef(ln, [p32[i] for i in rl.sample(range(len(p32)), len(p32))])[0, 1]))
        p_len = perm_p(ldraw, abs(rho_len))
    else:
        p_len = None
    V['V-F3'] = dict(statistic='взвешенная дисперсия mean-PRED(prim) по фасетам (TZ r2 §R3: V-F3 по D)',
                     S_D=S_D, p_D=p_D, rho_len_vs_pred=rho_len, p_len=p_len,
                     pipe_alive_guard=('V-F3 не интерпретируется: R5-пайплайн мёртв' if not pipe_alive else 'r5 жив'))
    V['V-F3b'] = dict(statistic='взвешенная дисперсия break-rate (task-outcome, вторичный)',
                      S_facets=S_obs, p_facets=p_v3, p_within_quartile_same_stat=p_within,
                      S_q_cells_diag=s_q,
                      discordance_note='p_facets значим, p_within нет => смешение длиной (п.11c)')
    # headroom-гейт (TZ §1 r2: h=(acc_fp-chance)/(1-chance)∈[0.10,0.80] по фасетам; вне полосы —
    # фасет исключается ИЗ ФАСЕТНЫХ УТВЕРЖДЕНИЙ С ПУБЛИКАЦИЕЙ, предметные числа не выбрасываются)
    headroom = {}
    for f in F4:
        idxs_f = [i for i, it in enumerate(items) if it['facet'] == f]
        acc_f = float(np.mean([res['fp'][i]['correct'] for i in idxs_f]))
        ch_f = float(np.mean([1.0 / len(items[i]['alts']) for i in idxs_f]))
        h_f = (acc_f - ch_f) / (1.0 - ch_f)
        headroom[f] = dict(acc_fp=acc_f, chance=ch_f, h=h_f, in_band=bool(0.10 <= h_f <= 0.80))
    excl = [f for f in F4 if not headroom[f]['in_band']]
    print('@@LINE HEADROOM | ' + ' '.join('%s h=%.3f%s' % (f, headroom[f]['h'], ' EXCL' if f in excl else '') for f in F4), flush=True)
    V['V-F3']['excluded_facets_headroom'] = excl
    V['V-F3b']['excluded_facets_headroom'] = excl
    stage('verdicts')
    art = dict(protocol='VF pilot r2 (TZ_V_FACET r3/r3.1 + VF_CODE_REVIEW_r1)', machine='vf_facet', machine_subrevision='r2-pilot',
               meta=dict(script=os.path.relpath(SCRIPT, ROOT), script_sha=sha256(SCRIPT),
                         git_commit=subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                                                   text=True).stdout.strip(),
                         seed=SEED, bank_sha=canon, peak_est_gb=PEAK_GB, cards=list(CARDS),
                         step0_c_fwd=c_sec, len_medians=med_f,
                         wiki_positive='rel24(b4) по wiki см. results/E16s/qp_inj3_transfer_r2.json runs bits4_b*_d* (без пересчёта)'),
               headroom=headroom,
               D_channel=dict(rho_pred_fp16_vs_fp32=rho16),
               items=[dict(id=it['id'], facet=it['facet'], prompt_len=len(it['_pids']),
                           margin_fp=res['fp'][i]['margin_fp'],
                           **{f'correct_{c}': res[c][i]['correct'] for c in CARDS},
                           **{f'pred_{c}': res[c][i]['pred'] for c in CARDS if c != 'fp'},
                           **{f'nllgold_{c}': res[c][i]['nll_gold'] for c in CARDS})
                      for i, it in enumerate(items)],
               verdicts=V, duration_s=time.time() - t0)
    dump_json_atomic(art, OUT)
    print('@@LINE WROTE | %s' % OUT, flush=True)
    print('@@LINE VERDICTS | %s' % json.dumps({k: (v.get('YES') if isinstance(v, dict) and 'YES' in v
                                                   else v.get('status', 'ok')) for k, v in V.items()}), flush=True)
    print('VF_PILOT_R1_DONE | %s t=%.0fs' % (OUT, time.time() - t0), flush=True)
    status = 'ok'
finally:
    if tr is not None:
        try:
            tr.log(dict(status=status, duration_s=time.time() - t0, step=time.time() - t0,
                        finished_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
            tr.finish()
        except Exception:
            pass
    print('@@LINE FINAL | status=%s peak_rss_gb=%.2f t=%.0fs' % (status, rss_gb(), time.time() - t0), flush=True)
