#!/usr/bin/env python
"""QP-INJ3-TRANSFER r2 — передаточная функция t_b(L) и показатель α (TZ docs/TZ_QP_INJ3_TRANSFER.md r3/r4).
Рамка: каскад с усилением G_L=‖h_L‖/‖h_{L−1}‖, аддитивный damage D_b; rel=1/SNR.
Правила решения ЗАФИКСИрованы в TZ ДО данных (in_gain_band / absorption / UNANSWERABLE;
α:=−наклон(log rel24 vs log qmax), α_doc по 6 документам, без bootstrap-CI).
Ключевые отличия от inj2: (a) artifact-дамП полной точностью ( inj2 ‖h‖ печатал с 2 знаков —
корень ошибки 10.12); (b) α-сетка с ОДНОЙ ручкой bits при grp=128 фикс (гейт N6; inj2 3bit шёл
с grp=32 — его пары 3/4bit для α невалидны, ОТЗЫВ в TZ r3); (c) трек A2: agree_fp/agree_truth/ΔNLL.
Каналы: A=чётные доки(14,37,44), C=нечётные(3,21,51), B=гейт float32/float64-реплики норм,
E=гейты N1,N2,N4,N6. Механика срезов/хуков — как inj2 (AUDIT §Корень 2b), не перепроверяется.
r2 (постмортем r1-краша): (1) t_curve база сдвинута b→b+1 — начало damage ИЗМЕРЕНО
(blk0→hidden_states[1] d=2.01, blk23→[24]; /tmp/damage_onset.log): в r1 база стояла на входе
блока b, где damage тождественно 0 → t≡nan, гейт N4 не пустил артефакт (гейт отработал).
(2) DIAG считается из REFH с измеренной семантикой слотов (hook-величины r1 были подписаны
неверно); числа аудита 6.59/38.6 остаются НЕ воспроизведёнными (определение не восстановлено).
(3) A2 = agree_fp (top-1 vs fp32 — семантический канал по заземляющей поправке 10.12),
agree_truth и ΔNLL по всем 6 документам. Правила вердиктов Q1/Q2 не менялись."""
import sys, json, time, os, subprocess, hashlib
from pathlib import Path
sys.modules['fla'] = None
import torch
sys.path.insert(0, '/home/survivor/work/prism/experiments/e16')
sys.path.insert(0, '/home/survivor/work/prism/tools')
from e16s_sb2_extract import quant_targets, fake_quant
import artifact_io

AVAIL_MIN = 10.5
avail = int(open('/proc/meminfo').read().split('MemAvailable:')[1].split('kB')[0]) / 1048576
if avail < AVAIL_MIN:
    print(f'FATAL avail={avail:.1f}G'); sys.exit(1)
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.1f}s]', *a, flush=True)
def rss(): return int(open(f'/proc/{os.getpid()}/statm').read().split()[1])*4/1048576

dev = Path('/data/Qwen/Qwen3.5-0.8B')
RUN_NAME = 'qp_inj3_transfer_r2'
REVISION = 'r2'
GRP = 128                      # ЕДИНСТВЕННОЕ значение grp во всех точках (TZ N6)
BITS_GRID = (3, 4, 5, 6)
BLKS = (0, 12, 23)
DOC_IDX = (14, 37, 44, 3, 21, 51)
ND = len(DOC_IDX)
SCRIPT_SHA = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
GIT_COMMIT = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()

import trackio
RUN = None
try:
    RUN = trackio.init(project='prism', name=RUN_NAME, group='CPU',
                       config={'started_at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'device': 'cpu',
                               'model': 'Qwen3.5-0.8B', 'log': 'logs/E16s/qp_inj3.log',
                               'revision': REVISION, 'script_sha': SCRIPT_SHA,
                               'bits': list(BITS_GRID), 'grp': GRP, 'blks': list(BLKS),
                               'docs': list(DOC_IDX), 'avail_gb_at_init': round(avail, 1)})
    RUN.log({'t': 0.0, 'stage': 'init'})
except Exception as e:  # noqa: BLE001
    log(f'trackio init FAILED: {type(e).__name__}: {e} — продолжаем без трекера')

def tk_stage(name):
    try:
        if RUN is not None:
            RUN.log({'t': time.time() - t0, 'stage': name, 'stage_s': time.time() - t0})
    except Exception as e:  # noqa: BLE001
        log(f'trackio stage FAILED: {type(e).__name__}: {e}')

def tk_pt(**kw):
    try:
        if RUN is not None:
            RUN.log({'t': time.time() - t0, **kw})
    except Exception as e:  # noqa: BLE001
        log(f'trackio pt FAILED: {type(e).__name__}: {e}')

def finish(status):
    try:
        if RUN is not None:
            RUN.log({'t': time.time() - t0, 'status': status,
                     'finished_at': time.strftime('%Y-%m-%dT%H:%M:%S')})
            RUN.finish()
    except Exception as e:  # noqa: BLE001
        log(f'trackio finish FAILED: {type(e).__name__}: {e}')

def norm_gate(v32, v64, what):
    if v32 == 0 and v64 == 0:
        return
    r = abs(v32 - v64) / max(abs(v64), 1e-30)
    assert r < 1e-5, f'B-гейт {what}: f32={v32!r} f64={v64!r} rel={r:.2e}'

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(str(dev))
    m = AutoModelForCausalLM.from_pretrained(str(dev), dtype=torch.float32).eval()
    eptr = m.model.embed_tokens.weight.data_ptr()
    orig = {n: p.data.clone() for n, p in quant_targets(m)}
    L, RAWS = 24, 25
    log(f'модель RSS={rss():.1f}G')
    tk_stage('load_done')

    texts = json.loads(Path('/home/survivor/work/prism/data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json').read_text())['texts']
    IDS = [tok(texts[i][:180], return_tensors='pt').input_ids for i in DOC_IDX]
    for j, i in enumerate(DOC_IDX):
        log(f'док{j} src_idx={i} n_tok={IDS[j].shape[1]}')

    def set_arm(keep, bits):
        assert GRP == 128, f'N6: grp={GRP} — сетка должна идти с grp=128 фикс'
        for n, p in quant_targets(m):
            p.data.copy_(fake_quant(p.data, bits, GRP) if (keep is not None and p.data_ptr() != eptr and keep(n)) else orig[n])

    @torch.no_grad()
    def fwd_one(ids, keep=None, bits=None):
        set_arm(keep, bits)
        RAW = {}
        hk = m.model.norm.register_forward_pre_hook(lambda mod, i: RAW.__setitem__('x', i[0][0].detach()))
        try:
            o = m(input_ids=ids, use_cache=False, output_hidden_states=True)
        finally:
            hk.remove()
        hs = [h[0].float() for h in o.hidden_states] + [RAW['x'].float()]
        return hs, o.logits[0].float()

    def nll(logits, ids):
        ls = torch.log_softmax(logits.double(), dim=-1)
        return float(-ls.gather(1, ids[0].unsqueeze(1).cpu()).mean())

    # базовые fp32 прогоны (все 6 документов) — и N1-гейт детерминизма на доке 0
    def ladders(hs_q, hs_fp):
        out_abs, out_rel = [], []
        for l in range(RAWS + 1):
            D = hs_q[l] - hs_fp[l]
            a32 = float(D.norm())
            a64 = float(D.double().norm())
            norm_gate(a32, a64, f'abs L{l}')
            hn = float(hs_fp[l].double().norm())
            out_abs.append(a64); out_rel.append(a64 / hn if hn > 0 else float('nan'))
        return out_abs, out_rel

    REFH, REFL, NLL0 = [], [], []
    for j in range(ND):
        hs, lg = fwd_one(IDS[j])
        REFH.append(hs); REFL.append(lg); NLL0.append(nll(lg, IDS[j]))
    hs2, _ = fwd_one(IDS[0])
    dz = max(float((hs2[l] - REFH[0][l]).abs().max()) for l in range(RAWS + 1))
    assert dz == 0.0, f'N1 null: fp32 недетерминирован, max|Δ|={dz!r}'
    del hs2
    log(f'N1 fp32-null: Δ=0 точно; H_ln fp: L1={float(REFH[0][1].double().norm()):.6e}')
    tk_stage('fp32_baselines')

    # ДИАГ: семантика слотов ИЗМЕРЕНА в постмортеме r1 (10.12, /tmp/hs_semantics.log,
    # /tmp/damage_onset.log): hidden_states[k] = выход блока k−1; слот[24] = post-norm (tie,
    # ‖·‖≈792 против 73 у pre-norm); damage блока b первым nonzero идёт на индексе b+1.
    # Hook-замеры r1 (o[0] слоя ≠ hidden_states у этой linear-attn модели) сняты как неверно
    # подписанные. Числа аудита 6.59/38.6 НЕ воспроизведены: определение слотов не восстановлено.
    DIAG = {}
    with torch.no_grad():
        for j in range(ND):
            normed = m.model.norm(REFH[j][RAWS].unsqueeze(0))[0].float()
            DIAG[f'd{j}'] = {
                'tie_gap_normed_vs_norm_raw': float((REFH[j][L] - normed).abs().max()),
                'shift_block23_raw_vs_out22': float((REFH[j][RAWS] - REFH[j][L - 1]).abs().max()),
                'norm_raw24': float(REFH[j][RAWS].norm()), 'norm_slot24': float(REFH[j][L].norm())}
            log(f"diag d{j}: " + ' '.join(f'{k}={v:.4f}' for k, v in DIAG[f'd{j}'].items()))
    tk_stage('diag_done')

    import math
    QM = {x: float(2 ** (x - 1) - 1) for x in BITS_GRID}
    def ols_alpha(pts):
        xs = [math.log(q) for q, y in pts]; ys = [math.log(y) for q, y in pts]
        n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
        den = sum((x - mx) ** 2 for x in xs)
        return -(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den)
    # N3 гейт оценщика α (ответ known до данных): синтетика со slope=2, инвариантность к порядку
    _pts = [(QM[x], 5.0 * QM[x] ** -2.0) for x in BITS_GRID for _ in range(3)]
    _a = ols_alpha(_pts)
    assert abs(_a - 2.0) < 1e-9, f'N3: OLS на синтетике slope=2 дал {_a!r}'
    import random
    _r = random.Random(7); _r.shuffle(_pts)
    assert abs(ols_alpha(_pts) - _a) < 1e-12, 'N3: α зависит от порядка точек'
    log('N3 гейт оценщика α: ok (slope=2 точно, порядок-инвариантность)')

    # N2: формула t на синтетике (D_syn = eps*h) обязана давать t==1
    def t_curve(absD, hn_fp, b0):
        # база b0 = ПЕРВЫЙ повреждённый слой (вызывается с b+1; замер: damage блока b первым
        # nonzero идёт на hidden_states[b+1]); в r1 база = b (вход блока, damage≡0) → t≡nan (краш N4).
        return [absD[l] * hn_fp[b0] / (absD[b0] * hn_fp[l]) if absD[b0] > 0 else float('nan') for l in range(b0, RAWS + 1)]
    hn = [10.0 ** (0.1 * l) for l in range(RAWS + 1)]
    eps, b0 = 0.01, 12
    absD_syn = [eps * hn[l] for l in range(RAWS + 1)]
    tsyn = t_curve(absD_syn, hn, b0)
    assert max(abs(t - 1.0) for t in tsyn) < 1e-12, f'N2 формула t на синтетике: {tsyn[:3]}'
    log('N2 гейт формулы t: ok (t≡1 на синтетике)')
    tk_stage('gates_passed')

    SEL = {b: (lambda n, b=b: n.startswith(f'model.layers.{b}.')) for b in BLKS}
    RES = {}
    for bits in BITS_GRID:
        for b in BLKS:
            for j in range(ND):
                hs, lg = fwd_one(IDS[j], SEL[b], bits)
                a, r = ladders(hs, REFH[j])
                assert a[b + 1] > 0.0, f'arm не сработал: absD[b+1]={a[b+1]!r} (bits={bits} b={b} d={j})'
                q1 = float((lg.argmax(-1).cpu() == IDS[j][0]).float().mean())
                afp = float((lg.argmax(-1).cpu() == REFL[j].argmax(-1)).float().mean())
                dn = nll(lg, IDS[j]) - NLL0[j]
                key = f'bits{bits}_b{b}_d{j}'
                tt = t_curve(a, [float(h.double().norm()) for h in REFH[j]], b + 1)
                RES[key] = {'abs': a, 'rel': r, 'rel24': r[L], 'rel_raw24': r[RAWS],
                            't': tt, 'agree_truth': q1, 'agree_fp': afp,
                            'dNLL': dn, 'grp': GRP, 'bits': bits}
                log(f'  bits={bits} b={b} d{j}: rel24={r[L]:.6f} rel24raw={r[RAWS]:.6f} '
                    f"t_raw={tt[-1]:.4f} agree_fp={afp:.4f} agree_truth={q1:.4f} dNLL={dn:+.4f}")
                del hs, lg
            log(f'grid bits={bits} b={b} готов, RSS={rss():.1f}G')
            med = sorted(RES[f'bits{bits}_b{b}_d{j}']['rel24'] for j in range(3))
            tk_pt(bits=bits, blk=b, rel24_med_even=med[1])
    tk_stage('grid_done')

    hn_fp = {j: [float(h.double().norm()) for h in REFH[j]] for j in range(ND)}

    # Q1 вердикт (правило TZ): t(24raw) в полосе по всем b, по медиане документов
    t24 = {b: sorted(RES[f'bits4_b{b}_d{j}']['t'][-1] for j in range(ND)) for b in BLKS}
    tmed = {b: t24[b][ND // 2] for b in BLKS}
    mono = {b: all(RES[f'bits4_b{b}_d{j}']['t'][k + 1] <= RES[f'bits4_b{b}_d{j}']['t'][k] * 1.001
                   for j in range(ND) for k in range(len(RES[f'bits4_b{b}_d{j}']['t']) - 1)) for b in BLKS}
    if all(2 / 3 <= tmed[b] <= 1.5 for b in BLKS):
        q1v = 'in_gain_band'
    elif all(tmed[b] < 0.5 and mono[b] for b in BLKS):
        q1v = 'absorption'
    else:
        q1v = 'UNANSWERABLE'

    # Q2: α_doc = −наклон ln rel24 vs ln qmax (OLS по 12 точек внутри документа); ols_alpha/N3-гейт выше
    alpha_doc = {}
    for j in range(ND):
        pts = [(QM[bits], RES[f'bits{bits}_b{b}_d{j}']['rel24']) for bits in BITS_GRID for b in BLKS]
        alpha_doc[j] = ols_alpha(pts)
    av = sorted(alpha_doc.values())
    alpha_verdict = 'alpha2_rejected' if all(abs(a - 2) > 0.5 for a in av) else 'CONCORDANT_PARTIAL'
    # канал C: t24(4bit) медианы чётные(0,1,2) vs нечётные(3,4,5), максимум отношений по b
    ratioC = max(max(sorted(RES[f'bits4_b{b}_d{j}']['t'][-1] for j in range(3))[1],
                     sorted(RES[f'bits4_b{b}_d{j}']['t'][-1] for j in range(3, 6))[1]) /
                 min(sorted(RES[f'bits4_b{b}_d{j}']['t'][-1] for j in range(3))[1],
                     sorted(RES[f'bits4_b{b}_d{j}']['t'][-1] for j in range(3, 6))[1]) for b in BLKS)
    repl = 'REPLICATED' if ratioC <= 1.3 else 'CONCORDANT_PARTIAL'

    print(f"Q1: t24raw(4bit) медианы по b: " + ' '.join(f'b{b}={tmed[b]:.4f}' for b in BLKS) + f' => {q1v}', flush=True)
    print('Q2: α_doc ' + ' '.join(f'd{j}={alpha_doc[j]:.3f}' for j in range(ND)) +
          f' | med={av[ND//2]:.3f} min={av[0]:.3f} max={av[-1]:.3f} => {alpha_verdict}', flush=True)
    print(f'канал C (чётн/нечёт t24): max-ratio={ratioC:.3f} => t_b {repl}; B-гейт f32/f64 пройден', flush=True)
    print('A2 (4bit) agree_fp/agree_truth/dNLL: ' + ' '.join(
        f'b{b}d{j}={RES[f"bits4_b{b}_d{j}"]["agree_fp"]:.4f}/{RES[f"bits4_b{b}_d{j}"]["agree_truth"]:.4f}'
        f'/{RES[f"bits4_b{b}_d{j}"]["dNLL"]:+.4f}' for b in BLKS for j in range(ND)), flush=True)

    flat = [x for v in RES.values() for x in (v['abs'] + v['rel'] + v['t'])]
    assert all(x == x and abs(x) != float('inf') for x in flat), 'N4: NaN/Inf в артефакте'
    out = {'meta': {'script': 'experiments/e16/e16s_qp_inj3.py', 'script_sha': SCRIPT_SHA,
                    'revision': REVISION,
                    'r1_crash': 't_curve база=hidden_states[b] (вход блока, damage≡0) → t≡nan; '
                                'N4 не пустил артефакт. Начало damage измерено: b+1.',
                    'git_commit': GIT_COMMIT, 'started_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
                    'tz': 'docs/TZ_QP_INJ3_TRANSFER.md r3', 'peak_rss_gb': round(rss(), 2),
                    'docs': {str(j): DOC_IDX[j] for j in range(ND)}, 'grp': GRP, 'diag': DIAG},
           'hn_fp': {str(j): hn_fp[j] for j in range(ND)}, 'nll0': NLL0,
           'runs': RES,
           'verdicts': {'q1': q1v, 't24_med': {str(b): tmed[b] for b in BLKS},
                        't24_med_note': 'при n=6 «медиана» = 4-й порядок статистика (не среднее 3/4)',
                        'alpha_doc': {str(k): v for k, v in alpha_doc.items()},
                        'alpha_med': av[ND // 2], 'alpha_min': av[0], 'alpha_max': av[-1],
                        'alpha': alpha_verdict, 'channelC_ratio_t24': ratioC,
                        't_status': repl}}
    p = Path('/home/survivor/work/prism/results/E16s/qp_inj3_transfer_r2.json')
    artifact_io.dump_json_atomic(out, p)
    log(f'артефакт {p} sha={hashlib.sha256(p.read_bytes()).hexdigest()[:12]} RSS={rss():.1f}G')
    tk_stage('artifact_written')
    finish('ok')
    log('DONE INJ3')
except Exception:
    import traceback; traceback.print_exc()
    try:
        finish('crash')
    except Exception:  # noqa: BLE001
        pass
    sys.exit(3)
