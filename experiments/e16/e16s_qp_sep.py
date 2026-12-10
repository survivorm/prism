#!/usr/bin/env python
"""QP-SEP R-SEP1 — a-priori разделимость сигнал/шум (TZ docs/TZ_QP_SEP_CHANNEL.md r1).
Вопрос: есть ли фиксированный F (по калибровке, без тестовых документов), убирающий заметную
долю D=h_q−h_fp при малой потере X=h_fp: S=removed_noise/removed_signal≫1?
Каналы (TZ): 1 low-rank P_k (k∈{4,16,64,128,256}); 2 bias-вычитание b=D̄_calib; 3 Wiener диагональ.
Правила вердиктов (YES/NO/UNANSWERABLE, пороги S≥3∧rn≥0.3∧rs≤0.15 по ВСЕМ тестовым документам;
YES при ≥2 руках) зафиксированы в TZ ДО данных; здесь исполняются буквально.
Операционализации пробелов TZ (фиксируются ДО данных, выносятся на кодовое ревью):
 (O1) convention удалённой доли: removed(v)=‖(I−F)v‖²/‖v‖² (доля энергии v, которую F убивает);
      для канала 1 это ровно TZ-формула S=(1−f_D)/(1−f_X) при F=P_k (в diag-секции TZ фильтр был
      подписан «I−P_k» — метка неверна, числа лога соответствуют убийству ортогоналя P_k);
 (O2) канал 2 (bias) по TZ §2 — transfer-зависимая метрика: removed_noise=1−E‖D−b‖²/E‖D‖² (ЧЕСТНАЯ,
      может быть ≤0 при плохом переносе), removed_signal=‖b‖²/E‖X‖² (цена сдвига относительно
      энергии сигнала). Наивная «kill-конвенция» для сдвига тавтологична (S≡‖X‖²/E‖D‖²=SNR), НЕ
      используется; null для канала 2 — случайный u с ‖u‖=‖b‖ (тот же детерминированный seed).
 (O3) сплиты явными списками: calib=(37,3,51), test=(14,44,21) (TZ зовёт их «нечёт/чёт», но 21
      нечётное — ярлык неточен, в скрипте только списки; N4-гейт = непересечение множеств).
Машина = inj3 (r2, sha в гейте): канон fake_quant импортом (N1), slot s=b+1, embed исключён,
grp=128, bits=4, руки b∈{0,12,23}; гейт идентичности rel24(b0,4bit,d0) против
results/E16s/qp_inj3_transfer_r2.json (rel<1e-9). fla-guard до импортов."""
import sys, json, time, os, subprocess, hashlib
sys.modules['fla'] = None
import torch
sys.path.insert(0, '/home/survivor/work/prism/experiments/e16')
sys.path.insert(0, '/home/survivor/work/prism/tools')
import e16s_sb2_extract as SB2
from e16s_sb2_extract import quant_targets, fake_quant
import artifact_io

assert sys.modules['fla'] is None, 'fla-guard снят'
assert SB2.__file__.endswith('e16s_sb2_extract.py'), f'N1: квантователь не из канона: {SB2.__file__}'

AVAIL_MIN = 10.5
avail = int(open('/proc/meminfo').read().split('MemAvailable:')[1].split('kB')[0]) / 1048576
if avail < AVAIL_MIN:
    print(f'FATAL avail={avail:.1f}G'); sys.exit(1)
PEAK_EST_GB = 4.5   # модель 3.2 + срезы X/D (24 слота×180×1024×4B×~24 прогона ≈ 0.5G) — по формуле
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.1f}s]', *a, flush=True)
def rss(): return int(open(f'/proc/{os.getpid()}/statm').read().split()[1])*4/1048576

dev = Path = __import__('pathlib').Path
MODEL = '/data/Qwen/Qwen3.5-0.8B'   # B1 (код-ревью QP_SEP_CODE_REVIEW, sha 339621f7): dev — конструктор
# путей, from_pretrained(str(dev)) получал "<class 'pathlib.Path'>" — модель не грузилась. Путь — как inj3:35.
RUN_NAME = 'qp_sep_r1'
REVISION = 'r1'
GRP, BITS = 128, 4
BLKS = (0, 12, 23)
CALIB, TEST = (37, 3, 51), (14, 44, 21)
KS = (4, 16, 64, 128, 256)
NULL_SEED = 1234
SCRIPT_SHA = hashlib.sha256(dev(__file__).resolve().read_bytes()).hexdigest()
GIT_COMMIT = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()

import trackio
RUN = None
try:
    RUN = trackio.init(project='prism', name=RUN_NAME, group='CPU',
                       config={'started_at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'device': 'cpu',
                               'model': 'Qwen3.5-0.8B', 'log': 'logs/E16s/qp_sep_r1.log',
                               'revision': REVISION, 'script_sha': SCRIPT_SHA, 'seed': NULL_SEED,
                               'bits': BITS, 'grp': GRP, 'blks': list(BLKS), 'ks': list(KS),
                               'calib': list(CALIB), 'test': list(TEST),
                               'avail_gb_at_init': round(avail, 1)})
    RUN.log({'t': 0.0, 'stage': 'init'})
except Exception as e:  # noqa: BLE001
    log(f'trackio init FAILED: {type(e).__name__}: {e}')

def tk_stage(name):
    try:
        if RUN is not None:
            RUN.log({'t': time.time() - t0, 'stage': name, 'stage_s': time.time() - t0})
    except Exception as e:  # noqa: BLE001
        log(f'trackio stage FAILED: {type(e).__name__}: {e}')

def finish(status):
    try:
        if RUN is not None:
            RUN.log({'t': time.time() - t0, 'status': status,
                     'finished_at': time.strftime('%Y-%m-%dT%H:%M:%S')})
            RUN.finish()
    except Exception as e:  # noqa: BLE001
        log(f'trackio finish FAILED: {type(e).__name__}: {e}')

# ---------------- гейты known-answer (ДО данных, падают до чисел) ----------------
def projector_metrics(V, M):
    """V: (k,d) орthonorm строки; M: (n,d). f = доля энергии строк M внутри span(V)."""
    return float((M @ V.T).square().sum() / M.square().sum())

def gate_N2_idempotence():
    g = torch.Generator().manual_seed(11)
    R = torch.linalg.qr(torch.randn(1024, 64, generator=g))[0].T  # (64,1024) orthonorm
    P = R.T @ R
    assert float((P @ P - P).abs().max()) < 1e-6, 'N2: P^2 != P'
    assert float((R @ P - R).abs().max()) < 1e-6, 'N2: R·P != R'
    assert abs(float((P - P.T).abs().max())) < 1e-6, 'N2: P не симметрична'
    log('N2 проектор: ok (P²=P, PV=V, симметрия; случайная матрица)')

def gate_N2_known_answer():
    # синтетика: сигнал в span(V64) (99% энергии), шум изотропен ⇒ S(64) обязан быть велик и
    # соответствовать формуле: fD≈64/1024, fX≈0.99 ⇒ S=(1−fD)/(1−fX)
    g = torch.Generator().manual_seed(12)
    V = torch.linalg.qr(torch.randn(1024, 64, generator=g))[0].T
    C = torch.randn(300, 64, generator=g) @ V
    # вне-подпространная добавка ~=1% энергии (E||C||²=300·64=19200; alpha²·300·1024=19200/99)
    X = C + 0.02515 * torch.randn(300, 1024, generator=g)
    D = torch.randn(300, 1024, generator=g)
    fD, fX = projector_metrics(V, D), projector_metrics(V, X)
    S = (1 - fD) / (1 - fX)
    assert abs(fD - 64 / 1024) < 0.03 and abs(fX - 0.99) < 0.02 and 60 < S < 150, \
        f'N2 known-answer: fD={fD:.4f} fX={fX:.4f} S={S:.1f}'
    log(f'N2 known-answer: ok (fD={fD:.4f}~k/d, fX={fX:.4f}~0.99, S={S:.1f})')

def gate_N3_isotropic_null():
    # D~N(0,I) независимо от X ⇒ f_D(k) в полосе mean±3se вокруг k/1024; 200 повторов, seed 1000+r
    for k in (4, 64, 256):
        p = k / 1024; fs = []; nrep = 200
        for r in range(nrep):
            g = torch.Generator().manual_seed(1000 + r)
            V = torch.linalg.qr(torch.randn(1024, k, generator=g))[0].T
            M = torch.randn(150, 1024, generator=g)
            fs.append(projector_metrics(V, M))
        mu_f = sum(fs) / nrep
        se = (sum((x - mu_f) ** 2 for x in fs) / (nrep - 1) / nrep) ** 0.5
        assert abs(mu_f - p) < 3 * se + 1e-4, f'N3 k={k}: mean={mu_f:.5f} p={p:.5f} se={se:.1e}'
        log(f'N3 изотропный null k={k}: mean={mu_f:.5f} p={p:.5f} ±3se=±{3*se:.5f} range=[{min(fs):.4f},{max(fs):.4f}]')

def gate_N4_leakage():
    assert set(CALIB).isdisjoint(TEST), 'N4: пересечение calib/test'
    assert len(set(CALIB)) == 3 and len(set(TEST)) == 3, 'N4: дубли в списках'
    log('N4: списки calib/test не пересекаются; F строится только из CALIB (структурно)')

def gate_N1_identity():
    ref_p = dev('results/E16s/qp_inj3_transfer_r2.json')
    ref = json.loads(ref_p.read_text())
    ref_sha = ref['meta']['script_sha']
    disk_sha = hashlib.sha256(dev('experiments/e16/e16s_qp_inj3.py').read_bytes()).hexdigest()
    assert ref_sha == disk_sha, f'эталон inj3: артефакт {ref_sha[:12]} != диск {disk_sha[:12]}'
    return ref

# ---------------- машина ----------------
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MODEL)
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    eptr = m.model.embed_tokens.weight.data_ptr()
    orig = {n: p.data.clone() for n, p in quant_targets(m)}
    RAWS = 25
    log(f'модель RSS={rss():.1f}G (peak_est={PEAK_EST_GB})')
    tk_stage('load_done')

    texts = json.loads(dev('data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json').read_text())['texts']
    ALL = list(CALIB) + list(TEST)
    IDS = {i: tok(texts[i][:180], return_tensors='pt').input_ids for i in ALL}

    def set_arm(keep):
        assert GRP == 128
        for n, p in quant_targets(m):
            p.data.copy_(fake_quant(p.data, BITS, GRP) if (p.data_ptr() != eptr and keep(n)) else orig[n])

    @torch.no_grad()
    def fwd_one(ids, keep=None):
        if keep is None:
            for n, p in quant_targets(m):
                p.data.copy_(orig[n])
        else:
            set_arm(keep)
        o = m(input_ids=ids, use_cache=False, output_hidden_states=True)
        return [h[0].float() for h in o.hidden_states]

    REF = {i: fwd_one(IDS[i]) for i in ALL}          # fp32 (N1-детерминизм ниже)
    h2 = fwd_one(IDS[CALIB[0]])
    dz = max(float((h2[s] - REF[CALIB[0]][s]).abs().max()) for s in range(RAWS))
    assert dz == 0.0, f'N1: fp32 недетерминирован max|Δ|={dz!r}'
    del h2
    log('N1 fp32-null: Δ=0 точно')
    tk_stage('fp32_baselines')

    ref = gate_N1_identity()
    gate_N2_idempotence(); gate_N2_known_answer(); gate_N3_isotropic_null(); gate_N4_leakage()
    tk_stage('gates_passed')

    # X/D по рукам; рука = (b, bits=4); срез s=b+1
    SEL = {b: (lambda n, b=b: n.startswith(f'model.layers.{b}.')) for b in BLKS}
    SEL['g'] = lambda n: True   # глобальный квант всех блоков — ТОЛЬКО для публикуемого spectral-канала
    # гейт идентичности машины (r3-правка код-ревью: ПЕРЕМЕЩЁН до 18 рук — разъехавшаяся машина
    # стоит не ≤4 мин, а нуля минут; и rel в fp64-нормах, как inj3 ladders: a64/hn, иначе
    # fp32-нормы дают rel_dev≈1e-6 и гейт 1e-9 падает на ВЕРНОЙ машине — замер ревьюера)
    hs_q24 = fwd_one(IDS[14], SEL[0])
    X24, D24 = REF[14][24], hs_q24[24] - REF[14][24]
    del hs_q24
    rel_mine = float(D24.double().norm()) / float(X24.double().norm())
    rel_ref = ref['runs']['bits4_b0_d0']['rel24']   # d0 == idx14 (DOC_IDX inj3); ref — из gate_N1_identity выше
    rel_dev = abs(rel_mine - rel_ref) / rel_ref
    log(f'гейт идентичности rel24 b0 (fp64-нормы): mine={rel_mine:.9f} ref={rel_ref:.9f} rel_dev={rel_dev:.2e}')
    assert rel_dev < 1e-9, f'машинный гейт: rel_dev={rel_dev:.2e} — машина разъехалась с inj3'
    XD = {}   # (b, idx) -> (X, D) на срезе s=b+1
    for b in BLKS:
        for i in ALL:
            hs = fwd_one(IDS[i], SEL[b])
            s = b + 1
            D = hs[s] - REF[i][s]
            assert float(D.norm()) > 0, f'arm b={b} не сработал на idx={i}'
            XD[(b, i)] = (REF[i][s].clone(), D)
            del hs
        log(f'рука b={b} готова, RSS={rss():.1f}G')

    # spectral-канал (ось глубины), TZ r2 DISCLOSURE: возвращается как ПУБЛИКУЕМОЕ число, не
    # вердиктный. Рука global-4bit (плотный D по L, как в зонде), траектория = среднее по позициям.
    TRAJ = {}
    for i in ALL:
        hs = fwd_one(IDS[i], SEL['g'])
        Xtr = torch.stack([REF[i][s] for s in range(1, 25)], dim=0).mean(1)   # (24,1024)
        Dtr = torch.stack([hs[s] - REF[i][s] for s in range(1, 25)], dim=0).mean(1)
        TRAJ[i] = (Xtr, Dtr)
        del hs
    log(f'spectral-траектории готовы, RSS={rss():.1f}G')

    def spectral_channel(test_ids):
        """low-pass f≤3 по оси L (rfft 24 отсчётов, бины 0..3 сохранены); kill-конвенция O1:
        removed = выброшенная доля энергии. Совпадает по определению с зондом /tmp/sep_probe.py."""
        per = []
        for i in test_ids:
            Xtr, Dtr = TRAJ[i]
            outp = {}
            for nm, V in (('X', Xtr), ('D', Dtr)):
                F = torch.fft.rfft(V.double(), dim=0)
                Fk = F.clone(); Fk[4:] = 0
                kept = torch.fft.irfft(Fk, n=24, dim=0)
                outp[nm] = 1 - float(kept.square().sum() / V.double().square().sum())
            rn, rs = outp['D'], outp['X']
            per.append({'idx': i, 'rn': rn, 'rs': rs, 'S': (rn / rs if rs > 0 else None)})  # код-ревью косметика: None вместо inf (published-only не имеет гейтовать артефакт)
        return {'per_doc': per, 'separated': False, 'S_min': min((p['S'] for p in per if p['S'] is not None), default=None),
                'note': 'published-only (TZ r2 DISCLOSURE); вердикт по каналам 1–3'}
    tk_stage('arms_done')

    def lowrank_arm(b, calib_ids, test_ids):
        rows = torch.cat([XD[(b, i)][0] for i in calib_ids], dim=0)
        mu = rows.mean(0, keepdim=True)
        U, S_, Vh = torch.linalg.svd(rows - mu, full_matrices=False)
        out = {}
        for k in KS:
            V = Vh[:k]
            # изотропный null: случайный проектор той же размерности (детерм. seed)
            g = torch.Generator().manual_seed(NULL_SEED + k)
            Vr = torch.linalg.qr(torch.randn(1024, k, generator=g))[0].T
            per, pnull = [], []
            for i in test_ids:
                X, D = XD[(b, i)]
                fD, fX = projector_metrics(V, D), projector_metrics(V, X)
                fDr = projector_metrics(Vr, D)
                rn = 1 - fD                      # TZ: removed_noise (kill-конвенция F=P_k, O1)
                rs = 1 - fX                      # removed_signal
                S = rn / rs if rs > 0 else float('inf')
                rnr = 1 - fDr
                per.append({'idx': i, 'fD': fD, 'fX': fX, 'rn': rn, 'rs': rs, 'S': S,
                            'fD_over_null': fD / (k / 1024)})
                pnull.append({'idx': i, 'rn': rnr, 'rs': 1 - projector_metrics(Vr, X),
                              'S': rnr / max(1 - projector_metrics(Vr, X), 1e-12)})
            sep_loose = all(p['S'] >= 3 and p['rn'] >= 0.3 and p['rs'] <= 0.15 for p in per)
            # TZ r2(i) beats_null: S_mean(F) / S_mean(null той же размерности) ≥ 2
            s_mean = sum(p['S'] for p in per) / len(per)
            sn_mean = sum(p['S'] for p in pnull) / len(pnull)
            beats = s_mean / max(sn_mean, 1e-9)
            # TZ r2(ii) LOO (только канал 1): V_k по 2 калибр. документах, правило S≥3 на третьем,
            # для всех 3 комбинаций и того же k
            loo = []
            for hold in range(len(calib_ids)):
                sub = [calib_ids[m] for m in range(len(calib_ids)) if m != hold]
                rows2 = torch.cat([XD[(b, i)][0] for i in sub], dim=0)
                V2 = torch.linalg.svd(rows2 - rows2.mean(0, keepdim=True), full_matrices=False)[2][:k]
                Xh, Dh = XD[(b, calib_ids[hold])]
                fdh, fxh = projector_metrics(V2, Dh), projector_metrics(V2, Xh)
                loo.append({'hold': calib_ids[hold], 'S': (1 - fdh) / max(1 - fxh, 1e-12)})
            loo_ok = all(x['S'] >= 3 for x in loo)
            out[k] = {'per_doc': per, 'null_random_projector': pnull, 'loo_calib': loo,
                      'beats_null': beats, 'loo_ok': loo_ok,
                      'separated': sep_loose and beats >= 2.0 and loo_ok,   # строгое правило r2
                      'separated_loose_r1': sep_loose,
                      'S_min': min(p['S'] for p in per)}
        return out, float(S_[9].item())

    def bias_arm(b, calib_ids, test_ids):
        bvec = torch.cat([XD[(b, i)][1] for i in calib_ids], dim=0).mean(0)  # D̄ по позициям и документам
        u = torch.randn(1024, generator=torch.Generator().manual_seed(NULL_SEED))
        u = u / u.norm() * bvec.norm()
        out = {'per_doc': [], 'null_random_shift': []}
        for i in test_ids:
            X, D = XD[(b, i)]
            dn = bvec - D.mean(0, keepdim=True)               # перенос: ошибка средних
            rn = 1 - float((D - bvec).square().sum() / D.square().sum())   # O2 честная
            rs = float(bvec.square().sum() / X.square().sum())             # O2 цена сдвига
            cos = float(torch.nn.functional.cosine_similarity(bvec.unsqueeze(0), D.mean(0, keepdim=True)))
            rn0 = 1 - float((D - u).square().sum() / D.square().sum())     # null (та же норма)
            out['per_doc'].append({'idx': i, 'rn': rn, 'rs': rs, 'S': rn / rs if rs > 0 else float('inf'),
                                   'cos_mean': cos, 'dnorm2_over_D2': float(dn.square().sum() / D.square().sum())})
            out['null_random_shift'].append({'idx': i, 'rn': rn0, 'rs': float(u.square().sum() / X.square().sum()),
                                             'S': rn0 / max(float(u.square().sum() / X.square().sum()), 1e-12)})
        per = out['per_doc']
        # r2(i)+O4: у константного сдвига S_null<0 по конструкции (null добавляет шум, не снимает)
        # ⇒ отношение S/S_null теряет знак. Дифференциальный вариант того же требования:
        # (rn_real − rn_null)/rs ≥ 2 ⇔ S_real − S_null ≥ 2
        adv = (sum(p['rn'] for p in per) - sum(p['rn'] for p in out['null_random_shift'])) / len(per)
        rs_m = sum(p['rs'] for p in per) / len(per)
        out['beats_null'] = adv / max(rs_m, 1e-12)
        out['separated'] = (all(p['S'] >= 3 and p['rn'] >= 0.3 and p['rs'] <= 0.15 for p in per)
                            and out['beats_null'] >= 2.0)
        out['S_min'] = min(p['S'] for p in per)
        return out

    def wiener_arm(b, calib_ids, test_ids):
        Xc = torch.cat([XD[(b, i)][0] for i in calib_ids], dim=0)
        Dc = torch.cat([XD[(b, i)][1] for i in calib_ids], dim=0)
        vs = Xc.var(0, unbiased=False) + 1e-12
        vn = (Dc - Dc.mean(0)).var(0, unbiased=False) + 1e-12
        w = vs / (vs + vn)
        # null для beats_null (r2i, канал 3): связь σn–σs рвётся перестановкой vn (детерм. seed),
        # профиль σn сохраняется — иначе у диагонального F нет «null той же размерности»
        vn_perm = vn[torch.randperm(1024, generator=torch.Generator().manual_seed(NULL_SEED))]
        wn = vs / (vs + vn_perm)
        def kill_frac(wv, X, D):
            k2 = (1 - wv) ** 2
            return (float((k2 * D.square()).sum() / D.square().sum()),
                    float((k2 * X.square()).sum() / X.square().sum()))
        per, pnull = [], []
        for i in test_ids:
            X, D = XD[(b, i)]
            rn, rs = kill_frac(w, X, D)
            rn0, rs0 = kill_frac(wn, X, D)
            per.append({'idx': i, 'rn': rn, 'rs': rs, 'S': rn / rs if rs > 0 else float('inf')})
            pnull.append({'idx': i, 'rn': rn0, 'rs': rs0, 'S': rn0 / max(rs0, 1e-12)})
        sm = sum(p['S'] for p in per) / len(per)
        sn = sum(p['S'] for p in pnull) / len(pnull)
        out = {'per_doc': per, 'null_w_perm': pnull, 'beats_null': sm / max(sn, 1e-9),
               'w_stats': {'min': float(w.min()), 'med': float(w.median()),
                           'max': float(w.max())},
               'separated': (all(p['S'] >= 3 and p['rn'] >= 0.3 and p['rs'] <= 0.15 for p in per)
                             and sm / max(sn, 1e-9) >= 2.0),
               'S_min': min(p['S'] for p in per)}
        return out

    def evaluate(calib_ids, test_ids):
        ev = {'spectral_global': spectral_channel(test_ids)}
        for b in BLKS:
            lr, s10 = lowrank_arm(b, calib_ids, test_ids)
            ev[b] = {'lowrank': lr, 'bias': bias_arm(b, calib_ids, test_ids),
                     'wiener': wiener_arm(b, calib_ids, test_ids), 'sv10_raw': s10}   # метка r3 (код-ревью): сырой S_[9], не отношение
            bestk = max(lr, key=lambda k: lr[k]['S_min'])
            log(f'b{b}: lowrank best k={bestk} S_min={lr[bestk]["S_min"]:.2f} sep={lr[bestk]["separated"]} | '
                f'bias S_min={ev[b]["bias"]["S_min"]:.2f} sep={ev[b]["bias"]["separated"]} rn='
                f'{ev[b]["bias"]["per_doc"][0]["rn"]:.3f} cos={ev[b]["bias"]["per_doc"][0]["cos_mean"]:.3f} | '
                f'wiener S_min={ev[b]["wiener"]["S_min"]:.3f} sep={ev[b]["wiener"]["separated"]}')
        return ev

    def verdict(ev):
        arms_sep = [b for b in BLKS if any(
            ev[b]['lowrank'][k]['separated'] for k in KS) or ev[b]['bias']['separated']
            or ev[b]['wiener']['separated']]
        s_max = max([ev[b]['lowrank'][k]['S_min'] for b in BLKS for k in KS] +
                    [ev[b]['bias']['S_min'] for b in BLKS] + [ev[b]['wiener']['S_min'] for b in BLKS])
        if len(arms_sep) >= 2:
            v = 'ANSWER_YES'
        elif s_max < 2:
            v = 'ANSWER_NO'
        else:
            v = 'UNANSWERABLE'
        return v, arms_sep, s_max

    EV_AB = evaluate(CALIB, TEST)
    vAB, armsAB, smaxAB = verdict(EV_AB)
    log(f'сплит A→B: {vAB} arms={armsAB} S_max={smaxAB:.2f}')
    EV_BA = evaluate(TEST, CALIB)          # REPLICATED: тот же стор, смена ролей
    vBA, armsBA, smaxBA = verdict(EV_BA)
    log(f'сплит B→A: {vBA} arms={armsBA} S_max={smaxBA:.2f}')
    tk_stage('verdicts_done')

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(x) for x in o]
        if isinstance(o, (bool,)):
            return o
        if isinstance(o, float):
            assert o == o and abs(o) != float('inf'), 'N5: NaN/Inf'
            return o
        if isinstance(o, int):
            return o
        return o

    out = {'meta': {'script': 'experiments/e16/e16s_qp_sep.py', 'script_sha': SCRIPT_SHA,
                    'revision': REVISION, 'git_commit': GIT_COMMIT, 'revision_note': 'r1=первая ревизия скрипта (прогон не делался); TZ — r3; метки не путать',
                    'tz': 'docs/TZ_QP_SEP_CHANNEL.md r3 (O4-O5 операционализации)', 'started_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
                    'source': {'path': 'results/E16s/qp_inj3_transfer_r2.json',
                               'script': 'experiments/e16/e16s_qp_inj3.py',
                               'script_sha': ref['meta']['script_sha']},
                    'bits': BITS, 'grp': GRP, 'calib': list(CALIB), 'test': list(TEST),
                    'ks': list(KS), 'null_seed': NULL_SEED, '_seed_note': 'канал 1: NULL_SEED+k по k (TZ r3 D2, детерминировано)',
                    'operationalizations': {'O1': 'removed=||(I−F)v||²/||v||²; канал1 F=P_k',
                                            'O2': 'bias: rn=1−E||D−b||²/E||D||², rs=||b||²/E||X||²; null ‖u‖=‖b‖',
                                            'O3': 'сплиты явными списками (ярлык чёт/нечёт TZ неточен: 21 нечётн)',
                                            'O4': 'bias beats_null=(rn_real−rn_null)/rs≥2 (S_null<0 по конструкции — отношение неопределено)',
                                            'O5': 'spectral: global-4bit, low-pass f≤3 по L; публикуемое число (TZ r2 DISCLOSURE), вне вердикта'},
                    'machine_gate': {'ref_rel24_b0_4bit_d0': rel_ref, 'mine': rel_mine,
                                     'rel_dev': rel_dev, 'tol': 1e-9},
                    'peak_est_gb': PEAK_EST_GB, 'peak_rss_gb': round(rss(), 2)},
           'eval_ab': EV_AB, 'eval_ba': EV_BA,
           'verdicts': {'split_ab': {'v': vAB, 'arms_separated': armsAB, 'S_max': smaxAB},
                        'split_ba': {'v': vBA, 'arms_separated': armsBA, 'S_max': smaxBA},
                        'rule': 'r2: sep=(по всем 3 тестовым S≥3∧rn≥0.3∧rs≤0.15) ∧ beats_null≥2 '
                                '(для канала 1 плюс LOO: S≥3 на удержанном калибр. документе, 3/3 комбинаций); '
                                'YES при ≥2 руках; NO при S_max<2 у всего; иначе UNS (next_step TZ)'}}
    p = dev('results/E16s/qp_sep_r1.json')
    artifact_io.dump_json_atomic(clean(out), p)
    log(f'артефакт {p} sha={hashlib.sha256(p.read_bytes()).hexdigest()[:12]} RSS={rss():.1f}G')
    tk_stage('artifact_written')
    finish('ok')
    log('DONE SEP')
except Exception:
    import traceback; traceback.print_exc()
    try:
        finish('crash')
    except Exception:  # noqa: BLE001
        pass
    sys.exit(3)
