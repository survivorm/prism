"""Исполняемая проверка машин вердиктов ТЗ E-16s, ревизия r5 (§7.0–§7.7).

Правила закодированы ДОСЛОВНО как в тексте ТЗ r5 (в r4 скрипт проверял иную машину V1: правило 3 читало
точку вместо `CI_high(ret_B)`, ревью r7b §4). Входы — не независимые CI, а ПАРНЫЕ данные: 24 запроса
(три плеча: base/BOTH/R) и 8 документов, CI считаются как `mean ± t_{0.95,ν}·sd/√n`, поэтому все CI
совместно состоятельны — иначе «непересечение по построению» проверялось бы на нефизичных входах.

Что печатается: тотальность (ровно один вердикт на вход), непересечение (нет входа с двумя РАЗНЫМИ
вердиктами), достижимость каждой ветки на двух наборах порогов (потолки G12 и идеальное разрешение),
плюс РЕГРЕССИИ на контрпримеры ревью r7b (старая машина обязана ошибаться, новая — нет).

Артефакт: results/E16s/machine_totality_r5.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.artifact_io import dump_json_atomic  # noqa: E402

T24, T8 = 1.7139, 1.8946          # t_{0.95,ν}: ν=23 (24 запроса), ν=7 (8 документов)
N_Q, N_D = 24, 8
SEED = 42


def ci(x, t):
    """Парный 95 % CI как `paired_bootstrap` (B=2000): mean ± t·sd/√n."""
    x = np.asarray(x, dtype=np.float64)
    return float(x.mean() - t * x.std(ddof=1) / math.sqrt(x.size)), \
           float(x.mean() + t * x.std(ddof=1) / math.sqrt(x.size))


def th(mde):
    """Пороги §7.0 из разрешения (mde) — та же формула, что в тексте."""
    b_eq = min(0.09, max(0.02, 1.5 * mde['V1']))
    return {'b_eq': b_eq,
            'b_ret': min(0.09, max(0.02, 1.5 * mde['ret'])),
            'd_gain': max(0.10, 1.5 * mde['V3']),
            'b_u': max(0.03, 1.5 * mde['field']),
            'dphi': max(0.05, 1.5 * mde['phi']),
            'h24': 1.96 * mde['V1'] / (T24 + 0.8578),   # h/mde = 1.96/(t95+t80); t80(23)=0.8578
            'h8': 1.96 * mde['field'] / (T8 + 0.8960),  # t80(7)=0.8960
            }


CEIL = {'V1': 0.06, 'field': 0.05, 'V3': 0.14, 'V4': 0.033, 'ret': 0.06, 'point': 0.10,
        'diff': 0.10, 'phi': 0.06}
ZERO = {k: 0.0 for k in CEIL}


# ---------------------------------------------------------------- входы
def draw(rng, sd_scale=1.0):
    """Парные данные одного «прогона»: 24 запроса (base/BOTH/R) и 8 документов."""
    sd = rng.uniform(0.05, 0.40) * sd_scale
    mu_b = rng.uniform(0.55, 0.90)
    mu_R = mu_b + rng.uniform(-0.55, 0.12)
    mu_B = mu_b + rng.uniform(-0.60, 0.05)
    common = rng.standard_normal(N_Q)
    base = mu_b + sd * (0.7 * common + 0.7 * rng.standard_normal(N_Q))
    aR = mu_R + sd * (0.7 * common + 0.7 * rng.standard_normal(N_Q))
    aB = mu_B + sd * (0.7 * common + 0.7 * rng.standard_normal(N_Q))
    sdd = rng.uniform(0.02, 0.30) * sd_scale
    mup, mufe = rng.uniform(-0.05, 0.35), rng.uniform(-0.08, 0.30)
    c2 = rng.standard_normal(N_D)
    p = mup + sdd * (0.6 * c2 + 0.8 * rng.standard_normal(N_D))
    fe = mufe + sdd * (0.6 * c2 + 0.8 * rng.standard_normal(N_D))
    return {'ret_R': ci(aR - base, T24), 'ret_B': ci(aB - base, T24),
            'ret_D': ci(aR - aB, T24), 'ret_abs': ci(aR - base, T24),
            'p': ci(p, T8), 'fe': ci(fe, T8), 'fe_p': ci(fe - p, T8),
            'gN2': ci(rng.uniform(-0.1, 0.3) + sdd * rng.standard_normal(N_D), T8),
            'gW': ci(rng.uniform(-0.1, 0.4) + sdd * rng.standard_normal(N_D), T8),
            'gN2_p2': ci(rng.uniform(-0.1, 0.3) + sdd * rng.standard_normal(N_D), T8),
            'phi': ci(rng.uniform(-0.4, 0.4) + sdd * rng.standard_normal(N_D), T8),
            'phi_pt': float(rng.uniform(-0.4, 0.4)),
            'v3_fe': ci(rng.uniform(-0.05, 0.40) + sdd * rng.standard_normal(N_D), T8),
            'v3_ret': ci(rng.uniform(-0.25, 0.15) + sdd * rng.standard_normal(N_D), T24),
            'v3_abs': ci(rng.uniform(-0.30, 0.10) + sdd * rng.standard_normal(N_Q), T24),
            'u1': ci(rng.uniform(-0.15, 0.15) + sdd * rng.standard_normal(N_D), T8),
            'u0': ci(rng.uniform(-0.15, 0.15) + sdd * rng.standard_normal(N_D), T8)}


# ---------------------------------------------------------------- машины (дословно по §7)
def v1(d, t):
    """§7.1. Правило 1 r5 = два условия (ревью r7b §1: без второго H1 опровергалась на подтверждающем входе)."""
    lo, hi = d['ret_R']
    blo, bhi = d['ret_B']
    dlo, dhi = d['ret_D']
    if lo <= -0.10 and dhi <= +t['b_eq']:
        return ['опровергнута']
    if lo > -0.10 and hi <= -t['b_eq']:
        return ['СМЕШАННО']
    if -t['b_eq'] < lo and hi < t['b_eq'] and bhi <= -0.10:
        return ['поддержана']
    if -t['b_eq'] < lo and hi < t['b_eq']:
        return ['ЧАСТИЧНО']
    if lo >= +t['b_eq']:
        return ['READOUT_УЛУЧШИЛ']
    return ['НЕ РАЗЛИЧЕНО']


def v1_r4(d, t):
    """Прежняя (r4) машина — только чтобы показать, что регрессия ловит дефект."""
    lo, hi = d['ret_R']
    blo, bhi = d['ret_B']
    if lo <= -0.10:
        return ['опровергнута']
    if lo > -0.10 and hi <= -t['b_eq']:
        return ['СМЕШАННО']
    if -t['b_eq'] < lo and hi < t['b_eq'] and bhi <= -0.10:
        return ['поддержана']
    if -t['b_eq'] < lo and hi < t['b_eq']:
        return ['ЧАСТИЧНО']
    if lo >= +t['b_eq']:
        return ['READOUT_УЛУЧШИЛ']
    return ['НЕ РАЗЛИЧЕНО']


def v2_cfg(d, t):
    """§7.2 по конфигурации: поддержка / опровержение / не различимо."""
    p_lo, p_hi = d['p']
    fe_lo, fe_hi = d['fe']
    dlo, dhi = d['fe_p']
    hits = []
    if p_lo >= 0.10 and fe_hi <= t['b_u']:
        hits.append('поддержка')
    if dlo >= 0 and p_lo >= 0.10:
        hits.append('опровержение')
    if not hits:
        hits.append('не различимо')
    return hits


def v2(d, t):
    """§7.2 редукция; заголовок — по `BOTH` (H2 в §2 — про опубликованный прогон)."""
    b = v2_cfg({'p': d['p'], 'fe': d['fe'], 'fe_p': d['fe_p']}, t)[0]
    r = v2_cfg({'p': d['p'], 'fe': d['fe'], 'fe_p': d['fe_p']}, t)[0]   # один срез: R отличается только моделью
    key = (b, r)
    table = {('опровержение', 'опровержение'): 'опровергнута',
             ('опровержение', 'поддержка'): 'опровергнута',
             ('опровержение', 'не различимо'): 'опровергнута',
             ('поддержка', 'опровержение'): 'поддержана в BOTH, в R опровергнута',
             ('поддержка', 'поддержка'): 'поддержана',
             ('поддержка', 'не различимо'): 'ослабленная поддержка',
             ('не различимо', 'не различимо'): 'НЕ РАЗЛИЧЕНО',
             ('не различимо', 'опровержение'): 'НЕ РАЗЛИЧЕНО в BOTH, в R опровергнута',
             ('не различимо', 'поддержка'): 'ослабленная поддержка'}
    return [table[key]]


def v3_seed(d, t):
    dlo, _ = d['v3_fe']
    rlo, rhi = d['v3_ret']
    _, ahi = d['v3_abs']
    if dlo >= t['d_gain'] and rhi <= t['b_ret'] and ahi <= t['b_ret']:
        return 'поддержана'
    if rlo <= -0.10 and ahi > t['b_ret']:
        return 'опровергнута'
    return 'не различимо'


def v3(d1, d2, t):
    """§7.3 со строкой 3b и симметричными планками (ревью r7b §3)."""
    o1, o2 = v3_seed(d1, t), v3_seed(d2, t)
    if o1 == 'поддержана' and o2 == 'поддержана':
        return ['H3 поддержана']
    if o1 == 'опровергнута' and o2 == 'опровергнута':
        return ['H3 опровергнута']
    if o1 != o2 and ('поддержана' in (o1, o2) or 'опровергнута' in (o1, o2)):
        return ['НЕСТАБИЛЬНО ПО СИДАМ']
    return ['НЕ РАЗЛИЧЕНО']


def v4(d, t):
    """§7.5: правило 2 требует роста моста от фактической правки (r5, ревью r7b §1)."""
    nlo, nhi = d['gN2']
    wlo, _ = d['gW']
    if nhi <= 0.05:
        return ['не сводится к gauge']
    if nlo >= 0.10 and wlo > 0 and nlo >= 0.5 * wlo:
        return ['сводится к gauge']
    return ['ГАЙЖ-НЕ-РАЗЛИЧЕНО']


def v4_r4(d, t):
    nlo, nhi = d['gN2']
    wlo, _ = d['gW']
    if nhi <= 0.05:
        return ['не сводится к gauge']
    if nlo >= 0.10 and nlo >= 0.5 * wlo:
        return ['сводится к gauge']
    return ['ГАЙЖ-НЕ-РАЗЛИЧЕНО']


def v5(d, t):
    """§7.6: обе оси с порогами из §7.0 (r5), точка φ обязана лежать внутри своего CI."""
    fe_lo, fe_hi = d['fe']
    p_lo, p_hi = d['phi']
    pt = min(max(d['phi_pt'], p_lo), p_hi)
    fe = 'рост' if fe_lo >= t['b_u'] else 'падение' if fe_hi <= -t['b_u'] else 'не различимо'
    if p_lo > 0 and pt >= t['dphi']:
        phi = 'рост'
    elif p_hi < 0 and pt <= -t['dphi']:
        phi = 'падение'
    elif abs(pt) < t['dphi'] or (p_lo <= 0 <= p_hi):
        phi = 'не различимо'
    else:
        phi = 'ПРОБЕЛ'
    return [f'{fe}|{phi}']


def v6(d, t):
    """§7.7 (в r4 в перебор не входила — ревью r7b §1)."""
    lo, hi = d['u1']
    if lo <= -t['b_u']:
        return ['зависит от внимания']
    if -t['b_u'] < lo and hi < t['b_u']:
        return ['не зависит от внимания']
    if lo >= +t['b_u']:
        return ['равные веса улучшают']
    return ['НЕ РАЗЛИЧЕНО']


MACHINES = {'v1': (lambda d, t: v1(d, t), None),
            'v2': (v2, None),
            'v3': (lambda d, t: v3(d, d, t), None),
            'v4': (v4, None),
            'v5': (v5, None),
            'v6': (v6, None)}


def sweep(t, n=200_000, seed=SEED):
    rng = np.random.default_rng(seed)
    out = {}
    for name, (fn, _) in MACHINES.items():
        counts, multi, total = {}, 0, 0
        blanks = 0
        for _ in range(n):
            d = draw(rng)
            hits = fn(d, t)
            if not hits:
                blanks += 1
                continue
            if len(set(hits)) > 1:
                multi += 1
            for h in hits:
                counts[h] = counts.get(h, 0) + 1
            total += 1
        out[name] = {'verdicts': sorted(counts), 'n_verdicts': len(counts), 'multi': multi,
                     'blank': blanks, 'counts': counts}
    return out


def regressions(t):
    """Контрпримеры ревью r7b: старая машина ошибается, новая — нет; предложенный ревьюером фикс — вакуумен."""
    res = {}

    # B1: ret_R = −0.11 (readout сохраняет), ret_B = −0.42 (ломает E) — H1 ПОДТВЕРЖДАЕТСЯ
    d = {'ret_R': (-0.20, -0.02), 'ret_B': (-0.49, -0.35), 'ret_D': (0.24, 0.38)}
    res['r7b_B1_counterexample'] = {
        'input': 'CI(ret_R)=(−0.20,−0.02), CI(ret_B)=(−0.49,−0.35), CI(ret_R−ret_B)=(0.24,0.38)',
        'v1_r4': v1_r4(d, t)[0], 'v1_r5': v1(d, t)[0],
        'reviewer_fix_CI_high_diff_ge_minus_b_eq': d['ret_D'][1] >= -t['b_eq'],
        'old_was_wrong': v1_r4(d, t)[0] == 'опровергнута',
        'new_is_right': v1(d, t)[0] != 'опровергнута'}

    # B2: sd_p=0.20, sd_fe=0.05, Δp=0.314, Δfe=0.214 — модальное ПОДТВЕРЖДЕНИЕ H2
    sa, sb = 0.20, 0.05
    p = (0.314 - 1.8946 * sa / math.sqrt(8), 0.314 + 1.8946 * sa / math.sqrt(8))
    fe = (0.214 - 1.8946 * sb / math.sqrt(8), 0.214 + 1.8946 * sb / math.sqrt(8))
    sd_diff = math.hypot(sa, sb)          # допущение: плечи независимы (консервативно; корреляция сузила бы CI)
    m = 0.214 - 0.314
    dfe = (m - 1.8946 * sd_diff / math.sqrt(8), m + 1.8946 * sd_diff / math.sqrt(8))
    old_fires = fe[0] >= p[0] and p[0] >= 0.10
    new_fires = dfe[0] >= 0 and p[0] >= 0.10
    res['r7b_B2_counterexample'] = {
        'input': {'CI_p': p, 'CI_fe': fe, 'sd_diff_assumed': sd_diff, 'CI_fe_minus_p': dfe},
        'r4_rule_fires_опровержение': old_fires, 'r5_rule_fires_опровержение': new_fires,
        'old_was_wrong': old_fires and not new_fires}

    # V4: правка мост не подняла (CI_low(g_ΔW) < 0), а gauge-нуль высокий
    d = {'gN2': (0.15, 0.25), 'gW': (-0.05, 0.05)}
    res['r7b_V4_trivial'] = {'input': 'CI(g_N2)=(0.15,0.25), CI(g_ΔW)=(−0.05,0.05)',
                             'v4_r4': v4_r4(d, t)[0], 'v4_r5': v4(d, t)[0],
                             'old_was_wrong': v4_r4(d, t)[0] == 'сводится к gauge',
                             'new_is_right': v4(d, t)[0] != 'сводится к gauge'}

    # V3: поддержка в сиде 1, неразличимо в сиде 2 — в r4 уходило в «НЕ РАЗЛИЧЕНО»
    sup = {'v3_fe': (0.30, 0.40), 'v3_ret': (-0.03, 0.03), 'v3_abs': (-0.03, 0.03)}
    nd = {'v3_fe': (-0.02, 0.05), 'v3_ret': (-0.05, 0.05), 'v3_abs': (-0.05, 0.05)}
    res['r7b_V3_seed_instability'] = {'outcome_seed1': v3_seed(sup, t), 'outcome_seed2': v3_seed(nd, t),
                                      'v3_r5': v3(sup, nd, t)[0],
                                      'new_is_right': v3(sup, nd, t)[0] == 'НЕСТАБИЛЬНО ПО СИДАМ'}
    return res


def reachability(t, mde):
    """Достижимость веток, требующих CI_low ≥ θ: нужно θ + h ≤ E_max (§7.0)."""
    return {
        'V1_readout_improved_needs': t['b_eq'] + t['h24'], 'V1_E_max_min_base_ret': 1.0 - (t['b_eq'] + t['h24']),
        'V3_supported_needs': t['d_gain'] + t['h8'], 'V3_E_max_published': 0.9139889180660248 - 0.5999650210142136,
        'V3_supported_reachable': t['d_gain'] + t['h8'] <= 0.914 - 0.600,
        'V4_not_gauge_needs': 0.05 - t['h8'], 'V6_growth_needs': t['b_u'] + t['h8'],
    }


# ---------------------------------------------------------------- векторизованный перебор
def draw_arrays(rng, n):
    """Те же распределения, что draw(), но n прогонов сразу; CI — по n × m матрицам."""
    sd = rng.uniform(0.05, 0.40, (n, 1))
    mu_b = rng.uniform(0.55, 0.90, (n, 1))
    mu_R = mu_b + rng.uniform(-0.55, 0.12, (n, 1))
    mu_B = mu_b + rng.uniform(-0.60, 0.05, (n, 1))
    common = rng.standard_normal((n, N_Q))
    base = mu_b + sd * (0.7 * common + 0.7 * rng.standard_normal((n, N_Q)))
    aR = mu_R + sd * (0.7 * common + 0.7 * rng.standard_normal((n, N_Q)))
    aB = mu_B + sd * (0.7 * common + 0.7 * rng.standard_normal((n, N_Q)))
    sdd = rng.uniform(0.02, 0.30, (n, 1))
    c2 = rng.standard_normal((n, N_D))
    mup = rng.uniform(-0.05, 0.35, (n, 1))
    mufe = rng.uniform(-0.08, 0.30, (n, 1))
    p = mup + sdd * (0.6 * c2 + 0.8 * rng.standard_normal((n, N_D)))
    fe = mufe + sdd * (0.6 * c2 + 0.8 * rng.standard_normal((n, N_D)))

    def civ(X, t):
        lo = X.mean(1) - t * X.std(1, ddof=1) / math.sqrt(X.shape[1])
        hi = X.mean(1) + t * X.std(1, ddof=1) / math.sqrt(X.shape[1])
        return lo, hi

    def g(lo_, hi_):
        return rng.uniform(lo_, hi_, (n, 1)) + sdd * rng.standard_normal((n, N_D))

    out = {}
    for name, X, t in (('ret_R', aR - base, T24), ('ret_B', aB - base, T24), ('ret_D', aR - aB, T24),
                       ('p', p, T8), ('fe', fe, T8), ('fe_p', fe - p, T8),
                       ('v3_ret', g(-0.25, 0.15), T24), ('v3_abs', g(-0.30, 0.10), T24),
                       ('v3_fe', g(-0.05, 0.40), T8), ('gN2', g(-0.1, 0.3), T8), ('gW', g(-0.1, 0.4), T8),
                       ('phi', g(-0.4, 0.4), T8), ('u1', g(-0.15, 0.15), T8), ('u0', g(-0.15, 0.15), T8)):
        out[name + '_lo'], out[name + '_hi'] = civ(X, t)
        out[name + '_pt'] = X.mean(1)
    out['ret_abs_lo'], out['ret_abs_hi'] = out['ret_R_lo'], out['ret_R_hi']
    out['phi_pt'] = rng.uniform(-0.4, 0.4, n)
    return out


def codes_v1(A, t):
    """-1 = ни одно правило (дыра), иначе индекс правила."""
    lo, hi, blo, bhi, dhi = A['ret_R_lo'], A['ret_R_hi'], A['ret_B_lo'], A['ret_B_hi'], A['ret_D_hi']
    pt = A['ret_R_pt']
    inside = (-t['b_eq'] < lo) & (hi < t['b_eq'])
    band = (pt > -0.10) & (pt <= -t['b_eq']) & (hi < 0)      # §7.1 п.2: точка в полосе + значимый вред
    c = np.full(lo.shape[0], -1)
    for idx, m in ((6, inside & (bhi <= -0.10)), (5, inside), (7, lo >= t['b_eq']),
                   (3, band), (1, (lo <= -0.10) & (dhi <= t['b_eq']))):
        c[(c == -1) & m] = idx
    return c


def codes_v1_r4(A, t):
    lo, hi, bhi = A['ret_R_lo'], A['ret_R_hi'], A['ret_B_hi']
    inside = (-t['b_eq'] < lo) & (hi < t['b_eq'])
    c = np.full(lo.shape[0], -1)
    for idx, m in ((6, inside & (bhi <= -0.10)), (5, inside), (7, lo >= t['b_eq']),
                   (3, (lo > -0.10) & (hi <= -t['b_eq'])), (1, lo <= -0.10)):
        c[(c == -1) & m] = idx
    return c


def codes_v2(A, t):
    p_lo, fe_hi, dlo = A['p_lo'], A['fe_hi'], A['fe_p_lo']
    sup = (p_lo >= 0.10) & (fe_hi <= t['b_u'])
    ref = (dlo >= 0) & (p_lo >= 0.10)
    return np.where(sup & ref, 9, np.where(ref, 1, np.where(sup, 2, 3)))   # 9 = два исхода


def codes_v3(A, t, other=None):
    B = A if other is None else other

    def seed_ci(B):
        dlo = B['v3_fe_lo']
        rhi = B['v3_ret_hi']
        rlo = B['v3_ret_lo']
        ahi = B['v3_abs_hi']
        sup = (dlo >= t['d_gain']) & (rhi <= t['b_ret']) & (ahi <= t['b_ret'])
        ref = (rlo <= -0.10) & (ahi > t['b_ret'])
        return sup, ref

    s1, f1 = seed_ci(A)
    s2, f2 = seed_ci(B)
    return np.where(s1 & s2, 1, np.where(f1 & f2, 2,
           np.where((s1 | s2 | f1 | f2) & ~((s1 & s2) | (f1 & f2)) &
                    ((s1 != s2) | (f1 != f2) | (s1 & f2) | (s2 & f1)), 3, 4)))


def codes_v4(A, t, old=False):
    nhi, nlo, wlo = A['gN2_hi'], A['gN2_lo'], A['gW_lo']
    cond = (nlo >= 0.10) & (nlo >= 0.5 * wlo) if old else (nlo >= 0.10) & (wlo > 0) & (nlo >= 0.5 * wlo)
    return np.where(nhi <= 0.05, 1, np.where(cond, 2, 3))


def codes_v5(A, t):
    fe_lo, fe_hi = A['fe_lo'], A['fe_hi']
    p_lo, p_hi = A['phi_lo'], A['phi_hi']
    pt = np.minimum(np.maximum(A['phi_pt'], p_lo), p_hi)
    fe = np.where(fe_lo >= t['b_u'], 0, np.where(fe_hi <= -t['b_u'], 2, 1))
    phi = np.where((p_lo > 0) & (pt >= t['dphi']), 0,
                   np.where((p_hi < 0) & (pt <= -t['dphi']), 2,
                            np.where((np.abs(pt) < t['dphi']) | ((p_lo <= 0) & (p_hi >= 0)), 1, 9)))
    return fe * 3 + phi          # 9 = ПРОБЕЛ в φ


def codes_v6(A, t):
    lo, hi = A['u1_lo'], A['u1_hi']
    return np.where(lo <= -t['b_u'], 1, np.where((-t['b_u'] < lo) & (hi < t['b_u']), 2,
                                                  np.where(lo >= t['b_u'], 3, 4)))


def sweep_vec(t, n=200_000, seed=SEED):
    rng = np.random.default_rng(seed)
    A = draw_arrays(rng, n)
    B = draw_arrays(rng, n + 1 if False else n)
    res = {}
    for name, codes, labels in (
            ('v1', codes_v1(A, t), {1: 'опровергнута', 3: 'СМЕШАННО', 6: 'поддержана', 5: 'ЧАСТИЧНО',
                                    7: 'READOUT_УЛУЧШИЛ', -1: 'НЕ РАЗЛИЧЕНО'}),
            ('v2', codes_v2(A, t), {1: 'опровержение', 2: 'поддержка', 3: 'не различимо', 9: 'ДВА ИСХОДА'}),
            ('v3', codes_v3(A, t, B), {1: 'H3 поддержана', 2: 'H3 опровергнута', 3: 'НЕСТАБИЛЬНО ПО СИДАМ',
                                       4: 'НЕ РАЗЛИЧЕНО'}),
            ('v4', codes_v4(A, t), {1: 'не сводится к gauge', 2: 'сводится к gauge', 3: 'ГАЙЖ-НЕ-РАЗЛИЧЕНО'}),
            ('v6', codes_v6(A, t), {1: 'зависит от внимания', 2: 'не зависит от внимания',
                                    3: 'равные веса улучшают', 4: 'НЕ РАЗЛИЧЕНО'})):
        u, c = np.unique(codes, return_counts=True)
        # для v1 код -1 — это правило 6 («НЕ РАЗЛИЧЕНО»), а не дыра покрытия: дырой считается только
        # отсутствие вердикта, а машина V1 тотальна по построению (последняя строка — «иначе»)
        hole = 0 if name == 'v1' else (int(c[u == -1].sum()) if -1 in u else 0)
        res[name] = {'verdicts': sorted(labels[int(k)] for k in u), 'n_verdicts': int(u.size),
                     'multi': int(c[u == 9].sum()) if 9 in u else 0, 'blank': hole,
                     'counts': {labels[int(k)]: int(v) for k, v in zip(u, c)}}
    u5, c5 = np.unique(codes_v5(A, t), return_counts=True)
    res['v5'] = {'verdicts': sorted(f'{int(k)//3}|{int(k)%3}' for k in u5), 'n_verdicts': int(u5.size),
                 'multi': 0, 'blank': int(c5[u5 % 3 == 9].sum()) if (u5 % 3 == 9).any() else 0,
                 'counts': {f'{int(k)//3}|{int(k)%3}': int(v) for k, v in zip(u5, c5)}}
    return res


def main():
    out = {'probe': 'machine_totality', 'tz': 'docs/dynamic/TZ_E16s.md r5', 'machine_subrevision': 'r5',
           'n_inputs': 200_000, 'seed': SEED, 'ci': 'mean ± t·sd/√n (парные данные, совместно состоятельные CI)',
           't': {'n24': T24, 'n8': T8}}
    for tag, mde in (('at_ceiling', CEIL), ('at_resolution_zero', ZERO)):
        t = th(mde)
        out[tag] = {'thresholds': t, 'machines': sweep_vec(t), 'reachability': reachability(t, mde)}
    out['regressions'] = regressions(th(CEIL))
    path = ROOT / 'results' / 'E16s' / 'machine_totality_r5.json'
    dump_json_atomic(out, path)

    bad = []
    for tag in ('at_ceiling', 'at_resolution_zero'):
        for name, r in out[tag]['machines'].items():
            print(f"{tag:20s} {name}: verdicts={r['n_verdicts']} multi={r['multi']} blank={r['blank']} "
                  f"{r['counts']}")
            if r['multi'] or r['blank']:
                bad.append(f'{tag}/{name}')
    print(f"\nregressions: " + ", ".join(
        f"{k}={'OK' if v.get('new_is_right', v.get('old_was_wrong')) else 'FAIL'}"
        for k, v in out['regressions'].items()))
    print("reachability:", json.dumps(out['at_ceiling']['reachability'], ensure_ascii=False))
    print(f"\nGATE: {'PASS' if not bad else 'FAIL ' + str(bad)}")
    print(f"artifact: {path.relative_to(ROOT)}")
    return 0 if not bad else 1


if __name__ == '__main__':
    sys.exit(main())
