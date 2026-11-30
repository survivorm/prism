"""Исполняемая проверка машин вердиктов ТЗ E-16s r4: тотальность, непересечение, достижимость.

Зачем: ревью r3/r5b ловили дефекты машин рассуждением на словах; здесь правила §7.0–§7.5
закодированы как В ПРОТОКОЛЕ и прогоняются по сетке входов + случайной выборке. Ничего не
считает про модель: только про правила.

Выход: results/E16s/machine_totality_r4.json (allow_nan=False, атомарно).
"""
import itertools
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.artifact_io import dump_json_atomic  # noqa: E402


def thresholds(mde):
    """§7.0: все пороги — функции разрешения (rev r4)."""
    beq = min(0.09, max(0.02, 1.5 * mde['V1']))
    d_ret = min(0.09, max(0.02, 1.5 * mde['ret']))
    d_gain = max(0.10, 1.5 * mde['V3'])
    b_u = max(0.03, 1.5 * mde['field'])
    dphi = max(0.05, 1.5 * mde['phi'])
    sup_fe = max(0.03, 1.5 * mde['field'])
    return dict(b_eq=beq, d_ret=d_ret, d_gain=d_gain, b_u=b_u,
                dphi_min=dphi, support_fe=sup_fe)


def v1(d, th):
    """§7.1: (точка, CI) по Δret; порядок правил 1..5."""
    lo, hi, d_ro, lo_b = d['lo'], d['hi'], d['d_ro'], d['lo_base']
    hits = []
    if lo <= -0.10:
        hits.append('ОПРОВЕРГНУТА')
    if lo > -0.10 and hi <= -th['b_eq']:   # §7.1 п.2: lo > −0.10 (исключает правило 1)
        hits.append('СМЕШАННО')
    if lo > -th['b_eq'] and hi < th['b_eq']:
        if d_ro >= 0.10:
            hits.append('ПОДДЕРЖАНА (readout достаточен)')
        else:
            hits.append('ПОДДЕРЖАНА (частично)')
    if lo >= th['b_eq']:
        hits.append('READOUT_УЛУЧШИЛ')
    if not hits:
        hits.append('НЕРАЗЛИЧИМО')
    return hits


def v2(d, th):
    """§7.2: Δp и Δfe (парные CI) → поддержка/опровержение/не различимо."""
    dp_lo = d['dp_lo']
    fe_lo, fe_hi = d['fe_lo'], d['fe_hi']
    hits = []
    if dp_lo >= 0.10 and fe_hi <= th['support_fe']:
        hits.append('поддержана')
    if fe_lo >= dp_lo and dp_lo >= 0.10:
        hits.append('опровергнута')
    if not hits:
        hits.append('не различимо')
    return hits


def v3(d, th):
    """§7.3: строка 3 (относительное И абсолютное) против строки 4 (P2_R + абсолютное)."""
    fe_lo, rel_hi, rel_lo, abs_hi = d['fe_lo'], d['rel_hi'], d['rel_lo'], d['abs_hi']
    ok_patience = d['dose_ok'] and d['fe_lo'] >= th['d_gain']
    hits = []
    if ok_patience and rel_hi <= th['d_ret'] and abs_hi <= th['d_ret']:
        hits.append('поддержана')
    if rel_lo <= -0.10 and abs_hi > th['d_ret']:
        hits.append('опровергнута')
    if not hits:
        hits.append('не различимо')
    return hits


def v4(d, th):
    """§7.5: gauge-нуль против фактической правки (обе — нижние границы CI)."""
    g_lo, g_hi, gd_lo = d['g_lo'], d['g_hi'], d['gd_lo']
    hits = []
    if g_hi <= 0.05:
        hits.append('bridge не сводится к gauge')
    if g_lo >= 0.10 and g_lo >= 0.5 * gd_lo:
        hits.append('bridge сводится к gauge')
    if not hits:
        hits.append('ГАЙЖ-НЕ-РАЗЛИЧЕНО')
    return hits


def v5(d, th):
    """§7.6: две оси одного прогона; проверяется непересечение бакетов."""
    fe_lo, fe_hi = d['fe_lo'], d['fe_hi']
    p_lo, p_hi, p = d['phi_lo'], d['phi_hi'], d['phi_pt']
    dphi = th['dphi_min']
    fe = ('рост' if fe_lo >= 0.03 else 'падение' if fe_hi <= -0.03 else 'не различимо')
    if p_lo > 0 and p >= dphi:
        phi = 'рост'
    elif p_hi < 0 and p <= -dphi:
        phi = 'падение'
    elif abs(p) < dphi or (p_lo <= 0 <= p_hi):
        phi = 'не различимо'
    else:
        phi = 'ПРОБЕЛ'
    return [f'{fe}|{phi}']


def sweep(fn, th, rng, n=200_000):
    """Тотальность (ровно 1 вердикт), непересечение (нет 2 правил), достижимость ветвей."""
    seen, multi = {}, 0
    for _ in range(n):
        a = rng.uniform(-0.45, 0.45)
        w = rng.uniform(0.0, 0.35)
        d = dict(lo=a, hi=a + w, d_ro=rng.uniform(-0.3, 0.6),
                 lo_base=rng.uniform(-0.6, 0.2),
                 dp_lo=rng.uniform(-0.2, 0.6), fe_lo=a, fe_hi=a + w,
                 rel_lo=rng.uniform(-0.6, 0.2), rel_hi=rng.uniform(-0.6, 0.2),
                 abs_hi=rng.uniform(-0.6, 0.3),
                 g_lo=rng.uniform(-0.2, 0.5), g_hi=min(0.6, a + w), gd_lo=rng.uniform(-0.1, 0.6),
                 phi_lo=rng.uniform(-0.25, 0.25), phi_hi=rng.uniform(-0.25, 0.25),
                 phi_pt=None,
                 dose_ok=rng.random() > 0.15)
        if d['hi'] < d['lo']:
            continue
        if fn is v3:
            d['rel_hi'] = max(d['rel_lo'], d['rel_hi'])
        if fn is v4:
            d['g_hi'] = max(d['g_lo'], d['g_hi'])
        if fn is v5:
            d['phi_hi'] = max(d['phi_lo'], d['phi_hi'])
            d['phi_pt'] = rng.uniform(d['phi_lo'], d['phi_hi'])   # точка внутри CI
        hits = fn(d, th)
        if len(hits) > 1:
            multi += 1
        for h in hits:
            seen[h] = seen.get(h, 0) + 1
    return dict(verdicts=sorted(seen), counts=seen, multi_hits=multi,
                total=sum(seen.values()))


def main():
    rng = random.Random(42)
    ceilings = dict(V1=0.06, field=0.05, V3=0.15, V4=0.033, ret=0.06, phi=0.06)
    ideal = dict(V1=0.0, field=0.0, V3=0.0, V4=0.0, ret=0.0, phi=0.0)
    out = {'machine': 'e16s', 'machine_subrevision': 'r4',
           'rules': 'docs/dynamic/TZ_E16s.md §7.0-§7.5 (r4)',
           'grid': 'random uniform 200k per machine, seed 42'}
    for name, mde in (('at_ceiling', ceilings), ('at_resolution_zero', ideal)):
        th = thresholds(mde)
        out[name] = {'mde': mde, 'thresholds': th}
        for fn in (v1, v2, v3, v4, v5):
            out[name][fn.__name__] = sweep(fn, th, random.Random(42))
    # G15: останов по лучу — доля шагов, где требуется t in (0,1]
    out['g15_ray'] = {}
    for w_prev, w_new in itertools.product([0.5, 0.99, 1.0, 1.5, 2.0], repeat=2):
        d_star = 1.0
        if w_new != w_prev and w_prev <= d_star <= w_new:  # d* между предыдущей и новой нормой
            t = (d_star - w_prev) / (w_new - w_prev)
            out['g15_ray'][f'{w_prev}->{w_new}'] = dict(t=round(t, 6), ok=(0 < t <= 1))
    out['g15_ray']['overshoot_present'] = any(
        abs(v['t'] - 1.0) < 1e-12 for v in out['g15_ray'].values() if isinstance(v, dict))
    path = ROOT / 'results' / 'E16s' / 'machine_totality_r4.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    dump_json_atomic(out, path)
    for blk in ('at_ceiling', 'at_resolution_zero'):
        print(f"== {blk}: thresholds={ {k: round(v,4) for k,v in out[blk]['thresholds'].items()} }")
        for fn in ('v1', 'v2', 'v3', 'v4', 'v5'):
            r = out[blk][fn]
            print(f"  {fn}: verdicts={len(r['verdicts'])} multi={r['multi_hits']} counts={r['counts']}")
    holes = [b for b in ('at_ceiling', 'at_resolution_zero')
             if any('ПРОБЕЛ' in v for v in out[b]['v5']['verdicts'])]
    print("g15_ray:", json.dumps(out['g15_ray'], ensure_ascii=False))
    print("V5 holes:", holes or "none")
    print(f"artifact: {path.relative_to(ROOT)}")


if __name__ == '__main__':
    main()
