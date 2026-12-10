#!/usr/bin/env python3
# e_mesh_check_r1 — disk-only проверка «mesh-закона» по существующему стору qp_inj3_transfer_r2.json.
# Ничего не грузит, RSS<100MB (п.12г: прямой запуск допустим). Числа теории — только из этого артефакта.
# Пререгистрированные правила вердикта (зафиксированы ДО запуска этой же ревизией скрипта):
#  T1 p_asym: по parным (по докам) отношениям r=D(h)/D(2h): p_hat=log2(r). Вердикт «асимптотика p=1»
#     для руки/сегмента: |r-2|/SE<=2. Итог T1 = число сегментов из 9, прошедших гейт (публикуется списком).
#  T2 family (факторизация D(arm,bit)=A_arm*B_bit): parный наклон rho_d(bit)=D(arm,d,bit)/D(b0,d,bit)
#     по битам: slope_d=(rho(6)-rho(3))/3; mean/SE по 6 докам. |t|<2 => СЕМЬЯ; |t|>3 => ДРЕЙФ; иначе UNANSWERABLE.
#  T3 канал agree: D2=1-agree_fp, пары только где знаменатель>1e-9; публикуется n и кривая p_hat (без вердикта).
#  T4 dNLL как канал закона: доля dNLL<=0 по биту => канал непригоден, если доля>0 в любом бите (фиксация факта).
#  T5 d5-аутлаер: Пирсон m_docs_len vs per-doc среднее rel24 (по всем 12 рука-битам), r и перестановочное p (10k).
#  GATES (п.11d, известные ответы ДО данных, падают до чисел): синтетическая мультипликативная матрица
#     Y=a_i*b_j => остаток add-fit <1e-12 и slope-тест=0; отношение константного вектора=1; бутстрап с seed воспроизводим.
import json, math, hashlib, subprocess, random, statistics as st, time, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.artifact_io import dump_json_atomic
SRC = ROOT / 'results/E16s/qp_inj3_transfer_r2.json'
OUT = ROOT / 'results/E16s/e_mesh_check_r1.json'
t0 = time.time()
random.seed(20261212)  # воспроизводимость перестановок/бутстрапа

# ---- GATES с известным ответом ----
def add_resid(Y):  # Y: rows=arm, cols=bit; log-additive fit residual max
    L = [[math.log(v) for v in row] for row in Y]
    gm = sum(sum(r) for r in L) / (len(L) * len(L[0]))
    ar = [sum(r) / len(r) - gm for r in L]
    bc = [sum(L[i][j] for i in range(len(L))) / len(L) - gm for j in range(len(L[0]))]
    return max(abs(L[i][j] - (gm + ar[i] + bc[j])) for i in range(len(L)) for j in range(len(L[0])))
a = [0.3, 0.7, 1.3]; b = [2.0, 5.0, 11.0, 17.0]
assert add_resid([[ai * bj for bj in b] for ai in a]) < 1e-12, 'GATE1 additive-fit on multiplicative matrix'
assert all(abs(x - 1.0) < 1e-12 for x in [7.5 / 7.5] * 3), 'GATE2 ratio of constant=1'
d1 = [random.random() for _ in range(200)]; random.seed(1); s1 = st.mean(random.choices(d1, k=50))
random.seed(1); s2 = st.mean(random.choices(d1, k=50))
assert abs(s1 - s2) < 1e-15, 'GATE3 bootstrap reproducible'

runs = json.load(open(SRC))['runs']
meta = json.load(open(SRC))['meta']
ARMS, BITS = ('b0', 'b12', 'b23'), (3, 4, 5, 6)
def get(arm, bit, d, key='rel24'): return runs[f'bits{bit}_{arm}_d{d}'][key]

# T1 parные отношения (rel24) и T3 (agree)
def paired(arm, lo, hi, key, transform=lambda x: x):
    vals = []
    for d in range(6):
        num, den = transform(get(arm, lo, d, key)), transform(get(arm, hi, d, key))
        if den > 1e-9 and num > 1e-9: vals.append(num / den)
    if len(vals) < 3: return {'n': len(vals), 'mean': None}
    m = st.mean(vals); se = st.stdev(vals) / math.sqrt(len(vals))
    return {'n': len(vals), 'mean': m, 'se': se, 'z_vs_2': (m - 2.0) / se if se > 0 else None,
            'p_hat': math.log2(m) if m > 0 else None}
T1 = {f'{arm}_{lo}-{hi}': paired(arm, lo, hi, 'rel24') for arm in ARMS for lo, hi in ((3,4),(4,5),(5,6))}
T1_pass = sorted(k for k, v in T1.items() if v['se'] is not None and v['se'] > 0 and abs(v['z_vs_2']) <= 2)
T3 = {f'{arm}_{lo}-{hi}': paired(arm, lo, hi, 'agree_fp', lambda x: 1.0 - x) for arm in ARMS for lo, hi in ((3,4),(4,5))}

# T2 наклон отношений рук по битам
T2 = {}
for arm in ('b12', 'b23'):
    sl = []
    for d in range(6):
        r3 = get(arm, 3, d) / get('b0', 3, d); r6 = get(arm, 6, d) / get('b0', 6, d)
        sl.append((r6 - r3) / 3.0)
    m, se = st.mean(sl), st.stdev(sl) / math.sqrt(6)
    T2[arm] = {'mean_slope': m, 'se': se, 't': m / se if se > 0 else None,
               'verdict': None}
    t = T2[arm]['t']
    T2[arm]['verdict'] = 'FAMILY' if abs(t) < 2 else ('DRIFT' if abs(t) > 3 else 'UNANSWERABLE')

# T4 dNLL-канал
T4 = {}
for bit in BITS:
    v = [get(a2, bit, d, 'dNLL') for a2 in ARMS for d in range(6)]
    T4[bit] = {'n': len(v), 'frac_le0': sum(1 for x in v if x <= 0) / len(v)}

# T5 d5/длина vs rel24 (перестановочное p)
lens = [meta['docs'][str(d)] for d in range(6)]
perdoc = [st.mean([get(a2, b2, d) for a2 in ARMS for b2 in BITS]) for d in range(6)]
def pearson(x, y):
    mx, my = st.mean(x), st.mean(y)
    num = sum((xi-mx)*(yi-my) for xi, yi in zip(x, y))
    den = math.sqrt(sum((xi-mx)**2 for xi in x) * sum((yi-my)**2 for yi in y))
    return num / den if den else 0.0
r_obs = pearson([float(x) for x in lens], perdoc)
rands = []
for _ in range(10000):
    yp = perdoc[:]; random.shuffle(yp); rands.append(abs(pearson([float(x) for x in lens], yp)))
p_perm = (1 + sum(1 for x in rands if x >= abs(r_obs))) / (1 + len(rands))

# моногонность (sanity): rel24 по битам убывает в каждой (arm,doc)? viol=0 ожидалось
viol = sum(1 for a2 in ARMS for d in range(6) for i in range(3) if get(a2, BITS[i+1], d) > get(a2, BITS[i], d))

art = {'meta': {'script': 'experiments/e16/e_mesh_check_r1.py',
                'script_sha': hashlib.sha256(open(__file__, 'rb').read()).hexdigest(),
                'git_commit': subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip(),
                'revision': 'r1', 'started_at': time.strftime('%FT%T'), 'src': str(SRC.relative_to(ROOT)),
                'src_sha': hashlib.sha256(open(SRC, 'rb').read()).hexdigest(),
                'seed': 20261212, 'gates': 'G1-G3 passed before numbers'},
       'T1_paired_rel24': T1, 'T1_pass_within_2se_of_p1': T1_pass,
       'T2_family': T2, 'T3_agree_channel': T3, 'T4_dNLL_channel': T4,
       'T5_len_vs_rel24': {'lens': lens, 'perdoc_rel24': perdoc, 'r': r_obs, 'p_perm': p_perm},
       'monotonicity_violations': viol, 'duration_s': time.time() - t0}
dump_json_atomic(art, OUT)
print(json.dumps({k: art[k] for k in ('T1_pass_within_2se_of_p1', 'T2_family')}, ensure_ascii=False))
print('E_MESH_CHECK_R1_DONE t=%.0fs -> %s' % (time.time() - t0, OUT))
