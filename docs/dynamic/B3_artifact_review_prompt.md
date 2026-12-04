# Артефакт-ревью STRAYED KAGGLE B3 (скриптованный)

Ты — внешний ревьюер АРТЕФАКТА. B3 = E-8 полный ранг: слой-свип 5 слоёв × N≥4 (0.8B, TPU).
Машина: `kaggle_kernel/kernel-exp8-svd-tpu/exp8_svd.py` (r2 split-run = HEAD).
**r2: split-run** — две TPU-фазы: s1 (wiki+math, b3_J_s1.pt) + s2 (code+chat, метрики на CPU).
Лог-файлы: `kaggle_kernel/kernel-exp8-svd-tpu/b3_s1_r2.log` + `b3_s2_r2.log` (JSON-lines Kaggle-вывод).
Статусы: ok | crash | stopped_timing | stopped_sha_mismatch | stopped_e_prov_mismatch —
если stopped_* → вердикт = REVISE (сценарий по addendum §4, не артефакт).
Результат — ФАЙЛ `docs/dynamic/B3_artifact_review.md` с `## VERDICT: PASS|REVISE|FAIL`
и финальной строкой `B3_ARTIFACT_REVIEW_DONE` (и в выводе, и в файле).

## ЖЁСТКИЕ ПРАВИЛА (нарушение = таймаут)

1. **НИКОГДА не читать файлы целиком.** Только `grep -n -m8` / `sed -n 'N,Mp'` (узкие, ≤20 строк).
2. **≤10 bash-команд, ≤15 минут.** Никаких kaggle CLI, torch, transformers.
   json.load() артефакта (<1MB) — допустим.
3. **Пиши ФАЙЛ ПЕРВЫМ ДЕЛОМ** (write с заголовком + пустыми секциями), потом 2–3 append.
4. Чужие файлы не править (кроме своего ревью).

## Контекст

- Прегрег-вердикт (TZ_KAGGLE_B3 §1):
  - `full_rank_needed_at(l)` = (gap(1024) < gap(k) − 0.05 для ВСЕХ k ∈ {16,32,64,128,256,512})
    И (CI95(mean gap(1024)) и CI95(mean gap(k)) НЕ пересекаются) — для каждого k отдельно.
  - `verdict`: sanity FAIL → `VOID_sanity_fail`; n_needed (слоёв с full_rank_needed) ≥ 3 →
    `full_rank_needed`; ≤ 1 → `full_rank_not_needed`; = 2 → `layer_dependent`.
  - Sanity: gap(1024) на каждом из 5 слоёв < 0.1 (identity-свойство: (J Eᵀ) E (EᵀE)⁻¹ = J → ≈0).
- Слои: {0, 6, 12, 18, 22}; n_components: {16, 32, 64, 128, 256, 512, 1024} (7 значений).
- Артефакт: `results/e8_rank_sweep.json`. Лог: `kaggle_kernel/kernel-exp8-svd-tpu/b3_v1_r1.log`
  (JSON-lines Kaggle-вывод; маркеры `STARTED_AT=`, `STAGE:`, `ARTIFACT:`, `FINISHED_AT=`,
  `STATUS:`, `[OK] B3 ... verdict=`).
- Прогноз-инцидент (зафиксирован ДО старта): тот же provenance-баг, что K1 r1/B2 v1
  (started_at=ftime в конце прогона); фикс STARTED_ISO в r2 (коммит b878226). Если ревью
  r1-артефакта — `started_at == finished_at` ОЖИДАЕМО (зафиксировать в NOTES); для r2-канона — FAIL.
- Часы: duration_s из артефакта → отчёт для заказчика (бюджет B3 ≤4 TPU-ч; стоп >4 ч).

## Проверки (точные команды)

### 1. Вердикт = пре-рег-правило, применённое к числам АРТЕФАКТА (value-independent)
```
cd /home/survivor/work/prism && .venv/bin/python -c "
import json
d = json.load(open('results/e8_rank_sweep.json'))
def ci_overlap(a, b): return not (a[1] < b[0] or b[1] < a[0])
full = {}
for l in ['0','6','12','18','22']:
    g1024 = d['sweep'][l]['1024']
    ok = True
    for k in ['16','32','64','128','256','512']:
        gk = d['sweep'][l][k]
        if not (g1024['mean'] < gk['mean'] - 0.05): ok = False
        if ci_overlap(g1024['ci95'], gk['ci95']): ok = False
    full[l] = ok
sanity = {l: d['sweep'][l]['1024']['mean'] for l in full}
sanity_ok = all(v < 0.1 for v in sanity.values())
n = sum(full.values())
v = ('VOID_sanity_fail' if not sanity_ok else
     ('full_rank_needed' if n >= 3 else ('full_rank_not_needed' if n <= 1 else 'layer_dependent')))
print('full_rank_needed:', full, '| n_needed:', n, '| sanity:', sanity)
print('verdict by rule:', v, '| verdict in artifact:', d['verdict'])
assert v == d['verdict'], 'VERDICT MISMATCH'
assert d['full_rank_needed_per_layer'] == {l: full[l] for l in full}, 'full_rank field mismatch'
assert d['sanity']['ok'] == sanity_ok, 'sanity.ok field mismatch'
print('OK')
"
```

### 2. Sanity-внутренняя согласованность (gap1024 = sweep[*]['1024']['mean'])
```
cd /home/survivor/work/prism && .venv/bin/python -c "
import json
d = json.load(open('results/e8_rank_sweep.json'))
s = d['sanity']
print('sanity.gap1024_per_layer:', s['gap1024_per_layer'])
for l, v in s['gap1024_per_layer'].items():
    assert abs(v - d['sweep'][l]['1024']['mean']) < 1e-12, f'sanity[{l}] != sweep'
for l, v in s['gap1024_per_layer'].items():
    if s['ok']:
        assert v < 0.1, f'layer {l}: {v} >= 0.1 but sanity.ok=True'
print('OK: sanity согласован со sweep')
"
```

### 3. Provenance vs log-маркеры (r2-канон: started_at = старт s1 (лог1), finished_at = финиш s2 (лог2),
duration = sum фаз; queue-время вне duration; split_run {s1,s2})
```
cd /home/survivor/work/prism && python -c "
import json, re
from datetime import datetime
d = json.load(open('results/e8_rank_sweep.json'))
p = d['provenance']
print('provenance:', p)
def decode_log(path):
    out = ''
    for ln in open(path, encoding='utf-8', errors='replace'):
        try: e = json.loads(ln)
        except Exception: continue
        if e.get('stream_name') == 'stdout': out += e.get('data', '')
    return out
out1 = decode_log('kaggle_kernel/kernel-exp8-svd-tpu/b3_s1_r2.log')
out2 = decode_log('kaggle_kernel/kernel-exp8-svd-tpu/b3_s2_r2.log')
s1 = re.search(r'STARTED_AT=([\d\-T:+]+)', out1); f2 = re.search(r'FINISHED_AT=([\d\-T:+]+)', out2)
print('s1 log STARTED_AT:', s1.group(1), '| s2 log FINISHED_AT:', f2.group(1))
assert f2.group(1) == p['finished_at'], 'finished_at != log s2'
assert s1.group(1) == p['started_at'], 'started_at != log s1 (addendum §2: старт s1)'
vd = re.search(r'\[OK\] B3 r2 s2 done\. verdict=(\S+)', out2)
print('log verdict:', vd.group(1) if vd else '(нет маркера)')
if vd:
    assert vd.group(1) == d['verdict'], 'log verdict != artifact'
sr = p['split_run']
print('split_run:', {k: (v['started_at'], v['finished_at'], v['duration_s']) for k, v in sr.items()})
assert abs((sr['s1']['duration_s'] + sr['s2']['duration_s']) - p['duration_s']) < 2.0, 'duration != sum(s1,s2)'
assert sr['s1']['sha256'] and sr['s2']['sha256'], 'sha s1/s2 отсутствуют'
assert sr['s1']['script_sha256_self'] and sr['s2']['script_sha256_self'], 'script_sha256_self отсутствуют'
print('OK: r2 split-провенанс согласован')
"
```

### 4. Sweep-структура: 5 слоёв × 7 nc, CI95 упорядочен, gap ∈ [0, ~1]
```
cd /home/survivor/work/prism && .venv/bin/python -c "
import json
d = json.load(open('results/e8_rank_sweep.json'))
layers, ncs = ['0','6','12','18','22'], ['16','32','64','128','256','512','1024']
assert sorted(d['sweep'].keys()) == sorted(layers), 'sweep layers mismatch'
for l in layers:
    assert sorted(d['sweep'][l].keys()) == sorted(ncs), f'sweep[{l}] nc mismatch'
    for k in ncs:
        v = d['sweep'][l][k]
        lo, hi = v['ci95']
        assert lo <= hi, f'{l}/{k}: CI95 inverted'
        assert 0 <= v['mean'] <= 2, f'{l}/{k}: mean {v[\"mean\"]} out of range'
        assert lo >= -1 and hi <= 3, f'{l}/{k}: CI95 out of range'
print('OK: 5×7 свип, CI95/диапазоны валидны')
"
```

### 5. Машина: r2-маркеры в HEAD (split, E_prov/sha-гейты, timing-gate, metrics-CPU, allow_nan=False)
```
cd /home/survivor/work/prism && grep -n -m16 "machine_subrevision\|allow_nan\|\"metrics_device\"\|TIMING_GATE_S\|S1_DS\|E_prov != s1_store\|EXPECTED_S1_SHA\|set_num_threads(METRIC_THREADS)\|split_run" kaggle_kernel/kernel-exp8-svd-tpu/exp8_svd.py
```
Сверка: `machine_subrevision: r2`, `json.dump(..., allow_nan=False)`, `metrics_device: cpu`,
`TIMING_GATE_S` (6600с), mount `S1_DS` (b3_J_s1.pt из prism-b3-s1out), E_prov-гейт
(`E_prov != s1_store["E_prov"]` → STOP до J), sha-гейт (`EXPECTED_S1_SHA`), `split_run` в артефакте.

### 6. Часы для заказчика (r2: sum(s1.duration, s2.duration) + очереди отдельно; бюджет B3 ≤4 TPU-ч)
```
cd /home/survivor/work/prism && python -c "
import json
d = json.load(open('results/e8_rank_sweep.json'))
p = d['provenance']
sr = p['split_run']
print('s1:', sr['s1']['duration_s'], 's | s2:', sr['s2']['duration_s'], 's | sum:', p['duration_s'], 's | status:', p['status'])
h = p['duration_s'] / 3600
print(f'={h:.2f} TPU-ч (бюджет <=4: {\"OK\" if h <= 4 else \"ПРЕВЫШЕНИЕ\"})')
"
```

## Формат (write + 2–3 append, компактно)
`## Проверки` (6 × PASS/FAIL + 1–2 строки), `## MAJOR`, `## MINOR`, `## NIT`,
`## NOTES` (r1-инцидент, если зафиксирован), `## VERDICT: PASS|REVISE|FAIL`,
финальная строка `B3_ARTIFACT_REVIEW_DONE`. PASS = 0 MAJOR.
