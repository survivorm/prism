# Артефакт-ревью STRAYED KAGGLE B3 (скриптованный)

Ты — внешний ревьюер АРТЕФАКТА. B3 = E-8 полный ранг: слой-свип 5 слоёв × N≥4 (0.8B, TPU).
Машина: `kaggle_kernel/kernel-exp8-svd-tpu/exp8_svd.py` (r2 = HEAD, с STARTED_ISO-фиксом).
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

### 3. Provenance vs log-маркеры (+ r1-инцидент: started==finished — ожидаемо для r1)
```
cd /home/survivor/work/prism && .venv/bin/python -c "
import json, re
from datetime import datetime
d = json.load(open('results/e8_rank_sweep.json'))
p = d['provenance']
print('provenance:', p)
out = ''
for ln in open('kaggle_kernel/kernel-exp8-svd-tpu/b3_v1_r1.log', encoding='utf-8', errors='replace'):
    try: e = json.loads(ln)
    except Exception: continue
    if e.get('stream_name') == 'stdout': out += e.get('data', '')
s = re.search(r'STARTED_AT=([\d\-T:+]+)', out)
f = re.search(r'FINISHED_AT=([\d\-T:+]+)', out)
print('log STARTED_AT:', s.group(1), '| log FINISHED_AT:', f.group(1))
assert f.group(1) == p['finished_at'], 'finished_at != log'
if s.group(1) == p['started_at']:
    print('started_at == log (r2-канон: фикс работает)')
else:
    print(f\"r1-инцидент: artifact started_at={p['started_at']} != log STARTED_AT={s.group(1)} — ОЖИДАЕМО для r1 (зафиксировать в NOTES)\")
    assert p['started_at'] == p['finished_at'], 'если started != finished и != log — это НЕ r1-инцидент'
vd = re.search(r'\[OK\] B3 .*verdict=(\S+)', out)
print('log verdict:', vd.group(1) if vd else '(нет маркера)')
if vd:
    assert vd.group(1) == d['verdict'], 'log verdict != artifact'
fmt = '%Y-%m-%dT%H:%M:%S%z'
delta = (datetime.strptime(p['finished_at'], fmt) - datetime.strptime(p['started_at'], fmt)).total_seconds()
print('duration_s:', p['duration_s'], '| finished-started (artifact):', delta)
print('OK (р1-инцидент зафиксирован, если есть)')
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

### 5. Машина: r2-фикс в HEAD (STARTED_ISO), allow_nan=False, pool_fp STOP-гейт, device=str
```
cd /home/survivor/work/prism && grep -n -m8 "STARTED_ISO\|allow_nan\|EXPECTED_POOL_FP\|pool_fp !=\|\"device\"" kaggle_kernel/kernel-exp8-svd-tpu/exp8_svd.py
```
Сверка: `STARTED_ISO = time.strftime(...)` в начале (рядом с STARTED), `"started_at": STARTED_ISO`
в artifact, `json.dump(..., allow_nan=False)`, pool_fp STOP-гейт (assert/fail при mismatch),
`"device": str(xdev)`.

### 6. Часы для заказчика (duration_s из артефакта; бюджет B3 ≤4 TPU-ч)
```
cd /home/survivor/work/prism && .venv/bin/python -c "
import json
d = json.load(open('results/e8_rank_sweep.json'))
print('duration_s:', d['provenance']['duration_s'], '| status:', d['provenance']['status'])
h = d['provenance']['duration_s'] / 3600
print(f'={h:.2f} TPU-ч (бюджет <=4: {\"OK\" if h <= 4 else \"ПРЕВЫШЕНИЕ\"})')
"
```

## Формат (write + 2–3 append, компактно)
`## Проверки` (6 × PASS/FAIL + 1–2 строки), `## MAJOR`, `## MINOR`, `## NIT`,
`## NOTES` (r1-инцидент, если зафиксирован), `## VERDICT: PASS|REVISE|FAIL`,
финальная строка `B3_ARTIFACT_REVIEW_DONE`. PASS = 0 MAJOR.
