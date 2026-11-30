# Артефакт-ревью STRAYED KAGGLE K1 (скриптованный)

Ты — внешний ревьюер АРТЕФАКТА. К1 = GPTQ per-носительная калибровка (E-39m остаток).
Результат — ФАЙЛ `docs/dynamic/K1_artifact_review.md` с `## VERDICT: PASS|REVISE|FAIL`
и финальной строкой `K1_ARTIFACT_REVIEW_DONE` (и в выводе, и в файле).

## ЖЁСТКИЕ ПРАВИЛА (нарушение = таймаут)

1. **НИКОГДА не читать файлы целиком.** Только `grep -n -m8` / `sed -n 'N,Mp'` (узкие, ≤20 строк).
2. **≤10 bash-команд, ≤15 минут.** Никаких kaggle CLI, torch, transformers.
   json.load() маленьких JSON-артефактов — допустим (они <10KB).
3. **Пиши ФАЙЛ ПЕРВЫМ ДЕЛОМ** (write с заголовком + пустыми секциями), потом 2–3 append.
4. Чужие файлы не править (кроме своего ревью).

## Контекст

- Машина: `experiments/e31_40/exp39m_per_carrier.py` (r2 = HEAD, 190bf45).
- r1-инцидент: `provenance.started_at == finished_at` (strftime в конце прогона). Fикс: t0_iso.
  r2 = канон. r1 — сохранён (results/exp39m_per_carrier_calib_r1.json).
- Якоря (κ' E-39d): base 0.015923±3e-4, floor_pearson 0.009324±1e-4, cheat 0.004436±1e-4.
- Пре-рег-вердикт (TZ_KAGGLE_K1 §1.2): ΔPPL (inc_pct, g128_b4, per-карриерная калибровка):
  base < flat < cheat (все различия > 0) → `flat_neutral_confirmed`; flat ≤ base →
  `calib_eats_effect`; иначе `order_disrupted`.
- Log r2: `kaggle_kernel/kernel-exp39m-pcc/k1_v5_r2.log` (JSON-lines Kaggle-вывод;
  строки `[pcc] STARTED_AT=...`, `[pcc] FINISHED_AT=... STATUS:`, `[pcc] VERDICT: ...`).
- Store E-39m: `results/exp39m/exp39m_flat_ptq_quant.json` (sha256 = dc7d5b7f1ef0f75fee464e3c8c68ac59289a7ed924db6db354f2d7e31fea800a).

## Проверки (точные команды)

### 1. Вердикт = пре-рег-правило, применённое к числам артефакта
```
cd /home/survivor/work/prism && .venv/bin/python -c "
import json
d = json.load(open('results/exp39m_per_carrier_calib.json'))
inc = {n: d['carriers'][n]['regimes']['g128_b4']['inc_pct'] for n in ('base','floor_pearson','cheat')}
b, f, c = inc['base'], inc['floor_pearson'], inc['cheat']
v = 'flat_neutral_confirmed' if b < f < c else ('calib_eats_effect' if f <= b else 'order_disrupted')
print('inc_pct:', inc)
print('verdict by rule:', v)
print('verdict in artifact:', d['verdict'])
assert v == d['verdict']
print('OK')
"
```

### 2. Sanity-якоря: κ' носителей = якоря E-39d ± tol, и = store kappa_fp
```
cd /home/survivor/work/prism && .venv/bin/python -c "
import json
d = json.load(open('results/exp39m_per_carrier_calib.json'))
st = json.load(open('results/exp39m/exp39m_flat_ptq_quant.json'))
anchors = {'base': 0.015923, 'floor_pearson': 0.009324, 'cheat': 0.004436}
for n in ('base','floor_pearson','cheat'):
    k = d['sanity'][n]['kappa']
    print(n, 'artifact:', k, 'anchor:', anchors[n], 'store:', st['carriers'][n]['kappa_fp'], 'pass:', d['sanity'][n]['pass'])
    assert d['sanity'][n]['pass']
    assert abs(k - st['carriers'][n]['kappa_fp']) < 1e-6, f'{n}: artifact != store'
print('OK: все якоря = store, pass=True')
"
```

### 3. Provenance r2: started_at ≠ finished_at, duration сходится с log-маркерами
```
cd /home/survivor/work/prism && .venv/bin/python -c "
import json, re
d = json.load(open('results/exp39m_per_carrier_calib.json'))
p = d['provenance']
print('r2 provenance:', p)
assert p['started_at'] != p['finished_at']
raw = open('kaggle_kernel/kernel-exp39m-pcc/k1_v5_r2.log', encoding='utf-8', errors='replace').read()
s = re.search(r'STARTED_AT=([\d\-T:+]+)', raw)
f = re.search(r'FINISHED_AT=([\d\-T:+]+)', raw)
print('log STARTED_AT:', s.group(1), '| log FINISHED_AT:', f.group(1))
assert s.group(1) == p['started_at'], 'started_at != log'
assert f.group(1) == p['finished_at'], 'finished_at != log'
vd = re.search(r'VERDICT: (\S+)', raw)
print('log VERDICT:', vd.group(1))
assert vd.group(1) == d['verdict']
assert p['store_sha256'] == 'dc7d5b7f1ef0f75fee464e3c8c68ac59289a7ed924db6db354f2d7e31fea800a'
print('OK: provenance = log, store_sha верен')
"
```

### 4. Детерминизм r1 vs r2 (bit-identical числа, вердикт)
```
cd /home/survivor/work/prism && .venv/bin/python -c "
import json
r1 = json.load(open('results/exp39m_per_carrier_calib_r1.json'))
r2 = json.load(open('results/exp39m_per_carrier_calib.json'))
assert r1['verdict'] == r2['verdict']
for n in ('base','floor_pearson','cheat'):
    for rn in ('g128_b4','g128_b3'):
        for k in ('kappa_q','inc_pct'):
            a = r1['carriers'][n]['regimes'][rn][k]; b = r2['carriers'][n]['regimes'][rn][k]
            assert a == b, f'{n}/{rn}/{k}: {a} != {b}'
print('OK: r1==r2 bit-identical (6x2 чисел + verdict)')
# r1-инцидент: started_at == finished_at (задокументировано)
p1 = r1['provenance']
print('r1 started==finished:', p1['started_at'] == p1['finished_at'], '(ожидаем True — инцидент)')
"
```

### 5. Машина r2: t0_iso в скрипте (фикс инцидента), allow_nan=False
```
cd /home/survivor/work/prism && grep -n -m8 "t0_iso\|allow_nan" experiments/e31_40/exp39m_per_carrier.py
```
Сверка: `t0_iso = time.strftime(...)` в начале run_per_carrier (до t0/после), обе строки
`"started_at": t0_iso`; все json.dump с `allow_nan=False`.

### 6. Часы для заказчика (wall_sec из артефакта)
```
cd /home/survivor/work/prism && .venv/bin/python -c "
import json
for tag, f in (('r1','results/exp39m_per_carrier_calib_r1.json'), ('r2','results/exp39m_per_carrier_calib.json')):
    d = json.load(open(f))
    print(tag, 'wall_sec:', d['wall_sec'])
"
```
Запиши: r1 и r2 часы (24+24 мин T4 ≈ 0.8 ч суммарно, бюджет 20 ч).

## Формат (write + 2–3 append, компактно)
`## Проверки` (6 × PASS/FAIL + 1–2 строки), `## MAJOR`, `## MINOR`, `## NIT`,
`## NOTES`, `## VERDICT: PASS|REVISE|FAIL`, финальная строка `K1_ARTIFACT_REVIEW_DONE`.
PASS = 0 MAJOR.
