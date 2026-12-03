# Артефакт-ревью STRAYED KAGGLE B2 (скриптованный)

Ты — внешний ревьюер АРТЕФАКТА. B2 = E-3 cross-model: цена G^-1 в боевом режиме
(4B→0.8B bridge, TPU). Машина: `kaggle_kernel/kernel-exp3-xmodel-tpu/exp3_xmodel.py` (r6 = HEAD).
Результат — ФАЙЛ `docs/dynamic/B2_artifact_review.md` с `## VERDICT: PASS|REVISE|FAIL`
и финальной строкой `B2_ARTIFACT_REVIEW_DONE` (и в выводе, и в файле).

## ЖЁСТКИЕ ПРАВИЛА (нарушение = таймаут)

1. **НИКОГДА не читать файлы целиком.** Только `grep -n -m8` / `sed -n 'N,Mp'` (узкие, ≤20 строк).
2. **≤10 bash-команд, ≤15 минут.** Никаких kaggle CLI, torch, transformers.
   json.load() артефакта (<500KB) — допустим.
3. **Пиши ФАЙЛ ПЕРВЫМ ДЕЛОМ** (write с заголовком + пустыми секциями), потом 2–3 append.
4. Чужие файлы не править (кроме своего ревью).

## Контекст

- Прегрег-вердикт (TZ_KAGGLE_B2 §1): sanity_pass = (max_l gap_id < 0.01) И (cross-check max rel diff < 1e-3, n>=8).
  Если sanity_pass → n_sig = число P1-valley-пар (из 5), где mean(Delta) CI95 не накрывает 0 и >0.
  n_sig >= 3 → `price_significant`; иначе `price_not_significant`; sanity FAIL → `VOID_sanity_fail`.
- P1_VALLEY = 0->2, 8->6, 16->12, 24->17, 30->22 (в артефакте `P1_valley`).
- Артефакт: `results/e3_xmodel_gap.json`. Лог: `kaggle_kernel/kernel-exp3-xmodel-tpu/b2_v6_r6.log`
  (канон = r6-прогон: все предшествующие v1–v5 упали до артефакта — crash-логи b2_v*_r*.log в той же директории).
  JSON-lines Kaggle-вывод; маркеры `STARTED_AT=`, `STAGE:`, `ARTIFACT:`, `FINISHED_AT=`,
  `STATUS:`, `[OK] B2 ... verdict=`.
- Прогноз-инцидент provenance (started_at=ftime в конце прогона) закрыт r2 (STARTED_ISO); r6-канон
  обязан иметь `started_at != finished_at`, совпадающие с log-маркерами. Если `started_at == finished_at`
  в r6-артефакте — это FAIL (регрессия).
- Часы: wall_sec/duration_s из артефакта → отчёт для заказчика (бюджет 20 ч).

## Проверки (точные команды)

### 1. Вердикт = пре-рег-правило, применённое к числам АРТЕФАКТА (value-independent)
```
cd /home/survivor/work/prism && .venv/bin/python -c "
import json
d = json.load(open('results/e3_xmodel_gap.json'))
cc = d['sanity']['cross_check']
max_gap = d['sanity']['max_gap_id']
sanity_pass = (max_gap < 0.01) and cc['pass']
n_sig, sig = 0, []
for pr in d['P1_valley']:
    dd = d['pairs'][pr]['delta']; lo, hi = d['pairs'][pr]['delta_ci95']
    if dd > 0 and lo > 0:
        n_sig += 1; sig.append(pr)
v = 'VOID_sanity_fail' if not sanity_pass else ('price_significant' if n_sig >= 3 else 'price_not_significant')
print('sanity_pass:', sanity_pass, '| max_gap_id:', max_gap, '| cc:', cc)
print('n_sig:', n_sig, sig)
print('verdict by rule:', v, '| verdict in artifact:', d['verdict'])
assert v == d['verdict'], 'VERDICT MISMATCH'
assert d['sanity']['sanity_pass'] == sanity_pass, 'sanity_pass field mismatch'
print('OK')
"
```

### 2. Sanity-внутренняя согласованность (gap_id, G@G_inv, cross-check)
```
cd /home/survivor/work/prism && .venv/bin/python -c "
import json
d = json.load(open('results/e3_xmodel_gap.json'))
s = d['sanity']
gl = s['gap_id_per_window_layer']
print('gap_id per layer:', gl)
assert max(gl.values()) == s['max_gap_id'], 'max_gap_id != max(values)'
for l, v in gl.items():
    assert v < 0.01 or not s['sanity_pass'], f'layer {l} gap_id {v} >= 0.01 but sanity_pass'
cc = s['cross_check']
print('cross_check:', cc)
assert cc['pass'] == (cc['max_rel_diff'] < 1e-3 and cc['n_compared'] >= 8), 'cc.pass inconsistent'
gi = s['G@G_inv_minus_I_max']
print('G@G_inv_minus_I_max:', gi)
assert gi < 1e-3, f'G@G_inv != I: {gi}'
print('OK: sanity согласован')
"
```

### 3. Provenance vs log-маркеры (r6-канон: started_at != finished_at, совпадают с log)
```
cd /home/survivor/work/prism && .venv/bin/python -c "
import json, re
from datetime import datetime
d = json.load(open('results/e3_xmodel_gap.json'))
p = d['provenance']
print('provenance:', p)
# log — JSON-lines (data экранированы): декодируем stdout-строки СНАЧАЛА
out = ''
for ln in open('kaggle_kernel/kernel-exp3-xmodel-tpu/b2_v6_r6.log', encoding='utf-8', errors='replace'):
    try: e = json.loads(ln)
    except Exception: continue
    if e.get('stream_name') == 'stdout': out += e.get('data', '')
s = re.search(r'STARTED_AT=([\d\-T:+]+)', out)
f = re.search(r'FINISHED_AT=([\d\-T:+]+)', out)
print('log STARTED_AT:', s.group(1), '| log FINISHED_AT:', f.group(1))
assert f.group(1) == p['finished_at'], 'finished_at != log'
if s.group(1) == p['started_at']:
    print('started_at == log (r6-канон: STARTED_ISO-фикс работает)')
else:
    print(f"REGRESSION: artifact started_at={p['started_at']} != log STARTED_AT={s.group(1)} — это НЕ r6-канон (MAJOR/FAIL)")
    assert p['started_at'] == p['finished_at'], 'если started != finished и != log — двойной инцидент (MAJOR)'
vd = re.search(r'\\[OK\\] B2 .*verdict=(\\S+)', out)
print('log verdict:', vd.group(1) if vd else '(нет маркера)')
if vd:
    assert vd.group(1) == d['verdict'], 'log verdict != artifact'
fmt = '%Y-%m-%dT%H:%M:%S%z'
delta = (datetime.strptime(p['finished_at'], fmt) - datetime.strptime(p['started_at'], fmt)).total_seconds()
print('duration_s:', p['duration_s'], '| finished-started (artifact):', delta)
print('OK (р1-инцидент зафиксирован)')
"
```

### 4. Pairs: 10 уникальных (5 P1 + 6 P2, пересечение 30->22), n_valid > 0, CI95 упорядочен
```
cd /home/survivor/work/prism && .venv/bin/python -c "
import json
d = json.load(open('results/e3_xmodel_gap.json'))
p1, p2 = d['P1_valley'], d['P2_proportional']
print('P1:', p1, 'P2:', p2)
expected = sorted(set(p1) | set(p2))
assert sorted(d['pairs'].keys()) == expected, 'pairs != P1|P2'
print('n pairs:', len(d['pairs']))
for pr, v in d['pairs'].items():
    lo, hi = v['delta_ci95']
    assert lo <= hi, f'{pr}: CI95 inverted'
    assert v['n_valid'] > 0, f'{pr}: n_valid=0'
    assert -1 <= v['gap_c'] <= 2 and -1 <= v['gap_r'] <= 2, f'{pr}: gap out of range'
print('OK:', len(d['pairs']), 'пар, CI95/n_valid валидны')
"
```

### 5. Машина: r6-фиксы в HEAD (STARTED_ISO, mount-path, device, precision, clone), allow_nan=False, device=str
```
cd /home/survivor/work/prism && grep -n -m14 "STARTED_ISO\|allow_nan\|\"device\"\|DS_OWNER\|to(device)\|_deep_clone_cache\|E_S_c" kaggle_kernel/kernel-exp3-xmodel-tpu/exp3_xmodel.py
```
Сверка: `STARTED_ISO = time.strftime(...)` в начале (рядом с STARTED), `"started_at": STARTED_ISO`
в artifact, `json.dump(..., allow_nan=False)`, `"device": str(xdev)`, mount-path резолвер
(`DS_OWNER`), модели `.to(device)`, грамий на CPU (`E_S_c`), robust `_deep_clone_cache`.

### 6. Часы для заказчика (duration_s из артефакта + TPU)
```
cd /home/survivor/work/prism && .venv/bin/python -c "
import json
d = json.load(open('results/e3_xmodel_gap.json'))
print('duration_s:', d['provenance']['duration_s'], '| status:', d['provenance']['status'])
"
```
Запиши часы в отчёт (TPU; бюджет 20 ч суммарно по волне).

## Формат (write + 2–3 append, компактно)
`## Проверки` (6 × PASS/FAIL + 1–2 строки), `## MAJOR`, `## MINOR`, `## NIT`,
`## NOTES` (инциденты v1–v5 — контекст, в р6 не ожидается), `## VERDICT: PASS|REVISE|FAIL`,
финальная строка `B2_ARTIFACT_REVIEW_DONE`. PASS = 0 MAJOR.
