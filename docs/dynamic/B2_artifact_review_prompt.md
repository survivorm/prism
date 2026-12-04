# Артефакт-ревью STRAYED KAGGLE B2 (скриптованный)

Ты — внешний ревьюер АРТЕФАКТА. B2 = E-3 cross-model: цена G^-1 в боевом режиме
(4B→0.8B bridge, TPU). Машина: `kaggle_kernel/kernel-exp3-xmodel-tpu/exp3_xmodel.py` (r7 split-run = HEAD).
**r7: split-run** — два kernel'а: j1 (wiki+math, b2_J_j1.pt) + j2 (code+chat, метрики на CPU).
Лог-файлы: `kaggle_kernel/kernel-exp3-xmodel-tpu/b2_j1_r7.log` + `b2_j2_r7.log` (JSON-lines Kaggle-вывод).
Статусы: ok | crash | stopped_timing | stopped_sha_mismatch — если stopped_* → вердикт = REVISE
(сценарий по addendum §4, не артефакт).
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

### 3. Provenance vs log-маркеры (r7-канон: started_at = старт j1 (лог1), finished_at = финиш j2 (лог2),
duration = sum фаз; queue-время вне duration — note; split_run {j1,j2})
```
cd /home/survivor/work/prism && python -c "
import json, re
from datetime import datetime
d = json.load(open('results/e3_xmodel_gap.json'))
p = d['provenance']
print('provenance:', p)
def decode_log(path):
    out = ''
    for ln in open(path, encoding='utf-8', errors='replace'):
        try: e = json.loads(ln)
        except Exception: continue
        if e.get('stream_name') == 'stdout': out += e.get('data', '')
    return out
out1 = decode_log('kaggle_kernel/kernel-exp3-xmodel-tpu/b2_j1_r7.log')
out2 = decode_log('kaggle_kernel/kernel-exp3-xmodel-tpu/b2_j2_r7.log')
s1 = re.search(r'STARTED_AT=([\d\-T:+]+)', out1); f2 = re.search(r'FINISHED_AT=([\d\-T:+]+)', out2)
print('j1 log STARTED_AT:', s1.group(1), '| j2 log FINISHED_AT:', f2.group(1))
assert f2.group(1) == p['finished_at'], 'finished_at != log j2'
assert s1.group(1) == p['started_at'], 'started_at != log j1 (addendum §2.5: старт j1)'
vd = re.search(r'\[OK\] B2 r7 j2 done\. verdict=(\S+)', out2)
print('log verdict:', vd.group(1) if vd else '(нет маркера)')
if vd:
    assert vd.group(1) == d['verdict'], 'log verdict != artifact'
sr = p['split_run']
print('split_run:', {k: (v['started_at'], v['finished_at'], v['duration_s']) for k, v in sr.items()})
fmt = '%Y-%m-%dT%H:%M:%S%z'
assert abs((sr['j1']['duration_s'] + sr['j2']['duration_s']) - p['duration_s']) < 2.0, 'duration != sum(j1,j2)'
assert sr['j1']['sha256'] and sr['j2']['sha256'], 'sha j1/j2 отсутствуют'
assert sr['j1']['script_sha256_self'] and sr['j2']['script_sha256_self'], 'script_sha256_self отсутствуют'
print('OK: r7 split-провенанс согласован')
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

### 5. Машина: r7-маркеры в HEAD (split, J23-fix, metrics-CPU, timing-gate, allow_nan=False)
```
cd /home/survivor/work/prism && grep -n -m16 "machine_subrevision\|allow_nan\|\"metrics_device\"\|J2_TIMING_GATE_S\|J1_DS\|J23\[(dom, doc, 0)\]\|torch.set_num_threads(METRIC_THREADS)\|split_run" kaggle_kernel/kernel-exp3-xmodel-tpu/exp3_xmodel.py
```
Сверка: `machine_subrevision: r7`, `json.dump(..., allow_nan=False)`, `metrics_device: cpu`,
`J2_TIMING_GATE_S` (6600с), mount `J1_DS` (b2_J_j1.pt из prism-b2-pool v2), J23-расчёт слоя 23,
`set_num_threads(METRIC_THREADS)` в run_metrics, `split_run` в артефакте.

### 6. Часы для заказчика (r7: sum(j1.duration, j2.duration) + очереди отдельно)
```
cd /home/survivor/work/prism && python -c "
import json
d = json.load(open('results/e3_xmodel_gap.json'))
p = d['provenance']
sr = p['split_run']
print('j1:', sr['j1']['duration_s'], 's | j2:', sr['j2']['duration_s'], 's | sum:', p['duration_s'], 's | status:', p['status'])
"
```
Запиши часы в отчёт: TPU-часы = sum(j1, j2) (queue-время НЕ входит — отдельно, note).

## Формат (write + 2–3 append, компактно)
`## Проверки` (6 × PASS/FAIL + 1–2 строки), `## MAJOR`, `## MINOR`, `## NIT`,
`## NOTES` (инциденты v1–v5 — контекст, в р6 не ожидается), `## VERDICT: PASS|REVISE|FAIL`,
финальная строка `B2_ARTIFACT_REVIEW_DONE`. PASS = 0 MAJOR.
