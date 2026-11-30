# TZ-ревью K1 (скриптованный) — TZ_KAGGLE_K1.md v1.0 + ядро

Ты — внешний ревьюер ТЗ + кода. Файлы: `docs/dynamic/TZ_KAGGLE_K1.md` (v1.0),
`experiments/e31_40/exp39m_per_carrier.py` (скрипт), `kaggle_kernel/kernel-exp39m-pcc/kernel.ipynb`
(ядро, 11 клеток). Результат — ФАЙЛ `docs/dynamic/TZ_KAGGLE_K1_REVIEW.md` с
`## VERDICT: PASS|REVISE|FAIL` и финальной строкой `TZ_K1_REVIEW_DONE` (и в выводе, и в файле).

## ЖЁСТКИЕ ПРАВИЛА (нарушение = таймаут)

1. **НИКОГДА не читать файлы целиком.** Только `grep -n -m8` / `grep -c` / `sed -n 'N,Mp'`
   (узкие, ≤15 строк).
2. **≤8 bash-команд, ≤15 минут.** Никаких kaggle CLI. Не torch.load. Не python-импорты
   тяжёлых модулей (transformers/torch запускать нельзя — только чистые exec-фрагменты).
3. **Пиши ФАЙЛ ПЕРВЫМ ДЕЛОМ** (write с заголовком + пустыми секциями), потом 2–3 append.
   Не уложился — в NOTES «непроверено: ...» и всё равно VERDICT.
4. Каждая проверка — КОПИРУЙ дословно команду ниже. Не изобретай свои.

## Проверки (точные команды)

### 1. Пре-рег-вердикт (TZ §1 vs код)
```
cd /home/survivor/work/prism && sed -n '150,170p' experiments/e31_40/exp39m_per_carrier.py
```
Сверка: `_order_verdict` — b<f<c → flat_neutral_confirmed; f<=b → calib_eats_effect;
иначе order_disrupted. TZ §1.2 дословно это? (b = base, f = floor_pearson, c = cheat).
Граница f == b → calib_eats_effect (TZ говорит «flat ≤ base») — совпадает.

### 2. Якоря (TZ §1.1 vs код vs store)
```
cd /home/survivor/work/prism && grep -n -A6 "^ANCHORS" experiments/e31_40/exp39m_per_carrier.py; echo ---; .venv/bin/python -c "import json,hashlib; d=json.load(open('results/exp39m/exp39m_flat_ptq_quant.json')); print({n: round(c['kappa_fp'],6) for n,c in d['carriers'].items() if n!='floor_pairwise'}); print(hashlib.sha256(open('results/exp39m/exp39m_flat_ptq_quant.json','rb').read()).hexdigest())"
```
Сверка: ANCHORS = base 0.015923±3e-4 / floor_pearson 0.009324±1e-4 / cheat 0.004436±1e-4
= store kappa_fp? STORE_SHA в коде = sha store?

### 3. Per-носительная калибровка (ранбук: «X снимается после загрузки носителя»)
```
cd /home/survivor/work/prism && sed -n '113,148p' experiments/e31_40/exp39m_per_carrier.py
```
Сверка: `calib_activations_with_W` — подстановка W в emb+lm_head (одна память, tied)
ДО forward; C4 skip 8192, 128×128 (константы N_CAL/S_CAL/C4_CAL_SKIP); restore в finally
+ assert; post-norm last_hidden_state (как `calib_activations`).

### 4. Гейты/VOID-ветки
```
cd /home/survivor/work/prism && grep -n -m10 "VOID\|assert.*якор\|assert.*anchor\|_find_carrier" experiments/e31_40/exp39m_per_carrier.py
```
Сверка: (a) носитель не найден → VOID-артефакт (json, status void_no_carrier);
(b) κ' носителя ≠ якорю → assert (краш = [FAIL] в ядре); (c) база ≠ якорю → assert.
STOP-гейты TZ §1.1 реализованы?

### 5. Ядро (11 клеток)
```
cd /home/survivor/work/prism && .venv/bin/python -c "
import json
nb = json.load(open('kaggle_kernel/kernel-exp39m-pcc/kernel.ipynb'))
for i,c in enumerate(nb['cells']):
    s=''.join(c['source'])
    t=[]
    if 'def build_context' in s: t.append('exp39m')
    if 'run_per_carrier' in s: t.append('K1')
    if 'main_39mpercarrier' in s: t.append('main/runner')
    print(i, len(s), t)
s9=''.join(nb['cells'][9]['source'])
print('K1: from-exp39m stripped:', 'from exp39m_flat_ptq import' not in s9)
print('K1: d39 import kept:', 'import exp39d_l23_training' in s9)
s8=''.join(nb['cells'][8]['source'])
print('exp39m: sys.path hack:', '/kaggle/input/prism-exp-code' in s8)
"
```
Сверка: exp39m-клетка ПЕРЕД K1-клеткой (глобалы доступны); K1-клетка без
from-import (в ядре имена — глобалы); d39/exp39f резолвятся из dataset
(prism-exp-code) через sys.path hack. metadata: T4, GPU, sources = e-39m (носители),
datasets = prism-exp-code + jcache-jcb.

### 6. Провенанс/агрегация
```
cd /home/survivor/work/prism && grep -n -m8 "allow_nan\|STORE_SHA\|started_at\|FINISHED_AT\|STATUS:" experiments/e31_40/exp39m_per_carrier.py | head -12
```
Сверка: json.dump allow_nan=False; provenance (started_at/finished_at/status/store_sha256);
лог-маркеры STARTED_AT/FINISHED_AT/STATUS (backfill trackio).

## Формат (write + 2–3 append, компактно)
`## Проверки` (6 × PASS/FAIL + 1–2 строки), `## MAJOR`, `## MINOR`, `## NIT`,
`## NOTES`, `## VERDICT: PASS|REVISE|FAIL`, финальная строка `TZ_K1_REVIEW_DONE`.
PASS = 0 MAJOR. Чужие файлы не править (кроме своего ревью).
