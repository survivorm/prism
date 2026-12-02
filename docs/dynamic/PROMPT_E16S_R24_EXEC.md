Ты — ЕДИНСТВЕННЫЙ исполнитель правки машины E16S r23 → r24. Рабочая директория:
`/home/survivor/work/prism`. Режим: только код + один быстрый прогон (<60 с, модель НЕ запускается,
torch НЕ импортируется). Никаких git-команд. Никаких правок ТЗ.

# Канон (читай ПЕРЕД работой, целиком)

1. `docs/TZ_E16S_R24.md` — ТЗ (§3 claims C1–C7, §4 артефакты, §5 гейты G24-1…G24-12, §6 запреты).
2. `results/E16s/replay_r2.json` — store (только чтение; sha256
   `a6fc7b4d924abd92540f882a4744746636beab48a63a0e843d4e944bb124df07`).
3. `results/E16s/p1b_r2.json` (поле `gate.bad`: `INSTRUMENT_TOO_COARSE` для mde_V1/mde_ret/mde_ret_RmB).
4. `results/E16s/g13_resolution_r23.json` (growth 0.037944, sd 0.092457, t 2.011, p 0.0562, mde 0.048529).
5. `results/E16s/machine_totality_r23.json` (образец формата; там же `gate_spec` и `gate_spec_sha256`).
6. `experiments/_audit_checks/e16s_machine_totality.py` — файл, который правишь (1394 строки).
7. `tools/artifact_io.py` — `dump_json_atomic` (использовать ТОЛЬКО его).

# Что сделать в `experiments/_audit_checks/e16s_machine_totality.py`

## Шаг 1. Ревизия
- `SUBREV = 'r24'` (строка 63). `ARTIFACT_NAME` подхватится сам.
- `G13_OUT` (строка 780): `g13_resolution_r23.json` → `g13_resolution_r24.json`.
- Комментарий над `SUBREV`: добавить строку, что r24 = правки C5 (G13 допуск) + C6 (G17 any-meter) +
  новые наблюдаемые C1/C2/C7 (провенанс), ничего больше.

## Шаг 2. Новая функция `_bistability_r24(bad)` → пишет `results/E16s/e16s_bistability_r24.json`
Источник — `replay_r2.json`, `retention[arm][s].per_query[].retention`, `arm ∈ {BOTH, R}`,
`s ∈ {"0.0","0.1","0.25","0.5","0.75","1.0"}`. n = 24 на клетку.

Обязательные поля (имена — ровно как в §4.1):
- `bins[arm][s] = {lo, mid, hi}`: `lo` = `ret < 0.10`, `hi` = `ret > 0.75`, `mid` = остальное.
- `bimodal_primary[arm][s] = {lo, mid, hi, supported, p_binom, rule}`,
  `supported = (mid < lo) and (mid < hi) and (P(X ≤ mid | n=24, p=1/3) < 0.05)`.
- `sensitivity`: тот же расчёт при границах `0.05` (lo = `ret < 0.05`) и `0.25` (lo = `ret < 0.25`);
  в каждой клетке — `{lo, mid, hi, supported, p_binom}`. Итог берётся ТОЛЬКО из 0.10.
- `outer_ratio_sensitivity[arm][s][thr]` для `thr ∈ {0.65, 0.75, 0.85}`:
  `(count(ret < 0.10) + count(ret > thr)) / 24`.
- `cp95[arm][s] = {k, lo, hi}` — Clopper–Pearson для доли `ret < 0.10` при n=24
  (реализовать через `scipy.stats.beta.ppf` или `statsmodels`; если недоступно — `scipy.stats.binomtest(k,24).proportion_ci(method='exact')`).
- `mcnemar[arm] = {primary: {a, b, c, d, p_two_sided, p_one_sided}, adjacent: [...], base_invariance_check}`
  где `a` = `s=0.25`, `b` = `s=1.0` (порог 0.10). `p_two_sided = min(1, 2 * P(X ≤ min(b,c) | n=b+c, p=0.5))`
  (точный биномиальный, χ² запрещён), `p_one_sided = P(X ≥ b | n=b+c, p=0.5)` при `b ≥ c`.
  `adjacent` — 3 шага `0.25→0.5`, `0.5→0.75`, `0.75→1.0`, каждый `{b, c, p_two_sided, p_one_sided}`.
  `base_invariance_check`: те же `b,c,p` при базе `s=0.0` и `s=0.1` (должны совпасть).
- `sorted_retention[arm][s]` — 24 значения по возрастанию (только для `s` из `{"0.0","1.0"}`).
- `largest_gap[arm][s] = {size, split}` — максимальный разрыв между соседними значениями и индекс
  разрыва (число значений ниже разрыва).
- `c1_rule_change = {from: "outer_ratio>=0.75", to: "three_bin+binom", reason: "..."}` (см. §3 C1).
- Провенанс: `machine='e16s'`, `machine_subrevision='r24'`, `script_sha256` (sha256 собственного файла),
  `tz_sha256` (sha256 `docs/TZ_E16S_R24.md`), `store_sha256`, `store_path`, `started_at`, `finished_at`,
  `wall_s`, `source_path` для каждого блока чисел, `marker='E16S_R24_DONE'`.
- Пиши через `dump_json_atomic(..., allow_nan=False)`; все numpy → `float`/`int`.
- Каждое ожидаемое число из ТЗ — в `checks`: `bins.BOTH["1.0"] == {lo:13, mid:3, hi:8}`,
  `supported(BOTH,1.0) is True`, `supported(R,1.0) is False`, `cp95.BOTH["1.0"] == [0.3282, 0.7445]`,
  `mcnemar.BOTH.primary.b == 13 and c == 0 and abs(p_two_sided - 2.4414e-4) < 1e-7`,
  `largest_gap.BOTH["1.0"] == {size≈0.355, split=13}`. Расхождение → `bad.append(...)` (не исключение).

## Шаг 3. C5: допуск G13 (в `_g13_resolution`)
Сейчас публикуется `tolerance_executed = 1e-6` и `verdict_changed: False`. Добавь (не удаляя старое):
- `allowances = {0.1: {abs: 0.0048529, pass: False}, 0.5: {abs: 0.0242645, pass: False},
  1: {abs: 0.048529, pass: True}, 2: {abs: 0.097058, pass: True}}` — `pass = (growth <= abs)`.
- `adopted = 1`, `adopted_abs = 0.048529`, `verdict_r24 = 'PASS'`,
  `plan_0.1mde_would_still_fail: True`, `plan_0.5mde_would_still_fail: True`,
  `transition_point = round(growth / mde, 4)` (ожидание 0.7819),
  `both_verdicts = {'r23': 'FAIL (допуск 1e-6)', 'r24': 'PASS (допуск 1·mde)'}`,
  `supersedes = 'r23'`, `principle = "допуск не может быть жёстче разрешения прибора mde"`.
- Ассерты в `bad`: `abs(growth/mde - 0.7819) < 5e-4`; `allowances[0.5].pass is False`;
  `allowances[1].pass is True`.

## Шаг 4. C6: G17 any-meter (в `_peaks_rss`)
Добавь в `statue['B']`: `verdicts = {'statm': 'PASS'|'FAIL', 'ru_maxrss': 'PASS'|'FAIL',
'any_meter': 'PASS'|'FAIL'}`, где каждый сравнивается с ОДНИМ и тем же `cap_b` (8.0),
`cap_needed_for_pass = round(ru_maxrss, 4)`, `note = 'ru_maxrss — high-water всего процесса; 0.59 ГБ —
верхняя оценка превышения стадии; вердикт читается FAIL_UNDER_DECLARED_BUDGET, не «прибор сломан»'`.
Новых капов НЕ вводить. Старые поля (`j_of`, `measure`, `B_peak_gb`, `ru_maxrss_gb`, `cap_gb`)
не менять. Ассерт в `bad`: `verdicts == {'statm':'PASS','ru_maxrss':'FAIL','any_meter':'FAIL'}`.

## Шаг 5. C3 / C4 в `machine_totality_r24.json`
- `v1 = {'status': 'INSTRUMENT_TOO_COARSE', 'source': 'results/E16s/p1b_r2.json', 'key': 'gate.bad',
  'mde_V1': 0.239510, 'mde_ret': 0.239510, 'mde_ret_RmB': 0.174644, 'v1_branch_published': False,
  'rule_order_changed': False}`, плюс проверка, что в `p1b_r2.json` → `gate.bad` действительно есть
  три записи `INSTRUMENT_TOO_COARSE`; нет — `bad`.
- `mean_axis = {'ret_R': {'mde': 0.23506, 'n_required': 368, 'ratio': 15.35},
  'ret_B': {'mde': 0.23951, 'n_required': 382, 'ratio': 15.93}}` — пересчитать из
  `sd` стора (`retention.R["1.0"]` и `retention.BOTH["1.0"]`... ВНИМАНИЕ: `ret_B` — это ось
  `ret_BOTH(1) − base`, `sd = 0.456309`; см. ТЗ F1/F7) по формуле `mde = 1.96·sd/√24/0.76223`,
  `n_required = 24·(mde/0.06)²`.

## Шаг 6. gate_spec r24 + diff
- Возьми `gate_spec` из `machine_totality_r23.json` (dict ключ→описание), сделай копию, измени РОВНО
  две записи: `G13` (допуск `1·mde`, было `1e-6`) и `G17` (правило «любой объявленный измеритель против
  объявленного бюджета 8.0», было «читает только `statm_peak_gb`»).
- В артефакт: `gate_spec`, `gate_spec_sha256` (sha256 канонического JSON `sort_keys=True,
  separators=(',',':')` — как в r23, проверь по коду r23 и повтори ту же функцию),
  `gate_spec_r23_sha256`, `gate_spec_diff = sorted(список изменённых ключей)`.
- Ассерт: `gate_spec_diff == ['G13', 'G17']`, иначе `bad.append('G24-8...')`.
- `supersedes = 'r23'`, `both_verdicts` (см. шаг 3/4).

## Шаг 7. main(): вызвать `_bistability_r24(bad)` и убедиться, что блоки C3–C6 попали в основной артефакт.

# Дисциплина
- Никаких правок в `results/E16s/replay_r2.json`, `p1b_r2.json`, `machine_totality_r23.json`,
  `g13_resolution_r23.json`, `docs/dynamic/E16S_VERDICTS.md`, ТЗ.
- Никаких новых констант, кроме перечисленных здесь и в ТЗ.
- Если что-то в ТЗ противоречит коду — **STOP** и запиши в `docs/dynamic/E16S_R24_NOTES.md` строку
  `STOP: <что>`; не выдумывай решение.
- CJK: в файлах, которые правишь, не должно быть иероглифов (проверь
  `grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]"`).

# Прогон (единственный, быстрый)
```bash
cd /home/survivor/work/prism
setsid nohup ./run_one.sh e16s_r24 ".venv/bin/python -u experiments/_audit_checks/e16s_machine_totality.py r24" &
```
Дождись завершения (≤ 60 с), читай лог `logs/E16S/…` (путь уточни по `run_one.sh`). Последняя строка
лога обязана быть `E16S_R24_DONE`.
Затем проверь артефакты:
```bash
python3 -c "import json;d=json.load(open('results/E16s/machine_totality_r24.json'));print(d.get('bad'));print(d.get('ok'))"
python3 -c "import json;d=json.load(open('results/E16s/e16s_bistability_r24.json'));print(d.get('bad'));print(d.get('checks'))"
```
Если `bad` непуст — исправляй причину (не глуши проверку) и перезапускай.

# Финальный отчёт (в конце вывода И в файле `docs/dynamic/E16S_R24_EXEC_REPORT.md`)
- что изменено (по шагам), sha256 изменённого скрипта, sha256 обоих артефактов;
- `bad` и `ok` из обоих артефактов;
- таблица: `bins` BOTH/R по 6 дозам, `supported`, `cp95`, `mcnemar` primary/adjacent;
- g13 allowances, g17 verdicts, gate_spec_diff;
- что НЕ сделано / где сомнение.
Последняя строка файла и вывода: `EXEC_DONE`.
