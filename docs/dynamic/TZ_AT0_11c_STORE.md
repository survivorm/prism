# ТЗ AT0_11c — per-doc стор рядов внимания (forward, закрывает открытый вопрос §11.3)

**Машина:** AT0_11c, под-артефакт **store** (не новая ревизия вердиктов — только
сохранение per-doc данных).
**Исполнитель:** одна модель, один скрипт, один прогон.
**Причина (аудит §11.3):** исходный артефакт AT0_11c r2 (9.5 КБ) и аудиторский реанализ
(16 КБ) сохранили только пуловые агрегаты — per-doc ряды внимания НЕ сохранены, любой
повтор = forward (433–454 с). Правило 10 AGENTS.md: стор — единственный источник данных.
Для будущих прогонов/ре-анализов (новые наблюдаемые, смена пространства/инструмента — см.
вопрос пользователя) сохранять per-doc ряды в `results/…/store/`.

## 0. Вопрос

Сохранить **per-doc per-head матрицы внимания** 6 FA-блоков (слои 3,7,11,15,19,23) по всем
32 докам пула, чтобы любой будущий ре-анализ наблюдаемых AT0_11c (A/B/C и новые) был
**disk-only** (без forward). Валидировать стор, пере-выводя из него опубликованные r2
величины (провенанс).

## 1. Что сохраняется (raw, не агрегаты)

Модель `Qwen/Qwen3.5-0.8B`, eager attention, **f32** (как опубликованный AT0_11c r2;
реанализ кастил в f64 только для расчёта — стор держит сырой f32 выход модели).
Пул `data/pool_exp27b_20261006.json`, 32 дока (2 на домен), S=128.

- `attentions` — numpy-массив f32, shape **`[6, 32, 8, 128, 128]`** =
  `[n_layers, nd, n_heads, S, S]`. Элемент `attentions[L, di, h, p, j]` = масса внимания
  головы h позиции p на ключ j (причинная матрица). **Per-head** (не head-mean): энтропия
  head-mean ≠ среднее энтропий (комментарий опубликованного скрипта), поэтому для
  воспроизведения H_full/H_fix нужны именно per-head матрицы.
- `docs` — список из 32 ключей `(domain, slot)` в том же порядке, что индексация дока.
- `layers` — `[3,7,11,15,19,23]` (индекс в массиве = позиция слоя в этом списке).
- `heads` — `8`, `S` — `128`, `n_layers` — `6`.

## 2. Контроли (гейты; нарушение = ABORT, стора/манифеста нет)

- **C0 (энтропия-код корректен):** векторизованная H_fix (копиа функции из
  `audit_at0_11c_observables.py`) vs построчная реализация опубликованного AT0_11c —
  max|diff| ≤ 1e-12 на первых 2 доках (та же проверка, что реанализ).
- **C1 (число матриц):** `len(out.attentions) == 6` (ровно по одной на FA-слой).
- **C2 (структура стора):** shape `[6,32,8,128,128]`; все элементы конечны (no
  NaN/Inf); причинная строка нормирована `|rowsum - 1| ≤ 1e-5`; причинность
  `|a[p, j>p]| ≤ 1e-7` (строго нижний треугольник).
- **C3 (провенанс r2):** из сохранённых per-head матриц пере-вывести
  (f32→f64 для энтропии — тот же путь, что реанализ) **per-doc** `A_Cstart` и `C_Hfix`
  для всех 6 слоёв и **pooled** `B_rho_Aprev` (F23) и сравнить с опубликованным r2
  `at0_11c_attention.json` (sha `2c51427418995ffa`): max|diff| ≤ 1e-4. Это доказывает,
  что стор faithfully хранит то, что давал реанализ (и, транзитивно, r2).

## 3. Проведение

- Скрипт: `experiments/_audit_checks/at0_11c_store_forward.py` (forward ~7–8 мин, ~4 ГБ).
- Запуск ТОЛЬКО: `setsid nohup ./run_one.sh at0_11c_store ".venv/bin/python -u experiments/_audit_checks/at0_11c_store_forward.py" < /dev/null &`
  (лог `/tmp/at0_11c_store.log`, в конце `RUN_RC`; BUSY = читать лог, не перезапускать).
- trackio: run name `at0_11c_store_r1`, group REVISION, import в try/except (trackio
  сломан `ImportError httpx`), поле `trackio {ok, error}` в манифест.
- Смоук: `AT11C_STORE_MAXDOCS=2` — C3/C0 report-only (2 дока не дают провенанс/энтропию
  по-полной), `status: SMOKE`, стор пишется, маркер `SMOKE_AT0_11C_STORE_DONE`.

## 4. Артефакт (манифест стора)

`results/_audit_checks/at0_11c_store_manifest.json` (`dump_json_atomic`, маркер
`AT0_11C_STORE_DONE`). Обязательные поля:
- `status: ok`, `machine: AT0_11c`, `kind: store`, `nd: 32`, `B: null` (нулей нет —
  это не прогон гипотез), `fa_layers: [3,7,11,15,19,23]`, `heads: 8`, `S: 128`.
- `store`: путь `results/_audit_checks/store/at0_11c_store/attentions.npz` +
  `store_sha256` (sha256 npz) + `store_bytes` + `dtype: float32` + `shape: [6,32,8,128,128]`.
- `controls` (C0–C3 + `gates` bool-карта): c0 maxdiff, c1 n_att, c2 (shape/finite/
  rowsum_maxdiff/causality_maxdiff), c3 max_abs_diff + per_item + ok.
- `provenance`: `prev_r2 {path, sha256: 2c51427418995ffa}`, `reanalysis {path, sha256:
  dc68d56854b0521d}`, `script {path, sha256}`.
- `prereg`: путь+sha256 ТЗ. `note`: «per-doc per-head внимание, disk-only для будущих
  ре-анализов (закрытие §11.3)».
- `trackio {ok, error}`, `duration_s`, `started_at`, `finished_at`, `script_sha256`,
  `marker: AT0_11C_STORE_DONE`.

## 5. После прогона (в том же коммите)

- `docs/dynamic/AT0_10_11_METHOD_AUDIT.md` §11.3: «закрыто (store)» + путь/manifest sha.
- `docs/dynamic/AT0_11_WHERE_NEXT.md`: баннер — пер-doc стор 11c сохранён (disk-only
  ре-анализ возможен).
- CJK-гейт по изменённым файлам; `tools/gate_all.sh` rc=0; коммит явными путями
  (манифест JSON + скрипт + ТЗ + ревью + доки; npz — в .gitignore, остаётся на диске
  с провенансом в манифесте, как другие стторы r3).

**Маркер ТЗ:** `AT0_11C_STORE_TZ_DONE`
