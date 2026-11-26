# ТЗ AT2e r6.7 — специфичность с ВЫРОВНЕННЫМ УСИЛИЕМ (matched effort)

**Статус:** проект под внешнее ревью (этот файл), до прогона.
**Исполнитель:** модель слабее, foreground, по шагам §9.
**Что чиним:** опубликованный `A_Q` (r6.5/r6.6) неспецифичен по конструкции. Нужен тест, в
котором пул «real + sham» одинаков по усилию, и пре-регистрированное правило решения ДО прогона.

---

## 0. Правила для исполнителя (читать первыми)

1. **Не менять уже опубликованное.** Вердикты r6.5/r6.6 (10 FOUND + 4 SHO + 2 NT; global
   `SCRATCHPAD_CANDIDATE`; stage1b `ARCHITECTURE`) авторитетны из артефакта r6.5 и **не
   пересчитываются**. r6.7 добавляет НОВЫЕ поля и НОВЫЙ вердикт; старый `A_Q` остаётся в
   артефакте с пометкой `report_only: true, nonspecific_by_construction: true`.
2. **Правило решения не меняется задним числом.** Пороги и предикаты (§3) вносятся в
   `docs/AT2e_prereg.md` секцией «r6.7» ДО запуска; sha256 прерг-файла записывается в
   артефакт (`prereg_sha256`) и в манифест. Если после прогона захочется другой порог —
   это НОВАЯ ревизия r6.8 + реанализ + публикация ОБОИХ вердиктов (правило 10 в AGENTS.md).
3. **Одна задача за раз**, только через `./run_one.sh` (CPU-смоук) или Kaggle-ядро (T4-main).
   `BUSY` = читать лог, не перезапускать. Никаких инлайн `bash -c '<цитата>'` в run_one.sh.
4. **Не трогать:** stage1b, `verify`, `rank`, `gzero_L23`, `secondary_k2`, `nonlin_probe`,
   `det_main`, B0-конструкцию, сиды (`seed=0`, `seed_null=1234`), амплитудные решётки,
   `N_ASCENT=16`, `N_SHAM=3`. Любое изменение этих чисел ломает гейт C0 (§5).
5. **Три файла-копии кода обязаны быть синхронны:** `experiments/at2/AT2e.py`,
   `experiments/kaggle_at2e/at2e_t4_main.py`, `experiments/kaggle_at2e/at2e_t4_canary.py`
   (последние два = AT2e.py + T4-bootstrap в шапке). Правки вносятся в AT2e.py и
   переносятся в оба T4-файла **одинаково**; гейт C7 проверяет синхронность.
6. **Маркеры обязательны**: в лог и в артефакт — `AT2E_R67_DONE` (успех) или `AT2E_R67_ABORT`.
   RC=0 без маркера = задача не выполнена.

---

## 1. Что доказано, а что нет (числа с провенансом)

Источники (не пересчитывать, только читать):
- артефакт r6.5: `results/AT2e_t4_main_r65_pulled/at2e_s1_r6_5.json` (sha16 `f4099e0c…`),
  лог md5 `c69b63cd…`, `script_sha` `a6378c5145cc…`, машина `r6.5`;
- само-проверка: `results/_audit_checks/at2e_r65_selfcheck.json` (sha16 `f3d72f155ec8c5f4`,
  маркер `AT2E_R65_SELFCHECK_DONE`, гейты C1–C7 все True), ревью
  `docs/dynamic/AT2e_SELFCHECK_REVIEW.md` → `ИТОГ_SELFCHECK: PASS`;
- durable-запись: `docs/AT2e_prereg.md` (секция «r6.7 — очередь работ»), `docs/ref-exp.md`
  (карточка AT2e).

**Доказано (воспроизведено из артефакта):**
- вердикты r6.5: 10 FOUND + 4 SHO + 2 NT, global SCRATCHPAD_CANDIDATE, stage1b ARCHITECTURE;
- `cos_gate = p90(60 cos_sham) = 0.24865531` — пересчитано;
- `A_Q = 0` в **20/20** замерах = 16 primary-клеток (`artifact.cells`) + 4 null-клетки
  (`artifact.stage1b.cells`, модель со случайными весами).

**Доказано, что `A_Q` неспецифичен:** `A_sham` считается ПОСЛЕ 16 шагов подъёма при t′
(min `A_sham` = 3.24311, max = 137.96541), а `A_real` — перенос v*(t) в t′ **без шагов**
(range `A_real` = 0.00279…0.96676). Значит min `A_sham` > max `A_real` **во всех 60**
замерах, `A_Q=0` следует из конструкции, а не из данных; калибровка M3 (FPR(H₀)=0.25)
к такому пулу неприменима.

**Доказано (честная версия с нулевым усилием у обеих сторон, disk-only):** `A_start` =
λ(B0-столбец; t′)/λ(B0max; t′) без подъёма ⇒ `A_real` = минимум fair-пула в **17/20**
клеток (H₀ ждёт 25%, бином. P = 2.9605e-08), median `A_Q_fair` = 0, max 66.67 (потолок:
`A_start[0] = 1.0`).
**НЕ доказано:** переносится ли v* **хуже/лучше** направлений, полученных ТОЙ ЖЕ процедурой
(подъём при t → перенос), т.е. специфичность v* при **выровненном усилии на обоих этапах**.
Ровно это и есть r6.7.

---

## 2. Определения r6.7 (что именно считается)

Обозначения (как в r6.5): `λ(v; t)` — целевой функционал `lambda^{K1,eps_fixed}` в позиции
`t`; `B0` — 32 ортонормированных направления клетки; `B0max(t′)` — столбец B0 с максимальной
λ при t′; `N_ASCENT = 16`; `N_SHAM = 3`.

**Реал (не меняется):** `v*(t)` — результат подъёма r6.5 при t (16 итераций, старт = argmax
по 33 кандидатам), перенос в t′ с 0 шагов:
`A_real = λ(v*(t); t′) / λ(B0max; t′)`. Значение берётся из артефакта r6.5
(`cells[i].stage1d.A_transfer`) и **пересчитывается** в r6.7 (гейт C0).

**Sham-набор S_sel (ПЕРВИЧНЫЙ, новый).** Выровнен и по t, и по t′:
1. при t берутся λ 32 столбцов B0 — они УЖЕ лежат в артефакте r6.5 как
   `cells[i].ascent.cand_lam` (**длина 33**: 32 столбца B0 + pencil последним элементом),
   номер победителя — `cells[i].ascent.v0_idx` (0…31 = столбец B0, 32 = pencil). Выбор идёт
   ТОЛЬКО из индексов 0…31: если `v0_idx < 32` — этот индекс исключается; если
   `v0_idx == 32` (pencil) — не исключается ничего (pencil в пул столбцов не входит;
2. берутся 3 столбца с наибольшей λ при t из оставшихся → `start_sel[0..2]`;
3. каждый поднимается при t **теми же** гиперпараметрами (`N_ASCENT=16`, `ETA0=0.2`,
   `ETA_MIN=0.01`, `REL_STOP=1e-6`, окно `K1`, `TAU_PRIMARY=1e-2`) → `v_sham_t[j]`;
4. **M0 (перенос без шагов):** `A_sham_M0[j] = λ(v_sham_t[j]; t′)/λ(B0max; t′)`;
5. **M1 (перенос + 16 шагов при t′):** `v_sham_tp[j]` = подъём `v_sham_t[j]` при t′ (16 ит.),
   `A_sham_M1[j] = λ(v_sham_tp[j]; t′)/λ(B0max; t′);` реал в M1 поднимается ТАК ЖЕ:
   `v*_tp` = подъём v*(t) при t′ (16 ит.), `A_real_M1 = λ(v*_tp; t′)/λ(B0max; t′)`.

**Sham-набор S_rand (вторичный, ТОЛЬКО непрерывность с r6.5).** Те же `start_idx`, что в
r6.5 (`cells[i].stage1d.sham_fpr.ascents[j].start_idx` — берутся ИЗ АРТЕФЕКТА, не
пере-семплируются), но с историей при t: подъём 16 при t → перенос в t′ (M0-стиль):
`A_sham_rand_M0[j]`, и `A_Q_rand_M0 = 100·#{A_sham_rand_M0[j] < A_real}/3`.
**Важно (иначе неверная трактовка):** в r6.5 старты sham отбирались как top-3 по λ **при t′**
(`sham_ascents()`: `order = sorted(range(32), key=lambda j: -lam_tp[j])`) ⇒ у sham есть
преимущество отбора при t′, поэтому `A_Q_rand_M0` СМЕЩЁН ПРОТИВ реала и годится только как
связка с r6.5, не как тест.

**Статистики:**
- `A_Q_sel_M0 = 100·#{j: A_sham_M0[j] < A_real}/3` (перцентильный ранг `A_real`, M3-конвенция);
- `A_Q_sel_M1 = 100·#{j: A_sham_M1[j] < A_real_M1}/3`;
- `A_Q_rand_M0` — как выше;
- `strict_max_X` — счётчик по 16 primary-клеткам, где `A_real` СТРОГО максимум пула
  {real, 3×S_sel}; отдельно `strict_max_X_M1` (по M1-пулу) и `strict_max_X_rand` (S_rand).

**Дополнительно публикуется (диагностика выравнивания):** `lam_t_ratio[j] = λ(v_sham_t[j];
t)/λ(v*(t); t)` для j=0..2, `n_iters_used[j]` (фактическая длина траектории), `v_norm`
(‖v‖ − 1) для всех стартов, и `A_real`/`A_start_min` для сверки с fair-версией.

---

## 3. Пре-регистрация правила решения (вносится в прерг ДО прогона)

**Основной предикат (M0, S_sel, 16 primary-клеток):**
`X = strict_max_X` (реал — строго максимум пула из 4 при выровненном усилии «16 при t + перенос»).

- H₀ (обменность по переносу, ожидание 25%) при n=16, p=0.25:
  P(X≥9) = 0.00747, P(X≥10) = 0.00164, P(X≥8) = 0.02713, P(X≤5) = 0.81035.
- **`SPECIFIC_TRANSFER`** ⇔ `X ≥ 9` (P(H₀) = 7.5e-03);
- **`NOT_SPECIFIC_TRANSFER`** ⇔ `X ≤ 5`;
- **`INCONCLUSIVE`** ⇔ 6 ≤ X ≤ 8 (тест не решён, публикуется как есть; НЕ «подкручивать»).
- Обязательная оговорка в любом вердикте: v* при t — победитель отбора, поэтому при
  H₀ «специальности нет» ожидание строгого максимума ≥ 25% (тест **консервативен**).
  Для контроля публикуются `lam_t_ratio[j]`: если при t все четыре направления
  насыщены (ratio ≥ 0.9), асимметрия отбора мала и 25% — корректная граница; если
  ratio < 0.9 — вердикт `SPECIFIC_TRANSFER` трактуется как **ослабленный** (записать в доке).

**Вторичные предикаты (публикуются всегда, вердикт не меняют):**
- `X_M1` (M1-пул) — если `X ≥ 9`, но `X_M1 ≤ 5` ⇒ добавить в отчёт строку
  `TRANSFER_ONLY_ADVANTAGE` («преимущество переноса исчезает при равном подъёме в t′»);
- `X_rand` — непрерывность с r6.5 (ожидание: высокое, т.к. S_rand не отобраны при t).
**Старый `A_Q` (r6.5) переводится в report-only** с флагом `nonspecific_by_construction`.

**Публикуется ВСЕ:** `A_Q` (r6.5), `A_Q_fair` (само-проверка), `A_Q_sel_M0`, `A_Q_sel_M1`,
`A_Q_rand_M0`, `X`, `X_M1`, `X_rand`, `lam_t_ratio`, `n_iters_used`, вердикт по §3 и его
обоснование одной строкой. Никаких вердиктов r6.5 не отзывать.

---

## 4. Изменения кода (минимальные, точные)

Файлы: `experiments/at2/AT2e.py` (+ те же правки в `experiments/kaggle_at2e/at2e_t4_main.py`
и `experiments/kaggle_at2e/at2e_t4_canary.py`).

### 4.1 Новый необязательный аргумент `v_start=None` у `ascent()`
Зачем: `ascent()` выбирает старт только из `b0`-списка или `start_idx`-столбца, а нам нужен
старт = произвольный вектор (результат подъёма при t). **Обёртка через `b0`-список длины 1
НЕ работает:** в `ascent()` есть жёсткий `for j in range(32)` при сборке `cand_lam`
(`AT2e.py`, строка ~585) ⇒ IndexError на коротком списке. Патчить надо саму функцию.
Как (минимально):
1. сигнатура: `def ascent(fwd, cell, b0, eps0, n_iters, window=K1, pencil_vec=None,
   pencil_val=None, start_idx=None, v_start=None)`;
2. сразу после существующего выбора `v = cand_vec[v0_idx].copy()` (строка ~605) — ветка:
   если `v_start is not None`: `v = np.asarray(v_start, dtype=np.float64).copy()`,
   `v0_idx = None`, `v0_source = "explicit"`, `cand_lam`/`cand_vec` остаются (report-only,
   относятся к столбцам B0 — так и записать в артефакт);
3. **обязательно**: в ветке `i == 1` сейчас есть дет-сверка батча и `raise SystemExit`
   при `rel_dev > 1e-6`. Для явного старта сертификата нет, поэтому ввести флаг
   `v0_no_certificate = (v_start is not None) or v0_pencil_used` и направить обе ситуации в
   «pencil-ветку» (запись `v0_recheck` с `note="explicit start: no certificate"`,
   `lam_cur = lam_probe`). **Если этого не сделать — прогон упадёт на первом же sham'е.**
4. `‖v_start‖ − 1 > 1e-6` ⇒ не нормировать молча: `raise SystemExit("ascent(v_start):
   ‖v‖≠1 (…)")` — пусть драйвер запишет `status: abort`, `abort_reason="v_start_not_unit"`.
Ожидание: `traj` длины ≤ `n_iters`, `v` единичной нормы, `lambda_vstar` = λ последней
принятой точки.
5. Сохранить ВСЕ существующие ключи выходного dict'а (`cand_lam`, `v0_idx`, `v0_sha256`,
   `v0_recheck`, `traj`, `ascent_stop`, …) и добавить только `v0_source` (`"b0"` | `"pencil"` |
   `"explicit"`). `v_start` и `start_idx` взаимоисключающие — `assert not (v_start is not None
   and start_idx is not None)`.

### 4.2 Новая функция `matched_shams(fwd, cell_t, cell_tp, b0, vstar_t, asc_t, lam_tp, n_sham, n_ascent)`
Вход: `cell_t` (позиция t), `cell_tp` (t′), `b0` (32 направления), `vstar_t` (v*(t)),
`asc_t` (блок `ascent` при t: `cand_lam_t`, `v0_idx`), `lam_tp` (λ всех 32 столбцов B0 при t′),
`n_sham=3`, `n_ascent=16`.
Шаги:
1. `order = sorted(range(32), key=lambda j: -float(asc_t["cand_lam"][j]))`;
   если `asc_t["v0_idx"] < 32` — исключить этот индекс; взять первые 3 → `sel_idx`;
2. для каждого `j`: `asc_s = ascent(fwd, cell_t, b0, cell["eps0"], N_ASCENT,
   v_start=b0[sel_idx[j]])`; `v_sham_t[j] = asc_s["v"]`; `lam_t_sham[j] = asc_s["lambda_vstar"]`;
   `n_iters_used[j] = len(asc_s["traj"])`;
3. `lam_tp_sham[j] = lam_k1_p({k: fwd.probe(L, t′, v_sham_t[j], a_p, z0, pwin_prime)[k]["q"]})` —
   ТОТ ЖЕ приём, что `pos_spec()` использует для `lambda_K1_tprime_vstar` (2 forward);
4. `A_sham_M0[j] = lam_tp_sham[j] / b0max_lam_tp`;
5. (флаг `AT2E_R67_M1=1`) `v_sham_tp[j] = ascent(fwd, cell_tp, b0, cell["eps0"], N_ASCENT,
   v_start=v_sham_t[j])["v"]`, `A_sham_M1[j] = λ(v_sham_tp[j]; t′)/b0max_lam_tp`;
   реал в M1 — так же: `v_star_tp = ascent(fwd, cell_tp, b0, cell["eps0"], N_ASCENT,
   v_start=vstar_t)["v"]`, `A_real_M1 = λ(v_star_tp; t′)/b0max_lam_tp`;
6. вернуть `{sel_idx, lam_t_sham, lam_t_ratio, A_sham_M0, A_sham_M1, n_iters_used, v_norm}`.
**Никаких новых гиперпараметров** — всё из `config` r6.5.

### 4.3 Расширение `sham_ascents()` для S_rand
Существующая функция уже делает подъём при t′ от `start_idx`. Добавить параметр
`history_at_t=False`; при `True` — сначала `ascent_from(fwd, cell_t, b0, eps0, b0[start_idx],
N_ASCENT)` при t, затем λ этого вектора при t′ (2 forward, п.4.2.3), затем (если не M1) СТОП.
`A_Q_rand_M0` считается из этих значений. Старое поведение (`False`) не меняется.

### 4.4 Публикация в артефакте
В `cells[i].stage1d` (16 primary) И в `stage1b.cells[i].stage1d` (4 null) добавить блок:
```
"r6_7": {
  "matched_sel": {"sel_idx": [...], "lam_t_ratio": [...], "A_sham_M0": [...],
                  "A_Q_M0": float, "A_sham_M1": [...] | null, "A_Q_M1": float | null,
                  "n_iters_used": [...], "v_norm_max_dev": float},
  "matched_rand": {"start_idx": [...], "A_sham_M0": [...], "A_Q_M0": float},
  "A_real": float, "A_real_M1": float | null,
  "strict_max": bool, "strict_max_M1": bool | null,
  "A_Q_r65_report_only": 0.0, "nonspecific_by_construction": true,
  "rule": "<строка с фактическим предикатом: M3, порог 75, FPR(H0)=0.25>"
}
```
и в корень артефакта: `r6_7 = {machine: "r6.7", machine_subrevision: "r6.7",
prereg_sha256, script_sha_env, script_sha_actual, X, X_M1, X_rand, n_primary=16,
verdict_r67, verdict_reason,
binom: {p_ge9: 0.00747…, p_ge10: 0.00164…, p_le5: 0.81035…, rule: "H0 p=0.25, n=16"}}`.
`X`/`X_M1`/`X_rand` считаются ТОЛЬКО по 16 primary; null-клетки — отдельный блок
`r6_7_null = {cell_id: A_Q_M0, ...}` (report-only).
В `header`: `"run_revision": "r6.7 (TZ r6.7)"`, `machine`/`machine_subrevision` = `r6.7`.

### 4.5 Две отложенные косметики — в ЭТОМ ЖЕ коммите (sha всё равно меняется)
1. `cos_sham_note`: «~63 коррелированные» → «60 значений (3 sham × 20 клеток)» —
   `AT2e.py:2780`, `at2e_t4_canary.py:2813`, `at2e_t4_main.py:2813`;
2. комментарий `# m2: c3/c11 (A_real = старт)` → `# A_real = A_transfer (перенос v*(t) в t′,
   0 шагов)` — `AT2e.py:1200`, оба T4-файла (строка ~1233; найти грепом, а не по номеру).

### 4.6 Регистрация sha
В `experiments/kaggle_at2e/at2e_t4_main.py` (шапка bootstrap) и в `at2e_t4_canary.py` поле
`AT2E_SCRIPT_SHA` = актуальный sha256 файла `at2e_t4_main.py`/`at2e_t4_canary.py`.
Ассерта на равенство в коде НЕТ (файл: `script_sha = (sha256_file(...) if "__file__" in globals()
else (os.environ.get("AT2E_SCRIPT_SHA") or "embedded-no-sha"))`) — но значение обязано быть
актуальным, иначе провенанс в артефакте ложный: в `config` попадут ОБА — из env
(`script_sha_env`) и фактический (`script_sha_actual`); при расхождении — ABORT.

---

## 5. Гейты (все обязаны быть `true`, иначе `status: abort`, вердикт НЕ публикуется)

- **C0 — регрессия машины.** Для всех 20 клеток перesчитанные значения совпадают с
  артефактом r6.5 (`machine` r6.5) с относительной точностью ≤ 1e-9: `A_transfer`,
  `stage1d.lambda_vstar_tprime`, `b0max_lam_tprime`, `sham_fpr.A_Q` (== 0.0),
  `sham_fpr.cos_Q`, `A_sham[j]`, `verdict`, `det_md5`. Дополнительно: `v_sha256` всех
  записей `ascent_tprime.traj` совпадают. Любое расхождение ⇒ ABORT (значит машина
  изменилась нечаянно).
- **C1 — провенанс входов.** Публи: `sha256` файла пула (`data/pool_exp27b_20261006.json`),
  `AT2E_JCACHE`, путь модели, `transformers` версия, `seed`, `seed_null`, `script_sha`,
  `prereg_sha256`. Сверить `sha256` прерг-файла с записанным ДО прогона.
- **C2 — выравнивание усилия.** Для всех клеток: (а) `n_iters_used` для каждого sham при t
  и для реала при t равны `N_ASCENT = 16` (если сработал `REL_STOP` — записать флаг
  `rel_stop_early[j]` и фактическую длину, но тогда гейт — только `ok_if` по
  опубликованному списку); (б) `‖v‖−1 ≤ 1e-6` для всех стартов и финалов (реал, `v_sham_t[j]`,
  `v_sham_tp[j]`); (в) `sel_idx` не содержит `v0_idx` (когда `v0_idx < 32`) и содержит три
  РАЗНЫХ индекса; (г) бюджет M1: `len(traj)` реала при t′ == `N_ASCENT` (или `rel_stop_early`).
- **C3 — непротекание реала в sham.** `A_sham_M0[j]` не совпадает с `A_real` до 1e-12 ни в
  одной клетке (иначе старт sham == v*), и `sel_idx[j]` различны.
- **C4 — согласованность с fair-версией.** Из ЭТОГО артефакта, по формуле без истории
  (`A_start` = `cand_lam_tprime`-нормировка), воспроизводится 17/20 «A_real = минимум пула»
  (как в `at2e_r65_selfcheck.json`). Расхождение ⇒ ABORT (разные шкалы λ).
- **C5 — null-клетки.** Блоки §4.2/§4.4 считаются И для 4 null-клеток (`stage1b.cells`, модель
  со случайными весами); их `A_Q_M0` публикуется, но в счётчик `X` НЕ входит и как тест не
  интерпретируется (n=4); регрессия C0 проверяется и по ним (`A_Q` null-клеток тоже был 0).
- **C6 — чистота JSON.** Нет NaN/Infinity (`allow_nan=False`), все numpy-типы приведены
  (`float/int/bool`), запись через `tools/artifact_io.dump_json_atomic`.
- **C7 — синхронность трёх копий кода.** Публикуются sha256 всех трёх файлов и результат
  проверки: `diff` между `at2e_t4_main.py` и `at2e_t4_canary.py` затрагивает только
  bootstrap/конфиг-строки (задокументированный список), а тело AT2e-кода совпадает
  (`diff <(tail -n +<bootstrap_end> ...) ...` → пусто, либо явный список ожидаемых различий).

---

## 6. Смоук (CPU) и основной прогон (T4)

**Смоук (обязателен до T4), CPU, ~20–25 мин:**
```
setsid nohup ./run_one.sh at2e_r67_smoke "env AT2E_SMOKE=1 AT2E_R67_M1=1 \
  OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 .venv/bin/python -u experiments/at2/AT2e.py" < /dev/null &
```
Ожидание смоука: пишется артефакт с `AT2E_R67_DONE`, гейты C2/C3/C6/C7 проверяемы, C0/C1/C4
на смоуке `ok=None` (неполный набор клеток), вердикт `NOT_TESTABLE` с причиной «смок».
Проверить глазами: `lam_t_ratio` не пустой, `n_iters_used` == 16 (или флаг rel_stop),
`A_Q_M0` в диапазоне 0…100.

**Основной прогон (Kaggle T4, ядро через `experiments/kaggle_at2e/build_kernel.py`):**
- режим `main`, `AT2E_DEVICE=cuda`, `AT2E_R67_M1=1`, сиды как в r6.5, тот же пул/jcache;
- **оценка времени:** r6.5-main ≈ 55–60 мин; добавка r6.7 = 20 клеток × (S_sel 3×16 при t
  = 48 итер. + S_rand 3×16 при t = 48 итер. + M1 4×16 при t′ = 64 итер.) = 160 итер./клетка
  × 1.48 с ≈ 240 с ⇒ **≈ 1.3–1.6 ч плюс форварды/оверхед**; суммарно ≤ 3 ч. Если лимит ядра
  меньше — прогнать M0 в первом ядре, M1 отдельным ядром ТОЙ ЖЕ ревизии (sha не меняется,
  артефакты сливаются по `cell_id`; в отчёте указать оба файла).
- CPU-прогон полного main НЕ делать: 1 итерация на CPU = 28.1 с (замер r6.5,
  `header.measured_constants.cpu_iter_s`), полный набор ≈ 20+ ч.

---

## 7. Артефакт, лог, маркеры

- Артефакт: `results/AT2e/at2e_s1_r6_7.json` (+ `results/AT2e_t4_main_r67_pulled/` после pull),
  манифест `at2e_s1_r6_7.manifest.json`: `artifact_sha`, `log_sha`, `script_sha`,
  `prereg_sha256`, `machine`/`machine_subrevision` = `r6.7`.
- Лог: `results/AT2e/at2e_s1_r6_7.log`; обязательные строки: `RUN_RC`, `VERDICT_R67: <...>`,
  `X=<..> X_M1=<..> X_rand=<..>`, `GATES: C0..C7 <ok/abort>`, `MARKER: AT2E_R67_DONE`.
- Trackio: на Kaggle не пишем (правило проекта) — потом бэкилл
  `experiments/trackio_migration.py`.

---

## 8. STOP-условия (что делать, а не «догадываться»)

1. C0 расходится хотя бы в одной клетке ⇒ **ABORT**, писать `abort_reason="c0_regression"`,
   разбираться: изменения кода затронули исполняемые ветки. Не «округлять» допуск.
2. `v0_idx == 32` (pencil-победитель) и при этом `sel_idx` выбирается из столбцов B0 — это
   НОРМА (r6.5: `v0_pencil_used=True` на части клеток), не STOP.
3. `lam_t_ratio` < 0.5 у большинства клеток ⇒ публиковать как есть + строку в отчёте
   «выравнивание не достигнуто, вердикт M0 ослаблен» (НЕ менять состав sham).
4. Смоук не даёт `n_iters_used == 16` (кроме флага rel_stop) ⇒ STOP, не отправлять T4.
5. Нехватка памяти/OOM на Kaggle ⇒ уменьшать не сиды и не клетки, а батч-размер forward
   (если параметр есть) и фиксировать это в config; при невозможности — STOP + отчёт.

---

## 9. Чек-лист исполнителя (по шагам)

1. Прочитать этот файл, `docs/AT2e_prereg.md` (секции r6.3–r6.6 + «r6.7 — очередь работ»),
   `docs/ref-exp.md` (карточка AT2e). Ничего не пересчитывать из опубликованного.
2. Внести §3 (пре-регистрация) в `docs/AT2e_prereg.md` новой секцией «r6.7 (пре-регистрация,
   до прогона)»; записать `sha256sum docs/AT2e_prereg.md`.
3. Внести код §4.1–4.4 в `experiments/at2/AT2e.py`; перенести в оба T4-файла; §4.5 косметику;
   §4.6 обновить `AT2E_SCRIPT_SHA`.
4. Само-аудит по чек-листу AGENTS.md (одинаковая статистика обеих сторон; guard'ы; каскад
   типов; json-санитайз; numpy→float; мёртвые параметры) — письменно, в
   `docs/dynamic/AT2e_R67_SELFAUDIT.md`.
5. Смоук (§6), проверка списка из §6; при ошибке — STOP/фикс, не отправлять T4.
6. Отправить T4-ядро; дождаться `AT2E_R67_DONE`; pull артефакта и лога в
   `results/AT2e_t4_main_r67_pulled/`.
7. Проверить гейты C0–C7 из pulled-артефакта (не «по памяти»); записать манифест.
8. Обновить `docs/AT2e_prereg.md` (результат r6.7 + вердикт) и `docs/ref-exp.md` (карточка:
   что добавлено, оба вердикта, sha артефакта). Durable, не dynamic.
9. Внешнее ревью артефакта (файл `docs/dynamic/AT2e_R67_REVIEW_ARTIFACT.md`, промпт — файл),
   дождаться `ИТОГ_ART: PASS|REVISE|FAIL` в ФАЙЛЕ на диске.
10. Коммит явными путями (без `git add -A`), CJK-гейт по файлам правки, `tools/gate_all.sh`.
    Сообщение: «AT2e r6.7: специфичность при выровненном усилии — X/16, вердикт …».

---

## 10. Что НЕ входит в r6.7

- Пересчёт вердиктов r6.5/r6.6 (10F+4SHO+2NT) — они не пересматриваются.
- Новые модели/домены, сэмплирование (T>0), другие t/t′ — отдельные ревизии.
- Изменение `N_ASCENT`, `N_SHAM`, порога M3=75, FPR-конвенции — правило решения
  фиксируется здесь и не меняется в этом прогоне.
