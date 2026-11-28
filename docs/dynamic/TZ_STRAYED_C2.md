# TZ STRAYED C2 — E-37: базис и покрытие, аудит указателей

> Задача №6 очереди `docs/dynamic/STRAYED_RUNBOOK.md` (C-пакеты, пересчёт из существующих
> артефактов/кэшей; CPU, без новых форвардов). Закрывает **E-37** (C2: «дописать `basis` +
> `coverage`; пересчитать 98.7/2.6 → 0.626/0.025 из артефакта (assert); `git add -f` двух
> B-артефактов по 8 КБ **только по указанию заказчика**; починить указатель в карточке —
> **сообщить заказчику точную строку, не править самому**»). Само-достаточная спека
> (у исполнителя нет памяти сессии). Числа — только из артефакта.

## 0. Вопрос и цель
Карточка E-37 (`docs/ref-exp.md`, блок E-37, ~строка 997): (1) секция B опирается на два
B-артефакта — `results/exp37r_B_ug_attribution.json` (freq-базис, exp27b) и
`results/exp37_exp27c_B_ug_attribution.json` (positional-базис, exp27c) — но **в самих
артефактах нет полей `basis` и `coverage`** (только `excluded_frac`); оговорка «исключение
живёт только на freq-базисе» держится на том, что заказчик знает, какой артефакт какой.
(2) Прежняя редакция карточки цитировала «random p убивает на L22 на 98.7 %, реальный p_t —
на 2.6 %» — числа 98.7 % сняты аудитом волны 8 (нет ни в одном артефакте); корректные
числа: `align_Kp` real = **0.025** (L22), random p = **0.626** (L22) — это косинусы
(`align_Kp_perP` / `null_align_Kp_rndp` в `results/exp37_A1_K_anatomy.json`), а не «доля
убитого». C2: (1) фиксирует `basis` + `coverage` каждого B-артефакта в новом артефакте;
(2) пересчитывает 0.626/0.025 из A1-артефакта с assert; (3) аудит указателей — **точные
строки** сообщаются заказчику в сводке, правки в канон **не делаются**; (4) `git add -f` —
**не выполняется** (только по указанию заказчика) — в сводке вопрос заказчику.

## 1. Данные (проверено; точные пути)
- **B-артефакты** (диск; `results/*.json` в `.gitignore` — в git не лежат):
  - freq: `results/exp37r_B_ug_attribution.json` (12 143 байта; слои **6/12/18/19/22/23**;
    per слой: `cat_*`/`base_*` {med, iqr, n_docs=32}, `perp_share`, `entropy`,
    `sigma_noise_rel_t`, `sig_share`, `excluded_frac`, `peaked_only_frac`).
  - positional: `results/exp37_exp27c_B_ug_attribution.json` (8 117 байт; слои **6/19/22/23**
    (только 4 — не 6); та же структура).
- **A1-артефакт** (источник 0.626/0.025): `results/exp37_A1_K_anatomy.json`
  (`results/exp37_A1_K_anatomy.json` — не `exp37r_`, md-сводка ссылается именно на этот):
  per слой: `align_Kp_perP.med`, `align_Kp_fixP.med`, `null_align_Kp_rndp.med` + iqr/n_docs.
  L22: `align_Kp_perP.med = 0.025017503648996353`, `null_align_Kp_rndp.med = 0.6262947767972946`
  (проверено по файлу).
- **Источники базиса** (маппинг кэш → базис, канон для C2):
  `experiments/e31_40/_e38_cache.py` (`_COLUMN_MODE = {"exp27b": "freq", "exp27c": "positional"}`,
  ~строки 55–60): exp27b = частотный топ-128 (общий набор токенов), exp27c = позиционный
  (per-position truncation реального softmax). Имена артефактов кодируют кэш:
  `exp37r_*` — прогон на exp27b (freq, `exp37r` = `--out-prefix` рерана, не имя кэша),
  `exp37_exp27c_*` — на exp27c (positional). Доказательство «exp37r = freq-прогон»
  (для сводки, N1): ref-exp:1007 «(B, freq)» + audit волны 8 + идентичность медиан
  `align_Kp_perP`/`align_Kp_fixP` A1/A1r на всех 6 слоях (при разных random-p null-ах).
- **md-сводка**: `results/exp37_p_sensitivity.md` (строка 3: «**Код:**
  `experiments/exp37_p_sensitivity.py`» — **битый путь**: файла нет, реальный скрипт —
  `experiments/e31_40/exp37_p_sensitivity.py` (проверено `ls`)).
- **Карточка**: `docs/ref-exp.md`, блок E-37: строка 1007 («Артефакты: … Указатель прежней
  редакции `exp37_B_ug_attribution.json` **файла не имеет** (снято аудитом волны 8)») —
  строка УЖЕ помечена как снятая, но ссылается на несуществующий файл; runbook: «починить
  указатель в карточке (сообщить заказчику точную строку, **не править самому**)».
- **Аудит волны 8** (контекст): `docs/strayed_experiments.md` ~строки 1535–1545 («Указателя
  на артефакт не существует… Ни один не закоммичен»).
- Модель: `Qwen/Qwen3.5-0.8B`; N=32 дока; K=128; S=128; слои 6/12/18/19/22/23 (A1).

## 2. Метод (disk-only, без forward)
1. **Базис и покрытие** (per B-артефакт):
   - `basis`: freq-артефакт → `"U128-freq"` (источник: `_e38_cache._COLUMN_MODE["exp27b"]`
     = "freq"); positional → `"U128-pos"`
     (`_COLUMN_MODE["exp27c"]` = "positional").
   - `coverage` (per слой): `alive_frac = 1 − excluded_frac` (из артефакта; freq: 0.345 на
     L6/12/18/22/23, 0.806 на L19; positional: 0.810 на всех 4 слоях) + `excluded_frac`
     как есть + `n_docs` (32).
     Пометка L19-freq (M3): там `excluded_frac == peaked_only_frac` (0.194091796875) —
     исключение только peaked, без sentinel (нет P128_RAW в кэше); 0.806 не «из ниоткуда»
     (источник: карточка E-37 «L19: 0.194 — нет P128_RAW в кэше, sentinel не сработал»).
   - `n_bytes := os.path.getsize(path)` (M2; цифры §1 — только кросс-чек, не хардкод).
   - `n_layers_present` и список слоёв (freq: 6; positional: 4 — зафиксировать, что
     positional-артефакт неполный: нет L12/L18).
2. **Пересчёт 0.626/0.025 (assert)**: из `results/exp37_A1_K_anatomy.json`:
   `a1 = json.load(...)`;
   - `real = a1["22"]["align_Kp_perP"]["med"]` — assert `round(real, 3) == 0.025`;
   - `rnd = a1["22"]["null_align_Kp_rndp"]["med"]` — assert `round(rnd, 3) == 0.626`;
   - полные числа публикуются в артефакт (0.025017503648996353 / 0.6262947767972946);
   - семантика (в сводке): это **косинусы** (`align_Kp` = |⟨u₁(K), p_t⟩|), НЕ «доля
     убитого»; «98.7 %» — артефактное число, в артефактах отсутствует (аудит волны 8).
3. **Аудит указателей** (поиск + классификация, **без правок**):
   - `grep -rn "exp37_B_ug_attribution" --include="*.md" --include="*.py" .` (всё репо) —
     каждая ссылка: файл, строка, текст, статус (`broken` — файл не существует /
     `historical` — комментарий в коде-истории / `ok` — ссылка на существующий файл);
   - `grep -rn "exp37_p_sensitivity.py" ...` — битые пути (md-строка 3) vs верные;
   - `grep -rn "Exp37\\.md" --include="*.md" .` (M4) — битый указатель на ТЗ в md:3
     (файла `docs/Exp37.md` нет — проверено `ls`);
   - **В md:3 два битых указателя на одной строке** (M4): код-путь
     `experiments/exp37_p_sensitivity.py` (реальный: `experiments/e31_40/exp37_p_sensitivity.py`)
     И путь ТЗ `docs/Exp37.md` (не существует) — в сводке зафиксировать оба;
   - `pointers[].text` = **полный текст строки** (M1 — для «починить сам»; строка 1007 в
     ref-exp длинная — фрагмент утратит контекст);
   - результат — таблица `pointers[]` в артефакте + точные строки в сводке (заказчик
     правит сам; предлагаемый фикс на каждую строку — в таблице).
4. **git add -f — НЕ выполнять** (runbook: «только по указанию заказчика»): в сводке —
   вопрос заказчику с точными путями и размерами двух B-артефактов; `git status` до/после
   — в провенансе (никаких staged-изменений от C2).

## 3. Стоп-условия
- Нет B-артефакта / A1-артефакта / `_e38_cache.py` → стоп-файл сводки + `C2_STOP` +
  SystemExit.
- Любой assert §2.2 (0.025/0.626) → STOP (источник чисел отличается от заявленного).
- `excluded_frac` (или любой элемент coverage) **не конечен (NaN/inf) ИЛИ вне [0,1]** →
  STOP (M5: сравнение с NaN ложно — проверять `np.isfinite` первым).

## 4. Артефакт — `results/exp37_basis_coverage.json`
Только `tools/artifact_io.dump_json_atomic` (внутренне `allow_nan=False`; N4 — аргумент
не передаётся). Схема:
```
meta: {script_sha256, sources: [пути: 2 B-артефакта + A1 + _e38_cache.py + md + ref-exp.md],
       model, started_at, finished_at, status, git_head,
       machine: "exp37_basis_coverage", machine_subrevision: "r1", machine_note}
b_artifacts:
  freq: {path, basis: "U128-freq", source_cache: "exp27b", n_bytes,  # getsize (M2)
         n_layers_present, layers: {L{L}: {alive_frac, excluded_frac, n_docs}}}
  positional: {то же, basis: "U128-pos", source_cache: "exp27c"}
align_kp_L22: {real_align_Kp_perP: 0.025017503648996353,
               random_null_align_Kp_rndp: 0.6262947767972946,
               source: "results/exp37_A1_K_anatomy.json",
               assert_round3: {real: 0.025, random: 0.626, passed: true},
               semantics: "align_Kp = косинус (не доля убитого); 98.7 % — артефактное число (аудит волны 8)"}
pointers: [{file, line, text (полный текст строки — M1), status: broken|historical|ok,
            suggested_fix}]
git_add_f: {performed: false,
            reason: "только по указанию заказчика (runbook C2) — вопрос в сводке",
            files: ["results/exp37r_B_ug_attribution.json", "results/exp37_exp27c_B_ug_attribution.json"]}
```

## 5. Сводка — `docs/dynamic/STRAYED_C2_RESULT.md`
(1) Таблица базис × покрытие (2 артефакта × слои: alive_frac, excluded_frac, n_docs;
пометка «positional — только 4 слоя (нет L12/L18)»). (2) Пересчёт 0.626/0.025 (полные
числа + assert + семантика «косинусы, не доля»). (3) **Таблица указателей: точные
файл:строка + статус + предлагаемый фикс** (заказчик правит сам; правок C2 в каноне нет).
(4) **Вопрос заказчику**: git add -f двух B-артефактов (пути, размеры) — выполнять ли.
(5) Провенанс (git diff --numstat + untracked-список; `git status` без staged от C2).
Последняя строка — **C2_DONE**. RC=0 без маркера = не выполнено.
Канон (`docs/paper.md`, `docs/ref-exp.md`, `docs/strayed_experiments.md`,
`docs/strayed_experiments_TZ.md`) **не трогать** (только читать).

## 6. Машина, запуск
- Машина `exp37_basis_coverage` r1 (первый прогон).
- Прогон — disk-only реанализ (секунды), без forward → trackio не обязателен (прецедент
  S2: «реанализ, trackio не обязателен», TZ S2 §10); запуск всё равно через
  `./run_one.sh` (одна CPU-задача, flock):
  `setsid nohup ./run_one.sh exp37_basis_coverage_r1 ".venv/bin/python experiments/_audit_checks/c2_basis_coverage.py" &`
  (лог `/tmp/exp37_basis_coverage_r1.log`; память avail ≥ 10G — гейт run_one.sh).
- Скрипт: `experiments/_audit_checks/c2_basis_coverage.py` (фиксированный путь;
  `script_sha256` в артефакте — от него).
