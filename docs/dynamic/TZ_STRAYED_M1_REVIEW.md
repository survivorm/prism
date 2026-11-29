# TZ-РЕВЬЮ STRAYED M1 (v1.0)
Ревьюер: prism-reviewer (внешний). Дата: 2026-11-29 (точная дата системного времени — см. маркер-прогон)

Объект: `docs/dynamic/TZ_STRAYED_M1.md` (v1.0, untracked, `git status` = `??`).
Ранбук: `docs/dynamic/STRAYED_RUNBOOK.md` (M1, табл. №27, класс CL3).
Сопутствующий факт: `tools/strayed_params_check.py` УЖЕ существует на диске (untracked,
`wc -l` = 269) — сверял TZ с ним как с референс-реализацией (мутаций не делал).

## Чек-лист

1. **Соответствие ранбуку** — ✓ с отклонением (NIT).
   Ранбук-M1: «сканирует артефакты, где в `params` есть `n_samples`/`layers`/`token_set`,
   сверяет (i) заявленное, (ii) фактическое (длины массивов/ключи слоёв), (iii) AST-оценку;
   RC=1 при расхождении; вывод — таблица; артефакт `results/_audit_checks/params_check.json`
   + инструмент в `tools/». TZ покрывает всё: 3 источника сверки (§0), RC=1 (§5),
   таблица в сводке (§7), оба артефакта (§4/§5/§1). Отклонение: TZ добавляет 4-е поле `K`
   (ранбук числит 3 поля) + RC=2 — расширение скоупа, частично обосновано заголовком
   «n_samples и friends», но явно не заявлено как отклонение от ранбука.

2. **Скоуп артефактов** — ✓.
   Exec: `glob.glob('results/*.json')` = 223; `glob.glob('results/_audit_checks/*.json')` = 60;
   суммарно 283 файла, 0 parse-ошибок. `results/archive/` — каталог существует, но в обоих
   glob'ах 0 файлов с `/archive/`; 0 файлов `*jcache*`; 0 `.npz` (glob `*.json` их не берёт
   по расширению). Артефактов с непустым `params` (dict): **72**; с релевантными полями
   {n_samples, layers, token_set, K}: **57**. Референс-скрипт использует `os.listdir` тех
   же двух каталогов (без рекурсии) — эквивалентно.

3. **Правила «фактического» (TZ §2)** — ✗ (MAJOR по layers; остальное — см. замечания).
   (a) layers: воспроизвёл правило TZ (`рекурсия ≤4`, паттерны `L?(\d+)`, `(\d+)->(\d+)`)
   exec'ом:
   - `results/e2_argmin_stability.json`: declared `[6,12,18,22,23]`, observed =
     **`[6, 8, 12, 18, 22, 23, 32, 64, 128]`**, симметричная разница `{8,32,64,128}` →
     по TZ это **mismatch → RC=1 на корректном артефакте**. Источник: ключи `8/32/64/128`
     в секции `/per_k_layer` — это значения K, не слои; `L?(\d+)` без обязательного `L`
     захватывает ЛЮБОЙ числовой ключ. Правило, как записано, заведомо ложно-срабатывает.
   - `results/exp27_6_isolation.json`: declared `[6,12,18,19,22,23]`, observed =
     `[6,12,18,19,22,23]`, разница пуста → pass. Правило работает, только когда в
     артефакте нет чужих числовых ключей.
   - (контроль) `results/exp01_coherence_v6.pinned.json`: declared/observed = `[6,12,18,22]` → pass.
   Референс-скрипт «чинит» это иначе: `re.fullmatch(r'(?:L(\d+))(?:->(?:L(\d+)))?', k)` —
   т.е. `L` ОБЯЗАТЕЛЕН (bare `6` не считается). Это прямое отклонение скрипта от TZ.
   (b) K: приоритет (a)→(c) противоречий не имеет: `K` в params и `K`/`k` на верху —
   РАЗНЫЕ поля (declared vs actual). Пересечение источников: `n_positions`/`n_draws`
   фигурируют и в K(c), и в n_samples(b) — не противоречие (один фактический источник
   на два declared-поля), но это NIT.
   (c) n_samples: false-positive риск ПРОВЕРЕН exec'ом по всем 72 артефактам: в артефактах
   с `params.n_samples` найдено 3 top-level-поля по подстроке sample/doc/position:
   `exp7_cka_baseline_n1024.json:n_samples` (int — не list, пропускается),
   `exp6_kl_baseline.json:kl_final_per_sample` (list, len=16; declared n_samples=16 —
   совпало СЛУЧАЙНО, по содержимому это per-sample KL, не «список сэмплов»),
   `e01_labels_F3F.json:docstring_discrepancy` (dict — пропускается). Ложных mismatches
   на текущих данных нет, но правило подстроки («sample_weights»-класс) не защищено;
   берётся ПЕРВОЕ совпадение в порядке dict — выбор источника произволен.
   (d) token_set: self-declaration, не проверяется — осознанное упрощение, но с дырой:
   из 57 артефактов **3 имеют token_set как STRING** (exec: `exp27_noise_floor.json`
   = «nested U128 (freq of final logits at S=256)», `exp38e_MK_diagnostic.json` =
   «exp27b U128», `exp17_fd_gate_v2.json` = «0..15 (default, ...)»), ни одного list.
   TZ пишет «token_set (list)», но не говорит явно «не list → inconclusive»; референс-скрипт
   молча пропускает такое поле (ни pass/mismatch/inconclusive-записи нет) — это нарушение
   духа «всё, что не вычислилось — inconclusive».

4. **AST (TZ §3)** — ✗ (обещает больше, чем даёт).
   Exec (ast.parse на контрольных сниппетах):
   - `s = "K"; d = {"K": 5, "n_samples": 3}; q = params.get("K")` → собранные
     ast.Name = {s, d, params, q}, ast.Attribute = {get}; **`K` не обнаружен**.
     TZ обещает: «used = true если имя встречается ≥1 раза ВСЕГДЕ (включая … строки-ключи
     dict'ов)» — ast.Name НЕ включает Constant-str, строки-ключи dict'ов механизмом
     (Name+Attribute) НЕ считаются. Обещание не выполняется. Последствие — ложноположительные
     `dead_param_candidate` при доступе вида `params.get("K")` (не RC — сигнал для
     человека, ущерб ограничен, отсюда MINOR, а не MAJOR).
   - Регистр: `K = 5; k = 3; obj.K; obj.k` → Name={K,k,obj}, Attribute={K,k}; `K`
     точный, `k` НЕ засчитан за `K` ✓ (механизм соответствует TZ). Но §2(a) допускает
     фактическое `K` из поля `k` (нижний регистр), а §3 `k` отбрасывает → поле,
     реально используемое через `k`-алиас, получит `dead_param_candidate` при фактическом
     pass — нестыковка §2/§3 (NIT).
   - CLI-парсинг/getattr как источник false-positive — учтён явно в TZ («не RC … это
     сигнал для человека») ✓.

5. **RC-логика (TZ §5)** — ✓ с NIT.
   RC=0 (нет mismatches) / RC=1 (mismatches>0) / RC=2 (ошибка >10%) — формальных
   пересечений нет, НО: при одновременном «mismatches>0 И parse-ошибки >10%» оба условия
   истинны, приоритет TZ не определяет (референс-скрипт: RC=2 проверяется первым и
   побеждает — де-факто решение, в TZ отсутствует). Знаменатель: «>10% артефактов» —
   все 283 файла (минимум 29 ошибок, т.к. 28/283=9.9% ≤ 10% < 29/283=10.2%) либо 72 с
   params (минимум 8, т.к. 7/72=9.7% < 8/72=11.1%) — TZ не фиксирует, референс-скрипт:
   `len(files)` = 283. На текущих данных parse-ошибок 0 → RC=2 недостижим; при
   маленьком знаменателе (гипотетически 3 артефакта) одна ошибка = 33% → RC=2, порог
   чувствителен.

6. **Trackio (TZ §6)** — ✓ формат, ✗ run name (MINOR).
   Команда TZ: `./run_one.sh m1_params_check "python3 experiments/trackio_run.py
   strayed_params_check_r1 --rev r1 --seed 0 --device cpu --model 0.8B -- .venv/bin/python
   tools/strayed_params_check.py --out results/_audit_checks/params_check.json"`.
   Сверка с прецедентом: docstring trackio_run.py приводит ровно эту форму
   (`./run_one.sh e80_r1 "python3 experiments/trackio_run.py exp80_ring_r1 --rev r1
   --seed 80 --device cpu --model none -- .venv/bin/python …"`); все флаги
   `run_name/--rev/--seed/--device/--model/--` существуют в argparse trackio_run.py
   (exec: строки 48–53). `--model 0.8B` для disk-only инструмента — косметика (честнее
   `none`, как в прецеденте). Run name `strayed_params_check_r1` НЕ соответствует правилу
   AGENTS.md:83 «run name = `expNN_<имя>_r{ревизия}`»; TZ §5 обосновывает trackio
   «инструмент, не эксперимент», но отклонение САМОГО run name от `expNN_` не
   проговорено явно; в `.trackio` прецедентов не-expNN нет (каталог пуст, exec find).

7. **Приёмка (TZ §8)** — ✓ с NIT.
   Все 6 пунктов формально проверяемы одним exec: (1) json-load + assert полей §4;
   (2) прогон скрипта + сверка RC с len(mismatches); (4) grep CJK + grep import +
   `wc -l`; (5) `git status`/`git diff` по 4 канон-файлам; (6) запрос run-записи в
   `.trackio` (config t=0 содержит revision/script_sha/git_commit/seed/device/model —
   по docstring trackio_run.py:9). Пункт 3 — spot-check: **конкретные артефакты НЕ
   указаны** («выбрать: 1 с layers, 1 с n_samples») — выбор не зафиксирован, приёмка
   воспроизводима только при повторном выборе; разумная фиксация: `e2_argmin_stability.json`
   (layers) + `exp01_coherence_v6.pinned.json` (n_samples) — оба существуют (exec: True/True).
   Пункт 4 «assert на RC-логика» — неоднозначно (assert в скрипте или в приёмке?);
   референс-скрипт assert'ов не содержит вовсе (exec: 0 в файле).

8. **Стоп-критерий (TZ §4/§9)** — ✓.
   «mismatches > 0 → НЕ чинить, зафиксировать» (§4) + «не править params в артефактах»
   (§9) согласовано с ранбук-правилами 5 (стор не перепускается), 11 (сомнение → STOP)
   и 3 (числа только из артефакта). «Сомнение → inconclusive»: глобальная оговорка §2
   («всё, что не вычислилось — inconclusive») + полевые оговорки покрывают ВСЕ 4 поля:
   layers ✓, K ✓ («первое вычисленное берём; несовпало → mismatch», всё-не-вычислено →
   inconclusive), n_samples ✓ («не вычислилось → inconclusive»), token_set ✓ («иначе
   inconclusive»). Дыры нет.

9. **Ограничения** — ✗ (≤150 строк нереалистично; зависимости неполны).
   Exec: `wc -l tools/strayed_params_check.py` = **269** — референс-реализация,
   приложенная к этому TZ, уже в 1.8× превышает лимит; 4 поля × правила + AST + поиск
   скрипта по sha + CLI + dump с провенансом в 150 строк не укладываются (реальные
   составные части: layer_numbers + find_script(sha256) + 4 check_* + main ≈ 200+ строк).
   «Без numpy/torch — json+ast+re+os» — недостаточно: импорты референс-скрипта:
   `argparse, ast, hashlib, json, os, re, sys, time` + `subprocess` (git_commit) +
   `tools.artifact_io.dump_json_atomic` (обязательно — ранбук-правило 2: артефакты
   ТОЛЬКО через dump_json_atomic; TZ §5 об этом молчит). hashlib — для sha256-поиска
   (§1), subprocess — для git_commit (§4).

10. **Формат артефакта (TZ §4)** — ✓.
    Все поля специфицированы: machine/machine_subrevision, scanned, with_relevant_fields,
    checks[] {artifact, field, declared, actual, status, ast_used, dead_param_candidate},
    mismatches, dead_param_candidates, provenance {script_path, script_sha256, git_commit,
    started/finished, duration_s, device}. dump_json_atomic — задан. machine="strayed_params_check"
    + machine_subrevision="r1" — по образцу. Provenance сверен с Б6-примером
    (exec: `results/exp19_provenance.json` → provenance = {script_path, script_sha256,
    git_commit, started_at, finished_at, duration_s}) — TZ-набор совпадает (+device,
    допустимо); единственная разница — имена started/finished vs started_at/finished_at
    (NIT, косметика).

## Замечания

**MAJOR (1):**
1. `TZ_STRAYED_M1.md` §2 (layers). Где: правило «фактического» для `layers`. Что:
   паттерн `L?(\d+)` (L опционален) считает ЛЮБОЙ числовой str-ключ числом слоя.
   Почему важно: exec на реальном артефакте `results/e2_argmin_stability.json` даёт
   observed={6,8,12,18,22,23,32,64,128} (ключи K в секции `/per_k_layer`) → симм.разница
   {8,32,64,128} → mismatch → **RC=1 на корректном артефакте**; гейт сразу «красный»
   по ложной причине, а ранбук-политика «не чинить, фиксировать» превратит это в
   заказчику-строку. Чинить: зафиксировать в TZ точный паттерн — либо `L(\d+)` +
   `(\d+)->(\d+)` (как в референс-скрипте), либо явный фильтр «ключ = имя слоя»
   (например, только с префиксом L и/или только в секциях, не несущих K-семантики);
   согласовать TZ и скрипт в одну формулировку.

**MINOR (5):**
2. §3 (AST). Обещание «включая строки-ключи dict'ов» не выполняется механизмом
   ast.Name/ast.Attribute (exec: `K` в `"K"`/`{"K":5}`/`params.get("K")` не обнаружен).
   Чинить: либо убрать строки-ключи из обещания, либо добавить сбор Constant-str
   (ast.Constant со str-значением из FIELDS) — иначе систематические ложные
   dead_param_candidate на `params.get("K")`-стилях.
3. §6 (run name). `strayed_params_check_r1` не соответствует AGENTS.md:83
   `expNN_<имя>_r{rev}`; отклонение для M1-гейта логично (инструмент, не эксперимент),
   но TZ его не фиксирует явно. Чинить: добавить в §5/§6 строку «run name без префикса
   expNN — допущение для гейт-инструмента (не CPU-прогон с forward)» или переименовать
   в `expNN_`-совместимый.
4. §5 (ограничения). Зависимости «json + ast + re + os» неполны: нужны hashlib
   (sha256-поиск §1), subprocess (git_commit §4) и tools/artifact_io.dump_json_atomic
   (ранбук-правило 2). Чинить: дополнить список, явно указать обязанность
   dump_json_atomic.
5. §5 (≤150 строк). Нереалистично: референс-реализация = 269 строк (exec wc -l);
   минимальный функциональный набор (4 check_* + layer_numbers + find_script + main +
   provenance) ≈ 200+. Чинить: поднять лимит до ~300 или снять.
6. §8 п.3 (spot-check). Конкретные артефакты не указаны («выбрать») — приёмка не
   воспроизводима. Чинить: зафиксировать 2 файла (например, e2_argmin_stability.json —
   layers; exp01_coherence_v6.pinned.json — n_samples; оба существуют, exec: True/True).

**NIT (7):**
7. §2 (token_set). 3 из 57 артефактов имеют token_set как string (exec:
   exp27_noise_floor / exp38e_MK_diagnostic / exp17_fd_gate_v2), list — 0. TZ не
   определяет явно «не list → inconclusive» (референс-скрипт молча пропускает поле).
   Чинить: явная оговорка по типу.
8. §5 (RC). Пересечение «mismatches>0 И ошибки>10%» не разобрано (приоритет?; в
   референс-скрипте RC=2 первый). Чинить: одна строка приоритета.
9. §5 (RC=2 знаменатель). «>10% артефактов»: 283 (все файлы) vs 72 (с params) —
   минимум 29 vs 8 ошибок; TZ не фиксирует (референс: все 283). Чинить: указать
   знаменатель.
10. §2(a)/§3 (K vs k). §2(a) принимает фактическое `k` (нижний регистр), §3 отбрасывает
    `k` → aliased-использование даст dead_param_candidate при pass. Чинить: согласовать
    регистровую политику в двух разделах.
11. §2 (n_samples, правило (a)). Подстрока sample/doc/position на ЛЮБОМ top-level list +
    первое совпадение в порядке dict (exec: `kl_final_per_sample` len=16 совпало с
    declared=16 случайно; `sample_weights`-класс не защищён). На текущих данных ложных
    mismatch 0. Чинить: whitelist имён (n_samples/n_docs/n_positions/… вместо подстроки)
    или приоритет точных имён.
12. §1 (K-скоуп). 4-е поле `K` — расширение за ранбук (3 поля); заголовок «n_samples и
    friends» частично покрывает, но явной пометки «отклонение от ранбука: +K» нет.
    Чинить: одна строка в §0/§1.
13. §6 (`--model 0.8B`). Disk-only инструмент, модель не используется — честнее `none`
    (как в прецеденте trackio_run.py docstring). Косметика.
    + косметика §4: started/finished vs started_at/finished_at (Б6-образец использует
    _at-сUFFIX).

## VERDICT

**REVISE** (1 MAJOR, 5 MINOR, 7 NIT)

Блокующее для запуска — только MAJOR №1: правило layers в текущей формулировке даст
заведомо ложный RC=1 (e2_argmin_stability.json, exec-подтверждено), т.е. гейт CL3
отработает «красным» из-за собственного дефекта правила, а не из-за стрейдов. Остальные
замечания — правки формулировок TZ (AST-обещание, run name, зависимости/лимит строк,
fix-спецификация spot-check, тип token_set); ни одно не ломает архитектуру: 3 источника
сверки, RC-логика, скоуп (283 файла, 72 с params, 57 релевантных, кэши/архив вне glob'ов),
стоп-критерий и формат артефакта — верны.

TZ_M1_REVIEW_DONE
