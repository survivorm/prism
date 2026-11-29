# TZ-ревью STRAYED M1 (v1.0)

Ты — внешний ревьюер ТЗ prism (проект /home/survivor/work/prism).
Объект: `docs/dynamic/TZ_STRAYED_M1.md` (v1.0, untracked). Ранбук:
`docs/dynamic/STRAYED_RUNBOOK.md` (задача M1, табл. №27 — «гейт CL3
(n_samples)»: скан артефактов, сверка declared/factual/AST, RC=1 при
расхождении). Протокол: AGENTS.md.

## Правила
- Только чтение + exec (git/grep/python read-only). Без мутаций.
- Каждый пункт — ЯВНО в выводе с exec-числами.
- Финальный формат:
  ```
  # TZ-РЕВЬЮ STRAYED M1 (v1.0)
  Ревьюер: prism-reviewer (внешний). Дата: …
  VERDICT: PASS|REVISE|FAIL (N MAJOR, N MINOR, N NIT)
  ## Чек-лист
  1..N: ✓/✗ + exec-числа
  ## Замечания
  (MAJOR/MINOR/NIT: где/что/почему важно/чинить)
  VERDICT: …
  TZ_M1_REVIEW_DONE
  ```
  Финальный маркер `TZ_M1_REVIEW_DONE` — в конце файла И в конце stdout.

## Чек-лист (каждый пункт)
1. **Соответствие ранбуку**: TZ покрывает ранбук-M1 (скан, 3 источника:
   declared/factual/AST, RC=1 при расхождении, артефакт params_check.json +
   инструмент в tools/). Отклонения — обоснованы?
2. **Скоуп артефактов**: `results/*.json` + `results/_audit_checks/*.json`
   (2 уровня) — согласуется с политикой (кэши `*_jcache*`, `*.npz`,
   `results/archive/` исключены — проверь, что glob'ы их НЕ берут:
   `glob.glob('results/*.json')` — нет archive; `results/_audit_checks/*.json`
   — нет jcache/npz?). Сколько артефактов с params и с релевантными полями
   (exec: посчитать).
3. **Правила «фактического» (TZ §2)**:
   (a) layers — рекурсия ≤4, паттерны L?\d+ и \d+->\d+: воспроизведи exec'ом
   на 2 артефактах (например results/e2_argmin_stability.json,
   results/exp27_6_isolation.json): declared vs observed — разумно?
   (b) K — приоритет (a)→(c): нет противоречий (одно и то же поле в двух
   правилах? «K» в params и «K» на верху — один уровень или разные?);
   (c) n_samples — «sample/doc/position» в именах соседних полей: false-
   positive риск (поле «sample_weights» ≠ n_samples)?
   (d) token_set — self-declaration, не проверяется: это осознанное упрощение
   или дыра?
4. **AST (TZ §3)**: имя K — только Name/Attribute, регистр точный:
   не пропустит `k` (другое поле)? false-positive от CLI-парсинга (get
   attr/args) — учтён? «≥1 раза ВСЕГДЕ» — строки-литералы считаются?
   (ast.Name не включает Constant str — проверяй, что TZ не обещает
   больше, чем даёт).
5. **RC-логика (TZ §5)**: RC=0/1/2 — без пересечений; «ошибка >10% — RC=2»
   — посчитать долю при скольких артефактах (минимальный знаменатель)?
6. **Trackio (TZ §6)**: формат команды — сверить с прецедентами
   (B6: `./run_one.sh <name> "python3 experiments/trackio_run.py
   <run_name> --rev … -- .venv/bin/python <скрипт>"`); run_name
   `strayed_params_check_r1` — соответствует правилу `expNN_<имя>_r{rev}`?
   (M1 — не expNN: допустимо ли? AGENTS: run name = expNN_… — M1-гейт
   инструментом, не экспериментом: формулировка допустима?).
7. **Приёмка (TZ §8)**: 6 пунктов проверяемы (каждый — один exec)?
   Spot-check (2 артефакта) — конкретные артефакты указаны?
8. **Стоп-критерий (TZ §4/§9)**: mismatches > 0 → не чинить, фиксировать —
   согласуется с CL3-политикой ранбука/АГЕНТов? «Сомнение → inconclusive»
   — нет дыры (все 4 поля покрыты: layers/K/n_samples/token_set)?
9. **Ограничения**: ≤150 строк реалистично для §2-§3 (оцени: 4 поля ×
   правила + AST + CLI + trackio-absent)? без numpy/torch — достаточно
   (re/ast/json/os — да)?
10. **Формат артефакта (TZ §4)**: все поля специфицированы;
    dump_json_atomic; machine r1; provenance — по образцу B6?

## Вывод
ФАЙЛ: `docs/dynamic/TZ_STRAYED_M1_REVIEW.md` (формат выше).
В конце stdout — `TZ_M1_REVIEW_DONE`.
Лимит: ≤20 tool-вызовов.
