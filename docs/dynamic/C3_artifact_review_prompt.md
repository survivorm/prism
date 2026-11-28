# Ревью АРТЕФАКТА STRAYED C3 (корень α* и монотонность сетки KL(α))

Ты — внешний ревьюер. У тебя НЕТ памяти сессии. Все правды — на диске.
Время-бокс: ~20 мин. Пиши отчёт ФАЙЛОМ ПО МЕРЕ ПРОВЕРКИ (создай файл сразу).

## Объект
- Артефакт: /home/survivor/work/prism/results/exp39c_pre_recalc.json (сначала `sha256sum` — в шапку)
- Скрипт: /home/survivor/work/prism/experiments/_audit_checks/c3_alpha_star.py (sha256 — сверить с meta.script_sha256)
- Сводка: /home/survivor/work/prism/docs/dynamic/STRAYED_C3_RESULT.md (маркер C3_DONE в конце?)
- Лог: /tmp/exp39c_pre_recalc_r1.log (RUN_RC=0, C3_DONE)
- Источник: /home/survivor/work/prism/results/exp39c_pre_kl_surgery.json (tracked, be732ea; sha256 сверить с meta.source_sha256)

## Канон (сверить дословно)
- TZ: /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_C3.md (v1.1 — после фикса 3 MINOR + 3 NIT;
  R1-ревью: docs/dynamic/TZ_STRAYED_C3_REVIEW.md — PASS, «MINOR-1..3 — правки-однострочники до запуска
  (рекомендую R2-док правкой)» — проверь, что фиксы применились в TZ v1.1:
  MINOR-1 ключ kl_full_nats_per_token; MINOR-2 tracked + source_sha256; MINOR-3 «скрипт — новый файл»)
- Runbook C3: /home/survivor/work/prism/docs/dynamic/STRAYED_RUNBOOK.md (блок C3: «интерполяция
  корня между α=0 и 0.01 (линейная и сплайн, оба значения); kl_monotone_on_grid на всей сетке
  (ожидается false на 0.9→1.0); округление до 3 значащих; артефакт results/exp39c_pre_recalc.json:
  alpha_star, alpha_star_method, kl_monotone_on_grid, kl_grid, sources»)
- Карточка: /home/survivor/work/prism/docs/ref-exp.md (E-39c_pre, :1500–1523)
- Правила: /home/survivor/work/prism/AGENTS.md (p.6 интерпретационный гейт, p.10 машина)

## Что проверить (таблица 1..N, по строке: № | пункт | статус | что пересчитал/нашёл)
1. **Провенанс**: meta.script_sha256 = sha256 реального скрипта; meta.source_sha256 = sha256
   источника; git_head существует (git rev-parse); started_at/finished_at/status=ok;
   machine = exp39c_pre_recalc r1; sources полные; scipy_version = 1.18.0 (сверь с
   `.venv/bin/python -c "import scipy; print(scipy.__version__)"`).
2. **Корень α\*** (пересчитать САМ из источника): linear = 0.01 × 0.05 / kl_t1(0.01);
   spline = PCHIP по всем 11 точкам + brentq на [0, 0.01]. Ожидаемо: linear =
   0.0037130594678311704 (sig3 0.00371), spline = 0.0055476373649120305 (sig3 0.00555).
   Проверить sig3-округление (3 значащих, не 3 знака после запятой).
3. **kl_grid**: 11 пар = точные значения kl_t1 из источника (побайтово, без переокругления);
   алфавит/порядок: по возрастанию α.
4. **Монотонность**: kl_monotone_on_grid = false; monotone_violations = [[0.9, 1.0]] ровно
   (пересчитать по kl_grid); Δ = −0.027270 (6.754856586456299 → 6.72758674621582).
5. **gate_vs_grid_note**: цитата endpoint_note Дословно (сверь с источником) + уточнение
   «grid = V_new_perp path; gate = raw V_new»; gate.value = 6.314577102661133 =
   kl_full_nats_per_token.mean_real_tokens_t_ge_1 (cross-check).
6. **Схема vs runbook**: поля alpha_star, alpha_star_method, kl_monotone_on_grid, kl_grid,
   sources — все есть (top-level sources — runbook-поле); extra-поля (scipy_version,
   monotone_violations, gate_vs_grid_note, meta) — допустимы (самообъясняющая схема, p.10).
7. **Сводка**: шапка (script_sha, git head, машина); таблица сетки = kl_grid (11 строк);
   α* sig3 + full = артефакт; монотонность = false + нарушение; grid vs gate — цитата;
   интерпретация «α* — интерполяция ИЗМЕРЕННОЙ сетки, не новое измерение» (p.6);
   CJK-clean (grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]"); маркер C3_DONE последней
   строкой; «staged-изменений от C3: нет».
8. **TZ v1.1 фиксы (R1-ревью)**: MINOR-1 (ключ kl_full_nats_per_token в TZ §2/§6),
   MINOR-2 (tracked + source_sha256 в §1/§3), MINOR-3 (скрипт — новый файл, §3) —
   применились; NIT-1 (дубль sources — задокументирован как намеренный), NIT-2
   (kl(0) ровно 0.0 + tol 1e-12), NIT-3 (1500–1523).
9. **Машина (AGENTS p.10)**: store = источник (read-only; sha256 сверен; mtime источника
   2026-11-04 — до прогона); disk-only (лог: 1 c, без форвардов); без trackio по прецеденту
   (TZ C2/S2); артефакт gitignored (results/*.json) — зафиксировано в провенансе сводки.
10. **Интерпретационный гейт (AGENTS p.6)**: полные числа опубликованы (sig3 И full);
    вердикт карточки E-39c_pre (disjoint trade-off) — цитата, не новый claim;
    «~0.4–0.6 % ротации» — арифметика от sig3 (проверь: 0.00371 = 0.371 %, 0.00555 = 0.555 %
    — «~0.4–0.6 %» честно).
11. **Канон не тронут**: git status — свои файлы (TZ, ревью, промты, скрипт, сводка);
    docs/ref-exp.md и канон — без изменений.

## Критерии
- MAJOR = число ≠ источник/пересчёт; провенанс сломан; runbook-поле отсутствует;
  интерпретация за пределами карточки. MINOR = текст/край. NIT = косметика.
- Сомнение → STOP-страница с вопросом.

## Формат отчёта
Файл: /home/survivor/work/prism/docs/dynamic/C3_artifact_review.md
Шапка: sha256 артефакта + скрипта + источника, дата.
Таблица 1..11. Секция «Замечания» (MAJOR/MINOR/NIT, поимённо).
Строка «VERDICT: PASS | REVISE | FAIL».
ПОСЛЕДНЯЯ строка файла и stdout: C3_ARTIFACT_REVIEW_DONE
