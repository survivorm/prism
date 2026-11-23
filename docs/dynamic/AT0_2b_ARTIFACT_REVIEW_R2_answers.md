# AT0_2b ARTIFACT REVIEW R2 — ответы (round 4)

Ревью: docs/dynamic/AT0_2b_ARTIFACT_REVIEW_R2.md (внешний, 2026-11-17,
VERDICT: REVISE; P0×0, P1×2, P2×5; sha256 81b237ad…).
Патч r4: маркер + P2-строки + RUN_LOG-фикс (reorg) + decode_probe ok.
Клетки bit-identical к r3 (0 расхождений по 480 клеткам — пересчёт store r3↔r4).

## P1-1 — r3-артефакты закоммичены

Коммит: <COMMIT_SHA> (этот коммит). Состав (явные пути):
- `experiments/AT0_2b_ra_split.py` — r4-скрипт (sha256 = manifest.script_sha256, проверено
  после прогона);
- `results/AT0/AT0_2b_RA.json` (claim r4), `results/AT0/AT0_2b_manifest.json` (manifest r4,
  script_sha256 зафиксирован — «обновление» по формулировке ревью),
  `results/AT0/store/<r4-sha16>.json` (store r4 — впервые в git: store-файлы серии
  не коммитились ранее, коммит по пункту «скрипт + store + claim + manifest + log»);
- `logs/AT0/AT0_2b_run.log` — лог r4 (с маркером, P1-2);
- `docs/AT0_2b_review_r3_answers.md` — P2-3;
- `experiments/at0/AT0_1_accounting.py`, `experiments/at0/AT0_2_shape.py` — ROOT-фикс
  reorg (см. ниже, «Вне пунктов ревью»).

script_sha256: manifest.script_sha256 == claim.meta.script_sha256 == sha256 файла скрипта
(проверено программно post-run).

**Вне пунктов ревью (обнаружено при выполнении P1-1):** reorg-коммит d6ab76b перенёс
AT0-скрипты в experiments/at0/, но ROOT-вычисление `dirname(dirname(__file__))` осталось
двухуровневым ⇒ ROOT = experiments/ вместо repo root ⇒ `import AT0_1_accounting` падал
(experiments/prism/field.py не существует; данные results/e64/… не резолвятся). Фикс:
3 dirname в двух файлах, которые импортирует AT0_2b (AT0_1_accounting, AT0_2_shape).
Остальные 7 at0-скриптов (AT0_3..AT0_7, at06_v22_pinned) имеют тот же баг — НЕ чинили
(вне сцены AT0_2b; паралл. сессия работает с ними, их WIP — AT0_8_vtanp с хардкод-ROOT).
Также: reorg b1dbf0d перенёс tracked-логи results/→logs/, но RUN_LOG в скриптах не
обновлён — AT0_2b теперь пишет в tracked-путь `logs/AT0/AT0_2b_run.log` (одна строка).

## P1-2 — маркер AT0_2B_DONE

`logline("AT0_2B_DONE")` в конце main после «gates: ALL PASS», до записи лога
(строка <N> скрипта). Re-run (детерминированный, клетки не пересчитываются — проверено
bit-identical): маркер в конце tracked-лога (последняя строка logs/AT0/AT0_2b_run.log).

## P2 (косметика/провенанс)

1. **P2-1 (overlap): принято.** Строка `pools_partition` добавлена в claim.meta
   (claim-only — store не меняется, его sha-содержимое не трогать):
   «pools partition 96 = 37 + 43 + 16; pairwise ∅; n_eff-коррекция не требуется».
2. **P2-2 (multiplicity): принято.** summary.note: 15 pool×layer без Holm (per-cell p<0.05
   зафиксировано в пре-реге); ключевое утверждение loopy L1 38/41 робастно:
   P(X≥38 | Bin(41, 0.05)) = 3.34e-46 (per-cell binomial-тест — число ревьюера).
3. **P2-3 (478/478): принято.** docs/AT0_2b_review_r3_answers.md: «в 478/478
   present-клеток» → «в 876/876 present-клеток (478 all_96 + 213 loopy + 185 primary;
   r4 P2-3: «478/478» — только all_96)».
4. **P2-4 (decode_probe): устарело в пользу ok.** В r4-прогоне decode_probe сработал
   (shared venv восстановлен паралл. сессией): decode_probe_status = ok,
   provenance_limited = None, store.meta.decode_probe содержит фактический decode первого
   дока (chat_0: « theme version.\nThe theme version is…»). gates.note обновлён (r3:
   skipped — история; r4: ok). Провенанс-ограничение снято полностью.
5. **P2-5 (устаревшая премисса промпта): принято, действий не требует.** Коммиты
   14788e0/7f4d1c8 в репо отсутствуют, docs/TZ_AT0_2b.md не существует (ТЗ =
   docs/TZ_add_0-3.md §1.5 T0.2b). Фактическое влияние post-run изменений на числа —
   ноль (доказано ревью §3; подтверждено r4: клетки bit-identical).

## Числа r4 vs r3

- Клетки: 0/480 расхождений (json-сравнение store f339894ff5e71108 [r3] ↔ store r4).
- store meta (законные различия): decode_probe skipped→ok; decode_probe_status
  skipped→ok; provenance_limited content_sanity_skipped→None; env (py 3.13.14/np 2.5.2 →
  py 3.12.9/np 2.5.3 — venv-обновление паралл. сессии; клетки bit-identical через смену
  окружения — дополнительный детерминизм-пин); script_sha256 (r4-скрипт).
- Все числовые ключи claim (aggregates, gate_max, compensation, boot_ci) — без изменений.

## Итог

P1×2 закрыты (коммит + маркер), P2×5 закрыты/устарели. Пересчёт не требуется
(ревью §7: «После (1)+(2) — PASS без повторного пересчёта»).

ANSWERS_DONE
