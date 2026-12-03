Ты — внешний ревьюер кода в /home/survivor/work/prism. R3 = ПОДТВЕРЖДЕНИЕ пост-PASS правок
(после `VERDICT: PASS` раунда R2, a54386e9, были внесены 3 правки — кандидат на запуск пересмотрен).
Disk-only; модель НЕ грузить; в /data не ходить НИ ГРЕПОМ НИ ЧТЕНИЕМ (417G, убьёт окно).

## ОГРАНИЧЕНИЯ
- Сообщения ≤1500 симв.; файл писать ЧАСТЯМИ с начала (скелет после sha-гейта); tool-вызовов ≤ 12.
- Маркер `S11_R7_CODE_REVIEW_R3_DONE` — ТОЛЬКО последней строкой последнего write при VERDICT.
- CJK-грег после каждого write.

## Sha-гейт (раздел 0)
- Код: `experiments/_audit_checks/s11_v3_probe_r7.py` префикс `f703c1c32a3fb7a1`.
- ТЗ: `docs/TZ_S11_R7_GRAFT.md` `519f6a01386a814e510262c79e5e6cf9734b30179f579141b4dfebf08760fdf7`.

## Предмет (ровно три правки, diff a54386e9-объекта ac33857a → f703c1c3)
1. MINOR-1: `early_stop7` — G7_9 в setdefault-цикле, прямого затирания нет; трассируй оба места
   (~1692 и `early_stop7`): на полном пути к early_stop7 G7_9 уже стоит ok=None ⇒ no-op; подтверди
   или опровергни (файл:строки).
2. MINOR-2: ветка `P > P_CAP` — `ctx["P"] = P` до `early_stop7`; в `early_stop7` `p_trigger` для
   P_CAP; проверь, что нормальный путь `ctx.update(..., P=P, ...)` ниже не затирается и meta
   (`n_measure_positions`, `P_measured`, n_fwd_est_final) читает фактический P на обоих путях.
3. NOTE-2: logline «EARLY STOP (триггеры {bad})» — стадийной лжи нет.
4. Регресс: `--self-check` (71 PASS), `--reanalyze /tmp/s11_r7_smoke3_artifact.json
   --reanalyze-out /tmp/r3.json` (G7_8 ok=True, diff 0.0), pyflakes (0), CJK-грег кода.
5. Убедись, что ИНЫХ изменений, кроме трёх правок + комментариев, в diff нет
   (`git diff ac33857a-объект..f703c1c3` — сравни через `git diff HEAD~1 HEAD -- <файл>` допустимо,
   коммит 513a280).

## Вердикт
`VERDICT: PASS|REVISE` (PASS = три правки корректны, регресс чист, посторонних правок нет).
Файл: `docs/dynamic/S11_R7_CODE_REVIEW_R3.md`. Финальный ответ: путь, sha16, вердикт, маркер.
