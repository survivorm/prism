# V2 Re-verify (R2) — проверка фиксов после REVISE

Ты — внешний ревьюер. Проверяешь ТОЛЬКО применённые фиксы (см. «Резолюция» в
`docs/dynamic/STRAYED_V2_REVIEW.md`). Бюджет: ≤ 15 bash-команд. Результат — ФАЙЛ
`docs/dynamic/STRAYED_V2_REVIEW_R2.md` с `## VERDICT: PASS|REVISE|FAIL` и финальной строкой
`STRAYED_V2_R2_DONE` (и в выводе, и в файле).

## Проверки (каждая — exec-доказательство)

1. **Пути 4 строк** (`docs/strayed_experiments.md`): E-13 (строка ~711), E-38d (~1243), E-38g (~1878),
   E-39c_pre (~2037) — каждый цитируемый путь: (a) существует на диске, (b) `git ls-files` — tracked,
   (c) числа в строке = числам в JSON (json.load): E-38g — z (стр: −10.43; json: meta.observed.z),
   E-39c_pre — α* 0.00371/0.00555 (json: alpha_star.*.sig3), E-13 — machine r5 (json: meta).
2. **Старых путей ноль:** `grep -c "c6_exp38g_null.json\|c8_e13_e38d_null_ci.json\|results/exp39c_pre\.json\|−10.6σ" docs/strayed_experiments.md docs/dynamic/STRAYED_V1_AUDIT.md` = 0 0.
3. **e39a:** `git ls-files results/e39a_identity_note.json` не пусто; sha256 в git = sha256 на диске.
4. **V1-аудит:** таблица синхронизирована (те же 4 пути исправлены там же; `grep -n "exp38g_null_recalc.json\|exp13_e38d_null_ci.json\|exp39c_pre_recalc.json" docs/dynamic/STRAYED_V1_AUDIT.md`).
5. **CJK:** `grep -lP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]" docs/strayed_experiments.md docs/dynamic/STRAYED_V1_AUDIT.md docs/dynamic/STRAYED_V2_REVIEW.md docs/dynamic/STRAYED_V2_REVIEW_R2.md` = пусто.
6. **Счёт статусов:** `grep -c "Статус (итер. 2)" docs/strayed_experiments.md` = 47.

## Формат
`## Проверки` (6 PASS/FAIL + exec-вывод), `## MAJOR/MINOR/NIT`, `## NOTES`,
`## VERDICT: PASS|REVISE|FAIL`, финальная строка `STRAYED_V2_R2_DONE`.
PASS = все 6 зелёные. Только чтение + exec; файлы не править (кроме своего ревью-файла).
