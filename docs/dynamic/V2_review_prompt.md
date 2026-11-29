# V2 — внешнее ревью артефактов и статусов итерации 2 (STRAYED)

Ты — внешний ревьюер. Проверяешь НЕ ТЗ, а **артефакты и статусы**: каждое число — из файла,
каждый вердикт — с машиной/ссылкой на нуль. Результат — ФАЙЛ `docs/dynamic/STRAYED_V2_REVIEW.md`
с `ВЕРДИКТ:` (PASS / REVISE / FAIL) и финальной строкой `STRAYED_V2_DONE` (и в выводе, и в файле).

## Что проверять

### 1. Статусные строки (23 новых) в `docs/strayed_experiments.md`
Записи: E-0.1, E-2, E-3, E-8, E-4, E-6, E-13, E-28, E-29, E-34/E-30/E-30b, E-32r.2/E-32r.3/E-32r.3.1,
E-32r.3 (вторая), E-38c, E-38d, E-36, E-37, E-17, E-18, E-19, E-38g, E-39a, E-39c_pre, E-11a.
Для КАЖДОЙ строки:
- **числа**: каждое число в строке сверить с артефактом/RESULT-файлом (exec: `json.load` + сравнение,
  не глазами). Артефакты: `results/e01_labels_F3F.json`, `results/e2_argmin_stability.json`,
  `results/e3_scope_identity.json`, `results/e6_nulls_power.json`, `results/_audit_checks/c8_e13_e38d_null_ci.json`,
  `results/e28_e29_angles_nulls.json`, `results/e30_pr_abs_recalc.json`, `results/exp32r_hc3_v2.json`,
  `results/exp32r3_quad_frac_recalc.json`, `results/exp38c_gate_v2.json`, `results/exp36_sentinel_medians.json`,
  `results/exp17_fd_gate_v2.json`, `results/exp19_provenance.json`, `results/_audit_checks/c6_exp38g_null.json`,
  `results/e39a_identity_note.json`, `results/exp11a_rank_recalc.json` (+ RESULT-файлы в `docs/dynamic/`).
- **машина/вердикт** (для a-записей): machine/machine_subrevision совпадает с артефактом
  (`provenance`/`machine`/`self_meta` в JSON); вердикт-строка в артефакте совпадает со строкой.
- **буква** (a/b/c): совпадает с TZ-триажем (`docs/dynamic/TZ_STRAYED_ITER2.md` или
  `docs/strayed_TZ.md` — найти таблицу триажа с колонкой a/b/c).
- **честность формулировок**: строка НЕ заявляет «снято из канона», если канон не правлен.
  Канон (`docs/paper.md`, `docs/ref-exp.md`) проверить grep'ом: маркеры, объявленные снятыми,
  реально отсутствуют; маркеры, заявленные pending, реально присутствуют.

### 2. V1-аудит `docs/dynamic/STRAYED_V1_AUDIT.md`
- 47 строк таблицы = 47 записей (сверить с `grep -c "Статус (итер. 2)"` в strayed_experiments.md).
- Результаты §9-команд воспроизводимы: `bash tools/gate_all.sh` (RC=0),
  `python tools/artifacts.py verify` (RC=0), null_registry ≥ 6, CJK-гейт на стрayed_experiments.md = 0.
- Таблица pending-правок: каждая строка — grep-аема (маркер реально в указанной строке канона).

### 3. Аудит-артефакты (машинные)
Спот-проверка (выборка ≥ 5 машин): `machine`/`machine_subrevision`/`script_sha256`/`seed` в
артефакте = тому, что написано в статусной строке; `provenance.sources` sha256 живы
(`sha256sum`); артефакт в git (`git ls-files`).

### 4. CJK + гигиена
`grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]"` на: strayed_experiments.md, STRAYED_V1_AUDIT.md,
все RESULT-файлы итерации 2 (A1–A6, B1–B8, C1–C9, M1, M3) → 0.

## Правила
- Только чтение файлов + exec-проверки (python/grep/git). Файлы НЕ править (кроме своего ревью-файла).
- Числа — только из артефактов/логов; каждое расхождение = MAJOR.
- Сомнение → STOP, записать в NOTES ревью, не угадывать.
- Формат ревью: `## Проверки` (нумерованный список с PASS/FAIL + доказательствами exec-вывода),
  `## MAJOR`, `## MINOR`, `## NIT`, `## NOTES`, `## VERDICT: PASS|REVISE|FAIL`, финальная строка `STRAYED_V2_DONE`.
- Вердикт: PASS = 0 MAJOR; REVISE = есть MAJOR/MINOR, но не системные; FAIL = системные дефекты.
