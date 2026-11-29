# V2 — внешнее ревью артефактов и статусов итерации 2 (STRAYED), попытка 2 (сжатый скоуп)

Ты — внешний ревьюер. Проверяешь **артефакты и статусы**: числа — из файлов, вердикты — с машиной/нулём.
Результат — ФАЙЛ `docs/dynamic/STRAYED_V2_REVIEW.md` с `## VERDICT: PASS|REVISE|FAIL` и финальной строкой
`STRAYED_V2_DONE` (и в выводе, и в файле).

**ЖЁСТКИЙ БЮДЖЕТ: ≤ 45 bash-команд, ≤ 20 минут. Пиши ревью-файл ИНКРЕМЕНТНО: сначала заголовок +
каркас (`## Проверки`, пустые `## MAJOR/MINOR/NIT/NOTES`), потом дописывай по мере проверки.
Если до конца не хватило — дописать в NOTES «непроверено: <список>» и всё равно закончить с вердиктом
(неполное покрытие — MINOR, не таймаут).**

## Проверки (в этом порядке)

### 1. Статусные строки 23 новых записей в `docs/strayed_experiments.md`
Записи: E-0.1, E-2, E-3, E-8, E-4, E-6, E-13, E-28, E-29, E-34/E-30/E-30b, E-32r.2/3/3.1, E-32r.3 (2-я),
E-38c, E-38d, E-36, E-37, E-17, E-18, E-19, E-38g, E-39a, E-39c_pre, E-11a.
- **a-записи (7)**: E-0.1, E-4, E-6, E-34/E-30/E-30b, E-32r.2/3/3.1, E-38c, E-38g — для каждой:
  1 числа в строке сверить с артефактом (exec: `json.load`, сравнить 2–4 ключевых числа),
  2 machine/machine_subrevision в артефакте = строке, 3 вердикт-строка в артефакте совпадает.
- **b/c-записи**: spot-check 5 штук на выбор (например E-2, E-3, E-17, E-19, E-39c_pre) — то же, но
  по 1 числу.
- **честность формулировок**: 3 grep'а — (i) маркеры, объявленные в строках «сняты», в каноне
  (`docs/paper.md`, `docs/ref-exp.md`) отсутствуют; (ii) pending-маркеры из таблицы
  `docs/dynamic/STRAYED_V1_AUDIT.md` реально в каноне.

### 2. §9-команды (4 команды)
`bash tools/gate_all.sh` (RC=0), `.venv/bin/python tools/artifacts.py verify` (RC=0),
`grep -c "Статус (итер. 2)" docs/strayed_experiments.md` (=47),
`grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]" docs/strayed_experiments.md docs/dynamic/STRAYED_V1_AUDIT.md | wc -l` (=0),
null_registry: `jq 'keys | length' results/_audit_checks/null_registry.json` (≥6).

### 3. Спот-проверка машин (5):
Для E-6 (results/e6_nulls_power.json), E-38c (results/exp38c_gate_v2.json), E-19
(results/exp19_provenance.json), E-2 (results/e2_argmin_stability.json), E-3
(results/e3_scope_identity.json): `machine`/`machine_subrevision`/`script_sha256` в JSON;
`sha256sum` script_path (совпадает); артефакт в git (`git ls-files`).

### 4. CJK на RESULT-файлах итерации 2 (1 команда):
`grep -lP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]" docs/dynamic/STRAYED_*RESULT*.md docs/dynamic/STRAYED_V1_AUDIT.md | wc -l` (=0).

## Правила
- Только чтение + exec (python/grep/git). Файлы не править (кроме ревью-файла).
- Каждое расхождение числа = MAJOR. Сомнение → NOTES, не угадывать.
- Формат: `## Проверки` (нумерованный, PASS/FAIL + exec-доказательство), `## MAJOR`, `## MINOR`,
  `## NIT`, `## NOTES`, `## VERDICT: PASS|REVISE|FAIL`, финальная строка `STRAYED_V2_DONE`.
- PASS = 0 MAJOR; REVISE = есть MAJOR/MINOR несистемные; FAIL = системные.
