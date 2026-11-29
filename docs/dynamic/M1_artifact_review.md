# АРТЕФАКТ-РЕВЬЮ STRAYED M1 (гейт CL3, machine `strayed_params_check` r1)

Ревьюер: prism-reviewer (внешний). Дата: 2026-11-30. Режим: только чтение +
exec (git/grep/python read-only), мутаций нет.

Объекты: `results/_audit_checks/params_check.json` (r1-артефакт),
`tools/strayed_params_check.py`, `docs/dynamic/STRAYED_M1_RESULT.md`,
TZ v1.1 `docs/dynamic/TZ_STRAYED_M1.md`, TZ-ревью `docs/dynamic/TZ_STRAYED_M1_REVIEW.md`.

## VERDICT: **PASS** (0 MAJOR / 0 MINOR / 3 NIT)

Все 13 пунктов TZ-ревью (1 MAJOR / 5 MINOR / 7 NIT) закрыты в TZ v1.1 и скрипте.
Числа артефакта замыкаются, spot-checks воспроизведены независимо, канон не тронут.
NIT'ы — документационные неточности без функционального влияния (см. «Замечания»).

## Чек-лист 1–11

1. **Машина/провенанс** — ✓.
   `machine=strayed_params_check`, `machine_subrevision=r1`;
   `script_sha256` артефакта = `386b209d2873…e486d3` = `sha256sum`
   `tools/strayed_params_check.py` на диске (exec: совпадение побайтово);
   `git_commit=ce8316c` = `git rev-parse --short HEAD` (exec: `ce8316c…06120`);
   `started_at 2026-11-29T22:08:11+0300 ≠ finished_at 22:08:12+0300` (duration 0.81 s);
   `device="cpu (disk-only)"`.
2. **Замыкание чисел** — ✓ (exec: Counter по (field,status) в артефакте).
   scanned=72 ✓, with_relevant_fields=57 ✓, len(checks)=107 ✓, mismatches=[] ✓
   (RC=0 согласован: скрипт возвращает 1 ⇔ mism>0), dead_param_candidates=[] ✓.
   Counter: K=42 inconclusive; n_samples=1 pass+35 inconclusive; layers=1 pass+28
   inconclusive; token_set=0 → **107 = 2 pass + 0 mismatch + 105 inconclusive** ✓
   (таблица сводки совпадает).
3. **MAJOR-1 закрыт** — ✓.
   Скрипт (exec grep, строки 41/44/48/61/120): observed-слои только по строгому
   `L(\d+)(?:->L?(\d+))?` и `(\d+)->(\d+)`; голый номер — только для declared
   (`strict_key=False`, строка 120); `layer_numbers` зовёт `strict_key=True`.
   TZ §2 — формулировка «Голые одиночные числовые ключи НЕ слои (MAJOR-1)».
   Артефакт: `e2_argmin_stability.json:layers` status=pass, actual [6,12,18,22,23] —
   без ложных 8/32/64/128. Exec-воспроизведение pre-fix правила `L?(\d+)`: observed
   = [6,8,12,18,22,23,32,64,128] (ключи `/per_k_layer` = 8/32/64/128 — значения K) —
   ложный mismatch, на котором бы сработал RC=1, подтверждён; после фикса его нет.
4. **MINOR-2 закрыт** — ✓.
   `ast_used()`: ровно 4 типа узлов — `ast.Name`(id), `ast.Attribute`(attr),
   `ast.keyword`(arg), `ast.Constant`(str из FIELDS) (read + grep).
   Артефакт: `e6_nulls_power.json:n_samples` ast_used=true,
   `e2_argmin_stability.json:layers` ast_used=true — пре-ревью кандидаты сняты;
   dead_param_candidates=[] (всего ast_used=true: 2, остальное 105 inconclusive —
   продюсерские скрипты не найдены по sha, что честно помечено).
5. **MINOR-3/4/5** — ✓.
   MINOR-3: TZ §6 «Run name без префикса expNN (MINOR-3, зафиксированное
   допущение)». MINOR-4: TZ §5 полный список зависимостей (json, ast, re, os, sys,
   time, argparse, hashlib + subprocess + tools/artifact_io.dump_json_atomic) —
   совпадает с фактическими импортами скрипта (exec grep: строки 9–19 +
   `from artifact_io import dump_json_atomic`). MINOR-5: `wc -l` = **261 ≤ 300** ✓.
6. **MINOR-6 (spot-checks, пересчёт вручную, exec)** — ✓.
   (a) `e2_argmin_stability.json` layers: declared [6,12,18,22,23]; observed по
   строгим L-ключам (рекурсия ≤4, логика скрипта зеркально воспроизведена) =
   [6,12,18,22,23] → pass ✓.
   (b) `exp01_coherence_v6.pinned.json` n_samples=8: n_docs/n_positions/n_draws =
   None/None/None, top-level list'ов нет вообще ({}), substring-list'ов (sample/
   doc/position) — нет → inconclusive ✓ (совпадает с артефактом).
   Бонус-проверка единственного n_samples pass: `exp6_kl_baseline.json` —
   `kl_final_per_sample` len=16 = declared 16 (fallback-substring; содержательно
   per-sample — совпадение не случайное, как заявлено в сводке) ✓.
7. **NIT-7/8/9/10/11** — ✓ (по TZ §0/§2/§5 и скрипту).
   NIT-7: token_set не-list (string) → inconclusive (TZ §2; на данных 3 из 57 —
   string, list-объявлений нет → строка 0/0/0 в таблице, объяснена в сводке).
   NIT-8: приоритет RC — в скрипте `return 2` (parse-ошибки >10%) проверяется ДО
   `mism` (строки ~183–186: errors-проверка до `mism = [...`).
   NIT-9: знаменатель RC=2 — все .json двух уровней: скрипт `len(files)` по
   `os.listdir(results)` + `os.listdir(results/_audit_checks)` (223+60 на момент
   прогона = 283; см. NIT-3 ниже про +1).
   NIT-10: K/k-политика — `check_k` принимает `k` нижнего регистра как фактическое
   (cands: K/k/n_positions/n_draws), AST считает только точный `K` (FIELDS, регистр
   точный) — согласовано с TZ §2.
   NIT-11: n_samples-приоритет — `check_n_samples`: (a) точные имена `n_docs/
   n_positions/n_draws` (int) → точные list'ы `samples/docs/positions` → (b)
   substring-fallback — точные имена первее substring ✓ (TZ §2 NIT-11).
8. **Trackio** — ✓ с пометкой (NIT-2).
   Артефакт — от r2-прогона: `script_sha256` артефакта = 386b209d… (финальный
   скрипт), started/finished 22:08:11–12 совпадает с r2 (22:08 МСК) из сводки.
   r1 «не засчитывается» — зафиксировано и в сводке («r1 — промежуточный прогон
   пре-ревью скриптом, не засчитывается»), и в TZ v1.1 §6. RC=0 r2-прогона
   выводимо из артефакта (mismatches=0 ⇔ RC=0 по логике скрипта).
   Сам trackio-run (`strayed_params_check_r2`, status ok, config revision r2 /
   model none) локально НЕ верифицируем: `.trackio/trackio.db` пуст (exec: 0
   таблиц), лог `/tmp/strayed_params_check_r2.log` не сохранился (tmpfs) — см. NIT-2.
9. **Скрипт-качество** — ✓.
   CJK-гейт: CJK-символов нет (exec grep по CJK-диапазонам: NO-CJK; кириллица —
   не CJK). Без numpy/torch (exec grep: упоминание только в docstring «без
   numpy/torch»; импорты — stdlib + artifact_io). `dump_json_atomic` — единственный
   writer (exec: 3 `open(` — все read-only: 'rb' строка 26, 'r' строки 90/197;
   запись только через `dump_json_atomic`). RC-логика 2→1→0 ✓ (п. 7, NIT-8).
10. **Канон не тронут** — ✓. `git status --short` по docs/paper.md, docs/ref-exp.md,
    docs/strayed_experiments.md, docs/strayed_TZ.md — пусто (exec).
11. **Сводка** — ✓.
    `M1_DONE` — последняя строка файла (read). Таблица 107 = 2/0/105 — совпадает с
    Counter артефакта (п. 2). «Строки для заказчика» — есть («Mismatch'ов нет —
    править params в артефактах нечего»; inconclusive не блокирует). Промежуточные
    прогоны зафиксированы (r1 21:54 — пре-ревью скрипт, не засчитывается; r2 22:08 —
    официальный). Git-блок/провенанс — есть (script_sha256, git_commit ce8316c,
    started/finished, log-указание).

## Закрытие TZ-ревью (13/13)

| # | Пункт | Статус |
|---|---|---|
| MAJOR-1 | layers: строгие L/стрелка, голые числа не слои | ✓ закрыт (TZ §2 + скрипт + артефакт e2 pass; pre-fix ложный observed воспроизведён exec) |
| MINOR-2 | AST: 4 типа узлов | ✓ закрыт (скрипт; e6_nulls_power/e2_argmin ast_used=true, dead=[]) |
| MINOR-3 | run name без expNN — допущение | ✓ закрыт (TZ §6) |
| MINOR-4 | зависимости полный список | ✓ закрыт (TZ §5 = фактические импорты) |
| MINOR-5 | лимит ≤300 строк | ✓ закрыт (TZ §5; wc -l = 261) |
| MINOR-6 | spot-checks конкретные | ✓ закрыт (TZ §8.3 = (a)/(b); воспроизведены вручную) |
| NIT-7 | token_set-тип | ✓ закрыт (TZ §2: не-list → inconclusive) |
| NIT-8 | RC-приоритет (RC=2 первым) | ✓ закрыт (TZ §5 + скрипт) |
| NIT-9 | знаменатель RC=2 = все файлы | ✓ закрыт (TZ §5 + скрипт len(files); см. NIT-3) |
| NIT-10 | K/k-политика | ✓ закрыт (TZ §2 + скрипт: actual принимает k, AST — точный K) |
| NIT-11 | n_samples: точные имена первее substring | ✓ закрыт (TZ §2 + порядок в check_n_samples) |
| NIT-12 | +K — отклонение от ранбука | ✓ закрыт (TZ §0 «Отклонение от ранбука (NIT-12)») |
| NIT-13 | --model none | ✓ закрыт (TZ §6; сводка: model none) |

## Замечания (NIT)

1. **NIT (косметика): started_at сводки расходится с артефактом на 1 s.** Где:
   «Провенанс» STRAYED_M1_RESULT.md — «started/finished: 2026-11-29T22:08:10+0300 /
   22:08:12+0300 (артефакт)». Что: в самом артефакте `started_at = 22:08:11`.
   Почему: неточная пересказ; на RC/числа не влияет. Чинить: поправить 22:08:10 →
   22:08:11 (или убрать точное время из сводки, оставив ссылку на артефакт). Серьёзность:
   косметика.
2. **NIT: trackio-run r2 не верифицируем с диска.** Где: сводка «trackio:
   strayed_params_check_r2 (status ok, rc 0, … model none)». Что: локальных записей
   нет — `.trackio/trackio.db` пуст (0 таблиц, exec), лог /tmp не сохранился (tmpfs),
   в сводке уже заявлено `log_md5=null`. Почему важно: статус/config r2 — внешнее
   утверждение, независимая проверка с диска невозможна; артефактная часть (sha
   386b209d…, время 22:08, rc 0 по mism=0, r1 «не засчитывается») — согласована.
   Чинить: при следующей возможности сверить run на trackio-сервере (revision r2,
   script_sha 386b209d…, model none) либо сохранить log в репо, а не в /tmp
   (ранбук-правило о /tmp: tmpfs 32G, логи теряются). Серьёзность: NIT (остаточный
   риск, не блокер: официальный артефакт от r2 подтверждён провенансом).
3. **NIT: знаменатель RC=2 «все 283» в TZ v1.1 — на момент r2-прогона их было 284.**
   Где: TZ §5 (NIT-9). Что: на момент r2 (22:08) в `results/_audit_checks/` уже
   лежал r1-артефакт `params_check.json` (r1 — 21:54, тот же --out-путь), т.е.
   `len(files)` = 223 + 61 = 284, а не 283 (283 — подсчёт TZ-ревью, до создания
   params_check.json; сейчас на диске 284 = 223+61, exec). Почему не важно: порог
   идентичен — 28/283=9.9% ≤ 10% < 29/283=10.2% и 28/284=9.9% ≤ 10% < 29/284=10.2%
   → RC=2 срабатывает при ≥29 ошибок в обоих случаях; parse-ошибок было 0.
   Чинить: в TZ §5 — «≈283 (все .json двух уровней; точное число на момент прогона)».
   Серьёзность: косметика. (Связанный остаточный риск: описание r1-прогона в
   сводке — «mismatches 0, dead 2» — неперепроверяемо: r1-артефакт перезаписан,
   /tmp-лог утерян; r1 в любом случае «не засчитывается».)

Позитивные подтверждения: pre-fix ложный observed [6,8,12,18,22,23,32,64,128] на
e2_argmin_stability воспроизведён exec (MAJOR-1 реально ловил ошибку); единственный
n_samples pass (exp6_kl_baseline, 16=16 через kl_final_per_sample) содержателен;
105 inconclusive — ожидаемо по CL3-политике (правила «фактического» покрывают только
top-level-источники; inconclusive в отчёт, не в RC).

## Прочее (контекст)
- Все 5 файлов объекта untracked (git status `??`) — коммит M1-набора в git ещё не
  сделан; git_commit ce8316c в провенансе — родительский HEAD на момент прогона.
  Для канона это не нарушение (чек-лист 10 пуст), но для полного провенанса
  артефакта желателен коммит tools/+results/_audit_checks/params_check.json.
- В git status много изменений параллельных сессий (AT-ветка) — вне скоупа M1.

M1_REVIEW_DONE
