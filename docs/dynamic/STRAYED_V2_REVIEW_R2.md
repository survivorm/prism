# STRAYED V2 — Re-verify (R2): проверка фиксов после REVISE

Ревьюер: внешний (prism-reviewer). Промт: `docs/dynamic/V2_reverify_r2_prompt.md`.
Скоуп: ТОЛЬКО применённые фиксы из «Резолюция» в `docs/dynamic/STRAYED_V2_REVIEW.md`
(M1–M3: 4 пути; N-1: −10.6σ → −10.43; m1: e39a в git; m2: machine-поля E-38g).
Бюджет ≤15 bash — использовано 11.

## Проверки

**1. Пути 4 строк — PASS.** (a)+(b) по всем 3 файлам-артефактам, (c) — числа:

```
== results/exp13_e38d_null_ci.json      DISK: EXISTS   git ls-files: 1
== results/exp38g_null_recalc.json      DISK: EXISTS   git ls-files: 1
== results/exp39c_pre_recalc.json       DISK: EXISTS   git ls-files: 1
```

- **E-13 (строка 711)**: `машина exp13_e38d_null_ci r5 · results/exp13_e38d_null_ci.json`
  = `json: meta.machine = "exp13_e38d_null_ci"`, `meta.machine_subrevision = "r5"` ✓.
- **E-38d (строка 1243)**: тот же файл + `машина exp13_e38d_null_ci r5 (shared с E-13)` ✓ (один артефакт на две строки — как и заявлено).
- **E-38g (строка 1878)**: `z = −10.43` = `json: meta.observed.z = -10.431549490315732` ✓ (округление до 2 зн.).
  Доп. сверка всех чисел строки с `results/exp38g_null_recalc.json` (json.load):
  mean 0.099523 = 0.0995229821…; sd 0.003827 = 0.0038274252…; q01 0.090832 = 0.0908324158…;
  порог 0.088041 = meta.threshold.mu3sigma 0.0880407065…; observed 0.0596 = meta.observed.value 0.0595970066…;
  gap 0.0284 = 0.08804071 − 0.05959701 = 0.02844370 ✓; `verdict = anti_correlated_at_mu3sigma` = «хвосты антикоррелированы» ✓.
  `meta.machine = exp38g_null_recalc / r2` — фикс m2 подтверждён: machine-поля ЕСТЬ (вложенные в `meta`).
- **E-39c_pre (строка 2037)**: `α* ≈ 0.00371 (линейно) / 0.00555 (сплайн)` =
  `json: alpha_star.linear.sig3 = 0.00371`, `alpha_star.spline.sig3 = 0.00555` ✓ (дословно).
  `kl_monotone_on_grid = false` ✓, нарушение 0.9→1.0 = `monotone_violations = [[0.9, 1.0]]` ✓;
  `meta.machine = exp39c_pre_recalc / r2` ✓.

**2. Старых путей ноль — PASS.**

```
$ grep -c "c6_exp38g_null.json\|c8_e13_e38d_null_ci.json\|results/exp39c_pre\.json\|−10.6σ" \
    docs/strayed_experiments.md docs/dynamic/STRAYED_V1_AUDIT.md
docs/strayed_experiments.md:0
docs/dynamic/STRAYED_V1_AUDIT.md:0
```
(Exit 1 = ноль совпадений, как и требовалось.) Фикс N-1 подтверждён: строка и таблица дают z = −10.43.
Примечание: в ЗАГОЛОВКЕ секции E-38g (~1878) осталось «−10.6 $\sigma$» — это постановка исходной
карточки (то, что опровергается строкой), литеральный паттерн «−10.6σ» не совпадает; см. NIT-2.

**3. e39a — PASS (с NIT-1).**

```
$ git ls-files results/e39a_identity_note.json
results/e39a_identity_note.json
$ git ls-files --stage results/e39a_identity_note.json
100644 e85f94060f5348160dce7eedb1d5cbb5e8301edf 0  results/e39a_identity_note.json
git(index) sha256: 3d7f0d20e6ce031c07fcf8cb14e46dba964c3f186fb23927c927166b98eb84d7
disk         sha256: 3d7f0d20e6ce031c07fcf8cb14e46dba964c3f186fb23927c927166b98eb84d7   ← совпадает
```
Файл force-added: `git status --porcelain` = `A ` (staged), индекс = worktree. Формулировка
проверки R2 («git ls-files не пусто; sha256 в git = sha256 на диске») исполнена — sha сверен по
index-blob. Файла ещё нет в HEAD (коммит pending, worktree dirty — V2 NOTES-3, вне скоупа) → NIT-1.

**4. V1-аудит — PASS.**

```
$ grep -n "exp38g_null_recalc.json\|exp13_e38d_null_ci.json\|exp39c_pre_recalc.json" docs/dynamic/STRAYED_V1_AUDIT.md
36: | E-13 | c | машина exp13_e38d_null_ci r5 · results/exp13_e38d_null_ci.json …
60: | E-38g | a | машина exp38g_null_recalc r2 · results/exp38g_null_recalc.json … z = −10.43 …
63: | E-39c_pre | c | машина exp39c_pre_recalc r2 · results/exp39c_pre_recalc.json (α* ≈ 0.00371/0.00555 …)
```
3 из 4 строк несёт новый путь + ту же машину; строка E-38d (строка 48) путь не дублирует —
«машина exp13_e38d_null_ci r5 (shared с E-13)», старый c8_-путь удалён (проверка 2 = 0) → NIT-3.
Таблица синхронизирована со статусными строками (машины, r-версии, z, α* — те же значения).

**5. CJK — PASS.**

```
$ grep -lP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]" \
    docs/strayed_experiments.md docs/dynamic/STRAYED_V1_AUDIT.md \
    docs/dynamic/STRAYED_V2_REVIEW.md docs/dynamic/STRAYED_V2_REVIEW_R2.md
(пусто, rc=1)
```

**6. Счёт статусов — PASS.**

```
$ grep -c "Статус (итер. 2)" docs/strayed_experiments.md
47
```

## MAJOR/MINOR/NIT

- MAJOR: нет.
- MINOR: нет.
- **NIT-1.** `results/e39a_identity_note.json` force-added в **индекс**, но не закоммичен
  (`HEAD:results/e39a_identity_note.json` — «not in HEAD»; porcelain `A `). Критерий R2
  (ls-files + sha-равенство) исполнён через index-blob; коммит — вместе с общим dirty worktree
  (V2 NOTES-3, вне скоупа R2). Где: results/e39a_identity_note.json. Чинить: включить в ближайший
  коммит ветки. Серьёзность: косметика (в рамках R2-критерия — PASS).
- **NIT-2.** Заголовок секции E-38g (docs/strayed_experiments.md ~1878) дословно:
  «наблюдённое 0.0596 лежит на −10.6 $\sigma$ от независимых случайных подпространств». Это
  формулировка исходной претензии (problem statement), которую строка статуса опровергает
  (z = −10.43); литеральный паттерн проверки «−10.6σ» не совпадает (в заголовке LaTeX-разрыв).
  Чинить (по желанию): пометить в заголовке «(→ −10.43)» или перефразировать. Серьёзность: косметика.
- **NIT-3.** Строка E-38d в таблице STRAYED_V1_AUDIT.md (строка 48) не содержит явного пути
  артефакта — только «shared с E-13». Старый битый путь удалён, машина указана; при желании —
  дописать `results/exp13_e38d_null_ci.json` для единообразия с соседними строками.
  Серьёзность: косметика.
- **NIT-4.** (перенесён из резолюции, подтверждён) В `results/exp38g_null_recalc.json`
  machine/machine_subrevision живут только в `meta` (top-level ключей нет; top-level =
  `meta, verdict, verdict_rule`). Для единообразия с другими машинами продублировать в top-level
  при следующем перепуске. Не блокер: claim строки «машина exp38g_null_recalc r2» подтверждён.

## NOTES

1. Все 4 зафиксированных в REVISE пути (M1–M3) исправлены в обоих местах (стратегия + V1-таблица);
   старые имена (`c6_exp38g_null.json`, `c8_e13_e38d_null_ci.json`, `results/exp39c_pre.json`)
   нигде не встречаются.
2. Falsification-запись N-1: z = −10.43 воспроизводится из артефакта: (mean − observed)/sd =
   (0.0995229821 − 0.0595970067)/0.0038274252 = 10.4315 → −10.43σ, метка «антикоррелированы»
   соответствует verdict-полю.
3. Резолюция m2 («false positive, machine в meta») подтверждена: `meta.machine = exp38g_null_recalc`,
   `meta.machine_subrevision = r2` присутствуют. (В V2-ревью было «только meta (experiment,
   script_sha256, git_head, sources)» — на момент R2 в meta полный набор machine-ключей;
   расхождение, вероятно, в артефакте до/после правки — не блокер, числа сходятся.)
4. Числа E-39c_pre сверены по `sig3` (0.00371/0.00555 — дословно совпадают); полные значения
   0.0037130594678311704 / 0.0055476373649120305.
5. Прочие статусные строки и D-плиты — вне скоупа R2 (см. V2 NOTES-3). Бюджет: 11/15 команд.

## VERDICT: PASS

Все 6 проверок R2 зелёные: 4 пути — существуют, tracked, числа = JSON; старые пути = 0 в обоих
файлах; e39a в git (index, sha = disk); V1-таблица синхронизирована; CJK = пусто; статусов = 47.
Фиксы M1–M3, N-1, m1 подтверждены exec-доказательствами; m2 — false positive, подтверждён.
Остатки — 4 NIT (косметика, не блокеры).

STRAYED_V2_R2_DONE
