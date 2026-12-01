# AT8_5_AUDIT — дельта до ТЗ r2 и ревизия r3: отчёт (числа, не пересказ)

Файл-спутник к `docs/dynamic/AT8_5_AUDIT_CODE_REPORT.md` (отчёт исполнителя r1/r2).
Причина отдельного файла: **основной отчёт был усечён внешней записью** — mtime
`16:06:20`, размер 41 132 B, раздел «дельта до r2» (50 925 B) исчез, остался только маркер
`AT8_5_AUDIT_DELTA_DONE`; ревью R2a его уже не нашло и работало по §7. Текст раздела
восстановлен здесь в редакции r3 (с числами фактического прогона r3, не r2).

Объекты и sha256 на момент отчёта:

| объект | sha256 |
|---|---|
| `experiments/at8/AT8_5_audit.py` | `b341de54c62ce80a…` (2 950+ строк) |
| `experiments/_audit_checks/at8_5_audit_smoke.py` | `bc8f25fa6df4cfe7…` |
| `docs/dynamic/TZ_AT8_5_AUDIT.md` (r2 + запись r3 в §7) | `5d7ecf7955c83386…` |
| артефакт прогона `/tmp/at8_5_audit_r3/AT8_5_audit.json` | `dac2e6bc9721e917…` (514 396 B) |
| манифест `/tmp/at8_5_audit_r3/manifest.json` | см. `artifact_sha256` = `dac2e6bc…` |

Ревизия машины: `at8_5_audit-r2` / `machine_subrevision = r3`, trackio-имя `expAT8_5_audit_r3`.
Официальный прогон выполнен через `./run_one.sh at8_5_audit "python3 experiments/at8/AT8_5_audit.py"`:
артефакт `results/AT8/AT8_5_audit.json` (sha `36c82364284eebe8…`), манифест
`results/AT8/AT8_5_audit_manifest.json`, лог `logs/AT8/AT8_5_audit_run.log`, trackio
`expAT8_5_audit_r3`. Числа официального прогона: `wall_s = 10.7`, `peak_rss_mb = 334.23`,
8/8 тяжёлых гейтов PASS, `claim_tz_matches_committed = True` (стало возможным после коммита
ТЗ обеих машин `95f9c2b`: у AT8_5 и AT8_5b `matches_current = matches_committed = True`, по 4
закоммиченные версии ТЗ), метка и вердикт-дерево совпадают с прогоном в `/tmp`.

---

## 1. Почему r3: что нашли два внешних ревью

**`docs/dynamic/AT8_5_AUDIT_REVIEW_R2a.md` — VERDICT: PASS** (числа). Проверено независимо:
`median/AT8_5_abs` пересчитана из зонных `k/n` → `scipy.binomtest` → `AT8_5.holm` →
`holm_min = 0.0501708984375`, `decide → CE_NULL`; `matches_published` = 3 из 10
(`mean/AT8_5_abs`, `mean/AT8_5b_norm`, `winsor5/AT8_5b_norm`); провенанс ТЗ — верно.
Замечания PASS-уровня, которые стали правками r3:
1. `sil_null95` нельзя пересчитать из артефакта: `silhouette_null_matrix` — 3 скаляра по `k`,
   а сама 200-выборка не публиковалась (`numpy.percentile` от неё давал другое число).
2. То же для `bc_null95`/`centre_null`: `null_boot` публиковал только перцентили, 2000
   bootstrap-рисунков не писались.
3. `holm_min = 0.0501708984375` против α = 0.05 — запас 1.7e-4: переключение
   `CE_NULL ↔ CE_INCONSISTENT_ACROSS_DOSES` держится на этой грани (публикуется как ограничение).

**`docs/dynamic/AT8_5_AUDIT_REVIEW_R2b.md` — VERDICT: REVISE** (код). Проверено и исправлено:
- **Б1 (блокер, снят не кодом):** `experiments/at8/AT8_5.py` и `AT8_5b.py` модифицированы в рабочем
  дереве (`git status` → ` M`, `+45/−14`) правками линии r2.3/r4 (`SUBREV r2.2→r2.3` у AT8_5,
  `r3→r4` у AT8_5b) — это долг незакоммиченной работы, а не правки аудита; аудит их только
  импортирует. Снимается коммитом машин вместе с `docs/TZ_AT8_5.md` r2.3 (делается в этом же
  коммите).
- **М2 (мажор, реальный дефект правила):** `sum_h = Σ(v is True)`, поэтому шесть `None` дают
  `ΣH = 0` → метка `SINGLE_PHENOMENON`, т.е. содержательное утверждение «явления нет» при полном
  отсутствии вычислимых признаков. Исправлено в r3 (см. §2), смоук-кейс теперь проверяет
  `INCONCLUSIVE`.
- **Мёртвый код (AGENTS п.9):** `gate_zero` собирал адрес нарушения из переменных уже
  отработавшего цикла (мог указать не ту клетку) — исправлено; `gate_order` проверял
  тавтологию — исправлено, и при исправлении выяснилось, что корректное условие другое:
  нативный `geo` **не** отсортирован (`wiki_0…`, `chat_0…`), а строки матриц идут в
  `sorted(geo)`; `except OSError: pass` в cleanup `G_repro` заменён на лог; `**log_md5`
  разворачивался в корень артефакта с ключом `rule` и затирал смысл имени — переименовано в
  `md5_rule`.
- **Ошибка ревьюера:** «artifact top-level `peak_rss_mb = null` (мёртвое поле)» — ключа в корне
  артефакта нет (`'peak_rss_mb' in artifact == False`), ревьюер читал через `.get()`;
  память публикуется в `artifact.memory` (`291.57 MB`) и в манифесте. Проверено на диске.

---

## 2. Правки r3 (что именно изменилось)

| № | правка | проверка |
|---|---|---|
| Р1 | Правило H1–H6: при непустом `undefined_flags` → `INCONCLUSIVE` (вместо `SINGLE_PHENOMENON`); `ΣH ≥ 3 → MIXED` не менялось | смоук: `undefined=6 → INCONCLUSIVE`; опубликованный прогон `undefined_flags=[]` ⇒ метка та же `SINGLE_PHENOMENON` (ΣH=1) |
| Р2 | `G_order`: assert `docs == sorted(geo)` + `order.row_order_equals_sorted is True`; нативный порядок `geo` публикуется, проверкой не является | смоук: PASS-кейс + дизайн-кейс «несортированный порядок → AssertionError» |
| Р3 | `gate_zero`: offenders адресуют свою клетку (`tag/zname/n` собираются на месте) | смоук: `G_zero` PASS, свёртки summary/magnitude разделены |
| Р4 | Публикуются сырые нуль-выборки: `E2.null_ensembles.sil_null_sample` (200), `E5.null_boot.bc_null_sample` (2000), `centre_null_sample` (2000) | пересчёт из артефакта: p95 = `0.462606` / `0.872173` / `0.75` — совпало до последнего знака |
| Р5 | `SUBREV = "r3"`, trackio `expAT8_5_audit_r3` | смоук проверяет `machine_subrevision == M.SUBREV` |
| Р6 | `md5_rule` вместо `rule` в развёртке `**log_md5` (коллизия ключа) | артефакт r3: `md5_rule` есть, `rule` не занят md5-текстом |
| Р7 | Убраны 6 мёртвых параметров `cfg` (`magnitude_block`, `gate_order`, `gate_zero`, `gate_units_struct`, `gate_claim_script`, `claim_tz_provenance`) — AST-проверка: `unused args: []` | вызовы в коде и смоуке приведены; смоук 0 провалов |

Вердиктные правила и пороги (кроме случая `None`), зоны, свёртки, Holm, нули **не менялись** —
поэтому пересчёт r2→r3 на том же сторе даёт те же числа (сверено поле-в-поле в §3).

---

## 3. Числа прогона r3 (факт с диска, `/tmp/at8_5_audit_r3/`)

```
wall_s = 9.4  (r2: 16.4; разница — нагрузка хоста, не логика)
peak_rss_mb = 291.65  |  peak_rss_total_mb = 300.54  (resource.getrusage, КБ→МБ)
гейты: G_sha, G_units, G_units_struct, G_claim_script, G_repro, G_order, G_zero, G_nan — все True;
       all_hard_pass = True;  status = ok
артефакт: 514 396 B; log: 97 строк, log_md5 = 56670d09… (md5 на момент дампа; маркер DONE
          печатается после и в md5 не входит — правило опубликовано в `md5_rule`)
метка гетерогенности: SINGLE_PHENOMENON, ΣH = 1, undefined_flags = []
```

**Содержательные числа (совпадают с r2 1:1):**

- **E2:** `sil_max_raw = 0.4324 ≤ sil_null95 = 0.4626` ⇒ `best_k_raw = 2`, `best_k = 1`,
  `structure_accepted = false` — «двухкластерность» внутри нуля (основание H3).
- **E5:** `bc_effect = 0.9181 > bc_null95 = 0.8722` (запас 0.046), `frac_center = 0.8125 >
  centre_null = 0.75` ⇒ H5 = false.
- **Хвостовой свип:** `c_grid = [24,28,32,36,48]`, `rho_D1_sides_tail = 1.0000` (доза 16) —
  `¬z3` не артефакт границы `c`.
- **Вердикт-дерево по 5 знаковым свёрткам: `CHOICE-DEPENDENT` на обеих машинах.**
  `AT8_5_abs`: `mean → CE_INCONSISTENT_ACROSS_DOSES`, `median/trimmed10/winsor5/w_decay → CE_NULL`;
  `AT8_5b_norm`: `mean/winsor5 → CE_LOCALIZED_FINITE·UNDETERMINED`,
  `median/trimmed10/w_decay → CE_INCONSISTENT_ACROSS_DOSES·UNDETERMINED`.
  `matches_published`: `AT8_5` — 1 из 5 (`mean`), `AT8_5b` — 2 из 5 (`mean`, `winsor5`).
  Позитивный контроль — PASS во всех 10 клетках; Holm-семья пересчитана на каждую свёртку
  (12 и 24 теста).
- **Провенанс:** `claim_tz_matches_committed = false` — локальное ТЗ AT8_5 (`180f8e55…`) совпадает
  с claim-овским (`matches_current = true`), но ни одна из 3 закоммиченных версий не равна текущей.

**Смоук:** `checks_failed = 0`, маркер `AT8_5_AUDIT_SMOKE_DONE`, ~55 с; проверяет H1–H6 на
синтетике с известным ответом (ΣH=4 → MIXED, ΣH=0 → SINGLE, ΣH=2 → INCONCLUSIVE + next_step,
все `None` → INCONCLUSIVE), нуль E2 на чистом нуле (`k_best=1`), пересчёт p95 из
`sil_null_sample`, FAIL-ветки (`подменённый claim → RC=1 без DONE`, `G_nan → артефакт не записан`).

---

## 4. Что осталось за пределами (осознанно, не маскировка)

1. `mde`/мощность для ветки `CE_NULL` не считается — аудит отвечает «что можно утверждать при
   данных B=2000 / n=32», не «достаточна ли мощность».
2. Свёрток ровно пять; `CHOICE-DEPENDENT` значит «вердикт зависит от свёртки», а не «любая
   свёртка даст `CE_NULL`».
3. `G_repro` доказывает воспроизводимость чисел в дочернем процессе, а не семантику эстиманда
   (loop−text vs loop−fillerA, выравнивание `cut+9n+d−1`).
4. Прогон в `/tmp` (9.4 с, 291.65 MB) и официальный (`results/`, 10.7 с, 334.23 MB) отличаются
   только памятью/временем: числа метки и вердикт-дерева бит-идентичны (сверено).

AT8_5_AUDIT_DELTA_R3_DONE
