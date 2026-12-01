# Отчёт исполнителя: код аудита AT8_5_AUDIT доведён до ТЗ r2 (пункты B1–B4 ревью r1 + 8 уточнений)

**Вход:** `docs/dynamic/TZ_AT8_5_AUDIT.md` — «Версия: r2 (02.12.2026)», sha256
`ab42b19815a124709e2d2525c8bec61695f10529346ffa5369170af6e1f2d26b` (не изменялся);
`docs/dynamic/TZ_AT8_5_AUDIT_REVIEW_R1.md`, sha256
`a03b222a654449920ec92f76bcc208529d2305fcc9d4b640a48d699a2df4903f`, `VERDICT: REVISE`
(B1–B4 + 8 уточнений), финальный маркер `TZ_AUDIT_REVIEW_R1_DONE` в файле есть (проверено grep'ом,
файл читался с диска, а не из чата — AGENTS п.8).

**Выход (финальная ревизия этого раунда):**

```
$ sha256sum experiments/at8/AT8_5_audit.py experiments/_audit_checks/at8_5_audit_smoke.py
ae6befb80c66c4abd17ebe456c59d3932dea6e2275bedfa66d9816670cba9fef  experiments/at8/AT8_5_audit.py      # 2923 строки
7f01ff5b0f800134ffb26364f9e1b1d82182966729f7e121cdd35953df694563  experiments/_audit_checks/at8_5_audit_smoke.py   # 1035 строк

$ .venv/bin/python -c "import ast
for f in ('experiments/at8/AT8_5_audit.py','experiments/_audit_checks/at8_5_audit_smoke.py'): ast.parse(open(f).read())
print('ast.parse OK: оба файла')"
ast.parse OK: оба файла
```

`pyflakes` по обоим файлам — 0 замечаний; `bash tools/gate_all.sh` → `rc=0` (G1/G2/G6: только
прежние чужие предупреждения, моих файлов в списке нет); CJK-гейт по двум файлам текущей правки —
`grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]"` → пусто. Машина: `at8_5_audit-r2`,
`machine_subrevision=r2`, trackio-run `expAT8_5_audit_r2`.

### Что НЕ тронуто и почему это проверяемо

* **`results/AT8/AT8_5_audit*.json` не создан**: `ls results/AT8/ | grep -ci audit` → `0`.
  Все прогоны шли с явным переназначением путей: `main(out="/tmp/…/AT8_5_audit.json",
  manifest=…, log=…)` (смоук — `/tmp/at8_5_audit_smoke/…`, пробный прогон —
  `/tmp/at8_5_audit_probe_FINAL/…`), `TRACKIO_DIR` в обоих случаях указывал в `/tmp`, поэтому
  боевая БД `.trackio/` тоже не тронута.
* **Машины не правились**: `experiments/at8/AT8_5.py`, `AT8_5b.py`, их ТЗ и сторы. (Их mtime —
  15:12, правка другого воркера в параллель; я в них не записывал.) На момент прогона это
  проверяется числами: `G_claim_script: PASS AT8_5:True (16e19b4b… vs 16e19b4b…)
  AT8_5b:True (a23c50fe… vs a23c50fe…)` — `claim.script_sha256 == sha текущего файла машины,
  с которого реально считается аудит`.
* **Сторы не перепускались**: аудит disk-only, читает `results/AT8/AT8_3_LOCALIZATION_store.json`
  (`0c9e73099d74d927…`, 75.7 MB) и `results/AT8/AT8_4_store.json` (`1278d40bab386e84…`, 5.7 MB);
  `G_sha` сверяет их с `store_sha256` обоих опубликованных claim.
* **Не коммитил** (`git status` показывает мои файлы как изменённые, новых коммитов нет).

---

## 1. Таблица 15 обязательных маркеров r2 (проверено grep'ом, не глазами)

`код` — `grep -c -- "<маркер>" experiments/at8/AT8_5_audit.py`;
`артефакт` — `grep -o -- "<маркер>" /tmp/at8_5_audit_probe_FINAL/AT8_5_audit.json | wc -l`
(пробный прогон финального кода в `/tmp`, **не** официальный артефакт);
`смоук` — `grep -c -- … experiments/_audit_checks/at8_5_audit_smoke.py`.

| # | маркер | код | артефакт | смоук |
|---|---|---|---|---|
| 1 | `G_units_struct` | 5 | 1 | 10 |
| 2 | `tail_sweep` | 3 | 1 | 4 |
| 3 | `c_grid` | 10 | 11 | 9 |
| 4 | `p_D1_persign` | 7 | 434 | 9 |
| 5 | `degenerate` | 20 | 99 | 14 |
| 6 | `rho_D1_sides` | 10 | 6 | 10 |
| 7 | `w_decay` | 5 | 47 | 11 |
| 8 | `winsor5` | 6 | 47 | 5 |
| 9 | `decide_verdict` | 9 | 10 | 11 |
| 10 | `null_ensembles` | 10 | 5 | 9 |
| 11 | `sil_null95` | 24 | 15 | 26 |
| 12 | `bc_null95` | 11 | 5 | 17 |
| 13 | `SINGLE_PHENOMENON` | 9 | 21 | 4 |
| 14 | `subprocess` (G_repro в дочернем процессе) | 6 | — (`command`/`recomputed_from`) | 1 |
| 15 | `claim_tz_matches_committed` | 6 | 3 | 6 |
| + | `log_md5` | 8 | 1 | 7 |
| + | `peak_rss_mb` | 7 | 1 | 10 |
| + | `list(geo) == sorted(geo)` | 2 | — (правило гейта) | 1 |
| + | `tr = trackio.init` | 2 | — (трекер) | 1 |
| + | `logline(f"B:` | 4 | — (лог) | — (проверка строк `B:` в логе) |

Все 15 обязательных — `> 0` и в коде, и в артефакте, и в смоуке. `subprocess`/`list(geo)…`/
`tr = trackio.init`/`logline(f"B:` по своей природе не могут попасть в JSON (это механизм, а не
метрика) — вместо них в артефакте лежат их следы: `gates.G_repro.command` содержит
`--repro-child`, `gates.G_order.rule` — формулировка `list(geo) == sorted(geo)`,
`trackio_run`/`status` — результат работы трекера, строки `B:` — в логе (смоук проверяет
наличие строк `A:`…`G:`).

---

## 2. Что добавлено/изменено против r1 (пункт → файл:строка → чем закрыто)

### B1/A2 — структурный инвентарь различий приборов + `G_units_struct`

* `STRUCTURAL_DIFFS` (`AT8_5_audit.py:749`) — 12 заявленных пунктов A2 (observable,
  normalization, reference, zones, flat_windows_min_cons, d_star_window_vs_tz, holm_families,
  seam_decay_p_rule, estimands, report_channels, two_part_only,
  normalization_null_and_control). Каждый пункт = строка ТЗ + **сниппет кода** каждой машины +
  `expect: present|absent` + `script_sha256` файла той ревизии, что зафиксирована в claim.
* `build_structural_diffs()` (`:849`) собирает 12 строк × 2 проверки (по машине), подставляя
  sha из claim'а; `units_data_diffs()` (`:866`) добавляет числовые различия: объём доков/доменов,
  размеры Holm-семей (12 vs 24), мощность (16 vs 32 документа), S3-несовпадения.
* `gate_units_struct()` (`:2379`) — **жёсткий** гейт: (а) сниппет реально найден в файле машины
  (regex или подстрока), (б) `script_sha256` файла == sha из claim (другая ревизия = FAIL),
  (в) опубликованные строки == пересчитанным (публикацию нельзя подправить постфактум).
  В прогоне: `G_units_struct: PASS (строк 24: сниппет не найден 0, sha не совпал 0, публикация 0)`.
  Ветки FAIL покрыты: подмена опубликованной строки → `n_published_failed≥1`; отсутствующий
  сниппет → `n_hit_failed=1`; нарушенный `expect=absent` (в `AT8_5.py` есть `def decide(`, а по ТЗ
  порога нет) → FAIL; подмена sha → `n_sha_failed=12`.
  Смоук: 4 строки `[PASS] G_units_struct …` + `[PASS] G_units_struct: сниппеты покрывают строки ТЗ §2A2 (…)`.

### B2 — сетки шва/хвоста и согласованность сторон

* `B_EDGES = (1,2,…,24,31,32)` (`:62`) — добавлены 31 и 32 (уточ. ТЗ); `DEGENERATE_B = (1,)`
  (`:63`) — клетка `b=1` публикуется с `degenerate=true`, и `summarize` **исключает** её из метки
  шва (`n_b_degenerate_excluded`), отдельно публикуя метку по всей сетке (`seam_all_b`).
* `C_GRID = (24,28,32,36,48)` (`:64`) + `block_B(..., c_grid=…)` (`:1010`): свип **хвостовой**
  границы, окно `[c, c_window_hi=96]`, в `zone_sweep.tail_sweep` (правило + сетка) и в
  `sides[tag].tails[c]`; клетка хвоста = `tail + head + D1 + p_D1 + p_D1_persign`.
* `p_D1` (агрегатный sign-flip по `A5.seam_decay_test`, тот же сид, что у машины) и
  `p_D1_persign` (знаковый тест по per-doc Δ1) публикуются **рядом**; в метки и в `summary`
  входит только `p_D1`, `p_D1_persign` — справочный (434 вхождения в артефакте).
* `rho_D1_sides` — Спирмен между рядами `D1(b)` двух сторон (per-dose) + `rho_D1_sides_tail`
  по хвостовым клеткам (`:1101-1109`). В пробном прогоне `rho_D1_sides(n2)=0.7033`,
  `n_b_used=13` невырожденных границ.
* Смоук: `[PASS] block_B: b=1 помечена degenerate…`, `[PASS] block_B: сетка r2 включает 31 и 32…`,
  `[PASS] block_B: p_D1 (агрегат) и p_D1_persign (per-doc) опубликованы рядом :: D1=0.2193
  p_D1=0.3035 p_D1_persign=0.03125`, `[PASS] block_B: tail_sweep по c_grid=[24,28,32,36,48]…`,
  `[PASS] block_B: rho_D1_sides …`, `[PASS] block_B: c_grid=() даёт пустой tail_sweep (нужно для
  G_repro-ребёнка)`, `[PASS] summarize: вырожденная клетка b=1 исключена из метки шва…`.

### B3 — знаковый канал свёрток, magnitude отдельно, вердикт по каждой свёртке

* `SIGN_AGGS = ("mean","median","trimmed10","winsor5","w_decay")` (`:310`),
  `AGGS_MAGNITUDE = ("mean_abs",)` (`:311`). `w_decay` = Σ w_d x_d / Σ w_d, w_d = 1/(1+d)
  (нормированные веса, `d` — позиция от границы зоны); проверено эталоном:
  `[PASS] w_decay = Σ w_d x_d / Σ w_d, w_d = 1/(1+d) (нормированные веса) :: 1.920000 = 1.920000`.
* `magnitude_block()` (`:576`) — канал `mean_abs` **без** знакового теста и без θ: публикуется
  `mean|Δ|` против `p95|null|` и флаг `exceed_null_p95`; в `summary`, в метки и в
  `verdict_tree` magnitude не попадает, за этим стоит гейт `G_zero` (`:2341`, в `HARD_GATES`):
  он перечитывает `summary.agg_sweep[*].aggs_used` и `verdict_tree.matrix` и падает, если туда
  затесалась magnitude-свёртка. В прогоне: `G_zero: PASS (свёртки в summary=['mean','median',
  'trimmed10','w_decay','winsor5'], magnitude=['mean_abs'], нарушений 0)`; смоук подсаживает
  `mean_abs` в метку и в дерево → `n_offenders=2`.
* Дегенераты свёрток считаются числами, а не объявляются текстом: `trimmed10 ≡ mean` на зонах,
  где `floor(0.10·L)=0` (Z1 5b = 8 позиций, Z1 AT8_5 = 4), публикуется в
  `degenerate_aliases` + `max_abs_diff`; смоук: `[PASS] block_C: дегенерат trimmed10≡mean на Z1 из
  4 позиций опубликован явно`.
* Bootstrap-CI по докам (`§2C.4`) — только у `mean/median`, `B = A5.N_BOOT = 10000`,
  `seed = BOOT_CI_SEED = 0`, считается **функцией машины** `A5.boot_ci` (та же статистика):
  `[PASS] block_C: bootstrap-CI для mean/median (§2C.4, B=N_BOOT, seed 0) :: CI=[-0.2200,0.3165]`.
* `decide()/decide_A()` по каждой свёртке: `res_b_from_mats` (`:1189`) и `res_5_from_mats`
  (`:1264`) пересобирают из матриц аудита структуру `res`, которую машины подают в `B5.decide` /
  `A5.decide` (свои зоны/дозы/Holm-семья варианта), `decide_verdict()` (`:1324`) вызывает
  **машинное** решение, `verdict_by_convolution()` (`:1359`) собирает матрицу
  «свёртка × сторона» с `holm_family_size` варианта (в проде 5b = 24 = 4 дозы × 3 зоны × 2
  гейта, 5 = 12) и метку `ROBUST/CHOICE-DEPENDENT` по дереву. Если `res` не восстанавливается,
  публикуется `verdict=None` + `unavailable_reason` (не подмена):
  `[PASS] decide_verdict: неполный res → verdict=None + причина (не подмена)`.
  Пробный прогон: `mean → CE_INCONSISTENT_ACROSS_DOSES` (5) и `CE_LOCALIZED_FINITE·UNDETERMINED`
  (5b), остальные 4 свёртки → `CE_NULL` / `CE_INCONSISTENT_ACROSS_DOSES·UNDETERMINED`; обе
  стороны помечены `CHOICE-DEPENDENT` (2 различных вердикта из 5 свёрток).

### B4 — нуль-калибровка E2 и E5

* `NULL_SEED = 12345` (`:58`) — отдельный сид для нуль-калибровок (не путать с `SEED` перестановок).
* E2: `null_ensemble_calibration()` (`:506`, вызов в `block_E:1758`) — `N_NULL_ENSEMBLES = 200`
  (`:74`) bootstrap-ансамблей из строк **той же** нуль-матрицы (тот же объём доков, та же длина
  профиля), для каждого — `cluster_pipeline` → `sil_null95` по `k` (публикуется и общий, и
  `sil_null95_by_k`, и доля дублей в ансамбле). `k_best` принимается только если
  `sil_max > sil_null95`; иначе `best_k=1` и `structure_accepted=false`. В проде это и есть то,
  что перевернуло r1-вывод: `sil_max=0.4324 ≤ sil_null95=0.4626` (200 ансамблей, seed 12345) →
  `best_k_raw=2`, но `best_k=1`, `H2=False`. Смоук: чистый шум (`[PASS] чистый шум: sil(k_best) ≤
  sil_null95 ⇒ k_best=1`), принятая структура на двух чистых формах (`[PASS] block_E: sil >
  sil_null95 ⇒ k_best≥2, кластеры + form-тест пары, H2=True`), детерминизм сида
  (`[PASS] нулевой ансамбль детерминирован (NULL_SEED)`).
* E5: `e5_null_calibration()` (`:549`, вызов `:1836`) — `E5_NULL_BOOT = 2000` bootstrap-нулей из
  нуль-вектора той же дозы/зоны → `bc_null95` и `centre_null` (порог BC теперь сравнивается не с
  теоретической константой в вакууме, а с нулём; `bc_null_reference_theoretical=5/9` остался
  рядом как справка). В проде: `BC=0.9181` при `bc_null95=0.8722` и `frac_center=0.8125` при
  `centre_null=0.75` → H5 не срабатывает (в r1 тот же BC читался бы как «смесь»).

### H1–H6 — правило «одно явление или несколько»

* Пороги — константы модуля (`:77-85`): `H1_ALPHA=0.05`, `H3_RHO_MAX=0.20`, `H4_RHO_MAX=0.20`,
  `H5_BC_MIN=0.555`, `H5_CENTRE_MAX=0.25`, `H6_ALL_NEG_MAX=0.80`, `H6_FEW_NEG_MIN=0.20`,
  `SUM_H_MIXED_MIN=3`, `SUM_H_SINGLE_MAX=1` (формулировки H2 — `sil(k_best) > sil_null95`).
* `heterogeneity_flags()` (`:1599`) возвращает `flags{H1..H6}` (True/False/**None**, если
  наблюдаема неопределима — тогда флаг идёт в `undefined_flags`, молчаливого False нет), `sum_h`,
  `phenomenon_label ∈ {SINGLE_PHENOMENON, MIXED, INCONCLUSIVE}`, `phenomenon_rule` (текст правила
  целиком, публикуется и в `rules.heterogeneity` артефакта), `next_step` + `budget_s`
  (Q-CLOSURE: INCONCLUSIVE несёт долг, а не молчание).
* Пробный прогон: `{'H1': False, 'H2': False, 'H3': True, 'H4': False, 'H5': False, 'H6': False}`,
  `ΣH=1 → SINGLE_PHENOMENON`. Смоук покрывает все три ветки правила (`ΣH=4 → MIXED`, `ΣH=0 →
  SINGLE_PHENOMENON`, `ΣH=2 → INCONCLUSIVE + next_step + budget`), гейт H5 по `bc_null95`
  в обе стороны и ветку неопределимых флагов.

### §4/§5 — провенанс и память

* `log_md5` (+ `log_bytes`, `log_lines`) — `_log_md5()` (`:2687`) с явным `rule`: хэш снимается на
  момент сериализации артефакта, поэтому строки `artifact →`/`AT8_5_AUDIT_DONE` в него не входят
  (иначе published-md5 был бы недостижим); поле дублируется в манифесте.
* `peak_rss_mb()` (`:2490`) — `getrusage` SELF/CHILDREN (дитя G_repro учитывается), публикуется в
  `artifact.memory.*` и `manifest.peak_rss_mb`.
* `claim_tz_provenance()` (`:2446`) — для обеих машин: sha ТЗ из claim, sha ТЗ на диске,
  `matches_current`, `matches_committed` (перебор всех коммитированных версий файла через
  `git log`+`git show`), `n_committed_versions`, `git_error`; агрегат
  `claim_tz_matches_committed` (bool) — в артефакте и манифесте. В текущем состоянии
  **числами зафиксировано**: `claim_tz_matches_committed=False`, при этом
  `matches_current=True` и `matches_committed=False` (версий в git 3) — то есть опубликованные
  claim'и соответствуют ТЗ **на диске**, но этот текст ТЗ не закоммичен. Это именно тот случай,
  ради которого пункт добавлен; он публикуется, а не замалчивается.
* `gate_claim_script()` (`:2426`) — `claim.script_sha256 == sha текущего файла машины`; в
  `HARD_GATES`; в проде PASS, в смоуке проверена FAIL-ветка (подменённый sha).
* В `inputs` артефакта лежат sha: сторы (2), claim'и (2), **код машин** (2), **ТЗ машин** (2),
  ТЗ аудита, сам скрипт аудита.

### G_repro — пересчёт в дочернем процессе (`subprocess`)

* `gate_repro()` (`:2245`) запускает `subprocess.run([sys.executable, __file__, "--repro-child",
  <tmp.json>, str(repro_b)])`; ребёнок (`repro_child_main`, `:2297`) заново читает оба стора,
  заново собирает матрицы и пересчитывает `block_B` на `b=cfg.repro_b=4` (без свипа хвоста),
  пишет свой JSON и печатает маркер `REPRO_CHILD_DONE`. Родитель сравнивает своё поддерево с
  детским побитово (`deep_diff`) и публикует `child_rc`, `child_marker`, `child_elapsed_s`,
  `command`, `n_compared_numbers`, `n_mismatch`.
* В проде: `G_repro: PASS (дочерний процесс, b=4, rc=0, маркер=True, 2.2 с, чисел 254,
  расхождений 0)`; смоук отдельно требует `--repro-child` в `command` и `child_marker is True`
  (`[PASS] main() PASS: G_repro считает в ДОЧЕРНЕМ процессе (subprocess + маркер)`).
  Роль r1-версии (вторичный вызов в том же процессе на тех же объектах) исключена: в `main()`
  больше нет второго вызова `block_B` вне ребёнка.

### G_order — порядок строк матриц

* `_order_info()` (`:662`) ставит ассерты при сборке (`docs == sorted(docs)`, ничего не потеряно
  при `_reorder`) и публикует нативный порядок стора; `gate_order()` (`:2316`) проверяет
  буквально `list(geo) == sorted(geo)` на порядке строк обеих сторон и публикует
  `rows_sorted/geo_sorted/native_order_sorted/n_out_of_place_native/n_rows/first_rows`.
* В проде нативный порядок стора **не** отсортирован (`native_sorted=False`, «из места 16 из 16»
  у AT8_3 и «32 из 32» у AT8_4) — без `_reorder` блоки E/F индексировали бы строки не теми
  именами; после пересборки rows_sorted=True с обеих сторон. Смоук покрывает и PASS, и
  designed-FAIL (`AssertionError: AT8_5_abs: geo не отсортирован`), и привязку строк
  (`[PASS] _reorder: строки матриц привязаны к sorted(docs) …`).

### trackio и лог

* `init_trackio()` (`:133`) — **`tr = trackio.init(...)`** (объект Run, не модуль), config:
  `device/model/log/md5/revision=r2/script_sha/seed/null_seed`; run `expAT8_5_audit_r2`
  (ревизия в имени — требование AGENTS); `tstage()` — точки `A_units, B_zone_sweep, C_agg_sweep,
  D_weights, E_heterogeneity, F_threshold_stability, G_summary` + `load/gates_inputs/gate_repro/
  gates_blocks`; `finish_trackio(tr, status)` — в `finally`, `status ∈ {ok, gate_fail, crash}`,
  `step` = wall-секунды. Смоук проверяет, что `init_trackio()` возвращает объект с `.log`
  (`type=Run`), иначе трекер был бы тихим no-op'ом.
* Лог: строки `A:`…`G:` с ключевыми числами каждого блока (значимые границы b/c, θ, p, p_D1,
  p_D1_persign, ρ, BC/bc_null95, флаги H, `d*` против claim, число сверток в G_zero) + строки
  гейтов + финал `wall=… peak_rss_mb=… AT8_5_AUDIT_DONE`. Смоук требует presence каждой из
  `A:`, `B:`, `C:`, `D:`, `E:`, `F:`, `G:`.

---

## 3. Смоук (обязательный прогон перед запуском)

```bash
cd /home/survivor/work/prism
setsid nohup ./run_one.sh at8_5_audit_smoke \
  "python3 experiments/_audit_checks/at8_5_audit_smoke.py" < /dev/null &
```

Итог финального кода (`/tmp/at8_5_smoke_logs/smoke_FINAL.log`):

```
checks_failed=0 []
AT8_5_AUDIT_SMOKE_DONE
RUN_RC=0
$ grep -c "^\[PASS\]" … → 140 ;  grep -c "^\[FAIL\]" … → 0
$ /usr/bin/time -v → Elapsed 0:43.77, Maximum resident set size 314996 KB (≈308 MB)
```

Структура: `part1` (`:119`) — аналитика (per_doc/sign_test/stat_block/θ-parity/magnitude-канал/
свёртки/силуэт/векторизованный Спирмен/нуль-ансамбли/E5-нуль/BC); `part2` (`:267`) — блоки B, C,
нормировки D, E + правило H на синтетике с заведомо известным ответом; `part3` (`:568`) —
сводка+`G_zero`, все новые гейты, **три прогона `main()` на реальных сторах** (PASS,
FAIL-claim, planted-`G_nan`) и трекер-пробник; дамп синтетического артефакта через
`dump_json_atomic(allow_nan=False)` + строгий парсер.

Ключевые строки (дословно, из `smoke_FINAL.log`):

```
[PASS] magnitude-канал: mean|Δ| против p95 нуля, БЕЗ p и θ :: 2.5 vs p95=1.9249999999999998
[PASS] знаковый канал = mean/median/trimmed10/winsor5/w_decay (ТЗ §2C.1) :: …
[PASS] spearman_profile_matrix == поштучный rho_safe (векторизация не врёт) :: max|Δ|=0.00e+00
[PASS] null_ensembles (E2): 200 ансамблей, sil_null95 опубликован :: sil_null95=0.4513 by_k={'2': 0.3817, '3': 0.3867, '4': 0.4487} dups=8.71
[PASS] чистый шум: sil(k_best) ≤ sil_null95 ⇒ k_best=1 :: sil_max(шум)=0.2165 ≤ sil_null95=0.4513
[PASS] e5 нуль-калибровка: bc_null95 и centre_null (bootstrap, NULL_SEED) :: bc_null95=0.5226 centre_null=0.3438
[PASS] block_B: b=1 помечена degenerate, остальные нет (ТЗ §2B.1) :: degenerate=[1]
[PASS] block_B: сетка r2 включает 31 и 32 (M.CFG.b_edges) :: [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 31, 32]
[PASS] block_B: p_D1 (агрегат) и p_D1_persign (per-doc) опубликованы рядом :: D1=0.2193 p_D1=0.3035 p_D1_persign=0.03125
[PASS] block_B: клетка хвоста = tail+head+D1+p_D1+p_D1_persign (¬z3-граница) :: tail θ=0.0222 m=+0.0221 D1=+0.0919
[PASS] block_B: rho_D1_sides (Спирмен между рядами D1(b) сторон) опубликован :: rho_D1_sides(n2)=0.9999999999999999
[PASS] block_C: mean_abs НЕ в знаковом канале, а в magnitude_channels :: magnitude Z1 n2=0.7450
[PASS] decide_verdict: матрица «свёртка × сторона» + Holm-семья варианта :: семьи: 5b=12, 5=6, …
[PASS] block_E E2: k_best принят ТОЛЬКО если sil_max > sil_null95 (ТЗ §2E2) :: 0.8873 vs 0.8896 → accepted=False k_best=1
[PASS] правило E: ΣH=4 → MIXED (H1..H4) ; ΣH=0 → SINGLE_PHENOMENON ; ΣH=2 → INCONCLUSIVE + next_step + budget
[PASS] G_zero PASS: magnitude-канал нигде не влияет на вывод ; G_zero FAIL ловит magnitude-свёртку в метке и в дереве вердиктов :: n=2
[PASS] G_order PASS: list(geo) == sorted(geo) на порядке строк обеих сторон ; G_order: неотсортированный порядок → AssertionError (дизайн-кейс)
[PASS] G_units_struct PASS: сниппеты A2 найдены в файлах ревизии claim'ов :: строк 24: сниппет-ошибок 0, sha-ошибок 0
[PASS] G_units_struct FAIL при несовпадении script_sha256 файла (другая ревизия) :: sha-ошибок 12 из 12 строк AT8_5
[PASS] G_claim_script PASS: claim.script_sha256 == sha текущего кода обеих машин
[PASS] claim_tz_matches_committed — bool + числа (claim/disk/git-версии) : провенанс ТЗ посчитан по git-истории (версий > 0, ошибок git нет)
[PASS] peak_rss_mb считается (ТЗ §6: память публикуется) :: peak_rss_mb=105.25
[PASS] _reorder: строки матриц привязаны к sorted(docs) (знаки sign-flip по строке) :: native=['d3','d0','d2','d1'] → rows=[1, 3, 2, 0]
[PASS] init_trackio(): tr = trackio.init(...) возвращает объект с .log (не None-модуль) :: type=Run
[PASS] main() PASS: RC=0, маркер AT8_5_AUDIT_DONE, все тяжёлые гейты ok :: rc=0 wall=17.9s гейты {'G_sha': True, 'G_units': True, 'G_units_struct': True, 'G_claim_script': True, 'G_repro': True, 'G_order': True, 'G_zero': True, 'G_nan': True}
[PASS] main() PASS: G_repro считает в ДОЧЕРНЕМ процессе (subprocess + маркер) :: чисел 254, расхождений 0, ребёнок 2.6 с, rc=0
[PASS] main() PASS: свип хвоста c ∈ {24,28,32,36,48} в артефакте ; b=1 degenerate ; p_D1_persign + rho_D1_sides
[PASS] main() PASS: decide_verdict по каждой свёртке × стороне + Holm варианта :: семьи 5b=24, 5=12
[PASS] main() PASS: нуль-калибровка E2 — 200 ансамблей и sil_null95 :: sil_null95=0.4626 k_best=1 (raw 2)
[PASS] main() PASS: нуль-калибровка E5 — bc_null95 и centre_null :: BC=0.9181 bc_null95=0.8722 centre_null=0.7500
[PASS] main() PASS: флаги H1–H6, ΣH, phenomenon_label, next_step в артефакте :: ΣH=1 → SINGLE_PHENOMENON
[PASS] main() PASS: log_md5 + peak_rss_mb в артефакте и манифесте ; status публикуется (art=ok manifest=ok)
[PASS] main() PASS: §2D.2 ρ(s_i,|эфф|) на сыром и нормированном ряду + §2D.4 колонка :: raw/norm Z1: -0.0513 / -0.5641; s_i(AT8_3) n=16
[PASS] main() PASS: d* аудита == d* опубл. claim во всех 8 клетках :: [True ×8]
[PASS] main() FAIL-ветка: подменённый claim → RC=1, DONE НЕ напечатан, G_sha и G_claim_script FAIL, status=gate_fail
[PASS] main() FAIL-ветка G_nan: артефакт НЕ записан, RC=1, DONE нет :: rc=1 файл_создан=False
```

Смок **не** пишет в `results/`: его пути — `/tmp/at8_5_audit_smoke/` (`run_pass/`,
`run_fail_claim/`, `run_fail_nan/`, `at8_5_audit_smoke_artifact.json`), трекер —
`TRACKIO_DIR=/tmp/at8_5_audit_smoke_trackio`.

---

## 4. Оценка полного прогона (по замерам в `/tmp`, не по «на глаз»)

| метрика | холодный кэш | тёплый кэш | источник |
|---|---|---|---|
| `wall_s` (main, trackio включён) | 48.5 с | 12.3 с | `/tmp/at8_5_audit_probe_run2`, `/tmp/at8_5_audit_probe_FINAL` |
| `wall_s` (main, trackio выключен) | 26.8 с | 17.9 с (внутри смоука) | пробы того же кода |
| `peak_rss_mb` | 346.3 МБ | 345.9 МБ | `artifact.memory` / `manifest.peak_rss_mb` |
| смоук целиком | 179 с | 43.8 с | `/usr/bin/time -v` |

Вся работа укладывается в ~15–50 с и ≈0.35 ГБ (бюджет ТЗ < 6 мин, лимит `run_one.sh` — память
≥10 ГБ avail; дочерний процесс `G_repro` даёт +2…7 с). Отдельного прогона «на время» не делал —
оценки получены из смоука и пробных прогонов в `/tmp`.

---

## 5. Само-аудит дельты (чек-лист AGENTS; по факту правок этого раунда)

1. **Одинаковая статистика на обеих сторонах.** θ везде из нуля той же свёртки/зоны/дозы
   (`stat_block` сверяет формы векторов, `ValueError` при рассогласовании — 2 смоук-проверки);
   `p_D1` считается `A5.seam_decay_test` с `seed=cfg.seed` для обеих сторон; вердикты берутся
   машинами (`decide`/`decide_A`), а не своей копией правила; magnitude-канал вынесен в
   отдельный канал и закрыт гейтом `G_zero`.
2. **Ветки и guard'ы.** Исполнены (не глазами): принятая/непринятая структура E2, все три ветки
   H-правила, неопределимые флаги → `None`, `b > Z2.hi`, `c_grid=()`, `b=1` degenerate,
   `verdict=None` при неполном `res`, обе ветки `G_units`, `G_units_struct` (4 ветки),
   `G_claim_script`, `G_order`, `G_zero`, `G_nan` (включая «артефакт не дампуется»),
   `claim_tz` (нет файла/нет git), `_log_md5` на отсутствующем логе.
3. **Каскад типов.** `decide_verdict` возвращает `Optional[str]` — все потребители
   (`verdict_by_convolution`, `summary`, логи) работают с `None` + `unavailable_reason`;
   `rho_safe/robustness_label/jnum` не получают `None − None` (проверено прогонами, `pyflakes`
   чист).
4. **JSON.** `gate_json` до дампа (nan/inf/numpy/tuple/не-строковые ключи), `jnum` на всех
   числах, `dump_json_atomic(allow_nan=False)`; смоук перепроверяет строгим парсером.
5. **Долгие прогоны.** только `setsid nohup … < /dev/null &` (смоук и пробы), перезапусков
   параллельно не было; `ps` после завершения чист.
6. **Калибровки читаются первыми.** Нуль-контроли — первые числа прогона (`G_order/G_sha/
   G_claim_script/claim_tz` до блоков); effect-size гейт — θ/`pass_abs` в каждой клетке;
   ровно на нуль-калибровках и сменился знак вывода (силуэт 0.4324 < sil_null95 0.4626,
   BC 0.918 < bc_null95 0.872·шкала → H2/H5 не приняты).
7. **Числа артефакта vs код.** Пробы гонялись **после** последней правки; `script_sha256`
   прогнанного артефакта == sha текущего файла: `ae6befb80c66c4ab…` (сверялось чтением
   `artifact.script_sha256` и `sha256sum`).
8. **Ревью = файл.** Citations взяты из `docs/dynamic/TZ_AT8_5_AUDIT.md` и
   `TZ_AT8_5_AUDIT_REVIEW_R1.md` с диска (sha приведены выше); «ревью из чата» не применялось.
9. **Мелочи вычищены в том же раунде:** устранена мёртвая строка `if False else` в смоуке,
   опечатка `агgregates` в логе `G_zero`, CJK-символы (2 протечки в комментариях/названиях
   проверок — исправлены, гейт чист), f-строки без плейсхолдеров, дубли констант (все новые
   пороги — константы модуля, а не литералы в теле), `bootstrap_ci`-дубль (CI считается
   `A5.boot_ci`).
10. **Версионирование/вердикт.** `machine=at8_5_audit-r2`, `machine_subrevision=r2` в артефакте и
    манифесте; сторы и claim'и не перепускались; вердикт T8 не выдаётся (`verdict=None` +
    `verdict_note`, `q_closure_status="unchanged: OPEN (долг)"`); правила решения опубликованы
    текстом (`rules.*`, `phenomenon_rule`, `heterogeneity.thresholds`) — claim самообъясняющий;
    провенанс ТЗ — факт из git (перебор версий), а не вывод из ожиданий.
11. **Комментарии с причиной — только с замером.** Новые пояснения ссылаются на числа: «нативный
    порядок стора не отсортирован (из места 32 из 32)», «`trimmed10 ≡ mean`, т.к.
    `floor(0.10·8)=0`», «`best_k_raw=2` не принят: `sil_max 0.4324 ≤ sil_null95 0.4626`». Нигде
    в коде нет формулировки «не сходится, потому что …» без ссылки на замер.

---

## 6. NOT_IMPLEMENTED (не удалено, а помечено)

* `blocks.heterogeneity.E5_bimodality.dip_test = null` + `dip_note="NOT_IMPLEMENTED: тест
  Хартигана на dip …"` — своя реализация dip-алгоритма без сверки с эталоном даёт расхождения
  того же класса, что уже ловились на BC; вместо него опубликованы BC, гистограмма и «доля в
  центре», и все три — на нуле (bootstrap-нуль даёт порог без теоретической шкалы). Пункт ТЗ
  остался в списке со статусом «не выполнен».

Больше пунктов ТЗ r2 без реализации нет: B1, B2, B3, B4, H1–H6, §4, §5 закрыты (см. таблицу
маркеров и §2).

---

## 7. Что увидит оператор при официальном запуске (числа пробного прогона финального кода в `/tmp`)

Это **не** официальный артефакт (`/tmp/at8_5_audit_probe_FINAL/AT8_5_audit.json`, sha
`fbe7fc0b7a10b11c…`), но тот же код и те же сторы; числа нужны, чтобы при запуске было с чем
сравнить:

```
gates: G_sha, G_units, G_units_struct, G_claim_script, G_repro, G_order, G_zero, G_nan — все ok; all_hard_pass=true; status=ok
claim_tz_matches_committed=false (matches_current=true, matches_committed=false, версий в git 3)
summary.counts = {CHOICE-DEPENDENT: 31, UNSTABLE: 10, ROBUST: 15}   (56 меток: шов, D1, хвост, свёртки)
summary.counts_phenomenon = {SINGLE_PHENOMENON: 1}                  (ΣH=1: только H3)
verdict_tree.labels: обе стороны CHOICE-DEPENDENT (2 различных вердикта из 5 свёрток)
E2: best_k_raw=2, sil_max=0.4324, sil_null95=0.4626 → structure_accepted=false → best_k=1, H2=false
E5: BC=0.9181, bc_null95=0.8722, frac_center=0.8125, centre_null=0.75 → H5=false
D: verdict по 5 нормировкам одинаков (CE_LOCALIZED_FINITE·UNDETERMINED) = опубликованный; ρ(s_i,|эфф|) Z1: −0.0513 (сырой) vs −0.5641 (нормированный)
F: d* == claim во всех 8 клетках; неустойчивость по сидам — 1 клетка (AT8_5, n=2: 18 vs 21)
B: AT8_5b_norm/n2 — значим шов 12/13 невырожденных границ b; AT8_5_abs/n2 — 3/13; хвост (c∈{24..48}) значим 0–1/5
```

Первое же чтение даёт два результата, ради которых и делался r2: (а) после нуль-калибровки
гипотеза «смеси явлений» **не** подтверждается (в r1 её «давал» силуэт 0.432 без нуля); (б)
вердикт обеих сторон **зависит от выбора свёртки** (`CHOICE-DEPENDENT`), а не только от нормировки.

---

## 8. Как запускать (для архитектора)

```bash
cd /home/survivor/work/prism
setsid nohup ./run_one.sh at8_5_audit "python3 experiments/at8/AT8_5_audit.py" < /dev/null &
# лог:      logs/AT8/AT8_5_audit_run.log
# артефакт: results/AT8/AT8_5_audit.json ; манифест: results/AT8/AT8_5_audit_manifest.json
# финальный маркер: AT8_5_AUDIT_DONE (RC=0 без маркера = не выполнено; статус — ещё и в trackio)
```

---

## 9. Ограничения (что этот аудит по-прежнему не показывает)

1. Не выдаёт и не опровергает вердикт T8: метки описывают устойчивость выбранных статистик.
2. Малая мощность части клеток (16 документов у стороны AT8_5, 8 на домен в E1); Holm применён
   внутри машин, но 12/24 варианта — это не «24 независимых подтверждения».
3. Одна модель, один пул, один набор слоёв: устойчивость к вариантам анализа ≠ воспроизводимость
   на другой модели/канале.
4. E2/E6 измеряют только различие формы профилей сильнее случайного разбиения; смесь явлений с
   одинаковой формой не видна. Окно профиля — первые 65 позиций (обоснование и guard в коде).
5. Dip-теста Хартигана нет (NOT_IMPLEMENTED, см. §6); шкала BC зависит от n, поэтому рядом
   публикуется `bc_null95`.
6. Варианты нормировки — 5 знаменателей (`no_norm/s_8/s_32/s_all/s_rms`) и только вердикт A;
   другие robust-масштабы не тестировались.
7. Устойчивость θ/d* — только по сидам перестановок при фиксированных B и данных; чувствительность
   к B, α и числу документов не покрыта.
8. Семантика эстиманда машин (loop−text vs loop−fillerA, выравнивание `cut+9n+d−1`) здесь не
   перепроверяется: `G_repro/G_units_struct/claim_tz` доказывают воспроизводимость и
   самоидентичность кода, а не то, что машина мерит заявленное.

> **Внимание (02.12, 16:06):** раздел «дельта до ТЗ r2» этого файла был усечён внешней
> записью (mtime 16:06:20, 41 132 B вместо 50 925 B); от него остался только маркер ниже.
> Дельтовый отчёт в редакции r3 (после ревью `AT8_5_AUDIT_REVIEW_R2a.md` PASS и
> `AT8_5_AUDIT_REVIEW_R2b.md` REVISE): **`docs/dynamic/AT8_5_AUDIT_DELTA_R2_REPORT.md`**.

AT8_5_AUDIT_DELTA_DONE
