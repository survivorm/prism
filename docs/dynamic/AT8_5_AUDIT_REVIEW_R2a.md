# AT8_5_AUDIT — ревью R2a (числа отчёта vs артефакт)

VERDICT: PASS

Scope-заметка: раздела «## 6. Дельта до ТЗ r2» в `docs/dynamic/AT8_5_AUDIT_CODE_REPORT.md` нет
(§6 = NOT_IMPLEMENTED, §7 = числа пробного прогона); проверял §7 + sha-блок шапки против
`/tmp/at8_5_audit_run/*`. Это уже зафиксировано как M2 в `AT8_5_AUDIT_REVIEW_R2.md`.

## Расхождения (число в отчёте / число на диске / вердикт)

1. Поле для пересчёта `sil_null95` в постановке задачи указано неверно: `E2.silhouette_null_matrix`
   = 3 скаляра `{2:0.322857,3:0.213211,4:0.189304}` (код `:1931` → `cl_null["silhouette"]`),
   `np.percentile(x,95)=0.311893` ≠ 0.462606. Реальный источник — `E2.null_ensembles.sil_null95`
   (p95 max-статистики по 200 ансамблям), сами 200 значений в артефакт не пишутся →
   пересчёт из артефакта невозможен: **NOT_VERIFIED (raw-выборка не опубликована)**,
   сверка с логом/агрегатами — совпало.
2. Аналогично `bc_null95`/`centre_null`: источник `E5_bimodality.null_boot` (n_boot=2000),
   2000 bootstrap-рисунков в артефакте нет → пересчёт p95 **NOT_VERIFIED**; опубликованные
   значения прочитаны и совпадают с отчётом и логом.
3. Хэши: 334a6438… — это sha `/tmp/at8_5_audit_run/AT8_5_audit.json` и `manifest.artifact_sha256`,
   но НЕ то, что заявлено в отчёте (§7 цитирует `/tmp/at8_5_audit_probe_FINAL/…` = fbe7fc0b…).
   Оба файла на диске, числа во всех 10 клетках + E2/E5 + counts в них идентичны → расхождения нет.
4. Отчёт §7 пишет `sil_max=0.4324`; в артефакте это `sil_max_raw=0.4324103121449928`, а
   `sil_best=null` (ветка accepted=False). Именование, не число.
5. Хрупкость (не ошибка): `holm_min(median/AT8_5_abs)=0.0501708984375` против α=0.05 — запас
   1.7e-4; весь flip CE_NULL↔CE_INCONSISTENT_ACROSS_DOSES держится над этой гранью.
6. Официального артефакта ещё нет (`results/AT8/AT8_5_audit*.json`, `logs/AT8/AT8_5_audit_run.log`
   — отсутствуют), что согласуется с оговоркой в §7.

## Проверенные числа (6 строк: что пересчитано, как, результат)

| # | что | как | результат |
|---|---|---|---|
| 1 | sha файлов | `sha256sum` кода/смоука/артефакта vs отчёт и manifest | код `ae6befb8…` ✓, смоук `7f01ff5b…` ✓, артефакт `334a6438…` ✓ (= manifest); отчёт `1d1d79c3…` (в отчёте не заявлен); строки 2923/1035 ✓ |
| 2 | `sil_null95`, `best_k` | прочитан источник (`null_ensembles`, max-статистика, 200 ансамблей, seed 12345); `percentile(silhouette_null_matrix,95)` даёт 0.311893 → NOT_VERIFIED по сырому вектору; `sil_max_raw=0.432410 ≤ 0.462606` ⇒ `structure_accepted=false`, `best_k_raw=2 → best_k=1` | совпало с 0.46261/0.4626 и с «k_best=1»; log:11.2s идентичен |
| 3 | `bc_null95`, `centre_null` | из `E5_bimodality.null_boot` (n=2000, seed 12345): `0.8721728513962179`, `0.75`; raw не опубликован → NOT_VERIFIED; контроль сетки n=32: 0.75=24/32, `frac_center=0.8125=26/32` ✓ | совпало с 0.87217/0.8722 и 0.75; `BC=0.918089165049697` ✓, H5=false |
| 4 | клетка `median/AT8_5_abs` | 12 зонных `k/n` → заново `scipy.binomtest` (все 12 p совпали <1e-12) → `AT8_5.holm` → `holm_min`; реконструированный `res` → `AT8_5.decide` | `holm_min=0.0501708984375` ✓ точно, `n_below=0` ✓, `decide → CE_NULL ("4/4 доз: [2,4,8,16]")` ✓ точно |
| 5 | `matches_published` | обход 10 клеток матрицы | true ровно в 3: `mean/AT8_5_abs`, `mean/AT8_5b_norm`, `winsor5/AT8_5b_norm`; false 7, null 0 ⇒ «AT8_5 — только mean; AT8_5b — mean+winsor5» ВЕРНО |
| 6 | `claim_tz_matches_committed=false` | `matches_current(AT8_5)=true` (180f8e55… = sha диска ✓); `git show <commit>:docs/TZ_AT8_5.md` по 3 коммитам → `2162b4b4` (c6ece82), `5536e2e7` (ce0f799), `5cc9312d` (cb04d26) — ни один ≠ 180f8e55; `git log` = ровно 3 версии; `git status` — файл изменён в working tree (+28 строк) | ВЕРНО и объяснимо: ТЗ на диске правлен после коммитов (AGENTS п.7) |

Доп. сверки §7 (все совпали): `counts={CHOICE-DEPENDENT:31, UNSTABLE:10, ROBUST:15}`,
обе метки `verdict_tree` = CHOICE-DEPENDENT (2 различных вердикта из 5), все 8 гейтов ok +
`all_hard_pass=true`, `status=ok`, `wall_s=16.4`, маркер `AT8_5_AUDIT_DONE` (log:100),
`log_md5=512223162a65b784cfe25ba343945bfc` = в манифесте. Не проверялось (вне 6 пунктов):
ρ=−0.0513/−0.5641, `d*` по 8 клеткам, строки `B:` (12/13, 3/13), md5 смоук-лога.

AT8_5_AUDIT_REVIEW_R2A_DONE
