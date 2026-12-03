# Внешнее ревью R1 — АРТЕФАКТ: E16s SB3a (SB3A_ARTIFACT_REVIEW_R1)

Ревьюер: независимый. Пересчёты — диск-онли, python, без запуска `--analyze`.

## Прочитано (sha256 сверены)

| файл | sha256 | статус |
|---|---|---|
| `docs/TZ_E16S_SB3A.md` (r4) | `f574e0ac…a4cee9` | совпадает с ТЗ-задачей |
| `results/E16s/sb3a_layers.json` | `65f86508…ffa8aa` | совпадает; `status: ok`, маркер `E16S_SB3A_DONE` |
| `experiments/e16/e16s_sb3a_layers.py` | `2f4f0c71…3f987087` | совпадает |
| `logs/E16s/e16s_sb3a_layers_r1.log` | `2f2e3fda…` (в задаче не задан; 7 сегментов истории) | прочитан целиком |
| `results/E16s/sb3a_selfcheck_r1.json` | — | 24/24 ok, `status: ok`, `finished_at 01:00:50` (до финального прогона) |
| `/data/e16s_sb3a/sb3a_layers_manifest.json` | — | `status: ok`, store_sha256 = `e0bc8a39…` = артефакт |

История лога (интерпретация только из финала): 4 `--all`-краша (22:27 `M.CAP`; 22:29 store-shape assert;
23:00 `std(ddof=)` TypeError; 23:39 `UnboundLocalError: layers_out`) → экстракция 23:39–00:01 ок
(store `e0bc8a39…`, 3 148 611 885 B) → 00:20 analyze С БАГОМ (sse_gramm-трансп: lam_rel=1e-4 на
границе для всех 25, 25 `lam_at_boundary`-deviations, deff_r≈1023.6, rescue_disk>1, s=[1,2,23]) →
00:50 analyze после фикса (числа корректные) → финал 01:00:52–01:05:57 rc=0,
`E16S_SB3A_DONE`, артефакт `65f86508…`.

## VERDICT: PASS

## [МАJOR] — нет

## [MINOR]

1. **trackio_run-указатель:** `manifest.trackio_run = exp111_e16s_sb3a_layers_r1` (буква ТЗ §5), но
   фактический run, записавший финальные числа (код `2f4f0c71`, `status=ok`, `t_s=301.0`,
   `deviations=[]`, `store_sha256_at_start=e0bc8a39…`), называется
   `exp111_e16s_sb3a_layers_r1_analyze` — ветка `--analyze` кода всегда делает суффикс
   `M.Trackio(f"{TRACKIO_RUN}_analyze", …)`. Под базовым именем в DB 4 `--all`-конфига, все
   `status=crash`, без ok-финиша. Читатель, шедший по манифесту, ok-ран не найдёт. Числам не
   влияет (диск-онли воспроизводимость подтверждена; stage-точки финала в `_analyze`-ране).
   Вопрос: указывать ли в manifest фактическое имя run (или убрать суффикс для финального прогона)?
2. **started_at ≠ старт run:** `meta.started_at = 01:00:54.805836`, а trackio-run начат
   `01:00:52.180517` (config `started_at`): в ветке `--analyze` `analyze()` вызывается без
   `started_override`, поэтому `started_at` = момент вызова `analyze()`, а `t_s = 301.0` считается
   от Trackio-t0. `finished_at − started_at = 300.5 s` против `t_s = 301.0` (сдвиг 0.5 s,
   косметический; в `--all`-ветке override передаётся).
3. **stage-строки не в канон-логе:** `Trackio.stage()` логирует «stage X @ Ys» лог-функцией модуля
   `e16s_sb2_sweep` (stdout только): в канон-логе 0 вхождений, в tee `/tmp/e16s_sb3a_layers_r1.log`
   есть (`stage grams @ 2s`, `stage profile @ 3s`). Требование ТЗ §6.4 по этапам — к trackio,
   stage-точки в DB на месте (preflight/extract_F/extract_Q в `--all`-ранах, grams/profile в
   analyze-ранах); в лог-файле есть эквивалентные маркеры (`preflight:`, `extract_F:`, `extract_Q:`,
   гейт-строки, первый `l=0:`). Наблюдаемость, не нарушение.

## [ПЕРЕСЧЁТ]

1. **rescue_disk(l) = 1 − Σsse_loo/Σsse_identity, все 25 слоёв:** max |Δ| = **0.0** (точное
   совпадение). rescue_disk_zero/se — тоже 0.0.
2. **r2_loo(l) = 1 − Σsse_loo/(rms_F²·n_pos·d):** max |Δ| = **1.1e-16**. Дополнительно:
   `r2_loo_grid[lam_rel] == r2_loo` (≤1e-12) и `lam_rel == argmax(grid)` для всех 25 слоёв
   (выбрано `lam_rel = 0.1` везде; соседи по сетке ниже: l=0 grid = 0.99330/0.99335/
   **0.99346**/0.99282/…). Алгебра: `SSE(I)full = rel_gap·sst`, `Σsse_loo = (1−r2)·sst`,
   `abs_gap² = rel_gap·rms_F²` — все 25 ок (≤1e-6 отн.).
3. **rescue_disk_se(l) = sd/√8 по пофолдовым (1 − loo_k/id_k):** max |Δ| = **0.0** при
   `statistics.stdev` (ddof=1) — конвенция кода; вариант ddof=0 даёт ~1e-4 (не то). SE zero-прайора
   — 0.0.
4. **Отбор §3:** воспроизведён на rescue_disk всех 25 слоёв (3 диапазона [1,24]/[1,12]/[1,23],
   коллизия l=24 → cand[1] + collisions, tie → меньший l): **s = [1, 2, 16], collisions = []** —
   совпадает с `candidates.s`/`collisions`. `rescue_disk_rank` — точное совпадение (24 элемента,
   l=0 исключён): `[1, 2, 24, 16, 23, 20, 3, 17, 21, 15, 22, 18, 19, 14, 4, 13, 12, 8, 11, 5, 9, 7,
   10, 6]`. Точных равенств rescue_disk в данных нет (порядок однозначен). Коллизия l=24 в данных
   не сработала (24 — третий в глобальном ранке, в диапазоне [13,23] лидирует 16). Self-check
   exec'ит коллизию/tie (chk `candidates_collision_24` = [23,12,22]+[24], `candidates_tie_smaller_l`
   = [3,5,13] — оба ok).
5. **Карты:** ровно 4 записи — 3 кандидата (1, 2, 16) + l=24. sha256 всех 4 файлов
   `results/E16s/sb3a_map_l{1,2,16,24}.pt` пересчитаны: **все совпадают**. `shape [1024,1024]`,
   `dtype float32` подтверждено загрузкой; keys {A, d, kind, lam, lam_rel, n_pos}, `kind=id_dense`;
   `lam` в каждой карте == `layers[l].lam` из артефакта (4.9005583…, 7.3272198…, 45.8988866…,
   49708.2520153…).

## [ПРОВЕРКИ по п.6–11]

6. **Гейты:** все 7 `ok=true`, у каждого `rule` + `values`. `h24_f = 2.073137e-4`,
   `h24_q = 2.071884e-4` ≤ 1e-3 — и **пересчитаны независимо** из стора против r3 store
   (`/data/e16s_sb2/sb2_store_b4.pt`, sha `10a492ca…55d80a`, 1 589 919 356 B — сверено): Δ = 0.0.
   `power.min = 3694` ≥ 2000; `per_fold` **пересчитан из T_d** (8 блоков × 64 дока, T−2): точное
   совпадение `[3863, 3856, 3915, 3768, 3942, 3694, 3891, 3819]`, Σ = 30748 = n_pos. G-pin:
   T_d[:8]/doc_sha[:8]/n_pos/n_docs — совпадение с пином (sha256 пинов с диска сверены:
   `b10d053d…`, `2a34a08f…`). G-bits: `max_diff = 0.0` (из манифеста экстракции, строка G-bits в
   логe). G-fla: строка `fla blocked: torch path` в логе есть (в каждом сегменте). G-degenerate:
   `min_sst = 13900.59`, `min_sse_id = 196.33`, `guard_l = []`.
7. **Лог(финал) ↔ артефакт** (строки `l=..` прогона 01:01:08/01:03:33/01:05:55):
   - l=0: rel_gap Δ=4.2e-6, r2_loo Δ=2.2e-6, rescue_disk Δ=3.1e-6
   - l=12: rel_gap Δ=3.7e-6, r2_loo Δ=2.6e-6, rescue_disk Δ=2.4e-6
   - l=24: rel_gap Δ=3.0e-7, r2_loo Δ=5.0e-7, rescue_disk Δ=4.4e-6
   все ≤ 5e-5 (округление лога до 5 знаков); rescue0/dist_I/deff_r/deff_F — в пределах того же
   округления.
8. **P-checks:** `checks.round` max = **4.308e-4** ≤ 2e-3; `checks.fp16_effect` max = **2.612e-7**
   ≤ 5e-4; `curve.rescue_disk_neg_l = []` — корректно: min rescue_disk = 0.21622 (l=6), отрицательных
   нет (отрицательный есть только у zero-прайора l=0: −0.72701 — диагностика, в отбор не входит).
   `meta.deviations = []` — согласовано с логом (`deviations=[]`) и с trackio-финалом. Дополнительно
   из стора (загружен): `checks.round == store.round_err` (Δ=0.0, 25/25);
   `fp16_effect == |rel_gap_fp32 − rel_gap|` (Δ=0.0, 25/25); раскладка стора `[25, 30748, 1024]`
   float16, `dtype="float16"`, T_d/doc_sha совпадают с meta и G-pin.
9. **Провенанс:** `script_sha == script_sha_start == 2f4f0c71…` == файл на диске (код не менялся
   во время финального прогона; в логе финала `script_sha_start=2f4f0c71bacf8699…`).
   `tz_sha256 = f574e0ac…` == файл ТЗ на диске. `manifest.log_md5 = 6783f5e032159949798a33f5c0019650`
   — **пересчитан**: md5 префикса лога до строки «артефакт:» (включая newline последней строки
   «карта l=24», 01:05:55) = ровно `6783f5e0…` (согласуется с note «md5 лога на момент записи
   артефакта, до финальных строк»). `store.sha256 = e0bc8a39…` == sha256
   `/data/e16s_sb3a/sb3a_layers.pt` (3 148 611 885 B ≈ 3.1 ГБ; совпадает с манифестом экстракции и
   строкой `store:` в логe 23:22/00:01). `trackio_run`: см. [MINOR] 1; `meta.t_s = 301.0` ==
   trackio-финальная точка (`t_s: 301.0`, `status: ok`, `deviations: []`).
10. **Метка:** `claim.status = DIAGNOSTIC_NO_VERDICT`. Меток-вердиктов в артефакте нет:
    ANSWER_YES/ANSWER_NO/UNKNOWN_POWER/SB3B_LAYER — 0 вхождений; единственное вхождение «VERDICT» —
    внутри самого `DIAGNOSTIC_NO_VERDICT`. Gates несут `ok: bool`, не метки.
11. **Запрет смешения шкал:** grep кода: порогов 0.02/0.01 к `rescue_disk` нет нигде; единственные
    0.01/0.02 в файле — синтетика self-check (шум σ и порог разности r2). Количественные пороги
    кода: TH_H24=1e-3, TH_ROUND=2e-3, TH_FP16=5e-4, TH_POWER=2000 — ни один не применяется к
    rescue_disk; rescue_disk участвует только в ранжировании/отборе §3 и публикуется как есть
    (включая отрицательные — ветка `curve.rescue_disk_neg_l`).

## Итог

Артефакт согласован с ТЗ r4: все алгебраические тождества (rescue_disk/r2_loo/SE) сходятся точно
(≤1.1e-16), отбор §3 воспроизведён побитово, карты и провенанс (код/ТЗ/лог-md5/стор/пины/r3-стор)
сверены с диском, все 7 гейтов ок и независимо пересчитаны. Три MINOR — провенанс trackio-run-имени
(фактический финальный ok-ран под суффиксом `_analyze`), 0.5 s смещение started_at в analyze-ветке и
отсутствие stage-строк в канон-логе — не меняют ни одного числа.

SB3A_ARTIFACT_REVIEW_R1_DONE
