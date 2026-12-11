# SB2b r2 — исполнительские заметки (код машины + расширение зонда)

Дата: 2026-12-02. Исполнитель: ассистент по промпту `docs/dynamic/PROMPT_SB2B_R2_EXEC.md`.
ТЗ: `docs/TZ_E16S_SB2B.md` r2, sha256 `5b2d3596e97604b60f27ec1c1247a152a67528b54c1b8a3a3e829e135db40052`
(сверено на диске — совпало; на диске 283 строки, в промпте «257 строк» —sha первичен, длина в промпте устарела).

## 0. Что сделано и чего НЕ сделано

Сделано (два файла, только код):
- `experiments/e16/e16s_sb2b_relation.py` — новая машина (полная сетка), sha256
  `edbc810c918f0515b0324f05513391393c2df7786c0a2ef23fcc9de625d9b722` (1492 строки; в промпте
  ожидалось 600–800 — раздуто комментариями-ссылками на §ТЗ, гет-кодом гейтов/меток и
  само-аудитным блоком `--self-check`, который обязан покрывать 4 сценария меток);
- `experiments/e16/e16s_sb2_probe_relation.py` — расширенный зонд, sha256
  `e4af0cd06b3614061724f0cd029b119619d9024e3ad98ec83f0e72e3427fa14d` (было 259 строк с sha
  `65a494a5…` — совпал с указанным в промпте; «400+ строк» в промпте — это про ожидаемое
  состояние ПОСЛЕ расширения, фактический base-файл был 259 строк).

НЕ делалось (по запрету промпта): полная сетка не запускалась; стор `/data/e16s_sb2/sb2_store_b4.pt`
в память НЕ загружался (только `sha256sum` файла как часть гейта G-store — 4.4 с дискового чтения,
в процесс не грузилось); модель не грузилась; ТЗ, машина SB2 r1 (`e16s_sb2_sweep.py`, sha
`92bb8695…` сверен) и её вердикт не менялись; в git НЕ коммитилось (файлы untracked, `git diff`
не содержит правок чужих файлов, кроме зонда — он трекаемый, правка в рабочем дереве не закоммичена).
Единственные исполнения кода: `py_compile`, `--self-check` (синтетика), `--reanalyze` на
ФИКТИВНОМ артефакте в `/tmp` (стор не читается), `tools/gate_all.sh` (rc=0, новых срабатываний нет).
`sha256` файлов ниже — на момент последней правки заметок; в артефакте прогона пишется `script_sha`,
посчитанный в момент запуска (любая правка кода меняет его — так и задумано).

## 1. Провенанс: что сверено числом

| вход | sha256 | результат сверки |
|---|---|---|
| `docs/TZ_E16S_SB2B.md` (r2) | `5b2d3596…0052` | ✓ равен указанному в промпте |
| `results/E16s/sb2_sweep_smoke.json` | `67ad9e80…ffd3` | ✓ равен цитате ТЗ §1 |
| `results/E16s/sb1_smoke_b4.json` | `798ababf…54e5` | ✓ равен цитате ТЗ §1 |
| `experiments/e16/e16s_sb2_sweep.py` | `92bb8695…9a8d` | ✓ = «текущий файл кода» из ТЗ §4/§5 |
| base-зонд до правок | `65a494a5…a4c1` | ✓ равен указанному в промпте |
| якорь | `label.r_max_hid_loo = −1.9019266360807228` | читается из артефакта, не константа (в ТЗ §4 поле названо `labels.…` — в артефакте ключ `label`; ревью R2 MINOR-6 то же) |
| `script_sha` генератора якоря | `ef32df8a87c3d8caa7f217f509206ebe2e46ffa861927249975011cd3bd13b0d` | полный sha взят из поля `script_sha` смоука (не из прозы ТЗ); в git/на диске такого файла нет → M5/G-anchor-regen |
| `V`, `ln V` | `248320`, `12.422473516` | из `/data/Qwen/Qwen3.5-0.8B/config.json` → `text_config.vocab_size`; машина/зонд читают config и сверяют с числом строк `E_F` |

**Находка (важно для G-ref, заранее, до прогона).** Смоук SB2 делался на 16-доковом ПРЕФИКСЕ стора:
`sb2_sweep_smoke.store_manifest.store_sha256 = a1d37b16…`, `n_docs=16`, `n_pos=939`,
`store_bytes=1 034 623 996`; текущий стор — полный n512: sha `10a492ca61a4065ca9b57375d5c97ba5d2e7be99e9032cf0eeee5b6ec455d80a`
(посчитан `sha256sum`, совпал с манифестом ⇒ G-store/STOP-4 проходит), `n_docs=512`, `n_pos=30748`.
Пин (`b10d053d…`), `pin_n8_sha256`, `n_rows=2609`, `bits=4`, `group=128`, `cap=64` и `script_sha`
экстрактора (`059076ff…`) — ОДИНАКОВЫЕ, значит префикс первых 939 позиций обязан совпадать, и
G-ref/G-anchor-regen ожидаемо сойдутся. Но sha стора в артефакте машины будет другим, чем у смоука,
это НЕ расхождение, а разные файлы (префикс vs полный) — зафиксировано здесь, чтобы ревьюер не
прочитал это как «стор не тот». Если G-anchor-regen всё же не сойдётся (rel > 1e-4) — это STOP-1/5,
разбор префикса, а не «подкрутить допуск».

## 2. Карта «функция → §ТЗ»: машина `e16s_sb2b_relation.py`

| функция/блок | §ТЗ | что делает |
|---|---|---|
| `LAM_GRID_REL` (8 значений) | §2, M2, R2 Б-1b | своя константа; `M.LAM_GRID_HID` (sweep.py:44, 5 значений) НЕ переопределяется |
| `TH = {rel_tol 1e-4, h2_margin 0.1, h3_yes 0.5, h3_partial 0.1, effect_se_mult 2.0, g_null_rescue_max −1.0, g_p_max −0.5}` | §3, §4 | печатается в `meta.thresholds` (требование промпта); правка любого = новая `machine_subrevision` (§5) |
| `N_GRID = (16,32,64,128,256,512)`, `N_H2`, `N_H3=512`, `N_H4=(16,32)` | §2, §3 | `--max-n` обрезает сетку, отсутствие 512 → `SB2B_RELATION_INSUFFICIENT` (m7) |
| `AccU` | §1.4, §4 (M1) | наследник `M.Acc` + `cross_uni += Σ_p Σ_v (−plf)`; `kl_uni = cross_uni/(n·V) − ln V` |
| `solve_ridge_lam` | §2 | копия `sweep.py:200-203` с ЯВНЫМ λ (для `id_block` масштаб λ обязан идти от полной G) |
| `block_sums` | §2, ячейка 5 (M3/R2 Б-2) | `S[i,blk] = Σ_{c∈blk} h[i,c]` — дизайн блочно-постоянной карты |
| `d_eff_ridge` | §8 (m6) | `Σ γ_k/(γ_k+λ)` при выбранном λ — ось мощности этого регрессора |
| `leverages_batched` | §3 H4 (m3) | `ℓ(h)=Σ_k (h·v_k)²/(γ_k+λ)` в базисе НЕцентрированной `G_train` |
| `Estimator` (5 ячеек) | §2 | fit/apply/predict64/dist_from_I/dense_matrix/n_params |
| `grams_of`, `g_diff` | §2 | fp64-грамицы точки и фолдов, общие для всех ячеек (одна статистика на всех) |
| `loo_curve` | §2, §4 G-lam | λ по LOO-R² (`sst=‖h_F[test]‖²`, как `sweep.py:303-323`) + LOO-состояния при КАЖДОМ λ |
| `fit_pub`, `fit_fixed_lam` | §2, §5 | ключи `fit{lam, lam_rel, lam_at_boundary, r2_loo, r2_loo_grid, dist_from_I}`; λ null/null_id — унаследован от `zero_dense` (`lam_rel_source`) |
| `fold_rescue`, `paired_se` | §2 M3 (а) | rescue по 8 фолдам и SE парной разности `sd/√8` (в `sweep.py` `boot_ci` НЕТ — см. §4 этих заметок) |
| `harness_block` | §3 H4 (m2/m3/m4) | λ и карта — только по A-фолдам; ℓ₀ по rescue на A (LOO-внутри-A), вердикт по rescue_B; отдельные накопители EF/Q/best на обеих половинах; публикация `l0_chosen`, 5×`rescue_B`, `n_distinct_w_by_fold`, `corr_l_dKL_B` |
| `run_point` | §2, §5, §6, §7.3 | точка сетки: 12 полных проходов + кривая rescue(λ) + упряжь; `t_s` в точке; assert`ы` STOP-3 |
| `derive_gates`, `gate_deviations`, `stop_reasons` | §4, §7 | G-ref, G-anchor-regen, G-EF-floor, G-P, G-null, G-null-id, G-lam; пишутся ДО меток |
| `slope_logN` | §3 H1 (m8) | наклон разрыва по log N + CI по фолдам — описательно, в метку не входит |
| `derive_labels`, `_closed` | §3, Q-CLOSURE | 4 метки + статусы `ANSWER_YES/ANSWER_NO/UNANSWERABLE` (UNANSWERABLE обязан нести `next_step`+`budget`) |
| `budget_estimate`, `budget_deviations` | §6, AGENTS п.5 | смета ДО прогона, отклонения — числом |
| `preflight_probe` | §5, §7.5 | STOP-5 до дорогой сетки |
| `reanalyze_artifact` | §5, AGENTS п.10 | диск-онли пересчёт вердикта, прежний вердикт → `verdict_history` (публикуются оба) |
| `_anchor_source` | §4/§5 (m5) | оба `script_sha` + `anchor_regenerated` |
| `check_cells`, `check_uni_and_none`, `check_run_point_synth`, `synth_scenarios`, `check_reanalyze` | AGENTS п.1–4, п.8 | `--self-check`, см. §7 |
| `main` | §5, §6, §7 | CLI `--self-check/--out/--max-n/--reanalyze`, `dump_json_atomic`, trackio-стеджи, `status=ok\|stopped\|crash` в `finally` |

## 3. Карта расширения зонда (`65a494a5…` → `e4af0cd0…`)

Добавлено по §5 ТЗ (структура и CLI сохранены: `--grid/--store/--manifest/--trackio-name` живут,
`--out-name` заменён на `--out` — один параметр вместо двух, раннера с `--out-name` в репо нет):
- кандидаты `P` (перестановка строк словаря), `null` (плотная карта на разорванных парах),
  `null_id` (identity-прайор на разорванных парах, λ унаследован от `zero_dense`), `uni`
  (из накопителя `AccU.cross_uni`, без матричного прохода) — 10 полных проходов вместо 8;
- λ-сетка расширена до `1e3`, флаг `lam_at_boundary` в `fit`, `r2_loo_grid` теперь 8-значный;
- `AccU` (тот же `cross_uni`), `kl_uni(V)`;
- гейты `probe_gates()`: `G_anchor_regen` (якорь смоука, перегенерированный ТЕКУЩИМ кодом,
  допуск `1e-4` относительного), `G_EF_floor`, `G_P`, `G_null` (с измеренным `KL(uni‖F)` и
  `g_null_informative`), `G_null_id` (дескриптивно + `stop2`), `G_lam`;
- `check_anchor_source{path,sha256,script_sha_anchor,script_sha_probe,anchor_regenerated}`,
  `deviations[]`, `stop_reasons[]`, `status=ok|stopped|crash`, `t_s` в точке, `--self-check`,
  `--max-n`, `verdicts: null` (зонд вердиктов не публикует);
- мёртвый параметр `rows` убран из `run_point` (AGENTS п.9), `machine_subrevision` → `r2`.

## 4. Что импортировано из `e16s_sb2_sweep.py` (модуль импортируется без исполнения —
`if __name__ == "__main__"` на sweep.py:672; проверено `python3 -c "import e16s_sb2_sweep"`
за 3.5 с без стора)

Импорт `import e16s_sb2_sweep as M` (машина и зонд):
`Acc` (sweep.py:222-271) — базовый накопитель, обёрнут в `AccU`;
`solve_ridge` (:200-203) — используется для плотных и диагональных ячеек через `Estimator.fit`;
`lam_abs` (:196-197) — λ = λ_rel·mean diag G;
`gram` (:190-193); `kfold/doc_slices/doc_to_fold` (:166-189, :157-164);
`out_of_span` (:206-213) — `xi` (дескрипция); `deff` (:216-219) — публикуется с пометкой
«дескриптивно, не ось мощности» (§8 m6); `fake_quant` (:147) — E_Q; `Trackio` (:99-143);
`san` (:83-96), `sha256_file` (:59), `rss` (:71), `log` (:67); константы `STORE`, `MANIFEST_IN`,
`K_BLOCKS`, `GROUP/BITS/ROWMIN`, `MAX_EVAL_POS`, `TORCH_THREADS`, `SEED`.
Скопирована (не импортирована) одна функция: `solve_ridge_lam` — дословная копия
`sweep.py:200-203` с явным абсолютным λ (иначе масштаб λ для блочного дизайна `SᵀS` отличался бы
от масштаба остальных ячеек, а ТЗ §2 требует одну λ-шкалу).
`hid_params` (:303-323) НЕ импортируется: он жёстко привязан к 5-значной сетке и плотной ячейке;
формула LOO-R² воспроизведена в `loo_curve` с теми же `sse/sst` (комментарий со ссылкой на строки
внутри функции).
**`boot_ci` в `sweep.py` ОТСУТСТВУЕТ** (`grep -rn "def boot_ci" experiments/e16/ ../../experiments`
пуст) — требование промпта «взять boot_ci импортом» неисполнимо по причине отсутствия; SE
реализована как требует §2 (а) — парные доковые разности, `paired_se = sd/√8`, детерминированно
(без бутстрапа, потому что ТЗ называет именно sd/√n).

## 5. Число параметров каждой ячейки (ТЗ §2) — проверено `check_cells()`

| ячейка | боевая (D=1024, group=128) | синтетика (D=64, group=8) | что проверяет assert |
|---|---|---|---|
| `zero_dense` | 1 048 576 | 4 096 | |
| `id_dense` | 1 048 576 | 4 096 | |
| `id_diag` | 1 024 | 64 | |
| `zero_diag` | 1 024 | 64 | |
| `id_block` | **8 192** | 512 | `nz == D·nb` (512 из 512 пар (out, blk) непустые) ⇒ НЕ диагональ |

Дополнительно в `check_cells()`:
- `id_block`: столбцы блока равны ровно (`cols_equal_within_block_max_dev = 0.0`), `b`
  восстанавливается из плотной матрицы без потерь (`b_roundtrip_max_dev = 0.0`),
  `‖A−I‖_F/√D` из состояния = `‖A−I‖_F/√D` из плотной матрицы (`0.4389111784658602` vs
  `0.4389111784658599`), `apply/predict64` = `h @ dense_matrix` с относительным расхождением
  `2.21e-16`;
- все 5 ячеек: `apply/predict64` совпадает с плотной матрицей (≤2.2e-16), `dist_from_I`
  совпадает с плотным вычислением (≤7e-16).

## 6. Смета: `n_passes`, `n_pos_sum`, `tflop_est` (печатается ДО прогона, AGENTS п.5)

Формула: `TFLOP = (n_eval·12 + n_sub·(5·8) + n_eval_H4·9) · 0.50856 GFLOP`, `0.50856 = 1024·248320·2`,
минуты = `TFLOP·1000/96.6/60` (96.6 GFLOPS измерено в SB2 при 6 потоках).

| компонент | проходов | позиций | TFLOP |
|---|---|---|---|
| полные проходы (5 оценщиков + 6 калибровок + z_F) | 12 | Σ n_eval | 12-проходная часть = **185.9 TFLOP ≈ 32.1 мин** по числам §6 (n_pos_sum 30 469) |
| кривая `rescue(λ_rel)` (5 ячеек × 8 λ) на подвыборке ≤1024 поз./точка | 40 | Σ min(1024, n_eval) | ≈124 |
| упряжь H4 (EF, Q, best, 5×ℓ₀, z_F) при N ∈ {16,32} | 9 | n_eval(16)+n_eval(32) | ≈13.6 |
| **итог** | | | **≈329 TFLOP ≈ 57 мин** |

Контроль арифметики: `budget_estimate([64]·512, N_GRID)` даёт `n_pos_sum=31 264`,
`tflop_full=190.8`, `tflop_lam_curve=124.3`, `tflop_harness=13.6`, `tflop_total=328.7`,
`min_est=56.7` (lens фиктивные, все T=64; на реальном `store["T_d"]` получится 30 469 и 185.9 —
расхождение фиксируется отклонением `n_pos_sum_differs_from_tz`, а не «съедается»).
`--max-n 64` → `grid=[16,32,64]`, `n_pos_sum=6 944`, `tflop_total=117.8`, отклонения
`[cost_above_tz_section6, n_pos_sum_differs_from_tz]`.

Отклонения от §6, публикуемые в `deviations[]` до прогона:
1. `cost_above_tz_section6` — §6 считал только 12 полных проходов (185.9 TFLOP, 32 мин); кривая
   `rescue(λ)` (требование §2/§4) и `rescue_B` (m2) добавляют ≈137 TFLOP (≈25 мин). Полные
   `rescue`, на которые смотрят метки, считаются на ПОЛНОМ eval-наборе; кривая `rescue(λ)` —
   на подвыборке ≤1024 позиций (одинаковой для всех λ и всех ячеек), это подписано в артефакте
   (`rescue_lam_curve` + `meta.lam_curve_max_pos`).
2. Пик RSS ≈ 4.5–5 ГБ (ТЗ оценивал 4 ГБ): те же 12 проходов, но кэш LOO-состояний при всех 8 λ
   (2 плотные ячейки × 8 λ × 8 фолдов fp32 = 512 МБ) + грамицы фолдов (≈128 МБ) + чанк
   `plf` fp64 128×248320 (254 МБ). Память на момент написания: `avail = 16 GiB` — гейт
   `avail ≥ 10 ГБ` (`run_one.sh`) проходит.

## 7. Прогон `--self-check` (4 прогона меточных сценариев + арифметика, стор не грузится)

`python3 experiments/e16/e16s_sb2b_relation.py --self-check` — проходит целиком за 22.9 с,
маркер `SB2B_RELATION_R2_DONE`. Внутри — 4 отдельные проверки `derive_labels`, каждая с assert
ожидаемой метки (прогнаны также четырьмя отдельными процессами, чтобы «4 прогона» были
буквальными):

| прогон | ANCHOR | STRUCTURE | RELATION | HARNESS | статусы closure |
|---|---|---|---|---|---|
| S1 `all_yes` | `SB2B_ANCHOR_YES` | `SB2B_STRUCTURE_YES` | `SB2B_RELATION_YES` | `SB2B_HARNESS_YES` | ANSWER_YES ×4 |
| S2 `mixed_no` | `SB2B_ANCHOR_NO` | `SB2B_STRUCTURE_NO` | `SB2B_RELATION_PARTIAL` | `SB2B_HARNESS_NO` | ANSWER_NO ×4 |
| S3 `insignificant` (effect ≤ 2·SE) | `null` (метка не выдаётся) | `SB2B_STRUCTURE_NO` | `SB2B_RELATION_PARTIAL` | `SB2B_HARNESS_YES` | UNANSWERABLE, ANSWER_NO, ANSWER_NO, ANSWER_YES |
| S4 `insufficient` (нет N=512) | `null` | `SB2B_STRUCTURE_YES` | `SB2B_RELATION_INSUFFICIENT` | `SB2B_HARNESS_YES` | UNANSWERABLE, ANSWER_YES, UNANSWERABLE, ANSWER_YES |

В S3/S4 у всех `UNANSWERABLE` заполнены `next_step` и `budget` (assert внутри `_closed`).

Арифметика синтетики (`1024×64`, V=16, group=8):
- `kl_uni` формулы накопителя vs brute-force KL(uni‖F) по определению: `3.1502690376630125` vs
  `3.150269037663013` → расхождение `4.44e-16`; `KL(C‖C) = −8.4e-18` (самоналожение);
- None-каскад: `san()` → `nan/inf/numpy-NaN/вложенный inf` = `null`, `1.5` и `2.0` целы;
  `paired_se` при n=1 → NaN → в JSON `null`; `M.corr([1],[1])` → NaN → `null`;
  `slope_logN` при 1 точке → `None`; `dump_json_atomic` с `allow_nan=False` на «сыром» NaN бросает
  `ValueError` (`raw_nan_rejected = true`), на `san()`-прогоне пишет и читает обратно;
- алгебра §4 (G-null-id) из `--self-check` зонда: `A_id − A_zero = λ(G+λI)⁻¹` —
  относительное расхождение `3.24e-15 / 4.64e-16 / 2.48e-16` при λ_rel = 0.1 / 1 / 1e3; доля
  прайора в ведущем направлении `λ/(γ_top+λ)` = `0.0816 / 0.4704 / 0.9989` (синтетика, её
  `d_eff=56.8`; боевое число ТЗ `0.77 %` при `d_eff=7.9304` остаётся из ТЗ);
- мини-`run_point` (полный конвейер точки на синтетике с блочно-постоянной истиной):
  `r2_loo` = zero_dense 0.9996 / id_dense 0.9996 / id_diag 0.8682 / zero_diag 0.8682 /
  **id_block 0.9996**; `rescue` = 0.9975 / 0.9975 / 0.0963 / 0.0962 / **0.9976**, EF 0.0834,
  `ro_only` 0.9364, P −13.82, null −10.31, null_id −10.31, uni −9.16; `best_estimator = id_block`;
  assert `r2_loo(id_block) − r2_loo(id_diag) = 0.131 > 0.02` (иначе блочная ячейка вырождается в
  диагональ); упряжь: `lam_rel_A = 1e-4`, `ℓ₀* = 8`, `rescue_B(w*) = +0.9852` против
  `rescue_B(EF) = +0.0738`, `n_distinct_w_by_fold = 8`; `t_s` точки 24.5 с (D=64!);
- `--reanalyze` на фиктивном артефакте: с зондом → `status=ok`, 4 метки YES,
  `verdict_history` = 1 после повторного реанализа, вердикт идемпотентен; без зонда →
  `status=stopped`, `labels=null`; при порче `rescue(zero_dense)` на 1 % →
  `G_ref rel = 1.0e-2 > 1e-4` → `status=stopped`, `labels=null`. CLI `--reanalyze` прогнан
  отдельными процессами на `/tmp/sb2b_fake_art.json` (стор не читался).
- зонд: `--self-check` проходит за 1.8 с (`kl_uni` расхождение `1.67e-16`, ёмкости 4096/4096/64/64,
  точность фита при λ→0 `2.53e-8`, `rel_resid` диагоналей на плотной истине `0.365` — как и должно).

## 8. Само-аудит по чек-листу AGENTS (п.1–9), своими руками, с числами

1. **Одинаковая статистика по сторонам сравнения.** Все кандидаты точки — одним классом `AccU`,
   на одном `eval_pos` (`MAX_EVAL_POS`, `stride` не зависит от кандидата); `rescue(λ)` — на одной
   и той же подвыборке для всех λ и ячеек (assert в self-check: `n_pos` всех кандидатов =
   `n_eval`); KL всегда `KL(C‖F)` (ни разу не `H(F)`); `uni` берётся из накопителя `Q`, т.е. с тех
   же позиций. Числовой контроль: в мини-прогоне `n_pos` = 1024 у всех 11 кандидатов (assert).
2. **Каждая ветка меток достижима** — 4 прогона §7 (YES/NO/PARTIAL/INSUFFICIENT + «метка не
   выдаётся»), каждая ветка подтверждена assert'ом, а не глазами.
3. **Каскад `None`.** `r2_loo` для null/null_id = NaN → `null`; `paired_se` при n<2 — и при
   пустом фолде (не-финитные разности отбрасываются, публикуется `n_finite_folds`) — и `M.corr`
   при n<2 → NaN → `null`; `slope_logN` при <2 точках → `None` (не 0); `rescue` не усредняется и не
   берётся по модулю там, где может отсутствовать (`max(rescue)` берётся только по существующей
   точке 512, иначе ветка INSUFFICIENT).
4. **json.** Все выгрузки через `tools.artifact_io.dump_json_atomic` (`allow_nan=False`), перед этим
   `M.san`; проверено: «сырой» NaN отвергается, санитайзер даёт `null` (`raw_nan_rejected=true`,
   `json_roundtrip_ok=true`); артефакт ≠ stdout (stdout — только лог и маркер).
5. **Бюджет до прогона** — §6, лог «СМЕТА ДО ПРОГОНА», плюс `budget` в артефакте и в каждой точке.
6. **Гейты читаются первыми.** Порядок в коде: `preflight_probe` (STOP-5) → сетка →
   `derive_gates` → лог всех семи гейтов → `stop_reasons` → только затем `derive_labels`;
   при STOP `labels = null`, `status = "stopped"` (§3 H3, m7).
7. **Числа кода vs ТЗ.** `λ_rel` = 8 значений (проверка `lam_at_boundary` на краях — self-check),
   `ℓ₀` = {0.5,1,2,4,8}, пороги `0.5 / 0.1 / +0.1 / 2·SE / 1e-4 / −1 / −0.5` — ровно ТЗ, напечатаны
   в `meta.thresholds`; якорь и EF-пол берутся из артефакта смоука, а не из текста ТЗ.
8. **Мёртвых параметров нет.** `pyflakes` на обоих файлах — 0 замечаний; `grep` по всем
   определениям: ни одного имени, встречающегося ровно 1 раз (только определение); удалены
   мёртвые `rows` в `run_point` зонда, `h_Q/h_F_t` в `fit_fixed_lam`, `gates` в `derive_labels`,
   `CFG_V`, `leverages()`, бессмысленный `assert`. Ключи артефакта: машинно-читаемые
   (`points.*.rescue/kl/fit/se_effect/harness/rescue_lam_curve`, `run_deviations`, `labels`,
   `probe.regen_dev_rel`, `store_manifest.store_sha256`) перечислены в §2; остальные — поля
   публикации (требование §5), читателем которых является ревью/paper.
9. **Ревизии.** `machine = e16s_sb2b`, `machine_subrevision = r2` — в шапке артефакта и в `meta`
   (`meta.thresholds`, `meta.budget`, …); `reanalyze_artifact` добавляет предыдущий вердикт в
   `verdict_history[]` (оба вердикта остаются), пороги из `TH` в этой ревизии не менялись;
   вердикт SB2 r1 не пересчитывается (`sb2_r1_verdict_untouched = true`, свип не запускался).

## 9. Двусмысленности: что решено, а что требует решения оператора (не догадка)

**A1 (блокер по формулировке, ТЗ §4 G-null — противоречие внутри одного абзаца).** ТЗ пишет гейт
как «`rescue(null) < −1` **и** `KL(null) ≤ KL(uni)`» и в следующем предложении объявляет гейт
неинформативным при «`KL(uni) ≥ KL(null)`». Это одно и то же неравенство ⇒ `ok` и
`g_null_informative` не могут выполниться одновременно: при истинном (по смыслу §1.4 и SB2)
исходе «нулевая карта хуже невежества» гейт был бы `ok=false` и, по §7.5, блокировал бы полную
сетку. Сделано: публикуются **обе** читаемости (`ok` — буквально по формуле, `ok_per_intent` —
по смыслу абзаца и по смыслу снятого гейта SB2 `GATE_NULL_MAX = −1.0`, `sweep.py:52`), плюс
поле `contradiction_in_TZ` с цитатой и запись в `deviations[]`
(`kind = tz_contradiction_g_null`). Как STOP (§7.5) трактуется только общий член
`rescue(null) < −1` (оба файла). Пороги не «подкручены»: буквальная формула ТЗ опубликована в
поле `ok`.
**Требуется:** правка формулировки в ТЗ новой ревизией.

**A2 (`rescue(λ)`-кривая vs смета §6).** §2/§4 требуют публиковать всю кривую `rescue(λ_rel)` для
каждой ячейки, но §6 считает 12 проходов, а схема артефакта §5 содержит только `r2_loo_grid`
(без `rescue(λ)`). Полный вариант стоил бы ≈620 TFLOP сверх сметы. Сделано: 40 доп. проходов на
подвыборке ≤1024 поз./точку (те же LOO-карты, та же подвыборка для всех λ/ячеек), отклонение с
арифметикой в `deviations[]` и в `meta.budget`; метки опираются только на полные `rescue`.
Если ревьюеру нужна кривая на полном eval-наборе — это ≈4× к времени, решение за оператором.

**A3 (`assert 512 ∈ points`).** §3/H3 требует и «`assert 512 ∈ points`», и метку
`SB2B_RELATION_INSUFFICIENT`, а промпт требует работающего `--max-n`. Литеральный `assert` убивал
бы прогон вместо метки. Сделано: метка `SB2B_RELATION_INSUFFICIENT` + `status=UNANSWERABLE` +
`next_step/budget`, и отдельная запись `grid_truncated` в отклонениях.

**A4 (`effect` против `2·SE`).** §2 требует SE парных доковых разностей, §2/§3 определяют эффект
как разность публикуемых `rescue` (весь eval-набор). Сделано: в тест идёт
`effect = rescue(a) − rescue(b)` (весь набор) против `2·se_fold_paired`; дополнительно публикуются
`effect_fold_mean` и `diffs_by_fold` (8 чисел), чтобы читающий мог пересчитать и по-другому.
Это не меняет пороги, но фиксирует конвенцию.

**A5 (утечка в H4).** §3 фиксирует «λ только по A-фолдам», но не говорит, на чём учить карту для B.
Сделано строже буквы: карта для B обучается только на A-позициях (B в обучении не участвует), а
для выбора ℓ₀ на A используются LOO-внутри-A карты (иначе ℓ₀ выбирался бы по ин-семплу).
Публикуются `lam_rel_A`, `lam_A`, `r2_loo_A_grid`, `lam_A_at_boundary`.

**A6 («число различных w по фолдам»).** `w` — непрерывная по позициям, «различные» буквально
неопределён. Публикуем `n_distinct_w_by_fold` (различные медианные `w` по 8 фолдам) И
`w_chosen_mean/median`, `w_chosen_frac_ge_0.99`, `w_chosen_frac_le_0.01` — по смыслу m2
(отличить «победа при наименьшем ℓ₀» от «EF по построению», т.е. `w→0`/`w→1` вырождения).

**A7 (строка маркера).** §5 требует поле `marker`, но не фиксирует строку. Выбрано
`SB2B_RELATION_R2_DONE` (+ `SB2B_RELATION_CRASH` при падении, rc=1); зонд сохраняет
`E16S_SB2_PROBE_DONE`.

**A8 (синтетика V=7 из промпта неисполнима).** Наследуемый `Acc.add` считает `recall@10`/`mass@10`
(`sweep.py:245-250`) → `torch.topk(k=10)` падает на `V=7` (`RuntimeError: selected index k out of
range`, воспроизведено). Само-аудит идёт на `V=16` при тех же `1024×64`; остальные числа промпта
(1024 позиций, D=64) соблюдены.

**A9 (`md5` лога в trackio-config).** Правило repo требует `md5` лога в config; лог = stdout-редирект
раннера, его md5 физически неизвестен в момент `trackio.init` (и меняется во время прогона).
Записаны `log`, `started_at`, этапы (`stage`), `status`/`finished_at` в `finally` — как в SB1/SB2.

**A10 (внешнее ревью смотрело другую редакцию).** `docs/dynamic/TZ_S11R6_SB2B_REVIEW_R2.md`
(sha `05d1e1a3…`, VERDICT REVISE) цитирует sha ТЗ `a5339792…`, а на диске r2 = `5b2d3596…`.
По AGENTS п.8 проверил по актуальному тексту: оба его MAJOR-блокера в r2 закрыты — Б-1 (λ для
`null`/`null_id` не назначен) закрыт §2 («λ наследуется от `zero_dense`», реализовано с
`lam_rel_source`), Б-2 (`id_block` был диагональным) закрыт §2 (блочно-постоянная матрица, 8 192 —
реализовано и проверено числом, §5 этих заметок). Его замена STOP-2 (`rescue(null_id) <
rescue(EF) − 0.05`) в актуальном §4/§7 отсутствует — не реализовано (это смена правила, не моя
полномочия); при унаследованном λ_rel ≈ 0.1–1 ожидаем `rescue(null_id) ≈ rescue(null) ≈ −12`,
т.е. STOP-2 не «монетка» (монеткой он был бы при λ_rel ≫ 1, где `A_id → A_zero + I`).

**A11 (числа, которых нет во входах).** Из ТЗ требует-чисел, отсутствующих в артефактах-входах,
только два: (а) `KL(uni‖F)` — ТЗ сам констатирует «не измерено», поэтому он и вычисляется машиной
и зондом (стоимость 0); (б) артефакт зонда `results/E16s/sb2_probe_relation.json` — его нет на
диске, поэтому `preflight_probe` сейчас дал бы `STOP-5: артефакт зонда отсутствует` (проверено
на фиктивном артефакте: `status=stopped`, `labels=null`). Ничего не выдумывалось.

## 10. Порядок запуска (после ревью этой записки; я не запускал)

1. зонд: `setsid nohup ./run_one.sh sb2b_probe "python experiments/e16/e16s_sb2_probe_relation.py --grid 16" >/dev/null 2>&1 &`
   (смета зонда ≈4 TFLOP ≈ 1 мин, §6). Читать первыми: `gates.G_anchor_regen.rel` (допуск 1e-4),
   `gates.G_EF_floor.rel`, `gates.G_P`, `gates.G_null` (`kl_uni` vs `kl_null`,
   `g_null_informative`), `gates.G_null_id.stop2`, `gates.G_lam.lam_at_boundary`. Провал любого из
   `G_anchor_regen/G_P/G_null` = полная сетка не запускается (§7.5).
2. полная сетка: `setsid nohup ./run_one.sh sb2b_machine "python experiments/e16/e16s_sb2b_relation.py" >/dev/null 2>&1 &`
   (одна CPU-задача, гейт `avail ≥ 10 ГБ`; смета печатается до прогона: ≈329 TFLOP ≈ 57 мин,
   пик RSS ≈ 4.5–5 ГБ). Деградационный запуск — с `--max-n 64` (тогда H3 обязан дать
   `SB2B_RELATION_INSUFFICIENT`, и это ожидаемое поведение, а не баг).
3. пересчёт вердикта — только диск-онли: `python experiments/e16/e16s_sb2b_relation.py --reanalyze results/E16s/sb2b_relation_r2.json`
   (стор не читается; прежний вердикт уходит в `verdict_history[]`).
4. trackio: runs `exp110_e16s_sb2b_relation_r2` (машина) и `exp109_e16s_sb2_probe_relation_r2`
   (зонд) — ревизия в имени, `stage`-точки на границах этапов, `status` в `finally`.

## 11. Что здесь НЕ является результатом

Ни одна метка не опубликована: полная сетка не запускалась, артефактов `results/E16s/*` не
создавалось (кроме служебных `/tmp`-файков само-аудита). Все четыре `SB2B_*`-метки = «не
исполнялось»; этот файл — отчёт о коде и само-аудите, а не вердикт.

## 12. r3-патч (после правки ТЗ и внешних ревью R4/R5; писал не исполнитель, а автор ТЗ)

ТЗ стало r3 (`docs/TZ_E16S_SB2B.md`, sha256 `c29d1184…`), правки — A1/A2/A3/A10 из §9 выше
(карта — §9.1 ТЗ). Что изменилось в коде относительно отчёта выше:

| файл | было (по r2) | стало (r3) | sha256 |
|---|---|---|---|
| `experiments/e16/e16s_sb2b_relation.py` | `REV=r2`, `OUT_NAME=sb2b_relation_r2.json`, маркер `..._R2_DONE`, `G_null.ok = cat ∧ KL(null) ≤ KL(uni)` + `ok_per_intent`/`contradiction_in_TZ` | `REV/OUT_NAME/marker` = r3; `G_null.ok = cat` (единственный STOP-член), KL → флаг `g_null_informative = (KL(null) > KL(uni))` и `deviations[g_null_uninformative]`; `preflight_probe` берёт поведенческий член из ЧИСЛА зонда (`probe.points.16.rescue.null`), а не из поля `ok`; `tz_section6` = 30 836 поз./188.2 TFLOP/32.5 мин; `--threads` + `threads` в артефакте; `MODEL_DIR` — env-override `PRISM_E16S_MODEL_DIR` | `5888cbb3…` |
| `experiments/e16/e16s_sb2_probe_relation.py` | `REV=r2`, `G_null.ok` склеен с KL | `REV=r3`, `G_null.ok = cat`, `ok_per_intent`/`contradiction_in_TZ` удалены, `g_null_uninformative` — в `deviations[]` (не STOP), `--threads`, env-override `MODEL_DIR` | `84e0078b…` |
| `docs/TZ_E16S_SB2B.md` | r2, sha `5b2d3596…` | r3: §4 G-null разведён, §6 = 324.6 TFLOP ≈ 56 мин (числа по `lens` манифеста, не «≈30.5k»), §3/H3 без `assert`, §4 G-null-id с письменным отклонением STOP-2 ревью R2, §9.1 | `c29d1184…` |

Само-аудит r3 (прогнан заново, `--self-check`, маркер `SB2B_RELATION_R3_DONE`): 4 сценария меток без
изменений; **новые** проверки G-null — (а) флаг true ⇒ отклонений нет; (б) `KL(null) < KL(uni)` ⇒
`deviations=[g_null_uninformative]` при `status=ok` и метках (не STOP); (в) `rescue(null) = −0.5` ⇒ STOP-5
и `labels=null`; (г) регрессия MAJOR-1: зонд со старым склеенным `ok=false`, но честным `rescue.null = −12.14`
**не** глушит сетку (`stop=[]`), а `rescue.null = −0.5` при `ok=true` — глушит.

Внешние ревью правки: `docs/dynamic/TZ_E16S_SB2B_REVIEW_R4.md` (REVISE: 2 MAJOR — зонд остался на r2-склейке,
которую машина читала как `ok`; обратный знак в пояснении §4 — оба закрыты) и
`docs/dynamic/TZ_E16S_SB2B_REVIEW_R5.md` (закрытие). NOTES §7/§10 выше описывают прогоны/имена **r2**:
после патча имена файлов — `sb2b_relation_r3.json`, `SB2B_RELATION_R3_DONE`,
trackio `exp110_e16s_sb2b_relation_r3` / `exp109_e16s_sb2_probe_relation_r3`.

SB2B_EXEC_DONE
