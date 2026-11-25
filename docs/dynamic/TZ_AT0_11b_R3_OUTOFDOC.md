# ТЗ AT0_11b r3 — out-of-doc gap₁₂ (disk-only, стор не перепускается)

**Машина:** AT0_11b, ревизия **r3** (официальная ревизия машины по плану §10 аудита).
**Исполнитель:** одна модель, один скрипт, один прогон.
**Основа:** аудит `docs/dynamic/AT0_10_11_METHOD_AUDIT.md` §5 (дефект D4: in-sample фит
1024×1024 на 4096 точках; out-of-doc R²(L6)=0.0081) и открытый вопрос §11: «`PROBE_BETTER`
(gap₁₂ = 9.0568 в r2) пересчитать на out-of-doc базе — in-sample разрыв мало что говорит».

**Данные:** ТОЛЬКО диск — кэши E-27b (`jc_a` L6/L12/L18, `jc_b` L19/L22/L23, хранят h_l)
+ `data/pool_exp27b_20261006.json` + таблица эмбеддингов E (safetensors, 1.0 ГБ f32).
**Ноль forward-прогонов, полная модель НЕ грузится.** Raw lens — тождественный readout
`h_l @ E^T` (нет фитa), tuned lens — `T_l = lstsq(X_l → X_23)` (только lstsq, без forward).

## 0. Вопрос

r2 публиковал вердикты по **in-sample** CEp переобученной карты: A=`PROBE_DEPTH`,
B=`PROBE_BETTER` (gap₁₂=9.0568). Аудит: in-sample R²(L6)=0.7221 при out-of-doc **0.0081** —
кривая CEp и gap на in-sample числах ничего не говорят о «сборке по глубине». Вопрос r3:
**каковы out-of-doc CEp (raw и tuned) и out-of-doc gap₁₂, и каков вердикт A/B на честных
out-of-doc числах.** Оба вердикта (r2 in-sample и r3 out-of-doc) публикуются (правило 10
AGENTS.md: все опубликованные вердикты остаются в доках).

## 1. Наблюдаемые (disk-only)

Для каждого l ∈ {6,12,18,19,22,23}:
- `h_series` — то же, что в r2: `H[(dom,si,127−p)]`, p=0..127, [128,1024].
- **Raw CEp** (тождественный readout, без фитa): `z_raw = H @ E^T`; `CE_raw(d,p) =
  −log softmax(z_raw)[y(p)]`, y(p) = истинный токен (ids[1:129]). Среднее по 128 позициям →
  per-doc `CEr_doc(d,l)`. Это disk-only: h из кэша, E из safetensors, фит не нужен.
- **Tuned CEp in-sample** (репродукция r2): `T_l = lstsq(X_l → X_23)` на **всех 32** дока
  (как в r2), `W_l = T_l.T @ E.T`, `CE_probe(d,p) = −log softmax(H @ W_l)[y(p)]`.
- **Tuned CEp out-of-doc** (репродукция r2 `block_D_crossdoc` + основа gap): `T_l` fit на
  **28** дока (все − holdout), тест на **4** holdout (wiki:0, math:0, code:0, chat:0), тот
  же holdout, что в r2. Per-doc `CEp_doc_o2d(d,l)` на 4 holdout.
- **gap_insample(l)** = CEr_mean_insample(l) − CEp_mean_insample(l) (репродукция r2).
- **gap_o2d(l)** = mean_{holdout} CE_raw(d,l) − mean_{holdout} CEp_o2d(d,l) — **основной
  результат** (gap₁₂_o2d = gap_o2d(12)).

## 2. Блоки и правила (правила НЕ меняются; меняется ТОЛЬКО числовая база — in-sample → out-of-doc)

### A. Кривая CEp проб (out-of-doc)
**Вердикт A r3** (по out-of-doc tuned CEp, те же пороги, что в пре-рег r1/r2):
- `PROBE_MONOTONE` — если ВСЕ 5 последовательных разностей CEp_o2d(l) > CEp_o2d(l+1) строго
  (l = 6→12→18→19→22→23).
- `PROBE_DEPTH` — иначе, если `CEp_o2d(6) − CEp_o2d(23) > 0.5` nats.
- `NO_PROBE_DEPTH` — иначе.

> Аудит §5: на out-of-doc числах r2 (5.5024/5.1355/3.6701/3.4276/2.7577/2.3935) все 5
> разностей > 0 ⇒ ожидается `PROBE_MONOTONE`. Но вердикт обязан вытекать из пересчитанных
> r3 чисел, а не из ожидания.

### B. Raw vs probe (out-of-doc)
**Вердикт B r3** (тот же порог, что в пре-рег r1/r2):
- `PROBE_BETTER` — если `gap_o2d(12) > 0.2` nats.
- `RAW_ENOUGH` — иначе.

> Аудит §11: r2 gap₁₂ = 9.0568 — in-sample, тривиально проходится гейт «> 0.2». r3
> пересчитывает gap на out-of-doc: raw (без фитa) vs tuned (fit на 28). Ожидание: gap_o2d(12)
> всё равно велик (raw lens средний слой плох) ⇒ `PROBE_BETTER`, но величина — честная.
> Если gap_o2d(12) ≤ 0.2 ⇒ `RAW_ENOUGH` (это тоже валидный результат: смена readout
> out-of-doc не даёт).

### C. Контроли (гейты; нарушение = ABORT, вердиктов нет)
- **C1 (пул):** `pool_fp` 4/4 совпадает с пересчётом (wiki 0cc16ec344e2, math e71cc282c85d,
  code 209e83b1898b, chat 2afac288344a).
- **C2 (пайплайн):** `max|softmax(H_L23 @ E^T)[U128] − P128_RAW| ≤ 1e-5` по 100 случайным
  ключам (seed 3, как в r2).
- **C3 (провенанс, f32-репродукция r2, tol 1e-4):** все ключи ≤ tol, иначе ABORT:
  - in-sample `CEp_mean` (6 слоёв): r2 = 3.4182 / 3.3362 / 2.8706 / 2.9012 / 2.7269 / 2.5499
  - in-sample `CEr_mean` (6 слоёв): r2 = 12.3872 / 12.3929 / 12.0844 / 12.0524 / 11.5486 / 2.5499
  - in-sample `gap` (6 слоёв): r2 = 8.9690 / 9.0568 / 9.2138 / 9.1511 / 8.8217 / 0.0
  - out-of-doc `CEp_mean_per_layer` (6 слоёв): r2 = 5.5024 / 5.1355 / 3.6701 / 3.4276 / 2.7577 / 2.3935
  - `R2` in-sample (6 слоёв): r2 = 0.7221 / 0.7415 / 0.8603 / 0.8880 / 0.9647 / 1.0
  - `R2_out_of_doc` (6 слоёв): r2 = 0.0081 / 0.0907 / 0.4669 / 0.5771 / 0.8687 / 1.0
- **C4 (структура):** 32 дока, S=128, 6 слоёв, holdout ровно 4, no NaN/None в пересчитанных
  величинах, rank(T_l) = 1024 для всех l (иначе ABORT).

> **Правка гейта после первого ABORT (если случится) фиксируется в поле `gates_revision`
> артефакта; решающие правила (§2 A/B) НЕ меняются.** (Прецедент AT0_11 r3.)

## 3. Проведение

- Скрипт: `experiments/_audit_checks/at0_11b_r3_outofdoc.py`.
- Запуск ТОЛЬКО: `setsid nohup ./run_one.sh at0_11b_r3 ".venv/bin/python -u experiments/_audit_checks/at0_11b_r3_outofdoc.py" < /dev/null &`
  (лог `/tmp/at0_11b_r3.log`, в конце `RUN_RC`; BUSY = читать лог, не перезапускать).
- trackio: run name `at0_11b_r3_rev_r1`, group REVISION, import в try/except (trackio
  сломан: `ImportError httpx`), поле `trackio {ok, error}` в артефакт.
- Смоук: `AT11B_MAXDOCS=2 AT11B_R3_OUT_SUFFIX=_smoke` — пишет `status: SMOKE`,
  гейты C1/C2/C3 report-only, вердиктов нет. (В r3 нет MC-нулей — env `B` не
  существует; единственный RNG — пайплайн-контроль seed 3.)

## 4. Артефакт

`results/_audit_checks/at0_11b_tuned_lens_r3.json` (машина AT0_11b, subrevision **r3**,
`dump_json_atomic`, маркер `AT0_11B_R3_DONE`). Обязательные поля:
- `status: ok`, `machine_subrevision: r3`, `marker: AT0_11B_R3_DONE`, `n_docs: 32`,
  `S: 128`, `layers: [6,12,18,19,22,23]`, `seed: 3` (единственный RNG — пайплайн-
  контроль; прогон иначе детерминирован), `pool_fp`, `controls` (C1–C4 +
  `gates` bool-карта), `gates_revision` (если была правка гейтов).
- `CEp_insample`, `CEr_insample`, `gap_insample` (по 6 слоям, репродукция r2).
- `CEp_o2d`, `gap_o2d` (по 6 слоям; `gap_o2d[12]` — основной результат).
- `block_A`: `{verdict_prev: PROBE_DEPTH, verdict: <r3>, rule, CEp_o2d_curve, diffs_o2d}`.
- `block_B`: `{verdict_prev: PROBE_BETTER, gap_12_prev: 9.0568, verdict: <r3>,
  gap_12_o2d, rule}`.
- `published_prev`: `{machine_subrevision: r2, artifact: at0_11b_tuned_lens.json,
  sha256, verdicts: {A: PROBE_DEPTH, B: PROBE_BETTER}}` (оба старых вердикта — история).
- `verdicts_delta`: `{A: (PROBE_DEPTH, <r3>), B: (PROBE_BETTER, <r3>)}`.
- `prereg`: путь+sha256 ТЗ ревизии; `prereg_original`: путь+sha256 `TZ_AT0_11b_tuned_lens.md`.
- `sources`: sha256 всех входов (6 кэшей, E, pool, prev-артефакт) с размерами.
- `store`: `results/_audit_checks/store/at0_11b_r3/series.npz` — per-doc raw CEp [32,6],
  per-doc in-sample tuned CEp [32,6], per-holdout-doc out-of-doc tuned CEp [4,6], docs;
  `store_sha256` в артефакт.
- `trackio: {ok, error}`, `duration_s`, `script_sha256`.

## 5. После прогона (в том же коммите)

- `docs/dynamic/AT0_10_11_METHOD_AUDIT.md` §5/§11: gap₁₂_o2d + вердикт B; §10: AT0_11b r3 ✅
  (артефакт + sha).
- `docs/dynamic/AT0_11_WHERE_NEXT.md`: ⚠-баннер — AT0_11b r3 выполнен (вердикты).
- `docs/dynamic/TZ_AT0_11b_tuned_lens.md`: строка «действующая ревизия — r3, артефакт …».
- CJK-гейт по всем изменённым файлам; `tools/gate_all.sh` rc=0; коммит явными путями.

**Маркер ТЗ:** `AT0_11B_R3_TZ_DONE`
