# ТЗ AT0_11c r3 — формализация вердиктов A/B/C (disk-only, из аудиторского реанализа)

**Машина:** AT0_11c, ревизия **r3** (официальная ревизия машины по плану §10 аудита).
**Исполнитель:** одна модель, один скрипт, один прогон.
**Основа:** аудит `docs/dynamic/AT0_10_11_METHOD_AUDIT.md` §6 (D5: блок A — дилюция
`1/(p+1)`, правильный observable `R(p)=A_start(p)·(p+1)` → ANCHOR_GROWTH), §7 (D6: блок C —
измерена не та величина, правильные `H_full`, `H/ln(p+1)`, recency → CONCENTRATING),
D1 (масштаб нуля: нуль той же агрегации, что статистика). **Артефакт-основа** (план §10):
`results/_audit_checks/at0_11c_audit_reanalysis.json` (sha `dc68d56854b0521d`) — аудиторский
реанализ, который уже выполнил forward (eager-attention, 6 FA-блоков) и сохранил пуловые
статистики с **правильным нулём среднего** (D1-фикс).

**Данные:** ТОЛЬКО диск — читает `at0_11c_audit_reanalysis.json` + `at0_11c_attention.json`
(r2). **Ноль forward в r3.** (Per-doc стор рядов внимания — отдельный follow-up с forward,
открытый вопрос §11.3 аудита; НЕ часть этого disk-only прогона.)

## 0. Вопрос

r2 публиковал вердикты A/B/C по (a) **не тем наблюдаемым** (A: сырой `C_start` с дилюцией;
C: энтропия на 8 ключах) и (b) **неправильным масштабом нуля** (пул per-doc вместо нуля
среднего). Аудит определил правильные наблюдаемые и пересчитал их с нулём среднего
(реанализ). Вопрос r3: **формализовать вердикты A/B/C машины по правильным наблюдаемым и
нулю среднего** (F23, как в пре-рег r2), опубликовав ОБА вердикта (r2 опубликованный +
r3 действующий, правило 10 AGENTS.md).

## 1. Наблюдаемые (правильные, из реанализа; вердикт — на F23, как в пре-рег r2)

- **A (anchoring):** `R(p) = A_start(p)·(p+1)` (перепредставленность key-0 относительно
  uniform; R=1 ⇔ как случайное). Статистики per FA-слой (пул = среднее по 32 докам):
  `trend(L) = Spearman(R(p), p)` и `R_end(L) = mean_{p∈[120,127]} R(p)`. В реанализе:
  блок `F{L}_A_R_trend` (`obs_pooled`=trend, `z`, `sign_pos`, `R_end_mean`, `R_end_gt1`).
- **B (locality):** `ρ_d = Spearman(A_prev(p), p)` (F23, 128 точек), пул = среднее по докам
  (тот же observable, что в r2). В реанализе: блок `F{L}_B_rho_Aprev` (`obs_pooled`=ρ_pooled,
  `null_mean_p99_abs`, `p_correct`, `z`, `sign_pos`).
- **C (entropy):** `H_norm_trend(L)` = тренд `H_full(p)/ln(p+1)` (нормированная полная
  энтропия; падает ⇒ концентрируется) и `recency_trend(L)` = тренд
  `Rl(p) = A_last·(p+1)/min(p+1,8)` (относительная recency; 1 = равномерно). В реанализе:
  блоки `F{L}_C_Hnorm_trend`, `F{L}_D_recency_trend`.

## 2. Блоки и a priori правила (вердикт — на F23, как в пре-рег r2; числовая база = реанализ)

- **A r3:** `ANCHOR_GROWTH` если `R_end_mean(F23) > 1` И `trend(F23) > 0` И `|z_trend(F23)| ≥ 3`;
  иначе `NO_ANCHOR_GROWTH`.
  (Обоснование: relative weight key-0 в конце префилла выше uniform (R_end>1) И растёт с
  позицией (положительный значимый тренд). Числа всех 6 слоёв публикуются.)
- **B r3:** `LOCALITY_TREND` если `|ρ_pooled(F23)| > null_mean_p99_abs(F23)` И
  `p_correct(F23) < 0.05`; иначе `STATIONARY_LOCALITY`. (Тот же observable, что r2; нуль —
  среднего, D1-фикс. `p_as_published` r2 = 0.0 ⇒ вердикт ожидается без изменений.)
- **C r3:** `CONCENTRATING` если (`H_norm_trend(F23) < 0` И `|z| ≥ 3`) И
  (`recency_trend(F23) > 0` И `|z| ≥ 3`); иначе `STATIONARY_ENTROPY`.
  (Обоснование: нормированная энтропия падает (поддержка концентрируется) И recency растёт —
  внимание концентрируется на sink (key-0) + recency, а не смазывается.)

> Вердикт обязан вытекать из чисел реанализа, а не из ожидаемых в аудите. Ожидаемые
> (для самопроверки, не для решения): A `ANCHOR_GROWTH` (R_end 1.865, trend +0.168, z +12.0),
> B `LOCALITY_TREND` (ρ −0.406, p 0.0), C `CONCENTRATING` (Hnorm −0.3996 z −25.7, recency
> +0.8588 z +56.7). Если числа дают другой вердикт — публикуется тот, что дают числа.

## 3. Контроли (гейты; нарушение = ABORT, вердиктов нет)

- **C1 (провенанс реанализа):** `sha256(at0_11c_audit_reanalysis.json)` = `dc68d56854b0521d…`;
  `status=ok`, `nd=32`, `B=200`, `layers=[3,7,11,15,19,23]`; все 4 нужных F23-блока
  (`F23_A_R_trend`, `F23_B_rho_Aprev`, `F23_C_Hnorm_trend`, `F23_D_recency_trend`)
  присутствуют.
- **C2 (провенанс r2):** `sha256(at0_11c_attention.json)` = `2c51427418995ffa…`;
  `verdicts` = `{A_anchoring: NO_ANCHOR_END, B_locality: LOCALITY_TREND,
  C_entropy: STATIONARY_ENTROPY}`.
- **C3 (структура):** все величины, используемые в правилах (§2), присутствуют, конечны
  (no NaN/None): R_end_mean(F23), trend(F23), z_trend(F23), ρ_pooled(F23),
  null_mean_p99_abs(F23), p_correct(F23), H_norm_trend(F23), z_hnorm(F23), recency(F23),
  z_rec(F23).
- **C4 (согласованность):** `R_end_gt1(F23) ≤ 32`; `sign_pos(F23) ≤ 32`; `p_correct(F23) ∈ [0,1]`.

## 4. Проведение

- Скрипт: `experiments/_audit_checks/at0_11c_r3_rederive.py` (disk-only, <1 мин).
- Запуск ТОЛЬКО: `setsid nohup ./run_one.sh at0_11c_r3 ".venv/bin/python -u experiments/_audit_checks/at0_11c_r3_rederive.py" < /dev/null &`
  (лог `/tmp/at0_11c_r3.log`, в конце `RUN_RC`; BUSY = читать лог, не перезапускать).
- trackio: run name `at0_11c_r3_rev_r1`, group REVISION, import в try/except (trackio сломан
  `ImportError httpx`), поле `trackio {ok, error}` в артефакт.
- Смоук: `AT11C_R3_SMOKE=1` — гейты report-only, вердиктов нет, `status: SMOKE`.

## 5. Артефакт

`results/_audit_checks/at0_11c_attention_r3.json` (машина AT0_11c, subrevision **r3**,
`dump_json_atomic`, маркер `AT0_11C_R3_DONE`). Обязательные поля:
- `status: ok`, `machine_subrevision: r3`, `marker: AT0_11C_R3_DONE`, `nd: 32`,
  `B: 200`, `fa_layers: [3,7,11,15,19,23]`, `controls` (C1–C4 + `gates` bool-карта).
- `block_A`: per 6 слоёв `{trend, z, sign_pos, R_end_mean, R_end_gt1}`; `verdict_prev:
  NO_ANCHOR_END`, `verdict: <r3>` (на F23), `rule`.
- `block_B`: `rho_pooled_F23`, `null_mean_p99_abs`, `p_correct`, `z`, `sign_pos`;
  `verdict_prev: LOCALITY_TREND`, `verdict: <r3>`, `rule`.
- `block_C`: per 6 слоёв `{Hnorm_trend, z_hnorm, recency_trend, z_rec}`; `verdict_prev:
  STATIONARY_ENTROPY`, `verdict: <r3>` (на F23), `rule`.
- `published_prev`: `{machine_subrevision: r2, artifact: at0_11c_attention.json,
  sha256: 2c51427418995ffa…, verdicts: {A: NO_ANCHOR_END, B: LOCALITY_TREND,
  C: STATIONARY_ENTROPY}}`.
- `verdicts_delta`: `{A: [NO_ANCHOR_END, <r3>], B: [LOCALITY_TREND, <r3>],
  C: [STATIONARY_ENTROPY, <r3>]}`.
- `prereg`: путь+sha256 ТЗ ревизии; `sources`: sha256 реанализа + r2 + скрипт.
- `note`: «disk-only формализация из `at0_11c_audit_reanalysis.json` (forward уже выполнен
  реанализом); per-doc стор рядов внимания — follow-up с forward (открытый вопрос §11.3
  аудита), не часть этого прогона».
- `trackio: {ok, error}`, `duration_s`, `script_sha256`, `marker`.

## 6. После прогона (в том же коммите)

- `docs/dynamic/AT0_10_11_METHOD_AUDIT.md` §6/§7: «формализовано в r3 (артефакт + sha)»;
  §10: AT0_11c r3 ✅ (disk-only; per-doc стор — follow-up); §13: добавить блок 3 (AT0_11c r3).
- `docs/dynamic/AT0_11_WHERE_NEXT.md`: ⚠-баннер — AT0_11c r3 выполнен (вердикты).
- `docs/dynamic/TZ_AT0_11c_attention.md`: строка «действующая ревизия — r3, артефакт …».
- Открытый вопрос §11.3 (per-doc ряды внимания, forward) — остаётся открытым (follow-up).
- CJK-гейт по всем изменённым файлам; `tools/gate_all.sh` rc=0; коммит явными путями.

**Маркер ТЗ:** `AT0_11C_R3_TZ_DONE`
