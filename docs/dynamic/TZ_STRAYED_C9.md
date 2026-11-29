# TZ STRAYED C9: E-28 + E-29 — средний угол, overlap, tr(F)/D (N8), C_F/(tr F/D)

Статус: draft v1.1 (2026-11-28). Runbook: docs/dynamic/STRAYED_RUNBOOK.md §C9.
Машина: e28_e29_angles_nulls r1. Протокол: disk-only реанализ кэша (без модели),
прогон через run_one.sh + trackio (прецедент C4).

## 0. Scope (runbook §C9 дословно)

«Заменить max-угол на средний угол и overlap (из тех же грамианов); добавить нули
tr(F)/D (сейчас N8 — число из карточки, 8.3/1024: пересчитать из кэша, чтобы N8
перестал зависеть от текста); пересчитать C_F/(tr F/D). Артефакт:
results/e28_e29_angles_nulls.json; если tr(F)/D пересчитан — в сводке явно новое
значение и предложение обновить N8.»

C9 — **реанализ**, не тест гипотезы. Вердикт описательный: какие числа карточек
воспроизводятся на кэше на диске (и каким вариантом протокола), какое новое
значение N8.

## 1. Контент (источник ТОЛЬКО /data/prism_kernels/exp27b/results/
exp27b_jcache_L{6,12,18,19,22,23}.pt: JR = raw logit-Jacobian ∂z/∂h [K=128,
D=1024], P128 = normalized p (sum=1), P128_RAW = raw sub-stochastic p (sum<1),
H = hidden state; S=128, 8 дока/домен × 4 домена = 32 дока/слой)

Per слой L, per (dom, si): один batched SVD [128,128,1024] на док
(`torch.linalg.svd(full_matrices=False)` — тот же путь, что exp28
`right_subspaces`), r-sweep {8,16,32} — префиксы одного Vh:

1. **Средний угол** (замена max-угла E-28, из тех же грамианов):
   M(t) = V_r(t)^T V_r(t+1) [r,r], batched: `torch.einsum('tdi,tdj->tij',
   V[:-1], V[1:])` (V [S,D,r]; **внимание**: в v1.0 было 'tdk,udk->tud' —
   неверно, t/u независимы и r-ось сконтрагируется — исправлено по TZ-ревью
   MAJOR 2). σ = `torch.linalg.svdvals(M)`.
   - mean_angle(t) = (1/r) Σ_i arccos σ_i — **главная метрика**;
   - max_angle(t) = max_i arccos σ_i (для сверки с Δ_SVD артефакта E-28).
2. **Overlap** (из тех же грамианов): overlap(t) = ‖M(t)‖²_F / r
   (= Σ_i σ_i² / r).
3. **trF/D** (пересчёт N8): trF(t) = Σ_k p_k‖J_k‖² − ‖Σ_k p_k J_k‖²
   (= tr(J^T F_p J); формула exp29_fisher.py L181-183 дословно: rows2,
   mu, trF). **4 варианта**
   (диагностика карточного T_eff = 8.3, TZ §2.2):
   - trF_D_s128_norm: P128, позиции t=0..127 (протокол артефакта exp29);
   - trF_D_s64_norm: P128, позиции t=0..63 (протокол карточки: S=64; causal —
     J_t на t<64 идентичен при S=64 и S=128);
   - trF_D_s128_raw: P128_RAW, t=0..127;
   - trF_D_s64_raw: P128_RAW, t=0..63.
   (trF gauge-инвариантен при Σp=1: J−μ не меняет tr(J^T F J) — F·1 = 0.)
   **Ограничение формата:** оригинальный кэш (L19) не имеет P128_RAW
   (exp27b docstring: «old ckpts lacking it resume via ck.get(...), so a
   fresh run is only needed to populate it» — задокументированный
   designed-сценарий) → raw-варианты для такого слоя = null + note;
   нормализованные варианты и углы — полные. L6 (N8-цель) — ребилд,
   P128_RAW есть → G2 по всем 4 вариантам.
4. **C_F lag1** — точная реплика exp29 `batched_cf` (raw J, P128, H, L=1,
   S=128; cf = d·q/‖d‖², d = h_{t+1}−h_t, q = Σ_k p_k(y_k−Σ_j p_j y_j) J_k,
   y_k = J_k·d; без кросс-доков), cf_lag1_s128; плюс cf_lag1_s64 (срез
   t=0..63, протокол карточки).
5. **C_F/(trF/D)**: cf_lag1_s128 / trF_D_s128_norm (согласованный протокол).

## 2. Провенанс (факты; в артефакт, с assert'ами)

0. **Кэш на диске ≠ кэш артефактов E-28/E-29 (проверено до TZ):**
   - L19: sha256_16 = 0b31baff7dbc6e38 = manifest эксп28/29 (оригинал,
     mtime 2026-10-02);
   - L6/12/18/22/23: sha на диске (6d6b8ce7/976079ce/e2a03bc3/36ed09eb/
     af125051) ≠ manifest (d014a6d5/650c9be5/2e9e7112/f301b7a2/4a22df13);
     mtime 2026-10-06, params_raw.source = «local-cpu-injection from
     exp27b_pool_ids_L23.pt» — пересборка; pool_fp совпадает (тот же пул).
   - Вывод: C9 — реанализ на ТЕКУЩЕМ кэше; расхождение/совпадение с
     артефактами (считанными на оригинальном кэше) — часть результата.
1. **Карточка E-28 = артефакт exp28 (факт СОВПАДЕНИЯ, сверено по
   ref-exp.md «### E-28» и results/exp28_leaf_structure.json):** Δ_SVD(r16)
   карточка 1.549/1.542/1.495/1.483/1.378/0.266 = артефакт delta_mean(r16)
   1.5490/1.5424/1.4955/1.4828/1.3782/0.2662 (все 6 слоёв, разность < 0.002).
   Карточка: L6–L22 — случайный уровень, L23 — лист (0.266 rad, 15.3°);
   κ (голономия) 3.960→0.018. Расхождений по E-28 нет.
2. **Карточка E-29 vs артефакт exp29 (факт ЧАСТИЧНОГО расхождения,
   ref-exp.md «### E-29» vs results/exp29_fisher.json):**
   - T_eff: карточка 8.3/8.3/7.9/7.7/7.3/7.1 (flat, S=64) vs артефакт
     58.368/72.817/32.845/27.170/19.981/0.209 (S=128) — расхождение на всех
     слоях: карточка = 0.11–0.37 × артефакт (L6–L22: 0.142/0.114/0.241/
     0.283/0.365); на L23 артефакт (0.209) в 34× ниже карточки (7.1);
   - C intra (cosine H): карточка 0.579/0.598/0.610/0.607/0.641/0.615 =
     артефакт 0.5791/0.5980/0.6103/0.6068/0.6412/0.6153 — совпадает (H-based,
     от J не зависит);
   - C_F lag1: карточка 0.038/0.050/0.053/0.053/0.055/0.003 vs артефакт
     0.16737/0.18660/0.06260/0.05332/0.05412/0.00039 — совпадает в пределах
     2% на L19/L22 (0.053/0.055 vs 0.05332/0.05412), расхождение ×3.7–4.4 на
     L6/L12 и ×7.7 на L23;
   - Вывод: J-зависимые числа карточки E-29 (T_eff, C_F на L6/L12/L23) не
     являются числами коммит-артефакта; C (H-based) — совпадает. C9
     устанавливает, воспроизводится ли T_eff = 8.3 каким-либо вариантом
     протокола на кэше на диске (§3, варианты trF).
3. **N8 (results/_audit_checks/null_registry.json):** id
   N8_cf_trace_frac, null_value = 0.00810546875 = 8.3/1024, formula
   «tr(F)/D, T_eff = 8.3 (L6)», source = docs/ref-exp.md (строка таблицы
   E-29), note: «число из карточки, не из артефакта: T_eff не сохранён.
   Первый кандидат на пересчёт в C9». C9 пересчитывает — новое значение N8
   с провенансом (какой кэш, mtime, вариант протокола).
4. **Прямые проверки кэша (выполнены до TZ, зафиксированы в артефакте):**
   - L6 (ребилд), (wiki,0), raw J: max-углы t=0..5 → 1.540/1.564/1.563/
     1.559/1.529 (≈π/2 = 1.5708); gauge-free (J−p-mean): 1.550/1.530/1.557/
     1.563/1.537; ‖pᵀJ‖/‖J‖ = 0.099 ≠ 0 → кэш raw (sanity exp29);
   - L19 (оригинал), (wiki,0), raw J: max-углы t=0..6 → 1.552/1.523/1.422/
     1.495/1.550/1.410/1.561 (max ≈π/2; mean по r = 0.56–0.89 — глубже =
     стабильнее); trF (t=0..7): 12.2/6.0/30.8/13.8/4.9/1.1/7.4/24.2
     (артефакт T_eff L19 = 27.17 на этом же кэше — тот же порядок).
   - Артефакт exp29 T_eff_by_pos L6: mean_all = 58.368, mean_first64 =
     58.434 (срез S=64 НЕ меняет T_eff на L6 — срез не объясняет 8.3).

## 3. Метод

1. **Подпространства**: per (L, dom, si): J_stack [128,128,1024] →
   `torch.linalg.svd(full_matrices=False)` → Vh [128,128,1024]; V_r =
   Vh[:,:r].T [128,1024,r]; r ∈ {8,16,32} — префиксы одного SVD;
   M(t) = `torch.einsum('tdi,tdj->tij', V_r[:-1], V_r[1:])` [127,r,r];
   σ = `torch.linalg.svdvals(M)`; θ_i = arccos(clamp(σ, max=1−1e−12)).
2. **Агрегаты**: per-layer mean по всем (32 дока × 127 пар) позиций:
   mean_angle, max_angle (mean max-углов — аналог `np.nanmean(A1)` exp28),
   overlap = mean(‖M‖²_F/r). Доля deg позиций (σ_r < 1e-9·‖J‖_F) считается
   и публикуется (не исключается — пересчёт; exp28 исключает, фиксируем
   разницу).
3. **trF**: per (L, dom, si), per вариант p ∈ {P128, P128_RAW} и sрез
   t ∈ {0..127, 0..63}: rows2 = J.pow(2).sum(-1); mu = (P.unsqueeze(-1)·J)
   .sum(-2); trF = (P·rows2).sum(-1) − mu.pow(2).sum(-1); trF_D = mean/D.
   Для RAW-варианта: P128_RAW (sum<1) — формула та же (не проектор; это и
   есть диагностический вариант, как у exp34).
   **Sanity (эксп29 EXP29_errors #2), STOP-ветка:** max|pᵀJ| < 1e-3·max|J|
   → `SystemExit` «кэш gauge-free» (проверяется на P128 per слой).
4. **C_F lag1**: реплика exp29 `batched_cf` (одиночный док, L=1, keep =
   (pos%S) < (S−1)); s128 и s64-срез.
5. **Nulls** (TZ §1):
   - overlap_null: ANALYTIC r/D = 16/1024 = 0.015625 (общая форма
     null-реестра: overlap двух независимых случайных r-подпространств в
     R^D = r/D; в реестре N5 — 8/64 = 0.125, N6 — 102/1024 = 0.0996, обе
     верифицированы MC против аналитики) + MC-верификация на B=2000 дро:
     mean(‖V1^T V2‖²_F/16); **assert |MC − analytic| < 0.001** (гейт G3).
   - angle_null / max_angle_null: MC, B=2000 Хаар-подпространств r=16 в
     R^1024 (QR gauss, torch.Generator seed=42 — прецедент exp28
     rand_baseline), 1999 последовательных пар; mean_angle_null =
     mean(mean θ_i), max_angle_null = mean(max θ_i). (Опорные, не гейты.)
6. **Стоимость/память**: 192 док-слоёв (32 дока × 6 слоёв) × 1 batched SVD
   ≈ 2.1 с (измерено) → ~7 мин; peak RAM ≈ 3.5 ГБ. Один CPU-прогон,
   pin P-cores 4 потока (прецедент exp28), run_one.sh + trackio (run name
   e28_e29_angles_nulls_r1).
7. **Детерминизм**: fixed seed 42, pin P-cores, 4 потока; перепуск →
   воспроизводимо в fp-точности (кроме started_at; битовый детерминизм
   BLAS-редукций при фиксированных потоках — прецедент exp28/C7,
   не гейт).

## 4. Вердикт-гейты (пре-регистр)

- **G1 E28_CARD_MATCH** (факт-чек): для ВСЕХ 6 слоёв |card Δ_SVD(r16) −
  artifact delta_mean(r16)| ≤ 0.002. Ожидание: PASS (сверено до TZ).
- **G2 E29_TEFF_REPRO** (основной результат): существует вариант
  v ∈ {s128_norm, s64_norm, s128_raw, s64_raw} с |trF_D_v(L6) − 8.3/1024|
  ≤ 0.003. PASS → «card_teff_reproduced_by_v» (назвать вариант);
  FAIL → «card_teff_not_reproduced» (публиковать min |diff| по вариантам —
  ожидаемый исход: все варианты ≫ 0.0081 (оценка по артефакту exp29,
  L6 на диске — ребилд); факт r1: norm 0.0489/0.0490, raw 0.0111–0.0120).
- **G3 NULL_MC_CONSISTENT**: |overlap_null_MC − 0.015625| < 0.001
  (MC-верификация аналитического нуля — методологический чек).
- **VERDICT**: G1 ∧ G3 → «reanalysis_valid_<G2-исход>» (например
  «reanalysis_valid_card_teff_not_reproduced»). G1 или G3 = FAIL →
  STOP-интерпретация: скрипт пишет артефакт с verdict «GATE_FAIL: …»
  (результат сохранён — как отрицательный прогон), но интерпретация
  запрещена до разбора (метод/данные невалидны); сводка в этом случае —
  только «GATE_FAIL + разбирать», без чисел-выводов.

Отчётные (не гейты): per-layer mean_angle/max_angle/overlap vs nulls
(overlap_over_null = overlap / 0.015625 — L23-лист должен давать
избыток; L6–L22 — ~случайный), r-sweep {8,32}, cf_lag1 (s128/s64),
cf_over_trF, 4 варианта trF_D per слой, доля deg,
artifact_vs_disk_max_angle per слой (L19 — тот же кэш, ≈0; остальные —
разница кэшей).

## 5. Формат артефакта

results/e28_e29_angles_nulls.json (через tools/artifact_io.dump_json_atomic,
allow_nan=False):
```
{
 "params": {layers, r_main: 16, r_sweep: [8,16,32], D: 1024, S: 128,
            n_docs_per_layer: 32, b_mc: 2000, seed: 42, device: cpu,
            threads: 4, ckpt_dir, metrics_note},
 "nulls": {overlap_null_analytic: 0.015625, overlap_null_mc, angle_null_mc,
           max_angle_null_mc, mc_note},
 "provenance": {
   "cache": {L: {sha256_16, mtime, pool_fp, S, source, rebuild_flag}},
   "artifact_manifest_match": {L: {exp28_manifest_sha, exp29_manifest_sha, on_disk_sha,
                                   exp28_match, exp29_match}},
   "card_vs_artifact": {
     "e28": {card_deltas: [...], artifact_deltas_r16: [...],
             max_abs_diff, matches: true, note: "L23 — лист 0.266"},
     "e29": {card_teff: [...], artifact_teff: [...],
             card_cf: [...], artifact_cf: [...],
             card_c_intra: [...], artifact_c_intra: [...],
             c_matches: true, cf_match_layers: [19,22],
             teff_matches: false, note: …},
     "n8": {registry_null_value, formula, source, note}},
   "pre_checks": {…§2.4 дословно…}},
 "layers": {L: {
   "r_main": {mean_angle, max_angle_mean, overlap, overlap_over_null},
   "r_sweep": {"8": {mean_angle, overlap}, "32": {…}},
   "trF_D": {s128_norm, s64_norm, s128_raw, s64_raw},
   "cf_lag1": {s128, s64},
   "cf_over_trF": {s128, s64},
   "n_degen_frac",
   "artifact_vs_disk_max_angle"}},
 "n8_proposal": {
   "old": 0.00810546875,
   "new_main": <trF_D_s128_norm L6>,
   "new_s64_variant": <trF_D_s64_norm L6>,
   "main_protocol": "s128_norm (протокол артефакта exp29; согласован с
                      C_F-определением)",
   "source": "exp27b_jcache_L6.pt sha <…> mtime <…> (<source>)",
   "card_reproduced": false, "card_variant_match": null | <variant>},
 "meta": {machine: "e28_e29_angles_nulls", machine_subrevision: "r1",
          machine_note, seed, device, n_threads, started_at, finished_at,
          script_sha256, git_commit,
          sources: {exp28_artifact: {path, sha256}, exp29_artifact: {…},
                    null_registry: {…}}},
 "verdict": {G1_e28_card_match: bool, G2_e29_teff_repro: bool,
             G2_min_diff_by_variant: {…}, G3_null_mc_consistent: bool,
             verdict: "…"}
}
```
Сводка: docs/dynamic/STRAYED_C9_RESULT.md (таблицы per-layer + nulls +
вердикт + новое значение N8 + предложение обновить N8 + что НЕ доказано).

## 6. Правила

- Только /data/prism_kernels/exp27b/results/exp27b_jcache_L{6,12,18,19,22,23}.pt
  + results/exp28_leaf_structure.json + results/exp29_fisher.json +
  results/_audit_checks/null_registry.json (чтение). НЕ трогать: модель,
  кэш (чтение только!), exp27b/exp28/exp29-скрипты, артефакты E-28/E-29.
- Реестр nulls читается ПЕРВЫМ и сверяется (N8 = 8.3/1024 — иначе STOP).
- Сомнение в расхождении → STOP + NOTES (не «сглаживать»).
- Числа только из кэша/артефактов; никаких «примерно».
- CJK-гейт на все новые файлы перед коммитом.
- Коммит: TZ + ревью + ответки + скрипт + артефакт (git add -f, решение
  заказчика 2026-11-28) + сводка.

## 7. Чек-лист

1. TZ-ревью (внешний, чистый файл) — выполнено (REVISE, v1.1 по замечаниям).
2. Ответка на ревью.
3. Скрипт: self-audit (AGENTS p.1-10): статистика на обеих сторонах; ветки/
   guard'ы (STOP-ветки протестированы exec'ом точных фрагментов); каскад
   (все потребители float); json.dump (float-касты, allow_nan=False);
   setsid nohup; калибровки первыми (N8-сверка, sanity raw-J); числа
   артефакта = код (мастер-скрипт не править после лонча).
4. Смоук: --smoke (слой 19, 2 дока, B_MC=10, stdout только).
5. Прогон: ./run_one.sh e28_e29_angles_nulls «python3
   experiments/trackio_run.py e28_e29_angles_nulls_r1 --rev r1 --seed 42
   --device cpu --model none -- .venv/bin/python
   experiments/_audit_checks/c9_e28_e29_angles_nulls.py» (setsid nohup, ~10 мин).
6. Само-ревью артефакта (независимый пересчёт: 1 слой × 1 док вручную,
   nulls MC-пересчёт, гейты).
7. Внешнее артефакт-ревью (чистый файл).
8. Ответка; коммит.

TZ_STRAYED_C9_DONE
