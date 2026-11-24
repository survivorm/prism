# Внешнее ревью АРТЕФАКТА r6.3 (AT2e T4 main)

Ты — независимый ревьюер. Проверь АРТЕФАКТ и его провенанс (не только ТЗ — код/артефакт
обязаны пройти внешнее ревью, AGENTS-протокол). Ревью р6 было PASS (18/18 пересчитаны);
r6.3 — новая машина (κ r_D-гейт, A3 pencil в t′, A2 подъём от измерения, permutation-null,
B3-поля) — ревью заново, по чек-листу ниже.

## Объекты (пути, sha проверить)

- Артефакт: `results/AT2e_t4_main_r63_pulled/at2e_s1_r6_3.json` (+ `.log`, `.manifest.json`)
- Summary: `results/AT2e_t4_main_r63_pulled/at2e_s1_r6_3_summary.json`
  (сгенерирован `experiments/at2/at2e_artifact_summary.py` — чистая функция)
- Код-машина: `experiments/at2/AT2e.py` (HEAD; script_sha артефакта = 206bdd5c183c… —
  сверить с `git show <HEAD>:experiments/at2/AT2e.py | sha256sum`)
- ТЗ: `docs/AT2e_prereg.md` (блок r6.3)
- Ссылки: `results/AT2e_t4_main_r6_pulled/at2e_s1_r6.json` (r6, заморожен),
  `results/AT2e_t4_main_r6_pulled/reanalysis_r6_audit.json` (генератор:
  `experiments/at2/reanalysis_r6_audit.py`)
- Смок: `results/AT2e/at2e_smoke_r6_3.{log,json,manifest.json}` (S16a-k 11/11)

## Чек-лист

1. **Провенанс-цепочка:**
   - script_sha в artifact.header == sha256 кода на момент билда (сверить: builder
     `experiments/kaggle_at2e/build_kernel.py` вставляет sha; текущее дерево может отличаться
     комментариями — тогда сверить с конкретным коммитом, например `git log --oneline -- experiments/at2/AT2e.py`);
   - machine/machine_subrevision = r6.3/r6.3; tz = r6.3 (main) в config;
   - RUN_NAME = at2e_s1_r6_3 (не перезаписал r6: `results/AT2e_t4_main_r6_pulled/at2e_s1_r6.json`
     sha/машина не изменились);
   - invariants: r5_sfloor_18dirs=False, r5_kappa_dual_threshold=False, r6_kappa_rdisc=True;
   - сиды SEED=0, SEED_NULL=1234.

2. **Вердикты = функция сохранённых метрик (disk-only пересчёт, exec фактического кода):**
   - `cell_verdict` (AT2e.py) по 16 primary-клеткам == saved verdicts (16/16);
   - `global_verdict_r6` == SCRATCHPAD_CANDIDATE; stage1b == ARCHITECTURE (rate-сравнение
     null 4/4 vs trained 2/4 FOUND на L12/t32: c8/c10 FOUND, c12 SHO, c14 NT);
   - κ-флаги: per-cell r_d_per_k/kappa_flags/kappa_blocked непротиворечивы правилу
     (s_hi>0.5 И r_D≥6.75 И k∈{1,2,4,8}); проверить c14 (blocked, k4) и c1/c4/c12 (noise);
   - recovery-клетки (cell_id 1/4/12/14, amplitude_grid='recovery') — exploratory, в
     вердикты не входят (сверить: per_cell в artifact.verdicts — только primary).

3. **Новые r6.3-поля — присутствие и корректность (выборочно, с пересчётом):**
   - A_transfer = gap × gain_tprime; gain_tprime = λ(v*;t′)/max(λ(B0j;t′)) по 33 кандидатам
     (32 + pencil) из probe_b0_tprime (пересчитать c0 и c6: 2·mean(q_K1)/(q0 + a_p²·TAU·eps0));
   - assert λ(v*;t) = gap·λ(v*;t′) (lambda_vstar_at_tprime) — для всех 16;
   - A2: ascent.lam_seq[0] == измеренный λ(v0) (≠ pencil_val, в целом); v0_recheck.certificate
     == pencil_val; gap = |λ_measured − cert| в логе «report-only»;
   - A3: probe_b0_tprime содержит dz (32×2 проб); ascent_tprime — 33 кандидата (pencil_v0
     сохранён); gap_null {p10,p50,jbest_t,rule} — report-only (не в гейт);
   - permutation-null: лог «null: permutation 320 параметр-тензоров (seed=1234,
     CPU-perm+chunked-device)»; null-клетки c100–103 с нормальными verdicts;
   - B3: per_amp.a_hi.b3[k] {top_dz (5 пар), argmax_flip, proj_self, proj_next} — для всех
     клеток и амплитуд;
   - B2: qfut_pct/lam_gain/lam_v0_over_ref в verify;
   - rel_gn_last + early_stop_iter в ascent/ascent_tprime; audit_nonfinite в артефакте
     (пустой список или fail-loud — проверить, что не NaN-молчание).

4. **Сверка с р6 (преемственность):**
   - r6-реанализ (reanalysis_r6_audit.json): verdicts_new 9F+4SHO+3NT == r6.3-исход (c1/c4
     FOUND, c12 SHO, c14 NT) — сформулировать как «прогноз подтверждён»;
   - r6.3 vs r6: что изменилось (κ: c1/c4/c12 сняты, c14 держится; 1d: A3-знаменатель;
     null: permutation); что не изменилось (c3/c11 NT — denom; c0/c2/c5/c6/c7/c8/c9/c10/c13/
     c15 те же вердикты);
   - floor_global r6.3 (1.33299e-11) vs r6 (1.33286e-11) — согласованно;
   - gap-значения: r6.3 gap vs r6 gap (A3-эффект: c6/c2/c13/c10 — выросли, как проекция,
     или нет?).

5. **Смета/тайминг:** duration_s vs TZ (н) (≈80 мин main); fwd_s/vjp_s; vram_peak ≤ 12GB;
   status=ok; trackio — T4 (не пишет локально; source of truth — лог — зафиксировать).

## Формат

Файл `docs/dynamic/AT2e_artifact_review_r63.md`:
- Разделы по чек-листу (1–5) с фактами и числами;
- Находки: BLOCKER/MAJOR/MINOR/NIT (с номером чек-листа);
- Строка `VERDICT: PASS|REVISE|FAIL` + финальный маркер `AT2E_ARTIFACT_REVIEW_R63_DONE`
  (последняя строка файла).

Сомнение → STOP + NOTES → REVISE/FAIL. Только чтение + `.venv/bin/python` (0 запусков модели).
