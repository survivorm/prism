# Промт: внешнее ревью АРТЕФАКТА r6 (AT2e, machine r6.2)

Ты — внешний ревьюер результата эксперимента. Spot-check ≤ 40 мин. ВСЕ числа
пересчитывай `.venv/bin/python` по файлам на диске. Модель НЕ запускать.
Канон правила: `docs/AT2e_prereg.md` — блок `**r6.2 (третье ревью r5 — ...)`
(r6.2-машина: pencil v0 (33-й v0-кандидат), κ-гейт эмпирика первична (двойной
порог r6.1 отменён), S_floor = ± асимметрия на a_hi, A'_k = 5·(ULP32·zmax)²·pmax/floor
— диагностик, НЕ порог; fail_cause-разводка).

## Файлы (проверять sha до чтения)
- Артефакт: `results/AT2e_t4_main_r6_pulled/at2e_s1_r6.json`
  (ожидаемый sha256: def89af952d8851fd1221d86b54307c749655a0ad5d5dcc9d5735dbe79399faf;
  sha256_16 в манифесте: def89af952d8851f)
- Сводка: `results/AT2e_t4_main_r6_pulled/at2e_s1_r6_summary.json`
- Лог: `results/AT2e_t4_main_r6_pulled/at2e_s1_r6.log` (+ `prism-at2e-t4-main.log`)
- Код: `experiments/at2/AT2e.py` (header.script_sha обязан =
  9aa0f33239d24d8b1c0d9c88d68cd46f9fbd04024daccd937a58b826154b5665 = sha256 кода на диске)
- Сводочный код: `experiments/at2/at2e_artifact_summary.py`
- Манифест: `results/ARTIFACTS_MANIFEST.json` (entry AT2e_t4_main_r6_pulled/at2e_s1_r6.json)

## Обязательные проверки (все — пересчёт, не вера тексту)
1. Провенанс: sha256(артефакт) = заявленный; header.script_sha = sha256(AT2e.py на диске);
   log_md5 header = md5(лога); machine = r6.2/r6; manifest sha256_16.
2. Headline: per-cell вердикты (16 primary) — пересчёт по TZ r6.2-дереву:
   7 FOUND (c0/c8/c2/c10/c6/c7/c15) + 3 SHO (c9/c5/c13) + 6 NT; global = ARCHITECTURE
   (n_found ≥ 2, docs_found ≥ 2, FOUND+SHO ≥ 4 в ≥ 4 доменах — сверить по артефакту).
   Сводка-консистентность: per_cell/счётчики = артефакту.
3. Pencil v0: у каждой клетки с подъёмом `ascent.v0_pencil_used` + `ascent_below_pencil`;
   гейт `λ(v*) ≥ pencil` (ascent_below_pencil обязана быть False — по построению
   недостижимо: старт с лучшего кандидата + монотонность); pencil_v0.value = pencil_report
   (±1e-9·max(1,|pencil|)); v0_idx=32 там, где pencil выиграл argmax.
4. κ-гейт r6.2 (эМПИРИКА первична): решательный ⟺ s_k > 0.5 И
   s_k > 3·S_floor,k·floor/max(q_k,floor); внутриоконный решательный {1,2,4,8} →
   blocked. Проверить на c1 (NT: s₈≈0.918, S_floor,8≈0 → решательный),
   c12/c14 (NT: kappa_decisive_window), c9 (SHO: s₈≈0.494 ≤ 0.5 → нет флага),
   c13 (SHO: все s_k ≤ 0.5). below_floor (c3/c11): r3-правило (любой s_k > 0.5 → kfail),
   fail_cause = kappa_r3_rule (НЕ null — баг-фикс r6.2).
5. S_floor r6.2 (± асимметрия на a_hi): S'_k = |2·(κ⁺−κ⁻) − (q⁺_one − q⁻_one)| /
   max(q_k, floor) — пересчитать из `verify.per_amp.a_hi` полей (kappa,
   kappa_minus, q_plus_one, q_minus_one) для ≥2 клеток (c0/c9); degenerate-гард
   (асимметрия бит-идентично 0 → S = A'_k + флаг).
6. Recovery (4 клетки: c1/c4/c12/c14): verdict + **fail_cause присутствуют**
   (просьба третьего ревью §5); primary margins (recovery_fallback_check) — сверить.
7. Summary-блоки (просьба третьего ревью §6): null-блок (per-cell null-вердикты,
   eps_share, lambda_ratio_trained_vs_null, response_floor_check; stage1b verdict
   ARCHITECTURE — 4 null-клетки FOUND), recovery fail_cause, per-cell verify
   (включая c1 — SHO-клетка, не NT), n_traj_t для t-подъёмов, ascent_table,
   linear_gate_decomp, counterfactuals (CF1/CF2 — правило в поле rule,
   per-cell изменения, unchanged_n).
8. A'_k (диагностик): `s_floor.analytic_per_k` = 5·(ULP32·zmax_k)²·pmax_k/floor —
   пересчитать для ≥1 клетки; `analytic_bound_violated_k` / `s_over_a_prime_per_k`
   согласованы (это НЕ порог — блокировки по ней быть НЕ должно; если блокировка
   fail_cause=kappa_decisive_window — только эмпирика).
9. Сметы/сигнатуры: pos_spec ratio(v*)/p10/ratio(v0), stage1d gap/bound/pass,
   scratchpad_signature — пересчитать для ≥2 FOUND-клеток (c2/c15) и 1 SHO (c9:
   ожидаемый ответ — rank1_K2 = 1 < 2, K2-rank {0.001: 1, 0.01: 2, 0.05: 10};
   1d-гейт pass=True, screen_ok=True — SHO именно по K2-ранку).
10. Детерминизм: md5 в артефакте (verify.det_md5, b0j0/b0j1) — присутствие;
    baseline md5 в логе = r5-лог? (T4-GPU: свой md5, дет-флаг True).

## Формат вывода
Файл `docs/dynamic/AT2e_artifact_review_r6.md`:
- §N на проверку (1–10), «СОВПАДЕЛО/НЕ СОВПАДЕЛО + числа (пересчёт)»;
- NOTES (методика, подвохи доступа к данным, например primary vs recovery по cell_id);
- `## VERDICT: PASS | REVISE | FAIL` (PASS = все блокировки согласованы с TZ r6.2,
  провенанс цел, сводка реконструируется);
- финальный маркер `AT2E_ARTIFACT_REVIEW_R6_DONE` (в конце вывода И в конце файла).
Сомнение → STOP + запись в NOTES (не додумывать). Числа только из файлов.
