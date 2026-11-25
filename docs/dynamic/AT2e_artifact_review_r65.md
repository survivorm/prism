# Ревью артефакта AT2e r6.5 (T4 main)

Артефакт `results/AT2e_t4_main_r65_pulled/at2e_s1_r6_5.json` (8.84 MiB, sha f4099e0c…), лог (AT2E_MAIN_DONE в конце, md5 совпадает), TZ r6.5 (а)–(и), код `experiments/at2/AT2e.py`.

## Проблемы

1. **MINOR — summary отсутствует.** `at2e_s1_r6_5_summary.json` нет в pulled-каталоге (у r6.4 есть; генератор `experiments/at2/at2e_artifact_summary.py` существует). П.6 (согласованность summary) не верифицирован. Фикс: прогнать генератор, сверить sham_fpr/qfut/cos_gate_r65-блоки.
2. **MINOR — TZ (б) «21×3 = 63 cos_sham» vs фактически 60.** Recovery-ветка не сработала (лог «recovery: целей = 0»: c3/c11 mode=denom_below_floor — вне триггера r9-N1; c14 в r6.5 FOUND, в r6.4 — recovery-кандидат). Машина кода корректна; TZ предполагала наличие recovery. Артефакт самодокументирован: `cos_sham_n=60`. Фикс: r6.6 — «p90 всех наличествующих cos_sham».
3. **MINOR — m2 vs конвенция.** TZ m2: «A_real у c3/c11 — значение СТАРТА». По зафиксированному тексту (б) «реальный A = A_transfer», код реализует A_real = A_transfer = 0.0727/0.0028 (перенос оптимизированного t-направления), а не «значение старта»; старт (pencil) при t′ — gain_tprime = 171.5/346.1 (выше всех Sham — то, против чего страховал флаг). Код верен; m2 путает t′-результат с A_real. Фикс: r6.6-пререг — явно зафиксировать величину пула (при gain_tprime A_Q было бы 100 для обоих NT).
4. **NIT —** `cos_sham_note` хардкодит «~63» при n=60 (поле `cos_sham_n` точное).

## OK-пункты

1. **Провенанс:** machine/machine_subrevision=r6.5, RUN_NAME=at2e_s1_r6_5; script_sha=a6378c51… = sha256(локального AT2e.py); manifest.artifact_sha = sha256(файла на диске); log_md5/log_sha совпадают; invariants r6_5_gqr_docL=True, r6_5_sham_fpr=True (инварианты r6.4 без изменений, diff = 2 новых); wall 5747.5 s ≈ 95.8 мин (смета 125–140); audit_nonfinite=[]; status ok; ≤10MB.
2. **(а):** gqr_seed per (doc,L) = 0..7 (8 пар); null c100–103 = 1235/1237/1239/1241; B0(t32) ≡ B0(t96) побайтово (b64+sha) для всех 8 пар; labels[16:32]=gqr_docL/gqr_null; top8/bot8-строки тождественны r6.4 (изменились только gQR-строки: c0/c2/c4/c6 сохранили базу r6.4, 12 клеток сменили); ref_seed без изменений (1088).
3. **(б):** 3 ascents/клетка; A_Q, cos_Q, would_be_1d_pass_sham пересчитаны для всех 20 клеток — 100% совпадение; real_tprime_no_steps=True только c3/c11 (len(traj)=0, совпадает с ascent_tprime); cos_gate_r65=0.24865531420989737 = p90(60 cos_sham) точно (лог=артефакт); pos_robustness — по 0.95 (cos_gate=0.95 везде), cos_gate_r65 — отдельное report-поле.
4. **(в):** r6_5.qfut = cells.*.b2.qfut_pct по всем клеткам: n_primary_found_sho=14, n_qfut_pass=14 (все qfut_pct=100.0) — как в логе «qfut pass=14/14».
5. **(г):** margin=0.3 и в r6.4, и в r6.5 (драйвер не менялся). Флипы (5): c7 F→SHO, c9 SHO→F, c10 F→SHO, c13 SHO→F, c14 NT→F — все ⊆ 12 клеток со сменённой gQR-базой; 4 клетки с неизменной базой (c0,c2,c4,c6) сохранили вердикты ⇒ флипы только от gQR. 10F+4SHO+2NT (r6.4: 9F+4SHO+3NT); global SCRATCHPAD_CANDIDATE, stage1b ARCHITECTURE (4/4 FOUND) без изменений; κ r_D, permutation-null, A3-pencil — без изменений.
6. **Смок (з):** все S-чеки ok, вкл. S14_r65_gqr_docL/sham/qfut/cosgate.
7. **r6.4-стор заморожен:** sha256 = его manifest.

## Научный исход

A_Q = 0 для всех 20 клеток (FOUND и NT/null в равной мере): H₁-прогноз не подтверждён. A_real (A_transfer ∈ [0.003, 0.97]) всегда ниже всех 3 Sham (A_sham ∈ [3.2, 138]); cos_Q не разделяет (0–100, мешано). cos_gate_r65 = 0.2487 (p90, n=60) — в ~4 раза ниже PROVISIONAL 0.95. qfut: 14/14 FOUND/SHO с qfut_pct=100 (насыщение). Sham-FPR не разделяет H₁/H₀ в предсказанном направлении — входные данные для r6.6 (вкл. фиксацию A_real из п.3).

**VERDICT: PASS.** Артефакт самодостаточен (disk-only), свойства TZ r6.5 (а)–(и) исполнены; все несоответствия — MINOR/NIT, на драйвер вердиктов (0.3-гейт) не влияют.

AT2E_ARTIFACT_REVIEW_R65_DONE
