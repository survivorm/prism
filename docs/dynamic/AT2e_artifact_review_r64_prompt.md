# Ревью АРТЕФАКТА AT2e r6.4 (T4 main)

Ты — въедливый внешний ревьюер АРТЕФАКТА (не ТЗ). Цель: доказать, что артефакт
самодостаточен (disk-only) и что заявленные в TZ r6.4 свойства выполнены; найти
согласованность/несогласованность между кодом, TZ, артефактом, summary, логами.

## Канон-файлы (читай ПОЛНОСТЬЮ перед выводами)
- `results/AT2e_t4_main_r64_pulled/at2e_s1_r6_4.json` — АРТЕФАКТ (объект ревью; компактный
  JSON, 8.13MB; 16 primary + 1 recovery + 4 null = 21 запись со stage1d).
- `results/AT2e_t4_main_r64_pulled/at2e_s1_r6_4.log` — лог прогона (маркер
  AT2E_MAIN_DONE; wall; machine-строка).
- `results/AT2e_t4_main_r64_pulled/at2e_s1_r6_4_summary.json` — summary (pos_robustness /
  effort_test блоки).
- `docs/AT2e_prereg.md` — TZ; объект: блок «**r6.4 (переделка 1d-маржи/базы ...**»
  (пункты (а)–(з), включая «Факт r6.4» в (в)).
- `experiments/at2/AT2e.py` — код (stage_1d: pos_robustness/C_p/O1_p/cand_lam/vecs_b64;
  ascent: cand_lam; константы REVISION/MACHINE/COS_GATE).
- `experiments/at2/at2e_r64_disk_verify.py` — disk-верификатор (выполни его:
  `.venv/bin/python experiments/at2/at2e_r64_disk_verify.py
  results/AT2e_t4_main_r64_pulled/at2e_s1_r6_4.json`).
- `results/AT2e_t4_main_r63_pulled/at2e_s1_r6_3.json` — r6.3-артефакт (сверка: r6.4 обязан
  быть идентичен r6.3 по траекториям/verdicts — TZ (а): 0 расхождений; проверь САМ).
- `docs/dynamic/AT2e_artifact_review_r63.md` — ревью артефакта r6.3 (контекст: MAJOR-1
  хранение A3 — r6.4 обязан закрыть).

## Чек-лист
1. **Машина/провенанс (p.10)**: header.machine/machine_subrevision = r6.4; RUN_NAME =
   at2e_s1_r6_4; invariants (r6_kappa_rdisc, r6_4_pos_robustness); manifest (sha артефакта
   соответствует файлу на диске — посчитай sha256; log_sha; script_sha = sha256 локального
   AT2e.py? — проверь `sha256sum experiments/at2/AT2e.py`); wall (duration_s из лога vs
   manifest; TZ смета 72–90 мин).
2. **m11-идентичность r6.3→r6.4**: для 16 primary + 1 recovery: verdict, det_md5,
   ascent.traj (v_sha256 + λ), stage1d.{gap, A_transfer, gain_tprime,
   b0max_lam_tprime, lambda_vstar_at_tprime, gate.pass, vstar_tprime}, ascent.v —
   идентичны r6.3 (TZ (а): «ЛЮБОЕ расхождение = численный баг»). Вердикты: 9F+4SHO+3NT,
   global SCRATCHPAD_CANDIDATE, stage1b ARCHITECTURE.
3. **A3-хранение (MAJOR-1 r6.3 — закрыт?)**: b0.vecs_b64 (21 запись, 174764 симв.);
   stage1d.probe_b0_tprime_C/O1 (32×32); ascent_tprime.{v0_idx, v0_pencil_used, pencil_v0,
   pencil_val, v0_recheck, cand_lam_tprime}. Disk-верификация (выполни verifikator):
   21/21 PASS? Точности: λ rel ≤ 1e-9, v0 sign-invariant ≤ 1e-9 (TZ (в): BLAS-jitter).
4. **pos_robustness (TZ (а))**: cos = |ascent.vᵀvstar_tprime| — пересчитай САМ для всех 21
   записи из сохранённых векторов; сверь с ascent_tprime.pos_robustness.cos и summary;
   gate 0.95, pass-бит; vstar_tprime_is_start (eta_floor i=1); claims 13 primary FOUND/SHO
   (n_pass); PROVISIONAL-статус в поле.
5. **effort_test (TZ (б))**: gap < gap_null.p50 — пересчитай; ожидаемый 21/21 True (TZ:
   «подтверждение, не дискриминатор»); min p10 > max gap (0.132 > 0.0545).
6. **Согласованность summary**: pos_robustness/effort_test блоки summary = факты
   артефакта (пересчитай); per_cell/verdicts-сводка; tprime_fix_monotonicity (data-driven
   property — r6.3 MINOR-2 фикс).
7. **audit_nonfinite / det_main / gates / canary** (в лог): нет не-finite; det-сверки OK.
8. **Новые дефекты**: что-то в TZ r6.4 не исполнено кодом? Что-то в артефакте
   не по TZ (пути полей: cells.*.b0.vecs_b64, cells.*.stage1d.ascent_tprime.pos_robustness)?
   Размер артефакта (8.13MB ≤ 10MB)?

## Формат (ФАЙЛ: docs/dynamic/AT2e_artifact_review_r64.md)
- Найденные проблемы: BLOCKER / MAJOR / MINOR / NIT (по каждой: цитата/число, проблема,
  фикс).
- Проверенные OK-пункты (кратко, с числами).
- **VERDICT: PASS | REVISE | FAIL**.
- Финальная строка: `AT2E_ARTIFACT_REVIEW_R64_DONE`.

## Правила
- Чтение + запуск ТОЛЬКО verifikator-скрипта (read-only) + запись ОДНОГО файла.
  Никаких экспериментов, git, правок других файлов.
- Числа — из артефактов/логов/кода (grep/exec), не из памяти. Сомнение → проблема.
- Маркер — в конец файла И stdout.
