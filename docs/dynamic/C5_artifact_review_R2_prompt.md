# R2-верификация: ревью STRAYED C5 после REVISE (MAJOR-1 + 3 NIT)

Ты — внешний ревьюер. R1: `docs/dynamic/C5_artifact_review.md` (VERDICT: REVISE,
sha256 f9983f10dd8d0e14873583a6794b1f5ee8c75e49e1536b12b3eaf589bf3b2776).
Ответка: `docs/dynamic/C5_artifact_review_answers.md`. Скрипт исправлен, прогон
перепущен как r2 (машина exp11a_rank_recalc r2). Твоя задача: НЕ полное ревью
снова, а компактная верификация, что каждый пункт R1 закрыт. Читаешь ТОЛЬКО
файлы на диске; выводы — только с цитатами.

## Контекст
- TZ (принят): `docs/dynamic/TZ_STRAYED_C5.md` (§3.5 — пре-рег правила)
- Скрипт (исправленный): `experiments/_audit_checks/c5_exp11a_rank.py`
- Артефакт (r2): `results/exp11a_rank_recalc.json`
- Сводка (r2): `docs/dynamic/STRAYED_C5_RESULT.md`
- Лог r2: `/tmp/exp11a_rank_r2.log` (trackio-обёртка, RUN_PROVENANCE внутри)
- Лог r1: `/tmp/exp11a_rank_r1.log`
- Источники: `results/exp11a_defrag_fidelity.json`, пин
  `data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n4__min24__max48__plain.json`

## Что верифицировать (по пунктам, каждый — ВЫДЕРЖКА)
1. **MAJOR-1 (правило в сводке)**:
   (a) строка вердикта в STRAYED_C5_RESULT.md: «≥ 11 из 12 — TZ §3.5; 10 из 12 =
       83 % < 90» (НЕ «≥ 10 из 12»);
   (b) скрипт: f-string с math.ceil(TOL_90 * len(pairs) - 1e-12) (не int());
   (c) TZ §3.5: «≥ 90 % (т.е. ≥ 11 из 12; 10 из 12 = 83 % < 90)» — сверка
       формулировки;
   (d) правило в артефакте (verdict_rule) — «≥11 из 12» (было верно в r1, не
       испорчено в r2).
2. **NIT-1 (размер модели)**: meta.sources.model в артефакте содержит
   size_bytes = 1746942600; сверка с диском (stat
   /data/Qwen/Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors).
3. **Детерминизм r1→r2 (AGENTS p.10: «числа r1→r2 идентичны»)**:
   (a) machine_subrevision = r2; machine_note r2 фиксирует: r2 = ревью-фикс
       текстовый (MAJOR-1 + NIT-1), r1 = trackio-совместимый прогон, отклонённый
       ранний запуск (exp36_sentinel_rank_r2) — не засчитан;
   (b) числа r2 == r1: пересчитай ИЗ r2-артефакта: part1 (324/171/0.082077,
       пороги 212/190/171/120/66/36/11, ratio 1.0094/[0.1349, 5772.8965],
       audit_match true/true); 12 пар: σ₁ (1.2503/0.4507/0.7204/0.4530/1.3611/
       0.5716/1.0000/0.3922/0.8987/0.5836/0.5733/0.2005 — per (L,s)),
       min σ/σ₁ (2.281e-08 … 1.807e-07), rank 1e-8/1e-10 = 32 у всех 12;
       verdict = full_rank_trivial (12/12). Сравни с r1-значениями из R1-ревью
       (п.2/п.3) — побитово.
   (c) сверка r1-чисел: лог r1 (RUN_PROVENANCE) — started_at 12:44:10,
       duration 828.2; артефакт r1 перезаписан r2-артефактом (это нормально —
       store = текущая машина; история r1 — в machine_note + логе + trackio).
4. **Провенанс r2**: RUN_PROVENANCE в /tmp/exp11a_rank_r2.log (run_name
   exp11a_rank_r2, started_at 13:20:14, finished_at 13:32:57, rc=0, status ok,
   duration ≈761.6, log_md5 — воспроизвести md5sum head -n -3); trackio run
   exp11a_rank_r2 в .trackio (config t=0 started_at + finish step 761.6);
   C5_DONE в логе; script_sha256 в артефакте = sha256 скрипта на диске
   (13b4f3bb...); git_commit из RUN_PROVENANCE существует в git log.
5. **Ответка**: C5_artifact_review_answers.md — все 4 замечания R1
   (MAJOR-1, NIT-1, NIT-2, NIT-3) покрыты с решениями; финальный маркер
   C5_ARTIFACT_REVIEW_ANSWERS_DONE; по NIT-2 — промт исправлен (проверь строку
   «2.281e-08 … 1.807e-07» в C5_artifact_review_prompt.md).

## Формат ответа (ФАЙЛ docs/dynamic/C5_artifact_review_R2.md)
- Header: `# C5 artifact review R2 (STRAYED)`, sha256 проверенных файлов, дата.
- Пункт 1–5: PASS/FAIL + выдержка.
- Итог: `VERDICT: PASS|FAIL` + список незакрытых (если есть).
- Финальная строка: `C5_ARTIFACT_REVIEW_R2_DONE`

Стоп-условие: расхождение числа r2 с r1 → FAIL (детерминизм сломан).
