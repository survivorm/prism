# Ревью артефакта STRAYED C5 (E-11a: численный ранг J^(p) при K=32)

Ты — внешний ревьюер. Задача: проверить, что ИСПОЛНЕНИЕ C5 соответствует
регламенту (TZ + runbook) и что цифры в артефакте/сводке — из источников,
а не выдуманы. Читаешь ТОЛЬКО файлы на диске; выводы — только с цитатами.

## Контекст
- TZ (принят, v1.1 PASS): `docs/dynamic/TZ_STRAYED_C5.md`
- Runbook C5: `docs/dynamic/STRAYED_RUNBOOK.md` (блок C5)
- Скрипт: `experiments/_audit_checks/c5_exp11a_rank.py`
- Артефакт: `results/exp11a_rank_recalc.json`
- Сводка: `docs/dynamic/STRAYED_C5_RESULT.md`
- Лог: `/tmp/exp11a_rank_r1.log` (trackio-обёртка, RUN_PROVENANCE внутри)
- Источники: `results/exp11a_defrag_fidelity.json` (E-11a, 324 записи),
  пин `data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n4__min24__max48__plain.json`
  (закоммичен до запуска), модель /data/Qwen/Qwen3.5-0.8B.

## Важный контекст (машина)
Перед засчитанным прогоном (exp11a_rank_r1) существовал отклонённый запуск без
trackio-обёртки (имя exp36_sentinel_rank_r2, лог /tmp/exp36_sentinel_rank_r2.log,
12:06–12:22 UTC) — отклонение от TZ §6.2, не засчитан. Это зафиксировано в
machine_note артефакта и сводки. Проверь, что фиксация честная (лог отклонённого
запуска существует, в нём нет trackio; засчитанный прогон — с trackio run
exp11a_rank_r1).

## Что проверить (по пунктам, каждый — ВЫДЕРЖКА из файла)
1. **Источники и пин**: sha256 в артефакте (meta.sources) реально совпадают с
   дисковыми (exp11a_defrag_fidelity.json, пин; модель — mtime/размер). Пин:
   git log подтверждает коммит ДО начала засчитанного прогона (started_at из
   артефакта vs дата коммита).
2. **Часть 1 (disk-only)**: пересчитай ИЗ results/exp11a_defrag_fidelity.json
   (324 записи): n_diff_nonzero (KL(dr4) ≠ KL(dr32) строго), count@|Δ|>1e-6
   (ожид. 171 — ровно), max|Δ| (ожид. ~0.0821, L12 s0 sem_4 scale=2.0),
   медиана |Δ|, пороговое распределение (>1e-8: 212, >1e-7: 190, >1e-5: 120,
   >1e-4: 66, >1e-3: 36, >1e-2: 11), ratio dr4/dr32 median 1.0094 / range
   [0.1349, 5772.8965]. Сверь с артефактом (part1) до 1e-6.
3. **Часть 2 (SVD)**: per-пара внутренняя согласованность (12 пар):
   rank@1e-8 = 32 ⇒ min(σ)/σ₁ > 1e-8; rank@1e-10 = 32 ⇒ min(σ)/σ₁ > 1e-10;
   rank@1e-4 < 32 ⇒ min(σ)/σ₁ < 1e-4. Проверь по min_sigma_over_smax для
   всех 12 пар (фактический диапазон: 2.281e-08 … 1.807e-07). SVD не пересчитывать
   (J^(p) не в артефакте — принять из артефакта).
4. **Вердикт**: full_rank_trivial ⇔ ≥ 11 из 12 пар с rank = 32 при ОБОИХ
   порогах (TZ §3.5, ≥ 90 %). Проверь по n_full_rank_pairs / n_pairs из
   артефакта (ожид. 12/12).
5. **Провенанс**: RUN_PROVENANCE в /tmp/exp11a_rank_r1.log (run_name
   exp11a_rank_r1, started/finished, rc=0, status ok, duration, log_md5);
   trackio run exp11a_rank_r1 в .trackio (t=0 config с started_at + finish);
   stage-маркеры [C5] STAGE (load_samples → load_model → jac/svd per слой+
   sample → artifact → summary); C5_DONE в конце.
6. **Код (само-ревью ревьюера)**:
   (a) часть 1 — disk-only: читает json, не запускает модель (проверь part1());
   (b) порог 1e-6 — не хардкод-«171» (число 171 — сверка с аудитом, не
   критерий);
   (c) SVD: f64-приведение перед numpy SVD (σ стабильность) — проверь код;
   (d) token_set = top-32(logits последнего токена sample 0) — дословно
   оригинал (TZ §3.2);
   (e) machine_note — честность (отклонённый запуск зафиксирован);
   (f) json.dump — атомарность (artifact_io.dump_json_atomic, allow_nan=False).
7. **Сводка vs артефакт**: spot-check 5 чисел (top-5 |Δ| таблица, σ₁ per
   слой, min σ/σ₁, z/вердикт).

## Формат ответа (ФАЙЛ docs/dynamic/C5_artifact_review.md)
- Header: `# C5 artifact review (STRAYED)`, sha256 проверенных файлов, дата.
- Пункт 1–7: PASS/FAIL + ВЫДЕРЖКА.
- Итог: `VERDICT: PASS|REVISE|FAIL` + список замечаний (MAJOR/MINOR/NIT).
- Финальная строка: `C5_ARTIFACT_REVIEW_DONE`

Стоп-условие: сомнение в числе → НЕ «принять», а FAIL с указанием пункта.
