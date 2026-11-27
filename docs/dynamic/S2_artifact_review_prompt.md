# Внешнее ревью артефакта STRAYED S2 (s2_snr_gf r2)

Ты — внешний ревьюер. У тебя НЕТ памяти сессии. Все правды — на диске.
Время-бокс: ~25 мин. Пиши отчёт ФАЙЛОМ ПО МЕРЕ ПРОВЕРКИ (создай файл сразу,
дополняй построчно — если утонешь, работа не потеряется).

## Объекты
- Артефакт: /home/survivor/work/prism/results/_audit_checks/s2_snr_gf.json (машина s2_snr_gf r2)
- r1-архив: /home/survivor/work/prism/results/_audit_checks/s2_snr_gf_r1.json
- Сводка: /home/survivor/work/prism/docs/dynamic/STRAYED_S2_RESULT.md
- Скрипт: /home/survivor/work/prism/experiments/_audit_checks/s2_snr_gf.py
- TZ (пре-регистр, v1.1, уже PASSED ревью): /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_S2.md
- Ревью TZ (контекст замечаний M1–M4, N1–N2): /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_S2_REVIEW.md
- Лог r2: /tmp/s2_snr_gf_r2.log (RUN_PROVENANCE на конце)
- Каноны: /home/survivor/work/prism/docs/ref-exp.md (E-0.1, E-14, E-27.6, N1 в null_registry),
  /home/survivor/work/prism/docs/dynamic/STRAYED_RUNBOOK.md (пункт S2)
- Ноль: /home/survivor/work/prism/results/null_registry.json (N1: F = 1/√(r_eff(K+D−r_eff)))
- Pinned-источник: /home/survivor/work/prism/results/exp01_coherence_v6.pinned.json

## Что проверить (таблица 1..N в отчёте, по строке: № | пункт | статус | что пересчитал)
1. **Проверенанс**: sha256 скрипта на диске = meta.script_sha256 в артефакте (r2); r1-архив существует,
   его sha в meta r1 отличен (текст null_note); git_head в meta = commit из RUN_PROVENANCE лога.
2. **Детерминизм r1→r2**: ВСЕ числовые поля (per-слой) r1 и r2 идентичны (max|diff| < 1e-12).
   Текст null_note r1 ≠ r2 (старый 0.0054–0.0076 → новый 0.0055–0.0062). Verdict один.
3. **Числа артефакта vs лог**: строки `[S2] L*:` лога (SNR_gf, pred, C_b_cs, CI, holds, cause) =
   артефакт = таблица сводки (все 5 слоёв).
4. **Формулы vs TZ**: SNR_gf = ‖M‖²_F / max(1e-12, V), M = mean по 4096 позиций (fp64),
   pred = SNR/(1+SNR); doc-level аналог; C_b_cs = среднее Frobenius-косинуса gauge-free J
   по упорядоченным diff-doc парам того же домена (917504/домен, 3670016 всего — пересчитать).
   Per-слой: signal + var = mean_norm_sq (fp64-алгебра), V ≥ 1e-12.
5. **Pass/fail по пре-регистрации**: identity_holds(L) ⟺ |C_b_cs − pred| < 0.02 (per-слой пересчёт);
   cause: «level» только если |C_b_cs − pred_doc| < 0.02, иначе «unexplained» (per-слой).
   Verdict: identity_confirmed только если все 5 holds (у нас L6/L12 holds, L18/L22/L23 fail →
   identity_partial — согласовано с правилом?).
6. **Pinned-канал**: значения c_b_pinned = C_at_sigma_d_b из exp01_coherence_v6.pinned.json
   (L6/12/18/22; L23 = null); pool_fp = e36a3157767d555f (сверка с params pinned-json);
   diff_pinned = |C_b_pinned − pred| (пересчёт); expected causes — дословно
   [pool, basis_K64_vs_128, binned_estimator].
7. **Нуль N1**: null_note несёт корректный текст (F ≈ 0.0055–0.0062 из r_eff_range 24.4–31.6;
   сетка реестра r=16/28/32: 0.007636/0.005805/0.005440); null_registry.json: N1 = матричный
   косинус; N2 (векторный) не применяется — обоснование в note; K=128-оговорка (open-item) есть.
   Значение F из реестра пересчитать: F(r) = 1/√(r·(128+1024−r)) при r=16/28/32 и r=24.4/31.6.
8. **Схема артефакта vs TZ §5**: все поля per-слой на месте (snr_gf, mean_norm_sq, signal, var,
   snr_gf_doc, pred, pred_doc, c_b_cross_sample{mean,se,ci95,n_pairs,n_pairs_zero_norm_excluded},
   c_b_pinned, diff_cross_sample, diff_pinned, identity_holds, cause, pinned_expected_causes);
   meta: script_sha256, seed, n_boot, tolerance, sources (6 путей), model, D, K, pool_fp_pinned,
   layers, started_at, finished_at, status, git_head, machine, machine_subrevision, machine_note.
9. **Бутстрап**: seed=0, n_boot=2000, юнит=документ (32), кратность r[a]·r[b], CI 2.5/97.5,
   se = std(ddof=1) бутстрап-распределения. Проверить по коду (не пере-гонять).
   Широты CI vs se (≈2·1.96·se порядок-величин) — sanity.
10. **Сводка = артефакт**: все числа таблицы сводки = артефакт (пер-слой), verdict-строка,
    pinned-таблица, null-абзац, провенанс-секция; последняя строка сводки = S2_DONE.
11. **Цикл-логика скрипта** (глазами, без прогонов): use-after-del отсутствует (print ДО del c, m);
    sys.path включает tools (import artifact_io); стоп-ветки (нет кэша/нет pinned) пишут S2_STOP
    в сводку и SystemExit; assert n_pairs = 3670016.
12. **Интерпретация (effect-size гейт, AGENTS p.6)**: сводка НЕ подгоняет ярлык под ожидание —
    «unexplained» для L18/L22/L23 честен? Заметь: C_b_cs систематически ВЫШЕ pred (gap +0.0048/+0.0078/
    +0.0221/+0.0231/+0.0213 — растет с глубиной, насыщается ~0.022; N1-null F ~0.0055–0.0062 → gap 3–4× null);
    pinned-канал L18 = 0.1187 vs cross-sample 0.0596 (спайк E-0.1 частично артефакт пула).
    Проверь, что сводка не делает выводов за пределы пре-регистрации и что эти наблюдения можно
    опубликовать как факт (числа из артефакта), не называя механизм.

## Критерии
- MAJOR = числа/провенанс/пре-рег не сходятся; MINOR = текст/формулировки; NIT = косметика.
- Если сомневаешься — STOP-страница в отчёте с вопросом, не додумывать.

## Формат отчёта
Файл: /home/survivor/work/prism/docs/dynamic/S2_artifact_review.md
Шапка: объект (пути + sha256), дата, «внешнее ревью артефакта S2 r2».
Таблица 1..12 (№ | пункт | статус OK/PROBLEM | что пересчитал/нашёл).
Секция «Замечания» (MAJOR/MINOR/NIT, поимённо).
Строка «VERDICT: PASS | REVISE | FAIL».
ПОСЛЕДНЯЯ строка файла и stdout: S2_ARTIFACT_REVIEW_DONE
