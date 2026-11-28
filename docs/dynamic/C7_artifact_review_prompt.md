# Ревью артефакта: STRAYED C7 (E-6b λ-сетка на кросс-модельном мосту 4B→0.8B)

Ты — внешний ревьюер. Ревью КОДА/артефакта (не ТЗ). Читаешь ТОЛЬКО файлы на
диске; каждое замечание — с цитатой. Протокол и правило вердикта — из TZ v1.4
(пройден TZ-ревью R1 PASS, docs/dynamic/TZ_STRAYED_C7_REVIEW.md, sha dcbc2934).

## Контекст (источники)
- TZ: `docs/dynamic/TZ_STRAYED_C7.md` (v1.4; §2 протокол, §3 правило, §4
  артефакт, §6 STOP, §7 приёмка)
- Скрипт: `experiments/_audit_checks/c7_exp6b_lambda.py` (sha256 в артефакте
  meta.script_sha256)
- Артефакт: `results/exp6b_lambda.json` (машина exp6b_lambda r1)
- Сводка: `docs/dynamic/STRAYED_C7_RESULT.md` (C7_DONE — последняя строка)
- Лог: `/tmp/exp6b_lambda.log` (RUN_PROVENANCE; trackio run exp6b_lambda_r1)
- Источники: `results/exp6b_condition_number.json` (E-6b identity),
  `data/calib_pins/wiki___data_Qwen_Qwen3.5_4B__n1__min32__max64__plain.json`
  (fp 58d0612d6a2f3b27), `results/.gramians/` (pinv-кэш)
- Машинерия: `prism/bridge.py`, `prism/calibration.py`, `prism/jacobian.py`

## Что проверить (по пунктам, каждый — ВЫДЕРЖКА)
1. **Соответствие TZ §2 (протокол)**: модели 4B/0.8B fp32 eager, wiki n=1
   min32/max64 с пином, пары (0,0),(6,4),(12,9),(18,13),(24,18),(30,22) =
   uniform_layer_mapping(32,24)[::6], token_set по 0.8B K=8 (n=1), probs_L =
   softmax(full logits 4B), threshold=1e-6 ОБЩИЙ во всех ветках (pinv vs
   ridge), λ-сетка {0,1,5,20,100}. Сверь со скриптом (константы + ветки
   gap_regularized).
2. **Числа артефакта (независимый пересчёт)**:
   (a) Грамиан: κ=1684.01 vs E-6b 1684 (±1 % — STOP-гейт TZ §6); λ_min=12.4924
       vs 12.5; d=1024. Пересчитай из E_S? НЕТ — E_S в артефакте нет; сверь с
       results/exp6b_condition_number.json (condition_number, eigenvalue_stats).
   (b) per_pair: пересчитай Δabs/Δrel из gap-значений в артефакте для всех 6
       пар × 4 λ — побитово (формула TZ §3).
   (c) verdict: max_rel=0.050860, argmax (30->22, λ=100) — пересчёт из (b);
       правило «≤ 0.10 → bridge_robust_to_lambda» — верно применено.
   (d) n_valid = 8 во всех 30 ячейках (K=8, threshold=1e-6).
   (e) monotone ли gap по λ (информативный пункт TZ §3): на каких парах
       монотонно, где нет — записать фактические данные (проверка: 0->0 и
       6->4 — строго растёт; 12->9, 24->18, 30->22 — не монотонны).
3. **Провенанс (TZ §7)**: RUN_PROVENANCE в /tmp/exp6b_lambda.log
   (run_name exp6b_lambda_r1, rc=0, status ok, duration 365.7, started 20:32:51
   UTC); trackio run exp6b_lambda_r1 в .trackio (config t=0: started_at,
   revision r1, script_sha, git_commit; finish step 365.7); script_sha256
   артефакта = sha256sum скрипта на диске; git_commit 0e131bc существует;
   пин: pool_fp 58d0612d6a2f3b27 = sha256 текстов пина (пересчитай);
   gramian_cache key g_dde198b28c0b5140 = _gramian_key(E_S) — воспроизведи
   ключ из E_S? (E_S нет — сверь файл results/.gramians/g_dde198b28c0b5140.pt
   существует + sha из артефакта).
4. **Честность машины (AGENTS p.10)**: machine_note фиксирует два незавершённых
   запуска (RC=127; crash dump_json_atomic) — сверь crash-run: в .trackio есть
   run exp6b_lambda_r1 со status=crash (duration 375.5, rc=1) ИЛИ лог crash-рана
   отсутствует (обёртка перезаписала)? Если crash-рана в .trackio — проверь
   его провенанс (script_sha должен быть СТАРЫМ — d0f4984e...). Детерминизм:
   смоук-числа (1.016468/1.016442) = gap пары 0->0 в артефакте — сверь.
5. **Сводка (STRAYED_C7_RESULT.md)**: числа = артефакту (таблица 6 пар × 5 λ,
   κ, n_valid); правило в заголовке («≤ 0.1»); C7_DONE — последняя строка;
   вывод не выходит за числа (вердикт robust + «карточка E-6b: нужность λ для
   моста не проверялась вовсе — теперь проверена»).
6. **Целостность**: dump_json_atomic (allow_nan=False), float-касты, нет NaN;
   CJK в файлах; артефакт ≠ stdout (сводка из артефакта).

## Формат ответа (ФАЙЛ docs/dynamic/C7_artifact_review.md)
- Header: `# C7 artifact review (STRAYED)`, sha256 проверенных файлов, дата.
- Пункты 1–6: PASS/FAIL + выдержки.
- Замечания: MAJOR/MINOR/NIT с номерами.
- Итог: `VERDICT: PASS|REVISE|FAIL` + список незакрытых.
- Финальная строка: `C7_ARTIFACT_REVIEW_DONE`

Стоп-условие: расхождение числа артефакта с пересчётом → FAIL.
