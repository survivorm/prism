# A4 artifact review — STRAYED A4 (results/e30_pr_abs_recalc.json, машина e30_pr_abs r2)

ВЕРДИКТ: PASS

## 0. r1 vs r2 (обязательное сверение)
PASS. Full-tree diff r1→r2: ровно 6 путей — 5 meta (started_at, finished_at, machine_note, machine_subrevision r1→r2, script_sha256) + top_mode_verdict.note. Все числовые поля (params/slices/sentinel_stats/published_comparison/verdict + 4 числа top_mode_verdict) бит-идентичны. r1 note был списком из 2 элементов; во 2-м элементе было «основной срез — all…» — во r2 это предложение убрано из артефакта (деградировало в код-комментарий скрипта), note стал str. TZ §4 требование «на каком срезе» по-прежнему выполнено: note говорит «на том же срезе all». NIT, не баг.

## 1. Независимый пересчёт (exec)
- 1a: PASS. Exec L6 (import exp30/exp34, decompose_batched, seed 42, threads=1, 26 s): per-position PR_modes/PR_abs/rho_gf(128)/rho_null(128) → все 3 среза × 4 величины = бит-в-бит артефакту (maxdiff 0.0e+00, включая PR_modes med 14.91827617808877 = published). n_blocks_used=32.
- 1b: ISSUE, MINOR. n_sent=2077, sent_frac=0.5070800781 (2077/4096 ✓), nonsent=2019 ✓ — НО `n_positions` в артефакте у среза `sent` = 2019 вместо 2077 (5 слоёв + строки sent в таблице сводки). Где: a4_e30_pr_abs.py `row["n_positions"] = int(N - (n_sent if name != "all" else 0))` — верно для nonsent, для sent даёт N−n_sent. Почему это не MAJOR: статистики посчитаны по корректной маске 2077 позиций (exec-сверка sent-срезов прошла), гейты/verdict не читают n_positions; correct 2077 доступен в sentinel_stats. Чинить: формула `n_sent if name=="sent" else (0 if name=="all" else n_sent)` → r3 или патч + note.
- 1c: PASS. G1 per слой (арифметика артефакт-all vs published JSON): L6/L12/L18/L22/L23 — dPR = drho = 0.0e+00 ≤ 1e-4.

## 2. Гейты
PASS. Пересчитаны из артефакта: G1 True (независимо, см. 1c); G2 True — N3 из null_registry: p_dirichlet = 0.020055348547548767, p_uniform = 0.03222620331167561 — точное совпадение с пинами (diff = 0 < 1e-12); G3 True — sent_frac = 0.5071 ∈ (0,1) во всех 5 слоях (L6 подтверждено exec'ом, остальные 4 — значения в артефакте равны). verdict = конъюнкция = «pr_abs_recalculated» — совпадает с артефактом.

## 3. Срезы
PASS (с учётом MINOR из 1b). all = 4096 (per_sample_stats дословно E-30 — exec-подтверждено); nonsent = 2019 (4096−2077 ✓); sent: реальная выборка 2077 (stats верны), поле n_positions = 2019 — см. 1b. n_blocks_used = 32 во всех 15 ячейках ✓. ratio_vs_null_N3 пересчитан для L6 и L22 (all): 0.06405500134763734/0.020055348547548767 = 3.193911150223632 и 0.055879694745699794/0.020055348547548767 = 2.786273926539641 — бит-в-бит артефакту; ratio_vs_null_empirical тоже сверены (0.8541036112128492 / 1.8823474514067216) — совпадает.

## 4. Провенанс
PASS (с оговоркой). sha256 пересчитаны и совпадают: скрипт a4_e30_pr_abs.py d99ba410… (script_sha256), exp30 json 1087e75c…, null_registry c37de5f8…, exp30 script baa7962c…, exp34 script 97f067c1…, full_spectrum 32a7d69b… (6/6). 5 кэшей /data — sha не верифицируются (ревью-запрет на /data). machine = e30_pr_abs, subrevision r2 (рерун после фикса note — ожидаемо, task-промпт это предусматривает), started/finished = 2026-11-29T02:15:34/02:16:37Z (~63 s, правдоподобно для 5 слоёв CPU).

## 5. top_mode_verdict
PASS. PR_modes_L22_all = 4.553373745417885 (≈4.5534 ✓, = published); PR_abs_L22_all = 4.965846130574931; threshold 5.0; changed = (4.5534>5) != (4.9658>5) = False — пересчёт = артефакту. Note честный: назван основной срез all, cited published 4.5534 ≤ 5, вердикт «не меняется».

## 6. published_comparison
PASS. 5 слоёв, все diff = 0.0 ≤ 1e-4. Значения = published JSON: сверены L6 (14.91827617808877 / 0.06405500134763734) и L22 (4.553373745417885 / 0.055879694745699794) дословно; остальные 3 — по арифметике из 1c.

## 7. Сводка (STRAYED_A4_RESULT.md)
PASS (наследует MINOR из 1b). Таблица 5 слоёв × 3 среза = артефакту (проверены строки L6/L18/L22/L23, all/nonsent/sent: медианы/отношения совпадают с округлением .3f/.2f/.5f); столбец n_pos у sent-строк = 2019 (то же нумеровое поле, см. 1b). N3-строки точные ✓; sentinel stats 0.5071 (2077/4096) ×5 ✓; приёмка: changed = False + срез назван (all) ✓; «Что НЕ доказано» — только внутри артефакта (PR_abs-интерпретация за экспериментом, nonsent/sent не воспроизводят published, L19) ✓; A4_DONE — последняя строка ✓.

## 8. Формат
PASS. Все поля: params/slices/sentinel_stats/top_mode_verdict/published_comparison/meta/verdict ✓. NaN/Inf: полный обход всех float'ов артефакта — нет неконечных ✓. A4_DONE — последняя строка сводки ✓.

## 9. Свободные наблюдения
- NIT: TZ §2.6 и docstring скрипта цитируют «PR_modes(all) L22 = 4.627 ≤ 5» — устаревшее число: published JSON med = 4.553373745417885 (TZ §1.2 сам это фиксирует: «4.6 — округление карточки; JSON med = 4.5534»). Артефакт работает по 4.5534 — правильно; чинить только TZ/docstring.
- NIT: docstring скрипта «Machine: e30_pr_abs r1» при артефакте r2 (косметика, r2 = задокументированный рерун).
- MINOR (дублирует 1b): n_positions sent — единственный фактический дефект артефакта.

Ponytail: пропущено — sha256 пяти /data-кэшей (запрет читать /data) и exec по L12/L18/L23 (чек-лист требует L6; остальные 4 слоя закрыты G1-арифметикой артефакт↔published). Риск: если кэш-файлы менялись после прогона, их sha из артефакта не проверить с репо — только из /data.

A4_ARTIFACT_REVIEW_DONE
