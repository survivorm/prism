# TZ STRAYED C8 review

- Дата: 2026-11-29
- TZ: `docs/dynamic/TZ_STRAYED_C8.md` (v1.0), sha256 `68bf4e273d8eb78973b307a65c691ee8b48c48d30ebc9d6ad08666965f2ec9ab`
- Свёрстано с: `STRAYED_RUNBOOK.md` (строка C8, L193), `results/exp13_domain_esg.json`, `results/exp38d_holonomy_spectrum.json`, `results/_audit_checks/null_registry.json`, `results/exp13_e38d_null_ci.json` (артефакт), `docs/dynamic/STRAYED_C8_RESULT.md` (сводка), `experiments/_audit_checks/c8_e13_e38d_null_ci.py` (+ c2/c3/c4 для прецедента).
- Не проверено (запрещено ТЗ ревью): .trackio-БД (отсутствие trackio-рана C8 сверено только структурно: в c8-скрипте нет импортов/создания trackio), лог /tmp/c8_run.log, git-история (контекст git_commit 0e131bc, коммиты C2/C3/C4), prism/*.py.

## 1. Runbook-соответствие — PASS
Выдержка: строка C8 (L193–197): «нули r/K, r/D (сверить с N5/N6)», «ρ без sentinel с CI (bootstrap по документам, N документов указать)», «ρ(r) с CI для всех r из уже сохранённых данных», «Артефат: results/exp13_e38d_null_ci.json», «Приёмка: оба нуля совпали с реестром (или расхождение объяснено); ρ(r) таблица полная».
Согласование: «нули» → TZ §2.1 (N5 для r/K, N6 как НЕ применима); «bootstrap по документам, N указать» → TZ §2.2 (N=8, B=10000); «таблица ρ(r) для всех r» → TZ §2.3 (6 слоёв × r=16/32/64/128 = 24); «приёмка: оба нуля совпали (или расхождение объяснено)» → TZ §3 (nulls_match_registry, иначе null_mismatch + объяснение) + §7 (24/24, N=8/32 указаны). Все пункты 1:1.

## 2. Числа (пересчёт из файлов) — PASS
- (a) `exp13_domain_esg.json`: monotonicity = −0.8944271909999157 во ВСЕХ 4 доменах (wiki/math/code/chat — сверено пополю); per_sample L0/6/12: min = max = 1.0, N = 8 — сверено для всех 4 доменов (не только wiki); NaN в per_sample: 0.
- (b) `exp38d_holonomy_spectrum.json`: params (seed 0, r_values [16,32,64,128], layers [6,12,18,19,22,23], N_docs 32, S 128, cache exp27b_jcache) — совпадает с TZ §1.3; metrics[L][r].trH_vs_omega: 24/24 ячейки, n_positions = 32 во всех, rho_median/p_med конечны — 24/24 пересчитаны и сверены с артефактом побитово.
- (c) `null_registry.json`: N5_overlap_random_subspaces_r8_K64: null_value 0.12489893922501748, null_sd 0.01884787232316314, analytic 0.125, K=64, r=8, n_draws=2000, source checks.C3_overlap_null — точное совпадение с TZ §1.2. N6_overlap_random_subspaces_r12_r102: null_value 0.09949484730886653, null_sd 0.003769886019997386, analytic 0.099609375 = 102/1024, D=1024, r1=12, r2=102, source checks.C7_subspace_overlap_null — ДРУГАЯ пара; TZ §1.2 верно отличает N5/N6 по существу (артефакт: crosscheck_N6 diff = 0, note «не применима к r=8»). Цитата note реестра — неточна, см. NIT-4.

## 3. Аналитика (TZ §2.1) — PASS
r/K = 8/64 = 0.125; r/D = 8/1024 = 0.0078125 — верно. MC-критерий |mean − analytic| < 3·sd (и mean < 0.02) — независимо воспроизведён (seed 42, 2000 дро, QR гауссова 1024×8): mean = 0.007811921170071074, sd = 0.0013319916065819884 — побитово = артефакту; diff = 5.788e-07 < 3·sd = 4.0e-03; mean < 0.02. Критерий воспроизводим. (Фрагмент выкладки в TZ — NIT-5.)

## 4. ρ без sentinel (TZ §2.2) — PASS
2 точки → Spearman = ±1 (вырожден): верно, в артефакте rho_2pt = −1.0000000000000000 во всех 4 доменах. Bootstrap (N=8, B=10000, seed 42, slope = mean(L24)−mean(L18), percentile CI95) — независимо воспроизведён побитово (slope_mean и CI95 совпадают по всем 4 доменам: wiki −0.147508 [−0.1970, −0.1002], math −0.104450 [−0.1328, −0.0781], code −0.149895 [−0.1896, −0.1050], chat −0.178662 [−0.2180, −0.1358]). Clopper–Pearson (binomtest, k=8/8, alternative=greater): [0.6877, 1.0000] — воспроизведён. Честная формулировка «мало точек, знак совпадает» — в TZ §2.2, в артефакте (formulation) и в сводке. Пересчёт ρ с sentinel = −0.8944271909999157 из per_sample (все 4 домена) — совпадает с JSON (STOP-критерий не сработал, верно).

## 5. CI Fisher (TZ §2.3) — PASS
tanh(atanh(ρ) ± 1.96/√(n−3)), n = 32 — стандартная асимптотика 95% CI для корреляции; 24/24 CI пересчитаны из rho_median + n — совпадают с артефактом побитово. Ограничение «per-doc (trH, Ω)-пары в exp38d не сохранены — bootstrap по документам невозможен» зафиксировано (rho_r_ci_note + сводка). Полнота 24/24 — гейт в коде (RuntimeError при <24 или NaN/н≠32). Нюанс интерпретации n=32 — NIT-6.

## 6. Машина/провенанс (TZ §4) — PASS (с оговорками)
Артефакт: machine = exp13_e38d_null_ci, machine_note (r1 disk-only, правило 7.2, прецедент C2/C3/C4; r2 = самоаудит), seed 42, device cpu, git_commit 0e131bc, started_at 2026-11-28T21:29:54Z (ISO). script_sha256 — сверен с файлом на диске: совпадает. 4 источника с sha256 — все 4 сверены с файлами на диске: exp13_domain_esg.json ✓, exp38d_holonomy_spectrum.json ✓, null_registry.json ✓, audit_checks.json ✓. Trackio НЕ создаётся: структурно подтверждено (в c8-скрипте нет импорта/запуска trackio; упоминания только в docstring/machine_note); из .trackio-БД и git-истории — не проверено (запрет). Прецедент «C2/C3/C4 — без trackio» — точен для C2/C3, для C4 неточен — см. MINOR-2.

## 7. Запуск (TZ §5) — PASS (с оговорками)
Команда TZ §5 — прямой `setsid nohup .venv/bin/python experiments/_audit_checks/c8_...py > /tmp/c8_run.log 2>&1 &`, не run_one.sh; disk-only ~1–2 мин; модель не нужна — правдоподобно по коду (только JSON-входы + MC/bootstrap). Прецедент: c2/c3 в _audit_checks без trackio (подтверждено по docstring'ам: «disk-only реанализ, без trackio»); c4_quad_frac_recalc.py — С trackio-раном через run_one.sh (L19, L474) — см. MINOR-2. Лог /tmp/c8_run.log (RUN-шапка, rc) — не проверено (запрет).

## 8. STOP (TZ §6) — PASS (критерии достаточны; реализация — MINOR-3)
Четыре критерия (ρ с sentinel ≠ −0.8944±1e-6; MC r/D mean > 0.02; <24 ячеек; NaN per_sample) достаточны для защиты от «данных не тех» — покрывают все три источника чисел. Реализация в скрипте: (1) ρ-пересчёт — hard STOP (RuntimeError) ✓; (3) <24 ячеек / NaN в ячейках — hard STOP ✓; (2) MC mean > 0.02 — встроен в mc_d_ok → вердикт MISMATCH (soft, артефакт всё равно пишется с флагом null_mismatch), а не hard STOP; (4) NaN/missing в per_sample — явной isfinite-проверки НЕТ (только assert shape (8,); NaN в per_sample не сработал бы: NaN > 1e-6 = False, ρ-проверка пропустит, bootstrap даст NaN). На текущих данных влияния нет (per_sample NaN-free, п. 2(a)) — см. MINOR-3.

## 9. Целостность — PASS (с оговорками)
- Артефакт `results/exp13_e38d_null_ci.json` = артефакт runbook'а (L196) ✓; имя совпадает в TZ §4 и сводке.
- C8_DONE — последняя строка сводки (tail = `C8_DONE`) ✓ и печатается в stdout ✓.
- Противоречия §1–§7: TZ внутренне согласован; отклонения артефакта/сводки от TZ — (i) subrevision r2 против TZ §4 «r1» и «r1» в строке Провенанс сводки (MINOR-1); (ii) цитата note N6 (NIT-4); (iii) доп. поле per_doc_cross_layer_spearman — явно помечено «не в TZ» (допустимо, честно); (iv) вердикт артефакта (nulls_match_registry_and_rho_sign_consistent) вытекает из TZ §3 и чисел (p. 2–4) — согласован.
- TZ §7-й пункт приёмки «внешнее ревью артефакта (docs/dynamic/C8_artifact_review.md, VERDICT + маркер)» — файл отсутствует на момент ревью (см. NIT-7; настоящий документ — TZ-ревью, не артефакт-ревью).

## Замечания

**MINOR-1 (провенанс, r1/r2).** Где: meta.machine_subrevision = `r2` (артефакт), TZ §4 (pre-reg: `r1`), сводка строка «machine: exp13_e38d_null_ci **r1**». Что: три разных чтения подревизии; сводка генерируется тем же скриптом, что пишет r2 в артефакт, но хардкодит «r1». Почему важно: машинный реестр и сводка должны называть одну подревизию; r1-баг (spearmanr(l18,l24) — корреляция 8 доков — помечена rho_2pt, отклонение от TZ §2.2) исправлен в r2 и задокументирован в machine_note, числа r1→r2 идентичны (детерминизм, воспроизведено мной). Чинить: в скрипте сводки брать subrevision из meta (не хардкод) — строка «Провенанс» скажет r2. Серьёзность: MINOR (числа не затронуты; r2 обоснован).

**MINOR-2 (прецедент C2/C3/C4).** Где: TZ §0/§4/§5, machine_note, сводка: «прецедент C2/C3/C4 — disk-only без trackio-рана». Что: C4 (`c4_quad_frac_recalc.py`, L19: «Trackio run (start/finish) — обёртка trackio_run.py (запуск через run_one.sh)», L474: «trackio run `exp32r3_quad_frac_...`») создавал trackio-ран; без trackio — только C2/C3. Почему важно: провенанс-заметка цитирует прецедент неточно; вывод C8 (disk-only без trackio по правилу 7.2) сам по себе корректен. Чинить: формулировка «прецедент C2/C3» (C4 — прецедент иного рода: реанализ С прогоном/trackio). Серьёзность: MINOR.

**MINOR-3 (STOP-реализация, TZ §6).** Где: `c8_e13_e38d_null_ci.py`, §2.2-блок и mc_d_ok. Что: (a) «MC r/D mean > 0.02 → STOP» реализован как вердикт MISMATCH, а не аварийный стоп; (b) «NaN/missing в per_sample → STOP» не реализован: нет isfinite-проверки per_sample, assert ловит только длину ≠ 8, а NaN молча проходит ρ-проверку (NaN > 1e-6 → False). Почему важно: протокол пре-рег требует STOP; текущие данные чисты (проверено), так что на числа не влияет — но при «не тех» данных артефакт мог бы быть записан с NaN-составляющими под видом обычного MISMATCH. Чинить: добавить `assert np.isfinite(per_sample).all()` по всем доменам/слоям при загрузке (hard STOP), mean > 0.02 — поднять как RuntimeError. Серьёзность: MINOR.

**NIT-4 (цитата note N6).** Где: TZ §1.2 и artifact.nulls.crosscheck_N6.note: «note реестра: «не путать с парой (12,102)»». Что: реальный note N6 в null_registry.json — про порог «anticorrelated» q01 = 0.091 и C6-порог mu-3sd; фразы «не путать» там нет. Суть (N6 — другая пара, не применима к r=8) верна по params (r1=12, r2=102). Чинить: убрать цитату или процитировать факт params. Серьёзность: NIT.

**NIT-5 (обрывок выкладки в TZ §2.1).** Где: TZ §2.1: «(MC-шум, sd 0.0188 → 5.4e-3/√2000 · ... зафиксировать...)». Что: фрагмент оборван и несёт несовместимое число (sd/√n = 0.0188/44.7 ≈ 4.2e-4, не 5.4e-3). Критерий «|diff| < null_sd» сам по себе ясен и реализован. Чинить: вычесть обрывок или дописать. Серьёзность: NIT.

**NIT-6 (интерпретация n=32 в CI Fisher).** Где: TZ §2.3 / rho_r_ci_note: «n = n_positions (= 32 документов на позиции)». Что: из сохранённого exp38d-артефакта не проверить, что n_positions=32 считает — 32 документ-позиции (независимые наблюдения) или 32 позиции внутри документов (коррелированные); Fisher z с n=32 корректен только в первом случае. Ограничение (per-doc пар нет) зафиксировано честно. Чинить: в note указать, что валидность CI опирается на интерпретацию n_positions как 32 независимых документ-наблюдений (проверить в метаданных exp38d). Серьёзность: NIT.

**NIT-7 (не закрыт пункт TZ §7).** Где: TZ §7, пункт «Внешнее ревью артефакта (docs/dynamic/C8_artifact_review.md, VERDICT + маркер)». Что: файла нет на 2026-11-29. Это пункт исполнения TZ (артефакт-ревью), не качество TZ; настоящий документ — TZ-ревью. Чинить: заказать/сделать C8_artifact_review.md. Серьёзность: NIT.

## Не проверено (по запрету ревью)
- .trackio-БД: отсутствие trackio-рана C8 — только структурная проверка (нет trackio в коде c8-скрипта).
- /tmp/c8_run.log: RUN-шапка (script_sha, git, started/finished, rc) — не проверено.
- git-история: git_commit 0e131bc, коммиты C2/C3/C4 без trackio-ранов — не проверено.
- prism/*.py — не открывалось.

VERDICT: PASS

TZ_C8_REVIEW_DONE
