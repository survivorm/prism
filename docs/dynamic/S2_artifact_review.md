# Внешнее ревью артефакта STRAYED S2 (s2_snr_gf r2)

Дата: 2026-11-27. Внешний ревьюер (сессия без памяти; все правды — с диска).
Время-бокс 25 мин, отчёт писался по мере проверки.

## Объекты

| объект | путь | sha256 |
|---|---|---|
| артефакт r2 | results/_audit_checks/s2_snr_gf.json | 10c02795f498c6808e561acf22973c205ebc03064c57e2289b7c94fed361ede3 |
| r1-архив | results/_audit_checks/s2_snr_gf_r1.json | c44d036a0aa7c2d50f85a2af03a992567ae35daf8138a7abfc39585fa4512baa |
| сводка | docs/dynamic/STRAYED_S2_RESULT.md | 5abb0b2961ef110af5c8cf85ad341897b92eb40579f21918eadcbd4801672c8e |
| скрипт (диск) | experiments/_audit_checks/s2_snr_gf.py | b26bb4a29176620b9098ef2de73680a8efd67ba6d1c2eaa7562ef97bcfa1c168 |
| TZ v1.1 (PASSED ревью) | docs/dynamic/TZ_STRAYED_S2.md | 759446d4dfc140e5cd18fa25b4569981825a6b1b39315353d0be99251dbbe2c6 |
| ревью TZ (M1–M4, N1–N2) | docs/dynamic/TZ_STRAYED_S2_REVIEW.md | 7026f4edb0d76767653ac64122de0d41ed967c94351827217397aa39fe0fa7bd |
| лог r2 | /tmp/s2_snr_gf_r2.log | e2fef0a5056cc8b7bdeee35de4fdb6645005d95ac14729bb2fce4969827957e7 |
| pinned-источник | results/exp01_coherence_v6.pinned.json | 3a2f1b1006c4e241f300866b211e4b7b8f62cca3450457da3fc73ff0df83c3c3 |
| null-реестр | results/_audit_checks/null_registry.json | (см. NIT-2 — путь из промта ревью неверен) |

## Таблица проверок 1..12

| № | пункт | статус | что пересчитал / нашёл |
|---|---|---|---|
| 1 | Провенанс | OK | sha256 скрипта на диске = `b26bb4a2…1c168` = meta.script_sha256 (r2) = RUN_PROVENANCE.script_sha — все три совпадают. r1-архив существует; meta.script_sha256 (r1) = `bc3f92dd…f26` ≠ r2 (скрипт переписан под null_note — как заявлено). git_head (meta r2) = `73842a3268870f2aecc80eda6fb9f657a6c2bc73` = git_commit RUN_PROVENANCE (`73842a3`, краткая) = текущий HEAD git на диске. Сводка: 3 файла untracked (git status подтверждает; r1-архив тоже untracked — не заявлен в сводке, см. NIT-1). |
| 2 | Детерминизм r1→r2 | OK | Перебор ВСЕХ числовых полей r1/r2 (88 общих ключей, перекличка ключей полная: нет только-в-r1/только-в-r2): **max\|diff\| = 0.0** (строго < 1e-12, бит-в-бит). null_note r1 ≠ r2 ровно как заявлено: «F ≈ 0.0054–0.0076 при K=64» → «F ≈ 0.0055–0.0062 из r_eff_range 24.4–31.6; сетка r=16/28/32: 0.007636/0.005805/0.005440». Verdict один: identity_partial в обоих. Не-числовые дельты только: machine_subrevision r1→r2, started/finished_at, script_sha256, добавлен machine_note. |
| 3 | Числа артефакта vs лог | OK | Все 5 строк `[S2] L*:` лога = артефакт (округление 4 знака) = таблица сводки: L6 0.0063/0.0062/0.0110[0.0088,0.0130], L12 0.0125/0.0123/0.0201[0.0150,0.0242], L18 0.0390/0.0375/0.0596[0.0451,0.0704], L22 0.0760/0.0706/0.0937[0.0765,0.1068], L23 0.0854/0.0786/0.0999[0.0848,0.1111]; holds/cause/pinned совпадают во всех трёх источниках. Вердикт-JSON лога = артефакт (кроме NIT-3: int-ключи fails в print). |
| 4 | Формулы vs TZ | OK | Per-слой пересчёт (все 5 слоёв, diff = 0.0): snr_gf = signal/var; pred = snr/(1+snr); pred_doc = snr_gf_doc/(1+snr_gf_doc); signal + var = mean_norm_sq (в fp64-алгебре ровно, т.к. var := max(1e-12, mean_sq − signal)); V ≥ 1e-12. Код: M = mean по 4096 позиций в float64 (a.double()), mean‖J‖² — fp64-накопитель, snr_e14_parts (fp32) НЕ вызывается — реализована формула в fp64 (M1 закрыт по сути). Doc-level: 32 док-средних по 128 t, та же формула. C_b_cs: per-пара Frobenius-косинус, упорядоченные diff-doc пары того же домена; n_pairs = 3670016 = 4 × 917504 = 4 × 8·7·128·128 (пересчитано); zero-norm сентинел считается только по diff-doc парам, все слои = 0. |
| 5 | Pass/fail по пре-регистрации | OK | Пересчёт per-слой: L6 \|C_b_cs−pred\| = 0.004755 < 0.02 → holds; L12 = 0.007802 → holds; L18 = 0.022146 → fail; L22 = 0.023126 → fail; L23 = 0.021277 → fail — совпадает с identity_holds артефакта. Cause per-слой: \|C_b_cs−pred_doc\| = 0.5380/0.6012/0.6032 ≫ 0.02 → «level» НЕ срабатывает → «unexplained» для L18/L22/L23 — ровно как в артефакте. Verdict: holds=2/5 → identity_partial по правилу (identity_confirmed только при всех 5) — согласовано. |
| 6 | Pinned-канал | OK | c_b_pinned (L6/12/18/22) = C_at_sigma_d_b из exp01_coherence_v6.pinned.json **бит-в-бит** (0.0010292971746821422 / 0.019631716842923197 / 0.11871038890967611 / 0.09986407074611633); в pinned-json слоя 23 нет → L23 = null ✓. pool_fp = e36a3157767d555f = params.pool_fp pinned-json = meta.pool_fp_pinned (в скрипте assert). diff_pinned пересчёт: 0.0051878/0.0072908/0.0812167/0.0292545 — совпадает с артефактом (diff = 0.0). expected causes дословно ["pool","basis_K64_vs_128","binned_estimator"] (L23 = null) ✓. |
| 7 | Нуль N1 | OK | F(r) = 1/√(r·(1088−r)) пересчёт: r=16 → 0.0076355902722690765, r=28 → 0.005804543252657151, r=32 → 0.005439926748615558 — **бит-в-бит** с null_value реестра и с цитатой note 0.007636/0.005805/0.005440; r=24.4 → 0.0062075, r=31.6 → 0.0054732 → «F ≈ 0.0055–0.0062» арифметически верно (в отличие от r1-текста 0.0054–0.0076 — M3 закрыт). Реестр: N1 = N1_matrix_cosine_floor_F («матричный косинус K×D») — корректный нуль для C_b_cs; N2 (1/√D = 0.03125, вектор) не применяется — обоснование есть в note и в not_applies_to реестра; K=128-оговорка (open-item) в note и сводке. null_note = шаблон TZ §5 дословно. |
| 8 | Схема артефакта vs TZ §5 | OK | Per-слой все поля на месте: snr_gf, mean_norm_sq, signal, var, snr_gf_doc, pred, pred_doc, c_b_cross_sample{mean, se, ci95, n_pairs, n_pairs_zero_norm_excluded}, c_b_pinned, diff_cross_sample, diff_pinned, identity_holds, cause, pinned_expected_causes. Meta: script_sha256, seed=0, n_boot=2000, tolerance=0.02, sources = 6 путей (5 jcache + pinned), model, D=1024, K=128, pool_fp_pinned, layers=[6,12,18,22,23], started_at, finished_at, status=ok, git_head, machine, machine_subrevision, machine_note (добавлено сверх TZ — фактологично и не противоречит). verdict/verdict_detail/null_registry_refs=["N1"]/null_note ✓. |
| 9 | Бутстрап | OK | По коду (без прогонов): seed=0 (default_rng(SEED)), N_BOOT=2000, юнит = документ (rng.choice(32, size=32, replace=True)), пара с кратностью r[a]·r[b] (cnt[ga]·cnt[gb], среднее = (vals·mult).sum()/mult.sum()), CI = перцентили 2.5/97.5, se = std(ddof=1). Sanity: ширина CI / (2·1.96·se) = 0.997/0.957/0.953/0.961/0.973 (L6…L23) — порядок величины ✓. |
| 10 | Сводка = артефакт | OK (+1 MINOR) | Все числа таблицы сводки = артефакт (4 знака): SNR/pred/C_b_cs/CI/pinned/diff/holds/cause; pinned-таблица (0.0052/0.0073/0.0812/0.0293 = diff_pinned); verdict-строка; null-абзац (N1 + оговорка K + N2); провенанс-секция; последняя строка = S2_DONE ✓. **MINOR-1: TZ §6 для identity_partial требует «причина per слой + что это значит для порога 0.1 (не «порог магический» без цифры)» — сводка содержит только причины, без одного предложения о значении для порога 0.1 (числа для этого есть в таблице).** |
| 11 | Цикл-логика скрипта (глазами) | OK | print ДО `del c, m` (print в цикле, del после; use-after-del нет). sys.path.insert(0, str(ROOT/"tools")) — import artifact_io из tools ✓. Стоп-ветки: нет кэша → S2_STOP в сводку + SystemExit; нет pinned → S2_STOP + SystemExit; NaN/inf → assert с текстом STOP (TZ §8 «не traceback» требует только для кэш/pinned-веток — соблюдено). assert n_pairs == 32·7·16384 = 3670016 ✓. |
| 12 | Интерпретация (effect-size гейт) | OK | «unexplained» для L18/L22/L23 честен: по пре-рег правилу \|C_b_cs−pred_doc\| = 0.538/0.601/0.603 — ветка «level» исключена, ярлык не подогнан. Систематический gap C_b_cs − pred = +0.004755/+0.007802/+0.022146/+0.023126/+0.021277 (растёт с глубиной, насыщается ~0.022) — всё из артефакта; против N1 (F ≈ 0.0055–0.0062) gap на L18–L23 = 3.4–4.2× null. Pinned-спайк L18: 0.1187 vs cross-sample 0.0596 (Δ = 0.0591) — согласуется с пре-зарегистрированной expected-cause «pool» (E-0.1-спайк частично артефакт пула). Сводка НЕ делает выводов за пределы пре-регистрации: ни механизма, ни интерпретаций сверх вердикта/pinned-диагностики; наблюдения публикуются как факт (числа — в артефакте), механизм не называется ✓. |

## Замечания

**MAJOR:** нет. Числа, провенанс и пре-регистрация сходятся на всех 12 пунктах.

**MINOR:**
1. (п.10) Сводка, `docs/dynamic/STRAYED_S2_RESULT.md`, verdict-секция: при `identity_partial` TZ §6 требует ещё «что это значит для порога 0.1 (не «порог магический» без цифры)» — в сводке только 3 строки «fail, cause = unexplained». Не хватает одного предложения с цифрами, напр.: «порог 0.1 как доля сэмпл-независимого поля подтверждён только на L6/L12; на L18–L23 C_b_cs − pred = 0.0213–0.0231 (3–4× N1-null) — тождество не выполняется, порог 0.1 там не интерпретируется как 0.1 ⟺ SNR=1/9». Числа для фразы уже в таблице — дело одной строки в генераторе сводки (скрипт, ветка else). Не блокирует: артефакт полон, ничего не подстроено.
2. (п.7, контекст) Путь к нулю: реестр на диске — `results/_audit_checks/null_registry.json`, а в промте ревью указан `results/null_registry.json` (не существует). На артефакт не влияет (note ссылается на id N1, путь не цитируется) — поправка в промте/руч.

**NIT:**
1. (п.1) Сводка заявляет untracked-список из 3 файлов; на диске untracked также `results/_audit_checks/s2_snr_gf_r1.json` (r1-архив, упомянут в сводке по тексту, но не в списке). Косметика.
2. (п.7) Путь null_registry в промте ревью неверен — см. MINOR-2 (один и тот же корень).
3. (п.3) Финальная JSON-строка лога печатает fails с int-ключами (`"18"`) при L-префиксе в holds (`"L6"`); в артефакте ключи `"L18"` — непротиворечиво, чисто print.

## VERDICT

VERDICT: PASS

12/12 пунктов: провенанс (sha скрипт=диск=лог, git_head=HEAD=RUN_PROVENANCE), детерминизм r1→r2 (88/88 числовых полей бит-в-бит, diff null_note ровно по M3), формулы (все пересчёты diff = 0.0, fp64-алгебра, n_pairs = 3670016), pass/fail по пре-регистрации (holds/fails/cause/verdict пересчитаны — совпадают), pinned (бит-в-бит с источником, pool_fp, causes дословно), нуль N1 (F пересчитан: 0.007636/0.005805/0.005440 на сетке и 0.0055–0.0062 из r_eff_range), схема, бутстрап (код + CI/se sanity), сводка (все числа = артефакт, S2_DONE), цикл-логика (print-до-del, tools-path, STOP-ветки, assert), интерпретация (unexplained честен, gap 3–4× null и L18-спайк — факт из артефакта без механизма). 1 MINOR — текст сводки (п.10), не блокирующий.

S2_ARTIFACT_REVIEW_DONE
