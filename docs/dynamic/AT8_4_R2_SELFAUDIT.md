# AT8_4 r2 — само-аудит артефакта (до внешнего ревью)

**Машина:** `at8_4-r2`, `machine_subrevision = 2.0` (TZ `docs/dynamic/TZ_AT8_4_r2.md`,
sha256 `3797fa0ca61cf3a393f8cddceeeb7a830cd2a9479fabeae26c952a8c135028c8`;
см. также `docs/dynamic/AT8_4_R2_TZ_REVIEW.md`, VERDICT: PASS, дефекты B1–B4
применены до кода).
**Прогон:** `./run_one.sh at8_4r2 ./experiments/at8/AT8_4_r2.sh` (disk-only),
RUN_RC = 0, маркер `AT8_4_R2_DONE`, wall 2.6 s, trackio
`at8_4_r2_reanalyze_r2b` (итерация прогона в имени — чтобы не плодить дубли run).

## 1. Вердикты (все опубликованные, ничего не переписано)
| машина | вердикт | источник |
|---|---|---|
| at8_4-r1.3 | INCONCLUSIVE (дескриптор) | claim r3 |
| at8_4-r1.4 | INCONCLUSIVE (дескриптор) | claim r3 |
| **at8_4-r1.5** | **LONG_RANGE_GENERIC** | `AT8_4_LOOP_FUNCTIONAL_r3.json` (sha `d8341bc3…`), не тронут |
| at8_4-r2 (strict, первичный) | **LOOP_SPECIFIC**, basis=seam_window, окно W | `AT8_4_r2_REANALYSIS.json` (sha `d8341bc3…`) |
| at8_4-r2 (loose, вторичный) | LOOP_SPECIFIC | там же, `verdict_loose_window` |

Пересчёт правил r1.5 из того же стора даёт ровно `LONG_RANGE_GENERIC` с
`loop_text_holm_windows = [V2, V3]` — совпадает с опубликованным (assert в коде,
`run_reanalyze`, иначе STOP). LODO (исключение любого домена, n=24): вердикт r2
сохраняется (strict и loose) → `domain_dependent = False`.

## 2. Провенанс (все связи проверены на диске)
- store `1278d40b…` = пин ТЗ, не изменён (sha до и после прогона совпал);
- claim r3 `45b2f7f9…` = пин; margins r1.5 `a8b65e44…` = пин;
- claim r2 `script_sha` = sha файла скрипта; `tz_sha256` = sha ТЗ r2;
- manifest `claim_sha256` = sha claim r2; финальная строка лога содержит
  `claim_sha256=d8341bc3…` — совпадает;
- `log_md5_upto_claim` — md5 лога ДО финальных строк (переименовано: в r1.5 поле
  `log_md5` не совпадало с файлом лога, т.к. лог дописывается после сборки claim —
  дефект провенанса r1.5, здесь исправлен честным именем + линком `claim_sha256=`);
- margins r2 записаны ДО контрастов (`written_before_contrasts = true`), `margins`
  в claim и в `AT8_4_r2_margins.json` идентичны.

## 3. Независимая сверка чисел (другой код, только чтение)
`/tmp/r2_verify.py` (отдельная реализация индексов) против claim:
`loop-shuf` W n=16 −0.3128 (25/32), n=8 −0.2839 (26/32); `loop-text` W n=16 −0.8522
(29/32); `loop-shuf` V2 n=16 −0.0583 (19/32); `loop-shuf` IND n=8/16 −3.0914/−2.7231
(32/32); `loop-P2` IND n=16 +0.0016 (17/32); `margin_CE(W)=0.206876`,
`margin_CE(IND)=0.050000`; `p_sign(25/32)=0.0021`. **Все совпали до 1e-9.**
`S-null` пересчёт: n_sig_ce = 0 (= claim r3); `S-pos` CSPOS: k_neg 32/32,
mean −1.8199485853873236 (= claim r3 до 1e-9).

## 4. Калибровка машины r2 (`AT8_4_r2_machine_calibration.json`, all_pass=true)
10 сценариев × {strict, loose}: null → NO_EFFECT; long_range_generic;
loop_specific_seam_window; loop_specific_induction; generic_not_loop_specific
(raw прошёл, Holm нет → LONG_RANGE_GENERIC); hole_window_split (strict →
NOT_RESOLVED, loose → LOOP_SPECIFIC); seam_only; generic_footprint;
inconclusive_s_pos; inconclusive_all_nan. Все 20 проверок OK.
Самопроверки порогов в коде: sign-test (23/32=0.0201, 24/32=0.0070, 25/32=0.0021,
18/24=0.0227), Holm-16 (25 pass / 24 fail), Holm-4 (24/23), Holm-2 (23/22).

## 5. Чек-лист само-аудита (AGENTS.md п.1–10)
1. **Одинаковая статистика на обеих сторонах**: margin и сравниваемые клетки
   считаются по одному и тому же per-doc среднему в одном и том же окне; CE и KL
   разделены; S-null для новых окон — в их собственной геометрии (W: [1,8],
   IND: повторы ≥1). ✔
2. **Ветки/guard'ы**: `tested=false` для V1 (4 позиции < N=8) — проверено на данных
   (в claim V1 cells `tested=0`, проходы не выставляются); `strict/loose` — обе
   ветки прогнаны на синтетике; `s_cal`-guard: первый прогон упал `KeyError: 'ok'`
   (в `s_cal` есть ключ `oos_diag`) — исправлено на явный проход по `V1..V4`. ✔
3. **Каскад фиксов**: `build_cells(with_ci=False)` для LODO (иначе 4×110 клеток ×
   20 000 бутстрэпов); `iterator loop_text` теперь `lt_all` (V2..V4 ∪ W) — без этого
   strict был бы недостижим при специфичности только в W. ✔
4. **json.dump**: только `tools.artifact_io.dump_json_atomic` (allow_nan=False,
   атомарная замена); `_clean` приводит numpy→python. Прогон не упал — NaN нет. ✔
5. **Долгие прогоны**: нет (2.1 с), но запуск всё равно через `./run_one.sh`
   (flock/память), `setsid nohup … < /dev/null`. ✔
6. **Калибровки/контроли первыми**: лаунчер идёт `--calib` → `--reanalyze`;
   в реанализе первыми считаются `_check_*` (пороги), затем S2, S-null, margins
   (артефакт), только потом контрасты. ✔
7. **Числа артефакта vs код**: финальный прогон — после последней правки кода и ТЗ
   (sha в claim = sha файлов). Промежуточные прогоны (before-правки) в артефакт не
   попали. ✔
8. **Ревью — файл на диске**: ТЗ-ревью (`docs/dynamic/AT8_4_R2_TZ_REVIEW.md`) и
   ревью артефакта — см. отдельные файлы; вердикт в чате не считается. ✔ (ожидается)
9. **Мелочи**: `ctrl_pass` удалён из машин r2/r15 (мёртвый параметр, правило 9);
   `snull_table` очищен от бессмысленного `__len__`-поля; `testable_n_pos` считается
   по стору, а не по хардкод-доку. ✔
10. **Машина и вердикт**: машина версионирована (`at8_4-r2` / 2.0), store —
    единственный источник, не перепускался; вердикт r1.5 остаётся в доке и в
    `verdicts_history`; правило решения не менялось задним числом — новые окна/клетка
    объявлены и обоснованы в ТЗ r2 §2 (структурно: первая тестируемая позиция d=4 при
    поддержке d=1..8 и <8 позициях в V1), статус **exploratory** зафиксирован в claim
    (`exploratory: true`) и в §8 ТЗ; confirmatory — AT8_4b. ✔

## 6. Известные ограничения (обязаны быть в claim/карточке)
- **exploratory**: W и IND выбраны после просмотра стора r3; confirmatory = AT8_4b
  (W/IND/margin до прогона, N=64–128, KL-нуль `shufA−shufB`).
- **KL мёртв в новых окнах** (§4.3 ТЗ): `margin_KL(W)=1.0532` vs max
  `dMeanKL(loop‖shuf, W)=0.2839`; KL остаётся только в V1..V4 (и там ни одна клетка не
  проходит margin — в r3 все 5 Holm-проходов CE-only).
- **W ∩ V2 = {4..8}** — клетки коррелированы, Holm-семейства раздельные (m=4 и m=16);
  обе публикуются, «выбора лучшего окна» нет.
- **V1 не тестируется** — ветка 3 (SEAM_ONLY) на реальных данных недостижима
  (как и в r1.5).
- `S-cal` в r2 — провенанс claim r3 (формула требует канала нормы `h`, которого нет
  в сторе); помечено в `exec_rules.s_cal`.
- `log_md5_upto_claim` — md5 до финальных строк лога (см. §2).

## 7. Вывод
Артефакт внутренне согласован, числа воспроизводятся независимым кодом, провенанс
сходится, обе версии правила 5a дают один и тот же вердикт на данных
(`LOOP_SPECIFIC`, окно W), r1.5-пересчёт совпадает с опубликованным.
Готово к внешнему ревью артефакта.

AT8_4_R2_SELFAUDIT_DONE

## 8. Ревизия r2.1 — после внешнего ревью артефакта (REVISE R1–R12)

Ревью: `docs/dynamic/AT8_4_R2_REVIEW.md` (`VERDICT: REVISE`, маркер
`AT8_4_R2_REVIEW_DONE`). Машина: `machine_subrevision = 2.1` — **правило решения не
менялось**, правки: реализация приведена к §5.2 и полнота публикации (таблица — ТЗ r2 §9).
Вердикт после правок **тот же**: `LOOP_SPECIFIC`, `basis=seam_window`, `window=[W]`
(strict и loose), `verdict_base` = `LOOP_SPECIFIC`, `domain_dependent` = false/false,
r1.5-пересчёт = `LONG_RANGE_GENERIC` (assert не сработал).

Проверки правок (на артефакте после прогона):
- R1: калибровка `hole_p2_ind` → `NOT_RESOLVED`/`NOT_RESOLVED` (ветка 4 больше не
  срабатывает при проходе `loop−P2` в IND);
- R2: `DOMAIN_DEPENDENT` реализован как вердикт; калибровка `lodo_all_same` →
  `LOOP_SPECIFIC`, `lodo_one_differs` → `DOMAIN_DEPENDENT` (strict) /
  `LOOP_SPECIFIC` (loose);
- R5: `kl_report.margin_kl_W = 1.0532`, `max_dkl_loop_shuf_W = 0.2838` (число в
  `notes[]` берётся из стора, а не из прозы);
- R6: assert'ы `s1/s8/s9 startswith pass`, `s3.pool_n == 32`,
  `s6.ce_bit_identical == 1`, `s_cal.*.ok == 1`, `n_sig_ce == 0` — все прошли;
- R7: `verdict_r13_r14_provenance = copy-from-claim-r3 (дескрипторы)`;
- R8: лог содержит блок `--calib` (все 14 сценариев) и `AT8_4_R2_CALIB_DONE`;
- R9: trackio config несёт `machine_subrevision=2.1`, run `at8_4_r2_reanalyze_r2c`;
- R11: top-level `holm` в claim, `wilcoxon_p` заполнен в 106/106 CE-клетках,
  IND-клетки несут `n_pos`, `pool_rule` без несуществующего `store.config.pool`,
  `verdict_info.window_doses_holm {W: [4,8,16]}`;
- R12: `notes[]` про квантование KL ≤3.6e-8, `s_null_check.n_sig_kl_inherited = 12`.
- Провенанс: `tz_sha256` = sha ТЗ (3797fa0c…), `claim_sha256` в логе = sha claim.

AT8_4_R2_SELFAUDIT_R21_DONE

## 9. Мелочи дельта-ревью (M1–M9) — закрыты

`docs/dynamic/AT8_4_R2_REVIEW_r2.md` (PASS) перечислил M1–M9; все закрыты: M1 —
артефакты закоммичены (стор 5.4 MB ≤ 10 MB), M2 — assert на дескрипторы r1.3/r1.4,
M3 — формулировка «НЕ пересчитывается», M4 — `claim.holm` с фактическими списками
прошедших клеток, M5 — `margin_rule` с числами из `kl_report`, M6 — `LODO_RAW_K`
используется, M7 — §7 ТЗ (лаунчер, r2d, 2.1), M8 — финальный run `at8_4_r2_reanalyze_r2d`,
M9 — `pool_rule` про фактический порядок. Итог: вердикт/числа те же (см. §8), claim
sha сменился из-за метаданных.

AT8_4_R2_SELFAUDIT_FINAL_DONE
