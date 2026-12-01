# ПРОМТ: внешнее ревью АРТЕФАКТА AT8_4 r2 (диск-реанализ)

Ты — внешний ревьюер артефакта. Рабочая директория `/home/survivor/work/prism`.
НЕ правишь код, ТЗ и артефакты. Пишешь РОВНО ОДИН файл:
`docs/dynamic/AT8_4_R2_REVIEW.md`.

## Что ревьюируется
1. `results/AT8/AT8_4_r2_REANALYSIS.json` (claim r2; `machine at8_4-r2`,
   sha256 `36c5329b11c9375be4b990730aceb9303d1b595c157c16a22c268ca4474e6aab`).
2. `results/AT8/AT8_4_r2_margins.json` (S-null + margins ДО контрастов).
3. `results/AT8/AT8_4_r2_machine_calibration.json` (все ветки на синтетике).
4. `results/AT8/AT8_4_r2_manifest.json`.
5. Код `experiments/at8/AT8_4_r2_reanalyze.py` (только чтение) и ТЗ
   `docs/dynamic/TZ_AT8_4_r2.md` (sha256
   `0ee7c9a9a5869357f5eb644bedcd1696f48f72c6c052457643add39bbeae66d3`;
   правила, которые код обязан исполнять; правки B1–B4 из ревью ТЗ применены —
   см. файл `docs/dynamic/AT8_4_R2_TZ_REVIEW.md`, VERDICT PASS).
6. Лог `logs/AT8/AT8_4_r2_reanalyze.log`.

## Проверить и записать (каждый пункт PASS/FAIL с числами)

A. **Провенанс на диске.** sha256 стора `results/AT8/AT8_4_store.json` ==
   `1278d40bab386e84d996b7e7d9975cff35fa9e87923d51ea90bbeb1b1a425fea`;
   claim r3 `AT8_4_LOOP_FUNCTIONAL_r3.json` == `45b2f7f9…`; margins r1.5 ==
   `a8b65e44…`; `claim.script_sha` == sha скрипта; `claim.tz_sha256` == sha ТЗ r2;
   `manifest.claim_sha256` == sha claim; финальная строка лога `claim_sha256=` ==
   sha claim. Store НЕ изменён (сравни с пином).

B. **Числа против стора (пересчитай сам, только чтение).** Индексы: `ce[p] = -log
   p(token p+1)`; для пары (a,b) равной длины `L`: `Δ(d) = ce_a[cut+L+d] − ce_b[cut+L+d]`;
   окно = среднее по доступным d (d ≤ D−1); IND = среднее по i=9r+k, r=1..n−1, k=0..8.
   Сверь: `loop-shuf` W n=8/16 (−0.2839/25?; −0.3128, 25/32), `loop-text` W n=16
   (−0.8522, 29/32), `loop-shuf` V2 n=16 (−0.0583), `loop-shuf` IND n=8/16
   (−3.0914/−2.7231, 32/32), `loop-P2` IND n=16 (+0.0016), `margin_CE(W)=0.206876`,
   `margin_CE(IND)=0.05`. Расхождение > 1e-6 — FAIL.

C. **Правила ТЗ vs код.** Реализует ли код ТЗ r2 §5.2 буквально: (i) ветка 4 требует
   «ни P2, ни shuf ни в одном окне V2..V4,W,IND»; (ii) ветка 5a strict = окно пары
   специфичности совпадает с окном, где прошёл loop-text (включая W), loose = любое
   окно; (iii) `loop-P2` в IND не даёт basis=induction; (iv) V1 не тестируется
   (4 позиции < N=8) и по этому не даёт проходов; (v) Holm-семейства m=16/4/2, CE и KL
   раздельно. Найди любое расхождение код↔ТЗ.

D. **Не переписан ли r1.5.** `AT8_4_LOOP_FUNCTIONAL_r3.json` (sha `45b2f7f9…`) и
   `AT8_4_margins.json` (`a8b65e44…`) не изменены; в claim r2 `verdicts_history`
   содержит r1.5 с прежним вердиктом; пересчёт r1.5 из стора даёт LONG_RANGE_GENERIC
   (проверь по claim `verdict_r15` + код `machine_r15`).

E. **Калибровка и гейты.** `machine_calibration.all_pass == true`, все 10 сценариев ×
   {strict,loose} ok; проверь, что сценарии действительно различают ветки (в т.ч.
   hole_window_split: strict NOT_RESOLVED / loose LOOP_SPECIFIC). Контроли в claim:
   `s_pos` (k_neg 32/32, mean −1.8199), `s_null_check.n_sig_ce == 0`, `s_cal` ok.

F. **Честность выводов.** Вердикт `LOOP_SPECIFIC` получен при strict-правиле и окне W;
   проверь, что: (i) это не опирается на V1; (ii) margin W посчитан из S-null в ТОЙ ЖЕ
   геометрии (W=[1,8]); (iii) exploratory-статус зафиксирован в claim (`exploratory`,
   `exploratory_note`); (iv) в claim есть ограничение про KL (не тестируется в новых
   окнах) и про перекрытие W∩V2.

G. **Дефекты/дыры.** Есть ли места, где claim утверждает больше, чем измерено; нет ли
   потери данных (NaN, None), не согласованы ли `cells`/`holm`-флаги с вердиктом;
   нет ли «мёртвых» веток, о которых не сказано.

## Выход
```
# AT8_4 r2 — внешнее ревью артефакта
claim sha256: ...
## A..G
## Дефекты (R1, R2, ...)
## VERDICT: PASS | REVISE | FAIL
AT8_4_R2_REVIEW_DONE
```
`REVISE` — дефекты, исправимые правкой кода/артефакта без смены правила;
`FAIL` — числа не воспроизводятся / правило изменено задним числом / r1.5 переписан.
Сомнение → STOP + запись в файл.

Финальный маркер (обязателен, в конце вывода и в конце файла): AT8_4_R2_REVIEW_DONE
