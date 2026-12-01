# ПРОМТ: дельта-ревью артефакта AT8_4 r2.1 (после REVISE R1–R12)

Ты — внешний ревьюер. Рабочая директория `/home/survivor/work/prism`.
НЕ правишь код/ТЗ/артефакты. Пишешь РОВНО ОДИН файл:
`docs/dynamic/AT8_4_R2_REVIEW_r2.md`.

Контекст: артефакт r2 уже ревьюился — `docs/dynamic/AT8_4_R2_REVIEW.md`,
`VERDICT: REVISE`, дефекты R1–R12. Автор заявил, что все они закрыты в ревизии
`machine_subrevision = 2.1` («правило решения не менялось»). Твоя задача — проверить
ровно это, а не переделывать полное ревью.

## Файлы
- claim: `results/AT8/AT8_4_r2_REANALYSIS.json` (r2.1)
- маржи: `results/AT8/AT8_4_r2_margins.json`
- калибровка: `results/AT8/AT8_4_r2_machine_calibration.json`
- манифест: `results/AT8/AT8_4_r2_manifest.json`
- код: `experiments/at8/AT8_4_r2_reanalyze.py`, лаунчер `experiments/at8/AT8_4_r2.sh`
- ТЗ: `docs/dynamic/TZ_AT8_4_r2.md` (§5.2 дерево, §5.3 оговорки, §9 таблица правок)
- лог: `logs/AT8/AT8_4_r2_reanalyze.log`
- стор (только чтение): `results/AT8/AT8_4_store.json`
  (sha `1278d40bab386e84d996b7e7d9975cff35fa9e87923d51ea90bbeb1b1a425fea`)

## Проверить по пунктам (каждый PASS/FAIL, с фактом из файла/кода)

- **R1**: в `machine_r2` ветка 4 требует `not ind_p2`; калибровочный сценарий
  `hole_p2_ind` существует, ожидание `NOT_RESOLVED` в strict и loose, `ok=true`.
  Дополнительно проверь ИСПОЛНЕНИЕМ (не глазами): вызови `machine_r2` на входе
  «loop_text прошёл V2, loop_P2 прошёл IND» и убедись, что вернулось `NOT_RESOLVED`.
- **R2**: `apply_domain_dependent` существует; при расхождении LODO вердикт
  `DOMAIN_DEPENDENT`; в claim есть `verdict_base`; калибровочные `lodo_all_same` /
  `lodo_one_differs` с ожиданиями и `ok=true`; в `verdicts_history` нет подмены r1.5.
- **R3/R4**: в `claim.notes[]` есть оговорки (i) `W ∩ V2 = {4..8}` и (ii) `IND` —
  механический контроль, не long-range. Обе — дословно по смыслу.
- **R5**: `claim.kl_report` содержит `margin_kl_W` и `max_dkl_loop_shuf_W`,
  посчитанные из стора; `notes[]` про KL берёт числа оттуда (не 0.2839). Пересчитай
  KL(loop‖shuf) в W из стора и сверь `max_dkl_loop_shuf_W` (допуск 1e-3).
- **R6**: в коде есть fail-closed assert'ы на `s1/s8/s9` (startswith pass),
  `s3.pool_n == 32`, `s6.ce_bit_identical == 1`, `s_cal.*.ok == 1`, `n_sig_ce == 0`.
- **R7**: `verdict_r13_r14_provenance` присутствует и говорит «дескрипторы, не
  пересчёт»; в ТЗ §5.4 формулировка согласована.
- **R8**: в логе есть строки `--calib`-блока (имена сценариев, в т.ч. `hole_p2_ind`,
  `lodo_one_differs`) и `AT8_4_R2_CALIB_DONE`, при этом лог не обнулялся после
  калибровки (проверь порядок строк: calib → reanalyze).
- **R9**: trackio config содержит `machine_subrevision`; имя рана — `r2c`.
- **R10**: артефакты/стор существуют на диске; отметь, закоммичены ли они в git
  (`git ls-files results/AT8/ | head`), и укажи это как остаточный пункт, если нет.
- **R11**: в claim есть top-level `holm`; `wilcoxon_p` не None хотя бы в части
  CE-клеток; IND-клетки несут `n_pos` (а не `testable_n_pos`); `pool_rule` не
  ссылается на `store.config.pool`; `verdict_info.window_doses_holm` есть.
- **R12**: `notes[]` про квантование KL и `s_null_check.n_sig_kl_inherited`.

## Главное: правило и числа не поехали
1. Вердикт остался `LOOP_SPECIFIC`, `basis=seam_window`, `window=["W"]`
   (strict), loose — тоже `LOOP_SPECIFIC`; `verdict_base` = `LOOP_SPECIFIC`.
2. Пересчитай из стора 3 контрольных числа и сверь: `loop−shuf` W n=16
   (mean ≈ −0.3128, 25/32), `loop−shuf` IND n=16 (≈ −2.7231, 32/32),
   `margin_CE(W)` = 0.206876. Допуск 1e-6.
3. `verdict_r15 == "LONG_RANGE_GENERIC"`, `verdict_r15_info.loop_text_holm_windows ==
   ["V2","V3"]`.
4. r1.5 не переписан: sha `results/AT8/AT8_4_LOOP_FUNCTIONAL_r3.json` ==
   `45b2f7f947626172c03248801f017855d1bdefe96d74a97cff350c0b0844064d`,
   `results/AT8/AT8_4_margins.json` == `a8b65e44a1b578cdb930e9a8eb611fadf25b1ae3e9df724a0c9bf23b591aeda1`.
5. Провенанс: `claim.tz_sha256` == sha файла ТЗ; `claim.script_sha` == sha кода;
   `manifest.claim_sha256` == sha claim; в логе `claim_sha256=` == sha claim.
6. Не появилось ли НОВЫХ дефектов от правок (напр. `wilcoxon` влияет на гейты;
   `verdict_base` путается с `verdict`; `add_doses` падает на IND).

## Выход
```
# AT8_4 r2.1 — дельта-ревью (R1..R12 + регрессии)
## По пунктам: R1..R12 PASS/FAIL
## Регрессии (если есть)
## VERDICT: PASS | REVISE | FAIL
AT8_4_R2_REVIEW_R2_DONE
```
`FAIL` — если поехали числа/правило/провенанс. Сомнение → STOP + запись.

Финальный маркер (обязателен, в конце вывода и в конце файла): AT8_4_R2_REVIEW_R2_DONE
