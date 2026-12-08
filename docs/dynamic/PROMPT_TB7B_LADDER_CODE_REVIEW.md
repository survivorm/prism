# Промпт внешнего ревью: exp125 TB7b лестница — СКРИПТ (pre-launch, машина r2)

РОЛЬ: ты — внешний ревьюер СКРИПТА эксперимента (до запуска, до данных). Прогон ещё не
выполнен — артефакта НЕТ, ревью только кода. Задача: найти дефекты, которые убьют прогон
(краш, логическая ошибка в гейтах/статистике, неверная реализация относительно спеки).

## ШАГ 0 (обязателен, страховка от пустой доставки)
```
cat /home/survivor/work/prism/docs/dynamic/PROMPT_TB7B_LADDER_CODE_REVIEW.md
```
Если пусто — напиши в файл результата «PROMPT_EMPTY: delivery failure» и остановись.

## Объект
- Скрипт: `/home/survivor/work/prism/experiments/e16/sb6_tb7b_ladder.py` (машина r2,
  коммит a540b28)
- Спека: `/home/survivor/work/prism/docs/dynamic/SB6_TB7B_OFFLINE_LADDER.md` (r2.3)
- Пилот (источник floor_head): `/home/survivor/work/prism/results/E16s/exp124_sb6_tb7b_pilot_r1.json`
- Результат: `/home/survivor/work/prism/docs/dynamic/SB6_TB7B_LADDER_CODE_REVIEW.md`
- Финальный маркер (последняя строка): `TB7B_LADDER_CODE_REVIEW_DONE`

## Контекст (коротко)
- 8 узлов REDUCE: rtn4, rtn2, gptq4, gptq2, randd4, randd2, permd, terth2.
- Машина: disk-only (стор h_F/E_F/T_d), CPU 8 потоков, per-node: build → stats → pass → del.
- r1-прогон умер на build(randd4): `float(...).item()` — исправлено в r2. r2-фикс №2:
  logit_rms по позициям (заявленная формула).
- Авторский self-audit r2: end-to-end синтез на реальном main() (оба пути: gate_fail и
  write) — пройден. Твоя задача — НЕДОВЕРЧИВО проверить, что не пропустил автор.

## Разрешено
- Чтение любых файлов; `git log`/`git show`.
- Python через `bash -c` heredoc — read-сверки и ВЫПОЛНЕНИЕ ФРАГМЕНТОВ СКРИПТА на
  синтетике (import sb6_tb7b_ladder, monkey-patch констант, вызов функций) — только
  для проверки логики, НЕ полный прогон (не трать >60 с на проверку).
- Запрещены: изменения любых файлов (кроме файла результата), git write, запуск
  run_one.sh, сеть.

## Бюджет
~20 минут, ≤ 25 команд. Скелет (заголовки) — первым в файл результата.

## Чек-лист (каждый пункт: OK / BUG / NOT_CHECKED + доказательство)

- **K1 (ранние краши).** Пройдись по main() сверху вниз: что исполняется ДО первого узла
  (load, pilot-json, gate 5.2)? Может ли что-то упасть: ключи pilot-json (floor_head.value —
  сверь с реальным файлом), формы стора (h_F/E_F/T_d — сверь с манифестом
  /data/e16s_sb2/sb2_store_b4_manifest.json), torch.load mmap + .float(), T_d-rows суммой
  30748.
- **K2 (ветки build_node).** Для КАЖДОГО узла: (a) rtn4/rtn2 — fake_quant guard bits≥2
  (e16s_sb2_extract.py:167) не сработает для b=4/2; (b) gptq4/gptq2 — сигнатура
  `_quantize_gptq(E, hF.float(), bits, 128, 0.01, "cpu")` совпадает с def в
  exp39b_ptq_perturbation.py:355; (c) randd — `drift_rtn[b]` ДОСТУПЕН в момент build
  (NODES порядок: rtn4, rtn2 идут раньше randd — проверь); тип `achieved` (python float
  после фикса) — `abs(achieved - drift_rtn[b])` не упадёт; `del delta` — после присвоения
  `E_p = cand` (cand живёт дальше — корректно?); (d) permd/terth2 — вызовы батч-функций
  с реальными размерами (V=248320, Dd=1024) не переполнят память (оцени пик).
- **K3 (проход узла).** Чанки: `hi = min(n_pos, done + CH)`, 30748/192 = 160.14 → последний
  чанк 28 поз; `hC = hF[sl]` — mmap-slice; `readout_logits(hC, E)` — сверь сигнатуру в
  e16s_sb1.py; `logpf = softmax(zF.double()).clamp_min(1e-30).log()`; G-a/G-экв считаются
  ТОЛЬКО при ni==0, done==0 (64 поз — в первом чанке их 192, ок); `lr[nm][sl] =
  ((z-zF).pow(2).mean(1)).sqrt().cpu().numpy()` — форма [len(sl)] совпадает со слайсом;
  `ag[nm][sl] = (...).mean()` — скаляр в слайс (broadcast) — корректно для numpy?
- **K4 (гейты).** (a) 5.1: `kl["rtn4"].mean()` — mean по ВСЕМ позициям (не eq-doc!) —
  сверь со спекой (сп. §5 п.1: «среднее KL(rtn4)» — по позициям или по документам?
  exp123-0.04557 — что это было? Проверь по артефакту exp123, какое определение:
  `results/E16s/exp123_sb6_damage_split_r2.json` — kl_head/mean — per-pos или eq-doc.
  Это ВАЖНО: если определение не совпадает, гейт 5.1 систематически смещён);
  (b) 5.2 — exec-проверка уже зелёная; (c) 5.3: сравнение `stats[nm]["drift"]` (per-node
  на полном E_p) с drift_rtn — одна и та же величина?; (d) 5.4 — покрывает ли NaN/Inf
  ВСЕ метрики (kl/js/lr/ag) — и E_p? (E_p не проверяется на NaN! — проверь, что
  build-функции не могут дать NaN: terth2/permd/randd — где проверка?);
  (e) permd selfcheck: d_perm считается на 4096 строках, если d_perm == 0.0 — gate_fail,
  но d_perm = float("nan") по инициализации — если permd-узел не достигнут (не возможно
  в фиксированном NODES, но проверь логику).
- **K5 (статистика).** (a) `per_doc` через starts/rows — корректность границ (starts[d] +
  rows[d]); (b) bootstrap: `idx = rng.integers(0, n_docs, size=(NBOOT, n_docs))` —
  с replacement (cluster-bootstrap) — верно; ОБЩИЕ индексы для всех узлов — да
  (один idx); (c) `ratio_stat`: `r_all = 1.0 - boot_a/boot_b` — деление на boot_b —
  может ли boot_b ≤ 0 (D_rtn4 ~ 0.0456, пересамплирование средних доков — нет, но
  проверь аргументом); (d) b_equiv: линейная интерполяция (4,D4)-(2,D2) — формула
  `4.0 + (x-D4)*(2.0-4.0)/(D2-D4)` — проверь подстановкой x=D4 → 4, x=D2 → 2;
  (e) q3 delta_D_ci — paired (boot["rtn2"] - boot["gptq2"]) на общих индексах — верно.
- **K6 (артефакт).** (a) json_safe: NaN/Inf → None, allow_nan=False (sb6_track.write_artifact);
  где в out может быть NaN: db_ref (если D2==D4), d_perm (nan по инициализации — но
  пересчитывается), ratio_q4 (деление на 0, если gptq4 == 0); (b) write_artifact(json_safe(out),
  OUT, meta=prov) — сверь сигнатуру в sb6_track.py; (c) trackio: double-finish в finally
  (status="gate_fail" → finish, return 2 → finally: status != "ok" → finish ещё раз) —
  есть done-guard?; (d) «TB7B_LADDER_DONE» печатается ТОЛЬКО перед return 0.
- **K7 (соответствие спеке).** (a) NODES = 8 узлов REDUCE по правилу r2.2 (сп. §7) — сверь;
  (b) GATE51_TARGET = 0.04557 (сп. факт 3b) — сверь с exp123-артефактом (head cell);
  (c) floor_head читается из пилот-артефакта (не хардкод) — сверь значение 1.603e-06
  с файлом; (d) NBOOT=6000, BOOT_SEED=20261209, SEED=20261208 — сверь со спекой §6;
  (e) 8 потоков (torch.set_num_threads(8)) — сверь со спекой (обоснование: машина exp123);
  (f) logit_rms-определение в docstring/артефакте = реализация (r2-фикс №2) — сверь.
- **K8 (память/производительность).** Оцени пиковый RSS: E (1.0 GB) + E_p (1.0 GB) +
  randd delta/cand (2×1.0 GB transient) + чанк-буферы (zF/z ~190 MB ×2, logpf/pe fp64
  ~380 MB ×2-3) + terth2-build (y/t_cand/y2 [124160,8,128] ×3 ×4B ≈ 1.5 GB) + hF mmap.
  Суммарный пик < 8 GB? run_one.sh гейт avail ≥ 10 GB — хватит ли при текущей load
  (llama-server 3.2G, pi ~4G)?
- **K9 (регрессии r2).** Два r2-фикса не сломали остального: (a) `achieved =
  ((cand-E).norm()/E.norm()).item()` — 0-d tensor → float; (b) lr per-position —
  `lr[nm].mean()` (используется в out_nodes logit_rms) теперь = среднее по позициям
  (заявленная формула) — сверь с LOGIT_RMS_DEF.

## Формат файла результата
```
# Внешнее ревью СКРИПТА exp125 TB7b лестницы (машина r2, pre-launch, 08.12)
(кто/что — 2 строки)

## K1..K9
каждый: OK / BUG / NOT_CHECKED + доказательство (числа/строки кода/выполнение фрагмента)

## ЗАМЕЧАНИЯ (FATAL / MAJOR / MINOR)
- FATAL: краш на полном прогоне / неверный гейт (систематическое смещение)
- MAJOR: логическая ошибка, влияющая на вердикты; несоответствие спеке
- MINOR: оформление, неточная строка
(каждое: номер K#, строка кода, 1-строчный фикс)

## NOTES
(не проверено / сомнений)

## VERDICT: PASS | REVISE | FAIL
(REVISE/FAIL — только при FATAL или MAJOR; запуск — только при PASS)

TB7B_LADDER_CODE_REVIEW_DONE
```

Приоритет: K4(a) (определение mean в гейте 5.1 — per-pos vs eq-doc) и K2 (ветки build).
Цифру, которую не можешь пересчитать — NOT_CHECKED, не OK.
