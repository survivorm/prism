# E16s P0 — внешнее ревью r2 (все 5 скриптов + 6 артефактов)

Ревьюер: внешний (headless, read-only для репо). Дата: 2026-12-01.
Все эксперименты — только в `/tmp/rev_p0_r2/`; в репо записан только этот файл.
4B-модель НЕ загружалась. 0.8B загружался ОДИН раз кратко (один 5-токенный форвард fp32 для
верификации блока `h_convention` — разрешено промптом); все остальное — арифметика, grep,
toy-тесты на случайных данных, чтение исходников transformers 5.15 / prism.

## 1. Объекты (sha256 сняты ДО чтения; все 11 == pinned из `e16s_machine_totality.py` P0-блока)

```
ad1005d391c63eaaded2947505995ffb1a97383be2afd1b47d15cb8c7fe807ea  experiments/_audit_checks/e16s_p0_student.py
c2190db61d42ab64cc3585ccaa3b34f4cd2cb0f0f42a3371c009298a50ef044e  experiments/_audit_checks/e16s_p0_teacher.py
22ab94073f3189846839b78f173bf03b1ae8de70a75dc786b1f675476ea12904  experiments/_audit_checks/e16s_p0_bridge.py
3a85ed071b08a432aa5c896be9a12d683286daed5c839603c3fe7ec5c8d5222c  experiments/_audit_checks/e16s_p0_retention.py
5e0240f3b8e8415d32d0849ef79aeb478ceaacc9623a9cf811dd60cfb684820d  experiments/_audit_checks/e16s_p0_uniform.py
5b4f27908ffa6449741a1d4f59f42c604c04bb511e10aaca495957e52bb613e9  results/E16s/p0_student_probe_r1.json
e58b815520e96188fe5adf5003d954dff120fe359546f17723062742b72f95f1  results/E16s/p0_teacher_probe_r1.json
735c7fd2d3d6a88d295c1be276e996c73327caea280ea9f32d3195eefb9d2c4e  results/E16s/p0_bridge_probe_r1.json
f1201244a559ed3fbffe5b8d4aa2c876ccacd4b8e202f673499296caac7636d6  results/E16s/p0_uniform_probe_r1.json
f86c16a4766f2daee41c10fa650ec1a9035499a0a7436b0f635075d4e7ff3593  results/E16s/p0_retention_teacher_r1.json
f4f3aee8a65e430256bd07eb4e40cc4bfe7c8f00b307bbc07e22e19e2c2aa11a  results/E16s/p0_retention_student_r1.json
```

Контекст: `docs/dynamic/E16S_P0_REVIEW_r1.md` (REVISE), `docs/dynamic/TZ_E16s.md` (r16-база + r17/r18
правки §3.3/§6), `prism/jacobian.py` (эталонные функции), исходники transformers 5.15
(`masking_utils.py`, `models/qwen3_5/modeling_qwen3_5.py`), `experiments/e11_20/exp16_readout_pull.py`
(опубликованная battery). Сопутствующие (не объекты): `p0_pins_probe_r1.json`,
`results/E16s/machine_totality_r18.json` (GATE PASS, 11 объектов, все sha == pinned — консистентно).

---

## 2. Пункт 1 — MAJOR-1 (r1): sha256 кэша целей учителя. **ЗАКРЫТО — OK**

**ВЫДЕРЖКА (код):**
- учитель: `e16s_p0_teacher.py` — кэш пишется сразу после цикла, `res["targets_cache"] =
  {"path", "size_mb", "sha256": P0S.sha256_file(cache), "n_positions", "note": "sha256 обязателен:
  мост считает G9/G1 из этого файла, кэш вне git"}`.
- мост: `e16s_p0_bridge.py` — `cache_sha = P0S.sha256_file(CACHE)` СДОЕ torch.load; сравнение с
  `p0_teacher_probe_r1.json:targets_cache.sha256`; при mismatch → `bad.append("кэш целей sha256=… !=
  артефакта учителя …: числа G9/G1 не привязаны")`; при отсутствии артефакта учителя → `bad.append(
  "артефакт учителя не найден — провенанс кэша целей не проверить (fail-closed)")`.

**Заключение (OK):**
- Артефакты: `p0_teacher_probe_r1.json:targets_cache.sha256 = 60769c29…448ab1`;
  `p0_bridge_probe_r1.json:targets_cache.sha256 = 60769c29…448ab1`,
  `sha256_matches_teacher_artifact: true`, `sha256_in_teacher_artifact` записан.
- Файл на диске: `sha256sum /tmp/e16s_p0_teacher_targets.pt = 60769c29cd763e2d62806645fcbc3f35c2a76d8d0f232287cd80209499448ab1`
  — цепочка файл ↔ артефакт учителя ↔ артефакт моста ЗАМКНУТА (ровно тот же sha, что r1 снял с файла).
- Арифметика G9/G1 пересчитана из `per_doc` (script `/tmp/rev_p0_r2/toy_tests.py`):
  `bridge_point4_s0.0 = fsum/4 = 0.5992178320884705` (== артефакт, битово),
  `Δ = −7.47188925743103e-4` (budget 0.747 ≤ 1), `bridge_point4_s1.0 = 0.9134529381990433` (битово),
  `Δ = −5.359798669815063e-4` (budget 0.536 ≤ 1). Мismatch-ветка fail-closed — исполняемая (код прочитан).
- Наблюдение (не дефект): пер-документные значения текущего прогона отличаются от r1-артефакта в
  7-м знаке (напр. doc3 s=0: 0.5580191016197205 vs 0.5580190420150757, Δ≈6e-8) — объясняется сменой
  кода (fused_j_norm → fused_j_s, другой порядок операций), а не недетерминизмом: внутрисессионные
  битовые проверки (G2b, `base_h_check` в G4) проходят.

## 3. Пункт 2 — MAJOR-2 (r1): G6_mask и G11_units. **ЗАКРЫТО — OK (с одним MINOR на поле)**

**ВЫДЕРЖКА (код):**
- mост: `mask_prov[int(di)] = {"ids_sha": sha256(ids), "mask_sha": sha256(mask)}` на документ;
  `res["G6_mask"] = {"per_doc": mask_prov, "n_arms_doses": 2, "same_ids_all_arms": …, "note"}`;
  межпроцессная сверка ids: `if not torch.equal(drec["ids"], docs[int(di)]): bad.append(...)`
  (кэш целей == токенизация пина).
- uniform: `g6[f"{mode}/{arm}/s={s}"] = {"ids_sha", "mask_sha", "mask_kind"}` на каждый из 12 прогонов
  (3 режима × 2 плеча × 2 дозы); `if not (same_ids and same_mask): bad.append("G6_mask: ids/маска
  различаются между плечами N5")` — **bad[] при разных ids/mask есть** (требование промпта).
- teacher: `res["G11_units"] = {"applies_from": "P3 (тренировка)", "declared_before_data": true,
  "lambda": 1, "text": "…λ объявлен до данных", "note": "в P0 кода не имеет: цели P3 ещё не
  написаны, гейт текстовый"}`.

**Заключение (OK):**
- G6_mask: измерен (per-doc/per-run sha), декларирован (ключ + note о скопе P0), исполняем в uniform
  (bad[]), в мосте межпроцессная сверка ids исполняема (bad[]), межплечевое тождество ids/маски
  структурно гарантировано (ОДИН и тот же тензор `ids`/`mask` в цикле `for s in (0.0, 1.0)`,
  `arms.set` трогает только таблицы весов). Независимая сверка (script `/tmp/rev_p0_r2/sha_checks.py`):
  `sha256(torch.ones(1,64,long)) = ae1fd128…` == mask_sha docs 0/1/3 ✓; `sha256(torch.ones(1,42,long))
  = 59bdd2fd…` == mask_sha doc2 ✓; `sha256(ids)` пина по 0.8B-токенизатору == ids_sha 4/4 документов ✓;
  `uniform:G6_mask.ids_sha == bridge:per_doc.0.ids_sha` ✓ (документ 0 один и тот же).
- G11_units: декларация в teacher-артефакте на месте (applies_from P3, λ=1, «гейт текстовый»).
- **НАЙДЕНО (MINOR-2):** `e16s_p0_bridge.py:259` — `same_ids_all_arms` вычислено как
  `len({v["ids_sha"]}) == len(mask_prov)`, т.е. «ids РАЗЛИЧИТЕЛЬНЫ ПО ДОКУМЕНТАМ» (4==4 — тривиально
  истинно для 4 разных документов), а не «ids одинаковы по плечам»; ветки `bad[]` для этого поля нет.
  Инвариант сам по себе держится структурно (выше) и межпроцессной сверкой — но поле с таким именем
  misleading. Правка: переименовать/пересчитать (per-arm sha) или удалить поле (строка 259).

## 4. Пункт 3 — r1 MINOR-ы, затронувшие измерения

| (r1) | статус | факт на живых файлах |
|---|---|---|
| (a) fused_j_norm [D,D] | **часть закрыта, остаток MINOR-3** | Измерительный путь чист: мост (226 позиций) и uniform (62 строки) используют `P0S.fused_j_s` (`[K,D]`, без diag) — grep `diag(`/`eye(` по 5 скриптам: единственное `torch.diag` — `e16s_p0_student.py:159` (`fused_j_norm`), вызывается 3 раза в G4-проверке `rel_fro_J_norm_only` (диагностика, транзиент 4 МБ, тождество точное — toy T3: 1e-16). Буква §3.3 («материализовать [D,D] … не разрешается») в этой диагностике ещё нарушена; поле/мост (смысл ограничения «память × T») — нет. |
| (b) G4 teacher 3 позиции | **OK** | `for tt in (T0-1, 7, 20)` — артефакт: 63/7/20, rel_fro 6.035e-08 / 5.756e-08 / 5.788e-08 ≤ 1e-6. |
| (c) G16b отклонение от §6 | **OK** | `G16b_peak_loop.deviation_from_tz` в артефакте (метод statm+free+trim, 226 позиций); строка §6 G16b в ТЗ r17 переписана на фактический метод. |
| (d) G17: ru_maxrss + is_true_peak | **OK в мосте/учителе; остаток MINOR-4** | mост: `G17_memory_B = {peak_gb: 7.38, samples: [6.39, 7.38×5], is_true_peak: false, ru_maxrss_gb: 7.8}` — оба < 8.0 (запас по истинному high-water 2.5 %). Учитель: `G17_memory_A` (имя сужено) с `ru_maxrss_gb: 10.7` + note. В uniform/retention — одна точка statm после free под именем `rss_peak_gb` без ru_maxrss (см. MINOR-4). |
| (e) .partial.json | **OK** | `if not bad and PARTIAL.exists(): PARTIAL.unlink()` (teacher); в `results/E16s/` остаточных `*.partial.json` нет (ls). |
| (f) дубли softmax_jacobian | **наполовину; остаток MINOR-5** | mост импортирует `from prism.jacobian import softmax_jacobian` ✓; в teacher осталась локальная копия (`e16s_p0_teacher.py:136`), тело побитово == `prism/jacobian.py:457-463` (diff — только docstring); обоснование в комментарии («импорт недоступен в stdlib-ветке смоука») слабое — teacher всё равно импортирует `prism.jacobian` в `main()`. |

## 5. Пункт 4 — новое с момента r1

### 5.1 `e16s_p0_student.py` — блок `h_convention` (главный фокус)

**Хук-логика — корректна:** `register_forward_hook(lambda m, a, o: captured.setdefault("l22"/"l23",
o.detach().clone()))` на `model.model.layers[22]`/`[23]` — захват ВЫХОДА модуля (output), `setdefault`
+ `detach().clone()` — без алиасинга с внутренними буферами; `h22.remove(); h23.remove()` — ДО любых
дополнительных вызовов `norm(...)` (порядок в коде: forward → remove → `model_norm_of_x23`);
`del o_probe, hs_probe, captured` в конце блока — утечек нет.

**J_one — норма в точке x23 (не в точке norm(x23)):** `J_one = fused_j_s(x23[0,-1,:], …)` — якобиан
финальной линейки, оценённый в истинном ВХОДЕ нормы; `J_two = fused_j_s(hs[24][0,-1,:], …)` — оценка в
точке norm(x23), т.е. published-путь. Проверено прямым замером (ниже): `J_two == W_K @
_last_layer_jacobian(hs[24], norm)` с rel 2.54e-7 (fp32) — т.е. J_two ТОЧНО published-J, а J_one ≠ J_two
(rel 9.27).

**Числа артефакта согласованы с кодом — воспроизведены живым промптом** (0.8B fp32, один 5-токенный
форвард, `/tmp/rev_p0_r2/verify_hconv.py`; дрейф ≤1e-5 — межпроцессный fp32):

| величина (артефакт) | артефакт | мой замер | совпадение |
|---|---|---|---|
| hs_n_equals_norm_of_x23_max_abs | 0.0 | 0.0 | точное |
| hs_23_equals_layer22_out_max_abs | 0.0 | 0.0 | точное (сдвиг списка hs подтверждён) |
| hs_23_is_NOT_x23_max_abs | 2.7918407917022705 | 2.791839122772217 | Δ1.7e-6 |
| fro_x23_last_row | 12.29287338256836 | 12.292877197265625 | Δ3.8e-6 |
| fro_hs_n_last_row | 126.27404022216797 | 126.27404022216797 | точное |
| max_abs_tensor_wide_hs_n_vs_norm_hs_n1 | 28.27840805053711 | 28.278398513793945 | Δ9.5e-6 (= «28.28» из шапки — MINOR-7 r1 теперь имеет провенанс и воспроизводится) |
| fro_tensor_wide_hs_n | 288.45477294921875 | 288.45477294921875 | точное (= «288.45») |
| rel_fro_J_one_norm_vs_two_norm | 9.272616650360494 | 9.272615714398393 | Δ9.4e-7 (= «9.27» в ТЗ r17) |

**State-leak между блоками — НЕТ:** G3-цикл оставляет плечо `('E', 1.0)` → G4 явно `arms.set("R", 0.0)`
+ `assert arms.arm == "R" and arms.s == 0.0` + `assert torch.equal(arms.fwd(…)["hidden"][24], h_full)`
(ловушка задокументирована комментарием в коде); h_convention начинает с `arms.set("BOTH", 0.0)`;
G7 — явные `set("BOTH", 0.0)` / `set("BOTH", 0.5)`; в конце `arms.set("BOTH", 0.0)`. Каждый блок
начинает с явного set, форвард h_convention — на базе (s=0).

**Детали:** `hs_n_equals_last_hidden_state: True` — хардкод с комментарием (transformers 5.15
`capture_outputs(tie_last_hidden_states=True)`); атрибута `last_hidden_state` у `CausalLMOutputWithPast`
в 5.15 нет (мои попытки — AttributeError), но материальная тождественность hs[24] = norm(x23) = выход
финальной нормы измерена (0.0), а перезапись последней записи — подтверждена исходником
(transformers/utils/output_capturing.py:269-277, сверено r1) и data_ptr-замером r1.
Walrus `W_K0 :=` в вызове J_one (`e16s_p0_student.py:360`) — дублирует уже определённый `W_K`
(косметика, см. MINOR-6).

### 5.2 `e16s_p0_uniform.py` — mask-dict фикс

- **Маска реально проходит (не None):** `mask_map = {"full_attention": create_causal_mask(**mask_kwargs),
  "linear_attention": create_recurrent_attention_mask(**mask_kwargs)}`; `if mask_map["full_attention"]
  is None: bad.append("маска full_attention не построена — форвард был бы без причинности")`
  (fail-closed). Артефакт: `full_attention_shape = [1,1,64,64]`, dtype fp32. Модель потребляет dict
  побаночно: `modeling_qwen3_5.py:1180` (`if not isinstance(causal_mask_mapping := attention_mask,
  dict)`) → `:1202` (`causal_mask_mapping[self.config.layer_types[i]]`) — структура mask_map ровно та,
  что модель ожидает (проверено по исходникам 5.15).
- **«Ловушка» подтверждена в исходниках:** `_preprocess_mask_arguments` (`masking_utils.py:819`):
  `config._attn_implementation not in ALL_MASK_ATTENTION_FUNCTIONS._global_mapping → early_exit=True,
  None` → `create_causal_mask` вернёт **None** для кастомного имени → форвард без причинной маски.
  Обход (явная маска + dict) — единственный правильный; `same_code_control` (≤1e-3, замер 3.8e-5/2.7e-5)
  независимо подтверждает эквивалентность explicit-4D-маски и внутренней.
- **repeat_kv обработан:** `from transformers.models.qwen3_5.modeling_qwen3_5 import repeat_kv;
  key = repeat_kv(key, module.num_key_value_groups); value = repeat_kv(…)` — функция самой модели,
  как в `eager_attention_forward` (исходник сверен); `scaling=self.scaling` модель передаёт в
  attention-интерфейс (`:690`), функция применяет его; eval-режим (dropout no-op); возвращаемая пара
  `(out, None)` корректна для `return_attn_weights=False`.
- **G6_mask хеширует 4-D маску в обоих режимах:** все 12 прогонов записывают `mask_sha =
  sha256(mask_map["full_attention"])` (одна 4-D маска на все прогоны; `same_mask`-чеку есть bad[]).
  Нюанс задокументирован: в `fact_default`-прогонах модель фактически строит маску ВНЕШНЕ
  (`mask_kind: "internal (эквивалентность по same_code_control)"`) — записанный sha не является
  фактически переданным в этих прогонах, но эквивалентность гейтирована (3.8e-5 ≤ 1e-3). Промпт
  упомянул «8 ранов» — на диске 12 (3 режима × 2 плеча × 2 дозы); это факт.
- **G18:** `patched_layers == [3,7,11,15,19,23]` во всех 4 комбинациях (через `module.layer_idx`,
  который `Qwen3_5Attention.__init__` действительно выставляет); `weight_spread_max = 0.0 ≤ 1e-7`
  (измерено, не заявлено); `attn_dp_max ≈ 0.98 > 0`; `rms_rel ≈ 0.30/0.28 ≥ 1e-3`;
  `max_abs_dp_model > 0`; `delta_bridge_field` печатается (2.2e-4/3.2e-3/2.2e-4/3.0e-4). Покрываемость
  6/24 + `tz_conflict` задокументированы; строка TЗ §6 G18 (r18) совпадает с покрытием
  («6 full-attention слоёв (индексы 3, 7, 11, 15, 19, 23)»). BOTH_s0.0 == R_s0.0 побитово — как
  и должно (s=0: дозы нулевые, плечо не играет).

### 5.3 `e16s_p0_retention.py`

- **teacher|student — отдельные процессы:** `MODE = sys.argv[1]`, `exit(2)` при неверном аргументе;
  учитель пишет `/tmp/e16s_p0_ret24_teacher.pt` (24×248320 fp32, 22.7 МБ), студент читает его и
  сверяет `cache["meta"]["pin_sha"]` + `fp` (mismatch → bad[]).
- **p_L-кэш:** p_L — полный вокабуляр на ПОСЛЕДНЕЙ позиции промпта (logits[0,-1], fp32 softmax,
  assert суммы 1±1e-3); **НО**: ни в артефакте учителя (`res["cache"]` — только path+size_mb,
  строка 146), ни в артефакте студента (поля о кэше НЕТ вовсе) нет sha256 файла — см. **MINOR-1**.
- **minimal-prefix k:** `torch.argsort(p, descending=True, stable=True)` (ничи → порядок массива =
  возрастание token_id — ровно как ТЗ §4 п.7), первый индекс с `cumsum ≥ 0.9` → минимальный префикс;
  `retention = p_model[T_q].sum()`. Внутренняя согласованность (пересчёт, toy T4): k идентичны для
  s=0/s=1 по всем 24 запросам (T_q_head тоже) ✓; teacher_mass ≥ 0.9 по 24/24 ✓; base_ret =
  0.784539115467472 (пересчёт битово) ∈ [0.6, 0.95] (G14 ✓); retention_s1 = 0.36767071746715124
  (битово); delta_ret = 0.4168683980003208 ∈ [0.25, 0.90] (G13, in_band, информационно в P0 ✓);
  median/sd/paired_sd пересчитаны битово.
- **G14 «BOTH/E/R при s=0 битово равны»:** при s=0 таблица не правится (`if s:` пропускает add) →
  один и тот же тензор на всех плечах; битовое равенство форвардов по плечам при ΔW=0 доказано
  отдельно G2b (студент, все 3 плеча, 0.0) ⇒ транзитивно для retention. OK (записано как вывод).
- `set_dose` через tied-таблицу: `tied` проверен (не-tied → bad[]), доза один раз на дозу,
  в конце `set_dose(0.0)`. OK.

## 6. Пункт 5 — честность артефактов

- **Каждое опубликованное число найдено в коде** (source key): h_convention → `hc`-dict (student);
  G9/G1 → `EXP` + fsum по `per_doc` (bridge); G4/G4b → циклы по позициям (teacher/student); G16/G16b/
  G17 → `guard`/`stages` (teacher); uniform → `run()`/`meas`; retention → `retention_values()`/`out`.
  Пересчитаны: bridge point4 и Δ (битово), exlast по 4 докам (битово), retention-статистика (битово),
  G3 `energy_share_token_set` из `exp16_lm_head_final.pt` (0.007434350377873547 vs …48 — 1 ulp,
  порядок fsum), teacher-пиковые numel (29360128 = 8192·(2560+1024) ✓; 2097152 = 256·8192 ✓;
  guard_calls 682 = 4 + 226·3 ✓; max_numel 15892480 = 64·248320 ✓).
- **NaN:** ни в одном из 6 артефактов нет NaN/Infinity (прочитаны полностью); `dump_json_atomic` —
  `allow_nan=False` (твёрдый гейт).
- **gate.bad=[] согласуется с числами:** все гейты зелёные с пересчётом (см. выше); единственное, что
  «не проверяется числом», — G11_units (текстовый, задекларирован как таковой).
- **elapsed/rss правдоподобны:** started/finished/elapsed консистентны по 6/6 артефактов (46.1/236.7/
  34.1/43.6/138.8/43.3 с); RSS: 4B bf16 (~8.6 ГБ весов) → teacher пик 10.55 (ru 10.7), ret-teacher
  8.88; 0.8B fp32 (3.49 ГБ) → bridge 7.38 (ru 7.8), ret-student 6.2, uniform 6.94, student ru 11.17
  (две fp32-копии таблицы + dW fp32 — объяснимо). Порядок прогонов согласован с зависимостями
  (учитель 20:48 → мост 20:57; ret-учитель 21:02 → ret-студент 21:04).
- **Межартефактная связность:** `E_S.sha` (teacher) == `embed_sha_before` (student) ✓; sha кэша целей
  (файл/teacher/bridge) ✓; ids_sha (bridge doc0 == uniform) ✓; TЗ цитирует Δ G9/G1 (−7.47e-4/−5.36e-4)
  и base_ret 0.784539 — совпадает с артефактами ✓; machine_totality_r18: GATE PASS, 11 объектов,
  все sha == pinned ✓.
- **Наблюдение:** «пик» uniform 6.94 / retention 8.88 — одна точка statm ПОСЛЕ освобождения (см.
  MINOR-4): истинный high-water не записан; гейты проходят с запасом (8.0/14.0), риск ложного прохода
  мал, но имя обещает неснятое.

## 7. Пункт 6 — toy-тесты и инъекции (все в /tmp/rev_p0_r2)

1. **T1 (обязательный): fp64-транспорт reassociated vs literal chunked, случайные данные.**
   Реальные формы (V=248320, D_L=2560, D_S=1024, K=256, chunk 8192; E_L/E_S — случайные bf16→double,
   как чекпоинт; G_S⁻¹ = pinv fp64, cond ≈ 1.29): **rel = 1.035e-15 ≤ 1e-14** (absmax 5.3e-16,
   ‖lit‖ = 52.1). Мелкие формы (V=4096, чанки 7 и 1000): 1.17e-15 / 9.68e-16. **ЗЕЛЁНЫЙ.**
   (Сопоставимо с артефактным 6.76e-16 — тот же порядок ULP fp64.)
2. **T2 (обязательный): fused_j_s против явного r·diag(g)·(I − x̂x̂ᵀ/D), случайный x [1024], W_K [256,1024],
   g — случайные, fp64:** **rel = 4.79e-16 ≤ 1e-15** (xhat_norm2 = 1023.99996 ≈ D — как в артефакте).
   **ЗЕЛЁНЫЙ.** T3 (вспомогательная): fused_j_norm vs явный: 1.01e-16.
3. **Верификация h_convention живым 0.8B** (один краткий промпт-прогон): все 9 величин блока
   воспроизведены в пределах межпроцессного fp32-дрейфа ≤1e-5 (две — точные), `J_two == published-
   эталон` (W_K @ _last_layer_jacobian(hs[24])) rel 2.54e-7. Таблица — п.5.1. **ЗЕЛЁНЫЙ.**
4. **SHA-инъекции** (`sha_checks.py`): mask sha (2/2 == recomputed ones()), ids sha (4/4 == пин-
   токенизация 0.8B), uniform↔bridge ids_sha. **ЗЕЛЁНО.**
5. **Арифметические инъекции** (`toy_tests.py`): bridge point4/Δ, exlast (4/4), retention-статистика,
   G3 energy share — все пересчёты совпадают (см. п.6). **ЗЕЛЁНО.**
6. **Чтение исходников** (инъекции логики): transformers 5.15 `masking_utils.py` (create_causal_mask
   early_exit → None для кастомной реализации; create_recurrent_attention_mask → None для all-ones
   маски — т.е. запись `"linear_attention": "None (…)"` в uniform-артефакте ИСТИННА для этого прогона,
   хотя записана строкой, а не замером), `modeling_qwen3_5.py` (dict-маски по layer_types;
   `module.layer_idx`; `scaling=self.scaling`; интерфейс attention), `prism/jacobian.py`
   (`_last_layer_jacobian` включает вес (1+w) и схлопывает [1,S,D] к последней позиции;
   `compute_hidden_jacobian(h=…)` пропускает форвард), `exp16_readout_pull.py:239-269` —
   **published battery использует `p_L` и на стороне студента** (`J_S_ed_p = softmax_jacobian(J_S_ed,
   p_L)`) — формула моста совпадает с опубликованной побуквенно.

## 8. Найденные дефекты (новые)

**BLOCKER: нет. MAJOR: нет.** (r1 MAJOR-1 и MAJOR-2 закрыты — п.2, п.3.)

**MINOR-1 (приоритетный, тот же класс, что r1 MAJOR-1 — но более слабая инстанциация):**
p_L-кэш retention `/tmp/e16s_p0_ret24_teacher.pt` (замерен на диске: sha256
`8a3cb2e75f97aa17c744bbb6be66fcf9bc05d53a358084aaf76673abd7c06244`, 23 841 739 Б) не зафиксирован
sha256 ни в `p0_retention_teacher_r1.json` (`res["cache"]` — path+size, `e16s_p0_retention.py:146`),
ни в `p0_retention_student_r1.json` (поля о кэше нет вовсе — студент не записал, ЧТО он читал).
Митигирует: ввод зафиксирован (pin_sha+fp в meta кэша, студент сверяет, fail-closed), учитель
публикует частичный фангопринт (per_query p_max, n_tokens_99), полосы широкие (G14 [0.6,0.95],
G13 — информационно в P0), центральные якоря (G9/G1) зафиксированы полностью. Суть риска: перезапуск
студента после замены кэша другим прогоном 4B пройдёт молча (meta pin-совпадения), и base_ret будет
привязан к другому файлу, чем teacher-артефакт. Правка (по образцу моста, 2–3 строки): teacher —
`"sha256": sha256_file(CACHE)` в `res["cache"]`; student — записать `res["cache"] = {"path",
"sha256", "meta_pin_sha"}` + bad[] при mismatch с артефактом учителя.
Почему не MAJOR (в отличие от r1): разница в плотности притязания — якоря 1e-3 (bridge) vs база с
полосой 0.35 (retention), плюс зафиксированный ввод и фангопринт; решение записано прозрачно.

**MINOR-2:** `e16s_p0_bridge.py:259` — `G6_mask.same_ids_all_arms` вычисляет «ids различительны по
документам» (тривиально true: 4==4), а не «ids одинаковы по плечам»; bad[]-ветки нет. Инвариант
держится структурно + межпроцессной сверкой (p.3), поле misleading. Правка: пересчитать per-arm или
удалить.

**MINOR-3:** `e16s_p0_student.py:159` — `fused_j_norm` (`torch.diag(g)` → [1024,1024]) по-прежнему
вызывается в G4 (3 позиции, `rel_fro_J_norm_only`). Измерительный путь (поле 226/62) чист; буква
§3.3 («не разрешается») в диагностике ещё не соблюдена (транзиент 4 МБ, тождество точное — T3).
Правка: удалить проверку либо пересчитать без [D,D] (действие на случайных векторах) + note.

**MINOR-4:** `e16s_p0_uniform.py:244` и `e16s_p0_retention.py:147,220` — `rss_peak_gb` = ОДНА точка
statm ПОСЛЕ освобождения тензоров, названная «пиком», без ru_maxrss/samples/is_true_peak (в mосте
р1-MINOR-17 закрыт именно этим паттерном; здесь — вспомогательные отрезки, гейты проходят с запасом:
6.94/8.0, 8.88/14, 6.2/8). Правка: ru_maxrss + samples + is_true_peak по образцу mоста.

**MINOR-5:** `e16s_p0_teacher.py:136` — локальная копия `softmax_jacobian` (тело == prism, diff только
docstring); mост уже импортирует из `prism.jacobian`; обоснование в комментарии слабое (teacher
импортирует prism.jacobian в main() всё равно). Правка: импортировать.

**MINOR-6 (гигиена, все — 1–2 строки):** teacher: `import math` не используется (`:48`; gc/hashlib
вычищены); дубль-проверка G17/A (`:431` поглощена `:446` — при пробое в bad уйдут два одинаковых
сообщения); student: `skipped_steps: []` (`:170`) заявлен и не заполняется (из teacher вычищен, из
student — нет); retention: `T_q_is_prefix` (`:95`) — тавтология (T_q по определению `order[:k]`,
всегда true); uniform: `res["mask"]["linear_attention"]` — хардкод-строка вместо замера (утверждение
проверено истинным — create_recurrent_attention_mask → None для all-ones, но не снято);
student h_convention: walrus `W_K0 :=` (`:360`) дублирует `W_K`.

**Не дефекты (проверено, снято):** G16b `delta_gb = −1.0` — задокументированная схема (обе точки после
первого форварда; после цикла — free+gc+malloc_trim); гейт консервативен (одиночная скрытая [K,V]
fp32 = 0.24 ГБ < порога 1.1 ГБ — реальная защита: G16-numel-guard, активен, max_numel = 64·V);
`hs_n_equals_last_hidden_state: True` — хардкод, но материальная тождественность измерена (0.0) и
подтверждена исходником+замером r1; asynchronia r1-чисел per_doc (6e-8) — смена кода, не дрейф;
N0/G14 «битово по плечам при s=0» — транзитивно через G2b.

## 9. Не проверено (и почему)

- **4B не загружался** (ограничение ревью): `forward_s` учителя (26–37 с), `rel_fro` G4 (5.8–6.0e-8),
  RSS-этапы учителя, `G_S_cond_est = 1684.0`, p_L-значения кэша retention — приняты как есть;
  проверены их внутренняя арифметика, согласованность форм (peaks/guard_calls) и цепочка sha.
- **Пересчёт J_tgt_p учителя (226 позиций)** — требует 4B; вместо этого: toy T1/T2 на реальных формах
  + воспроизведение якорей G9/G1 (конец в конец) + тождество формулы mоста с published (p.6).
- **Битовое воспроизведение межпроцессное** (реран того же скрипта) — не делал (машина занята
  прогоном); использован межпроцессный дрейф ≤1e-5 как ожидаемый уровень.
- **G4_teacher J_norm-only-проверка отсутствует** (учитель сверяет композицию W·J_norm vs
  fused_u; у студента есть J_norm-only). Математически: ошибка J_norm, лежащая в нуль-пространстве
  W_K (dim 2304), была бы невидима teacher-чеку; снимается transitively — та же формула
  (fused_u ≡ fused_j_s) проверена у студента и против композиции (2.5e-7), и против J_norm (6e-8),
  эталон одна и та же функция (`_last_layer_jacobian`). Дефектом не считаю (р1 принимал ту же
  структуру).
- `p0_pins_probe_r1.json` — не объект этого ревью (смотрел r1).

## 10. Вердикт

**Все MAJOR r1 закрыты на живых файлах:** MAJOR-1 — sha256-цепочка «файл ↔ teacher-артефакт ↔
bridge-артефакт» замкнута и проверена на диске (60769c29…448ab1 в трёх точках), fail-closed-ветки
исполняемы; MAJOR-2 — G6_mask измерен (per-doc/per-run sha, независимая сверка 2/2 + 4/4),
декларирован и исполняем (bad[] в uniform; межпроцессный bad[] в mосте), G11_units декларирован
(applies_from P3, λ=1). **Новых MAJOR/BLOCKER нет.** Toy-тесты (обязательные T1/T2 + h_convention-
верификация на живом 0.8B + sha-инъекции + арифметика) — **все зелёные**. Блок h_convention
(главный фокус) — хук-логика корректна (захват выхода, удаление, без утечек), J_one — в точке x23,
числа воспроизведены (9.27/28.28/288.45/0.0), state-leak между блоками отсутствует (явные set +
bitwise-assert). Mask-dict фикс uniform — маска проходит (4-D, не-None, fail-closed), repeat_kv и
scaling как у модели, «ловушка» подтверждена в исходниках transformers, G18 зелёный по всем 4
комбинациям на 6 full-attention слоях. Retention — определение ТЗ §4 п.7 реализовано точно
(stable sort, минимальный префикс), статистика пересчитана битово.

Остатки — 6 MINOR (MINOR-1 — провенанс p_L-кэша retention, тот же класс, что r1 MAJOR-1, но более
слабая инстанциация: зафиксированный ввод, фангопринт, широкие полосы; все правки — 1–3 строки и
должны быть закрыты до P1). По критериям ревью (PASS = MAJOR r1 закрыты + нет новых MAJOR/BLOCKER +
toy-тесты зелёные):

VERDICT: PASS

E16S_P0_REVIEW_R2_DONE
