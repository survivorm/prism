# E-69c holdout-ветка — пре-рег (17.12, r1)

**Статус спецификации:** фикс до прогона. Прогон обязан совпасть с этой спецификой;
любое отклонение = новая ревизия (r2) + пересчёт.

## Задача

TZ_add_4-8 §10.0 (волна 0): «написать holdout-ветку E-69c (math/code/chat, disjoint, n≥4)».
Цель — дать provenance «absent»-числам E-69c (TZ_add_4-8.md:141-142):

| Число прозы (provenance: absent) | Что меряет эта ветка |
|---|---|
| чужие math/code/chat nll **7.6/8.9/7.3** против нормы **1.4/3.3/2.2** | nll на holdout для 3 состояний модели |
| ритм на чужих после терапии **−0.145/−0.125/−0.128** против fp32 **−0.132/−0.140/−0.143**; svd8 **−0.26…−0.29** | dip L23 на holdout для 3 состояний модели |

## Фиксированные выборы (до данных)

1. **Модель:** Qwen3.5-0.8B fp32, локальный путь `/data/Qwen/Qwen3.5-0.8B`.
2. **Три состояния** (каждое строится с fresh-загрузки base — нет общей мутации,
   `state0 restore` тривиален, помечено в meta артефакта):
   - `healthy` = base;
   - `lesion_only` = SVD8 на MLP (`down_proj`/`up_proj`/`gate_proj`, топ-8 сингулярных
     значений сохраняются) — **lesion-only базлайн без терапии** (обязателен по TZ Q1);
   - `lesion_therapy` = SVD8 + LoRA R=16 из `results/e69c/lora_r16.pt`,
     **alpha = 32** (scale = alpha/r = 2.0).
3. **Почему alpha=32 (измерено до прогона, 17.12):** свип alpha на wiki-тренировочных
   8 доках (тот же пул, что `exp69_therapy.py`): alpha=8 → 6.860; alpha=16 → 3.529;
   **alpha=32 → 0.376 = якорь E-69c 0.38** (wiki-nll «зазубрено», TZ_add_4-8.md:141);
   alpha=64 → 1.070 (overshoot). Конвенция scale=2.0 совпадает с `exp69_therapy.py`
   (R=8, ALPHA=16). Контроли той же пробы: healthy wiki-nll 3.159, svd8 wiki-nll 10.219.
4. **Тренировочные доки (якоря):** wiki-пул = пин `wiki___data_Qwen_Qwen3.5_0.8B__n16__min64__max256__plain.json`
   (pool_fp=144c722df3046f2d), первые **8** доков, truncate 256 — тот же пул и агрегатор,
   что `exp69_therapy.py`.
   **F2 (ревью R1):** пин читается СКРИПТОМ НАПРЯМУЮ (JSON → `_texts_to_docs`), а не через
   `load_calibration_data`: пин записан с model_name="/data/Qwen/Qwen3.5-0.8B" (slug
   `_data_Qwen_…`), а `_pin_path("Qwen/Qwen3.5-0.8B", …)` строит slug `Qwen_…` ⇒ файл не
   находится ⇒ `load_calibration_data` ушёл бы в Hub-стрим, запрещённый правилом
   calibration.py (детерминизм). Результат идентичен: тот же файл, тот же fp, тот же
   plain-путь токенизации. Holdout-пины (п.5) — наоборот, через `load_calibration_data`
   без проблем: их slug `Qwen_…` совпадает с `_pin_path("Qwen/Qwen3.5-0.8B", …)`,
   пин находится, Hub-стрима нет («поток не читается» в логе).
5. **Holdout-доки:** math/code/chat × **4 дока на домен** (12 всего) из пинов
   `{domain}__Qwen_Qwen3.5_0.8B__n8__min64__max64__plain.json`
   (`load_calibration_data(..., max_length=64, min_length=64, n_samples=8, domain=d)[:4]`),
   первые 4 в фиксированном порядке пина. Disjoint по id и домену: доменное
   разделение (wiki train vs math/code/chat holdout) + assert неравенства
   first-16-token префиксов (паттерн AT0_8 §4).
6. **Измерения на каждый (состояние × док):**
   - `nll` = cross-entropy на позициях 1..T (та же конвенция `evalm` из `exp69_therapy.py`);
   - `dip` L23 = `curves_series(h_L23)["dip"]` (механизм `e64_gpu.py` через ast+exec
     с файлевым sha-пином).
7. **Агрегаты:** per-doc записи в каждой ячейке + mean(nll) и median(dip) по домену.
   Агрегация чисел прозы неизвестна ⇒ мы не претендуем на их точное воспроизведение;
   сверка — по величине и порядку (норма math < chat < code по proza).
8. **G12-полнота (аналог):** до записи assert: на каждое состояние ровно 8 wiki- +
   12 holdout-записей; запись атомарная (`prism.artifact_io.dump_json_atomic`),
   resume отсутствует (перезапуск = полная перезапись).
9. **Якоря-контроли читаются первыми (checklist п.6):** healthy wiki-nll (ожид. ~3.159),
   svd8 wiki-nll (ожид. ~10.219), lesion_therapy wiki-nll (ожид. ~0.376; полоса
   [0.1, 1.0], вне полосы = `anchor_drift: true` в meta + WARNING в лог).
10. **trackio:** run `e69c_holdout_r1`, group CPU, t=0 config (started_at, device,
    model, log, revision r1, script_sha, seed: n/a — детерминированный eval),
    stage-точки на каждом состоянии, финиш status ok/crash в atexit.

## Границы

- Без генерации (rep16/loopy_rate через greedy-генерацию = полный прогон Q1-клетки
  T4.2, волна 2 — не здесь).
- Без вердикта «ритм восстановлен»: ветка даёт ЧИСЛА с provenance; интерпретация
  и band-hinge — в T4.2.
- `lora_r16.pt` не переписывается, в git не кладётся (18.5M > 10MB-правила).
- `exp69_therapy.py` не трогается.

## Артефакт

`results/e69c/E69C_HOLDOUT.json` (self-describing: script path/sha256, git_commit,
ckpt path/sha256, e64_gpu.py sha256, pin fp's, alpha, layer_types из config).
Лог: `results/e69c/E69c_holdout_run.log`.

## Ревизия машины r2 (17.12, post-r1)

r1-прогон (17.12, 19:23–19:33) выполнен; два дефекта скрипта найдены ПОСЛЕ прогона:
1. `meta.started_at` фиксировался в момент сборки артефакта (в r1
   started_at == finished_at); фикс: started_at в старте main().
2. Ключ `meta.script_sha256` не проходит G7 (гейт читает SHA_KEYS =
   `script_sha`/`sha256_script`/`code_sha`) ⇒ переименован в `script_sha`.

Меряющая часть (состояния, доки, nll/dip, alpha=32, пины) НЕ МЕНЯЛАСЬ — числа
детерминированы и ожидаются побайтово идентичными; следующий прогон =
`e69c_holdout_r2` (run name не переиспользуется после правки скрипта — trackio-правило).
r1-артефакт остаётся на диске как история (meta.r1_artifact_note).
