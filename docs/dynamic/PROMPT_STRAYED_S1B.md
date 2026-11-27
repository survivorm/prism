# Пакет S1b: живой ли взвешенный путь метрики (отсекающий контроль)

Цель (отсекающая проверка): если подмена **prob-весов** и **token_set** не двигает
`jacobian_gap`, то взвешенный путь мёртв — и все взвешенные bridge-числа проекта
надо публиковать с этим флагом.

**Канонические доки не править** (`docs/paper.md`, `docs/ref-exp.md`,
`docs/strayed_experiments.md`). Пиши только скрипт/артефакт/сводку.

## Что сделать

1. Новый скрипт `experiments/_audit_checks/s1b_liveness.py` (CPU, fp32, gpt2-124M,
   transformers уже стоят; **никаких других моделей**, один прогон ≤ 5 мин).
2. Взять 2 «базы» (bases) по 8 коротких промптов (`"The cat sat on the mat"` и
   т.п., детерминированный список в скрипте), 1 слой (L6) и 1 фиксированный
   `K=32` набор ключей (`build_global_token_set` из `prism` — если функции нет,
   сделай простую: top-K токенов по частоте на калибровочном тексте, сид 0).
3. Для каждой базы посчитать 4 варианта `jacobian_gap`:
   - `real` — реальные probs и реальный token_set;
   - `probs_shuffled` — probs переставлены **внутри позиции** (сид 0), token_set тот же;
   - `tokenset_shuffled` — token_set переставлен, probs те же;
   - `both_shuffled` — и то и другое.
   Метрику бери из `prism.bridge` (`jacobian_gap`); если сигнатура другая — используй
   ту, что реально лежит в репозитории, и опиши в сводке.
4. Бутстрап: 2000 ресэмплов, **юнит = промпт**, сид 0; считай Δ = shuffled − real и
   SE(Δ).
5. Артефакт `results/_audit_checks/s1b_liveness.json` (через
   `tools/artifact_io.dump_json_atomic`, `allow_nan=False`):
   `{"meta": {"script_sha256": …, "model": "gpt2", "layer": 6, "K": 32, "seed": 0,
   "n_prompts": 8, "torch": …, "transformers": …, "started_at": …, "finished_at": …},
   "bases": [{"name": …, "real": …, "probs_shuffled": …, "tokenset_shuffled": …,
   "both_shuffled": …, "delta_probs": …, "se_probs": …, "delta_tokenset": …,
   "se_tokenset": …}]}`.
6. Решение (записать в сводку, не в доки): путь жив, если хотя бы в одной базе
   `delta_probs` или `delta_tokenset` ≥ 3·SE; иначе — «взвешенный путь мёртв,
   взвешенные bridge-числа публиковать с флагом».

## Приёмка (выведи вывод)

```
python3 experiments/_audit_checks/s1b_liveness.py 2>&1 | tail -20
python3 -c "import json;d=json.load(open('results/_audit_checks/s1b_liveness.json'));print([(b['name'],round(b['delta_probs'],4),round(b['se_probs'],4)) for b in d['bases']])"
grep -nP "[\x{3000}-\x{9fff}]" experiments/_audit_checks/s1b_liveness.py results/_audit_checks/s1b_liveness.json
git status --short experiments/ results/ docs/
```

Правила: субагент не запускает Kaggle; если не хватает памяти/падает — уменьшить
число промптов до 4 и записать это в сводку; `run_one.sh` не нужен (прогон ≤ 5 мин,
но если пойдёт дольше 5 мин — останови и запиши частичный результат).

## Результат

`write docs/dynamic/STRAYED_S1B_RESULT.md` (≤ 20 строк): числа (real/Δ/SE по базам),
вердикт «жив/мёртв», `git diff --numstat` (канон не должен фигурировать).
Последняя строка файла и ответа: `S1B_DONE`. Не коммитить.
