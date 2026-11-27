# Пакет M1+M2: инструмент сверки параметров + реестр нулей

Ты пишешь **новые файлы** (`tools/`, `results/`), канонические доки
(`docs/paper.md`, `docs/ref-exp.md`, `docs/strayed_experiments.md`) НЕ трогаешь
вообще. Без прогонов моделей (только чтение артефактов и AST).

## M1 — `tools/strayed_params_check.py`

Назначение: для карточек `docs/ref-exp.md` сверить **заявленные параметры** с
фактом — (1) текст карточки (`**Params:**`/заголовок `### E-xx. … (N=…, K=…)`),
(2) артефакт JSON (поля `n_samples`, `K`, `layer`, `model`, `seed`), (3) фактическое
использование в скрипте через AST (`n_samples=`, `K=`, `layers=`, `seed=` в вызовах
и присваиваниях).

Требования:
- входы: `--cards docs/ref-exp.md --results results/ --experiments experiments/`;
- выход: `results/_audit_checks/strayed_params.json` (через
  `tools/artifact_io.dump_json_atomic`, `allow_nan=False`), схема:
  `{"meta": {"script_sha256": …, "generated_at": …, "n_cards": N},
    "cards": [{"id": "E-10a", "declared": {...}, "artifact": {...},
               "ast": {...}, "mismatch": ["K"], "verdict": "ok|mismatch|no_artifact"}]}`;
- `mismatch` — только те поля, где значения различаются И оба источника непусты;
- ничего не «исправляет», только репортует; exit code 0 всегда, если артефакт записан;
- 30 строк `--selftest` (внутри файла, не отдельный тест): на 3 синтетических карточках
  (ok / mismatch / no_artifact) проверяет классификацию и печатает `SELFTEST_OK`;
- стиль: `from __future__ import annotations`, `pathlib`, никаких `sys.exit(1)` кроме
  аргументов; комментарии по-русски.

Прогон: `python3 tools/strayed_params_check.py --selftest` и затем полный прогон.
Проверь, что JSON валиден: `python3 -c "import json;d=json.load(open('results/_audit_checks/strayed_params.json'));print(len(d['cards']), sum(1 for c in d['cards'] if c['verdict']!='ok'))"`.

## M2 — `docs/NULL_REGISTRY.md` + `results/_audit_checks/null_registry.json`

Нулём называем «что было бы, если бы сигнала не было» для каждой метрики. Собери
**из существующих источников** (не выдумывая) минимум 6 записей:
`jacobian_gap` (0 = совпадение, 1 = ортогональность; нуль-модель — случайные
ортогональные направления, `E[gap]=1`); `arccos`-нуль (`E[arccos]=π/2=1.571`,
σ=1/√D); `C_b` флор (`F = 1/√(r_eff(K+D−r_eff))`, ~0.0055–0.0062 при K=64, D=1024);
`φ` (пол сетки 0.005 — сообщать как `floor_frac`, не как «нет эффекта»);
`overlap_hidden` (нуль — независимые подпространства, ожидание по формуле
`(K1·K2)/D`); `trace-доля` (нуль — равномерный спектр).

Формат JSON: `{"nulls": [{"metric": …, "null_value": …, "sigma": …|null,
"source": "<файл:строка или артефакт:поле>", "convention": "…"}]}` — минимум 6
записей, каждая со `source`. В `docs/NULL_REGISTRY.md` — таблица тех же записей +
правило: «число публикуется только вместе с нулём и сигмой нуля».

## Приёмка (выведи вывод)

```
python3 tools/strayed_params_check.py --selftest
python3 tools/strayed_params_check.py --cards docs/ref-exp.md --results results/ --experiments experiments/
python3 -c "import json;d=json.load(open('results/_audit_checks/strayed_params.json'));print('cards',len(d['cards']),'bad',sum(1 for c in d['cards'] if c['verdict']!='ok'))"
python3 -c "import json;d=json.load(open('results/_audit_checks/null_registry.json'));assert len(d['nulls'])>=6, len(d['nulls']);print('nulls',len(d['nulls']))"
grep -nP "[\x{3000}-\x{9fff}]" tools/strayed_params_check.py docs/NULL_REGISTRY.md results/_audit_checks/strayed_params.json
git status --short tools/ docs/NULL_REGISTRY.md results/_audit_checks/
```

## Результат

`write docs/dynamic/STRAYED_M12_RESULT.md` (≤ 25 строк): что создано, сколько карточек
разобрано, сколько mismatch (список 5–10 первых), вывод команд, **`git diff --numstat`**
(ожидание: канонические доки не менялись — их в выводе быть не должно).
Последняя строка файла и ответа: `M12_DONE`. Не коммитить.
