# STRAYED B5 — результат (E-18: объявить незавершённым)

Machine: **exp18_incomplete r1** — disk-only манифест. Артефакт: `results/exp18_incomplete_manifest.json`.

## Статус: `incomplete` (объявлен)

Факты (assert-проверены скриптом):
- `comparison_with_exp17 = null` в закоммиченном `results/exp18_logit_kd.json` (сравнение не выполнено).
- `per_layer` (8 пар: 28_21 … 0_0) — только «after»-значения (`bridge_mean`, `KL_ed_orig` после пары); «before» отсутствуют.
- exp17 (`results/exp17_lora_distill.json`) имеет ровно одну пару `4_3` на каждый order; она входит в exp18 ⇒ `len(shared) = 1` ⇒ формула вырождена: bridge = 0, kl = 0, ratio = inf vs inf (демонстрировано в артефакте `degenerate_check`).
- Глобальный «before» серии существует (exp16 step 0: bridge = 0.5999650210142136), но он НЕ per-pair и не «до пары» внутри exp18 — для Δ по паре непригоден.

## Точные строки для заказчика (карточка/paper не ссылаются на E-18 как на контроль)

Канон я НЕ правлю (runbook: «правит заказчик»). Строки, требуемые правки:

1. `docs/paper.md:84` — «…при этом logit-KD-контроль подтверждает направленность движения, а детектор разрушения различает направления.» → убрать/ослабить «logit-KD-контроль подтверждает» (контроль E-18 незавершён; направленность подтверждена самим exp17/exp16, не logit-KD-контролем).
2. `docs/paper.md:81` (таблица P2) и `:88` — «Exp 17–19» — E-18 в этом перечне должен читаться как incomplete (пометка заказчика).
3. `docs/strayed_experiments.md` (карточка E-18, строка ~1630) — статус итерации 2: b → incomplete (manifest `results/exp18_incomplete_manifest.json`).
4. `docs/ref-exp.md` — прямых ссылок на E-18/exp18 нет (проверено grep) — править нечего.

## Provenance
- exp18 sha256: 4d5ca5fd67e754f6af55175d594bdeac93028a84c6d169d824872c1c6200ffda
- exp17 sha256: fdfaa8518eb9b501d8a4c206591e98a5735545b8187730e8d82d3c12beadb45b
- exp16 sha256: b240ec2764f86c49ca47e55ad2ea8ea1a2bb1ddc23ef4874578ca4a041fff784
- script_sha256: d2719ff8f17a4ff51b5ee4ca7708c7bead894665397b278a65b39057e0f3bc46
- git_commit: c69fbcc
- started/finished: 2026-11-29T06:47:54+0300 / 2026-11-29T06:47:54+0300, 0.01s

## Ревью
- Внешнее артефакт-ревью (B5+Q1 совместное): **PASS (0 MAJOR, 1 MINOR, 3 NIT)** —
  `docs/dynamic/B5_Q1_artifact_review.md`, маркер `B5_Q1_REVIEW_DONE`. Все 12
  пунктов чек-листа ✓ с exec-доказательствами (degenerate_check
  воспроизведён на фактических данных: bridge=0.0/kl=0.0 для обоих order'ов;
  baseline 0.5999650210142136 = curve[0] и baseline.bridge exp16; exp33r_fixp
  бит-в-бит с git-версией; verdict_original — дословно; числа verdict_current —
  точное равенство float с источником).
- MINOR (исправлено, r2-перепуск): note-строка «paper §18» — раздела нет в
  актуальном paper (v6.0), v4.0-формулировок в paper тоже нет; заменена на
  верифицированное описание (§5.1 п.3/4 уже пересогласованы с E-33r.2, править
  нечего).
- NIT-1 (исправлено): тавтологический assert в b5-скрипте удалён.
- NIT-2 (исправлено): нумерация docstring — B5 (№24), Q1 (№29) по ранбуку.
- NIT-3 (принято, конвенция): артефакты под .gitignore (`results/*.json`) —
  провенанс = sha256 в сводках (store = source of truth, AGENTS.md п.10).

B5_DONE
