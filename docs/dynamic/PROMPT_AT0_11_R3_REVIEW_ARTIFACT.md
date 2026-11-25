# ПРОМПТ: внешнее ревью артефактов ревизий AT0_11 r3 + AT0_11de r2

Ты — внешний ревьюер артефактов. Директория: /home/survivor/work/prism.
Только чтение/grep/python ≤ 60 с на команду; тяжёлых прогонов/forward — не делать; ничего не менять.

## Ревьюируемые (sha256[:16] — проверь и запиши)

- `results/_audit_checks/at0_11_answer_path_r3.json`
- `results/_audit_checks/at0_11de_decomp_r2.json`
- ТЗ: `docs/dynamic/TZ_AT0_11_R3_REVISIONS.md` (правила §3, контроли §4, амendment 0a)
- Скрипт: `experiments/_audit_checks/at0_11_r3_revisions.py`
- Пре-реги: `docs/dynamic/TZ_AT0_11_answer_path.md`, `docs/dynamic/TZ_AT0_11de_decomp.md`
- Публикации prev: `results/_audit_checks/at0_11_answer_path_r2a.json`
  (sha 313203051ed0d5a3), `results/_audit_checks/at0_11de_decomp.json` (d920646ab90ee7c0)
- Аудит: `docs/dynamic/AT0_10_11_METHOD_AUDIT.md`

## Проверки — ровно 6 (по одной строке на каждую)

1. **Провенанс:** `controls.provenance_11` — все 7 ключей с diff ≤ 1e-3 и `sign_match == 22`;
   `controls.provenance_11de` — все ≤ 1e-3. Пересчитай сам 3 любых diff из полей обоих артефактов
   и из prev-артефактов (числа, не слова).
2. **Вердикты соответствуют ПРАВИЛАМ, а не ожиданиям ТЗ.** Для каждого из 8 вердиктов
   (A/B/C/D, d2/d3/E) возьми числа из артефакта и проверь по пре-рег правилу (порог, знак,
   гейт 24/32, p<0.05): вердикт обязан вытекать из чисел. Отдельно проверь D: `sign_match`
   и `sign_gate_ok`, и что `exploratory_note` НЕ назван вердиктом (в `verdicts` должен быть
   ровно `NO_LINK`).
3. **published_prev и дельты:** в каждом артефакте есть `published_prev` (machine_subrevision,
   artifact, sha256 — сверь с фактическими файлами) и `verdicts_delta`, где `prev` совпадает
   с `published_prev.verdicts`. Проверь, что оба старых вердикта сохранены (правило 10 AGENTS.md).
4. **Смена конвенции ACF (D3):** в обоих артефактах есть `observable_revision` с причиной;
   опубликованы И старая (нецентрированная) И новая (центрированная) ACF + их нули + вердикты.
   Проверь арифметику: t128 d2 — `d2_max_acf_c_obs` против `d2_null_c_p99`; mass128 C —
   `max_acf_c_obs` против `null_c_p99`; и что оговорка «mass128 ≠ t128» (`series_note`) есть
   в `block_C`.
5. **Честность гейтов:** поле `gates_revision` присутствует и объясняет правку C1/C2 (1e-4 → 1e-3)
   и C3 (A выведен из гейта) ПОСЛЕ первого ABORT; `controls.null_scale.A_L23` имеет `gated:false`
   с причиной (тяжелохвостый нуль); остальные 6 блоков гейтятся в [0.75,1.30]. Проверь по числам
   `null_scale`, что это так.
6. **Целостность:** `status: "ok"`, маркеры `AT0_11_R3_DONE`/`AT0_11DE_R2_DONE`, `n_docs=32`,
   `S=128`, `B=200`, `seed=11`, стор `store/at0_11_r3/series.npz` существует и его sha совпадает
   с полем артефакта; `trackio.ok` отражает факт (ожидаемо false с ImportError httpx);
   JSON без NaN (grep), все значения `published_prev.verdicts` совпадают с prev-артефактами.

## Формат (жёстко)

Не более 16 строк:
`1..6. <OK|FAIL> <одна фраза + число/показание>`
`ИТОГ_ART: <PASS|REVISE|FAIL>`
`FIX: <список или "нет">`
Последняя строка ровно: `AT0_11_R3_ART_REVIEW_DONE`

Не уверен — `UNVERIFIED`. Выдумывать числа запрещено.
