# ПРОМПТ: внешнее ревью артефакта AT0_11c store (per-doc ряды внимания)

Ты — внешний ревьюер артефактов. Директория: /home/survivor/work/prism.
Только чтение/grep/python ≤ 60 с на команду; forward НЕ делать (стор уже на диске); ничего не менять.

## Ревьюируемые (sha256[:16] — проверь и запиши)

- `results/_audit_checks/at0_11c_store_manifest.json` (манифест стора)
- Стор: `results/_audit_checks/store/at0_11c_store/attentions.npz` (sha e5886058a2df5edf)
- ТЗ: `docs/dynamic/TZ_AT0_11c_STORE.md` (478241391b2eadd6)
- Скрипт: `experiments/_audit_checks/at0_11c_store_forward.py`
- Пре-артефакт r2: `results/_audit_checks/at0_11c_attention.json` (2c51427418995ffa)
- Аудит: `docs/dynamic/AT0_10_11_METHOD_AUDIT.md` (§11.3)

## Проверки — ровно 6 (по одной строке на каждую)

1. **Провенанс стора:** `store.store_sha256` = e5886058a2df5edf совпадает с фактическим
   sha256 npz; `store_bytes` совпадает с фактическим размером; `provenance.prev_r2.sha256`
   = 2c51427418995ffa, `reanalysis.sha256` = dc68d56854b0521d (сверь с файлами).
2. **Гейты (все 4):** `controls.gates` = {c0_entropy_vec, c1_n_att, c2_structure,
   c3_provenance} все True; C0 maxdiff 4.44e-16 ≤ 1e-12; C2 shape [6,32,8,128,128] +
   rowsum ≤ 1e-5 + causality ≤ 1e-7; **C3 max|diff| 5.50e-07 ≤ 1e-4, n=416** (6 слоёв ×
   32 дока × (A+C) + 32 × B). Покажи числа из манифеста.
3. **Стор исполняемый (disk-only):** загрузи npz стандартным `np.load` (БЕЗ
   allow_pickle=True) — должно работать (docs — unicode-массив "domain:slot", не
   object/pickle). Проверь shape [6,32,8,128,128], dtype float32, finite, docs n=32.
4. **Fidelity (пере-вывод):** выбери 1 (doc,layer) — пересчитай из npz head-mean A_start
   (a[:,0]) и per-doc C_start = mean(A_start[120:128])-mean(A_start[1:8]); сверь с r2
   `block_A_anchoring[F{L}].per_doc[di]` (|diff| ≤ 1e-4). Покажи число.
5. **Честность границ:** `kind: store`, `B: null` (нет нулей — не прогон гипотез),
   `note` говорит «per-doc per-head, disk-only для будущих ре-анализов, закрытие §11.3,
   npz gitignored с провенансом в манифесте»; `trackio.ok=false` (ImportError httpx).
6. **Целостность:** `status: ok`, маркер `AT0_11C_STORE_DONE`, `nd=32`, `heads=8`,
   `S=128`, `fa_layers` 6, JSON без NaN (grep), `prereg.sha256` = 478241391b2eadd6,
   `script_sha256` совпадает с фактическим скриптом; npz не в git (gitignored).

## Формат (жёстко)

Не более 16 строк:
`1..6. <OK|FAIL> <одна фраза + число/показание>`
`ИТОГ_ART: <PASS|REVISE|FAIL>`
`FIX: <список или "нет">`
Последняя строка ровно: `AT0_11C_STORE_ART_REVIEW_DONE`

Не уверен — `UNVERIFIED`. Выдумывать числа запрещено.
