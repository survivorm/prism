# TZ KAGGLE-K1: GPTQ per-носительная калибровка (E-39m остаток)

Версия 1.0, 2026-11-30. Задаёт: ядро Kaggle T4 (GPU), фаза `quant` БЕЗ `train`,
per-носительная Hessian-калибровка GPTQ для трёх носителей base/flat/cheat.
Ранбук: «K1 — пер-носительная калибровка GPTQ (Kaggle, последним)»; порядок
Kaggle-волн B2→B3→B6→K1 — K1 **последний** (не лончится, пока B2/B3/B6 не завершены).

## 0. Связь с ранбуком и бюджет

- Ранбук: «фаза `quant` без `train` (~200 с/режим), `X` снимается **после** загрузки
  носителя; три носителя base/flat/cheat; опубликовать оба варианта (общая и
  пер-носительная калибровка). Артефакт: `results/exp39m_per_carrier_calib.json`.
  Порядок «base < flat < cheat» сохранился ⇒ `flat_neutral` подтверждён; flat ≤ base ⇒
  вердикт «эффект есть, но съедался калибровкой».»
- Бюджет K1: **≤4 TPU/GPU-часа** (оценка §5).
- Канон не трогается; строки для заказчика — в RESULT-файле.

## 1. Научный вопрос и пре-рег вердикта

**Вопрос:** «съедается ли» порядок урона носителей (ΔPPL после PTQ) при per-носительной
калибровке GPTQ? E-39m (общая калибровка от БАЗОВОЙ модели, §6.5) показал:
base +0.92 % < flat +1.46 % < cheat +2.69 % (4 бит g128) — flat_neutral (конъюнкция
GATE=0.5pp не выполнена). Но flat/cheat квантовались Гессианом базовой модели —
заведомо не-оптимальным для себя; направление bias совпадает с наблюдённым порядком
урона (дрейф активаций 0/+1.6 %/+32.3 %). Per-носительная калибровка — контроль:
если порядок сохраняется — flat_neutral подтверждён; если flat ≤ base — эффект есть,
но съедался общей калибровкой.

**Вердикт-правило (пре-рег, зафиксировано до вида чисел):**
1. `sanity` (STOP-гейт): воспроизведение якорей — κ'(base)=0.015923 (±3e-4),
   κ'(flat)=0.009324 (±1e-4), κ'(cheat)=0.004436 (±1e-4) на загрузке носителей
   (якоря E-39d, как в E-39m `run_quant` asserts). НЕ сходится → VOID (носители сломаны).
2. `order` = порядок ΔPPL (4 бит g128, per-carrier):
   - base < flat < cheat (все различия > 0) → **`flat_neutral_confirmed`**
     (порядок урона сохранился при честной калибровке).
   - flat ≤ base (инкремент flat не выше base) → **`calib_eats_effect`**
     («эффект есть, но съедался калибровкой» — общая калибровка создавала
     ложное преимущество base).
   - иначе (cheat < flat или другое переставление) → **`order_disrupted`** (с таблицей).
3. Оба режима (4 бит g128 И 3 бит g128) публикуются; вердикт по 4 биту (основной режим
   E-39m), 3 бит — рядом (контроль).
4. `delta_vs_common`: для каждого носителя ΔPPL_per_carrier − ΔPPL_common (из store
   `results/exp39m/exp39m_flat_ptq_quant.json`) — «сколько сдвинула per-носительная
   калибровка».

## 2. Машина

- Kaggle **T4** (GPU, 14.7GB — как E-39m v6; TPU не нужен: 0.8B fp16 + GPTQ-Хессиан
  [V,D]×[V,D] чанками). transformers 5.15.1 (пин, как exp19-tpu) ИЛИ версия из
  E-39m v6-ядра (проверить, что в kernel-exp39m pinned — использовать ТУ ЖЕ,
  воспроизводимость якорей важнее).
- Модель: `Qwen/Qwen3.5-0.8B` (24 слоя, tied W_lm [248320, 1024], L23 — единственный
  слой с живым J — как E-39m).
- GPTQ: `exp39f_full_tied._quantize_gptq` (дословно E-39f/E-39m), 4 бит g128 И
  3 бит g128, DAMP_FRAC как в exp39m.
- Ядро: `kaggle_kernel/kernel-exp39m-pcc/` (notebook, как kernel-exp39m v6 — тот же
  формат, что отработал; code_file — скрипт на базе `experiments/e31_40/exp39m_flat_ptq.py`
  phase `quant` + новая фаза `per_carrier`).

## 3. Данные

1. **Носители** (из E-39m train-фазы): self-reference предыдущего прогона
   `voroninmichael/e-39m-flat-carrier-vs-ptq` (kernel_sources, как v6) — файлы W
   носителей (floor_pearson, cheat) из /kaggle/input/<prev-run>. **СТОП-гейт:**
   κ' каждого носителя = якорю E-39d (±толеранс §1.1); если носителей нет в
   self-reference (output пропал) → VOID + сообщение (не тренировать заново —
   это уже train-фаза, вне K1-бюджета).
2. **Общая калибровка X** (base): C4 skip 8192, 128 док × 128 ток (дословно E-39m
   `calib_activations`) — для варианта «общая» (базовая модель, пост-norm).
3. **Per-носительная X_carrier**: ТО ЖЕ C4-skip-8192 128×128, но активации снимаются
   **После загрузки носителя** (W_lm носителя в модель, пост-norm hidden state —
   «X снимается после загрузки носителя», ранбук).
4. **PPL**: C4 holdout skip 4096, 32×128 (шкала E-39d — НЕ 30.47 из E-39b/E-39f),
   парный bootstrap по документам (дословно E-39m `_boot_ci`).
5. **Store-сверка**: `results/exp39m/exp39m_flat_ptq_quant.json` (общая калибровка) —
   источник ΔPPL_common для §1.4 (local read; если в git — sha из манифеста).

## 4. Сетка

- Носители: base (оригинальный W_lm), flat (floor_pearson), cheat (flatness-тренировка)
  = 3.
- Режимы: 4 бит g128, 3 бит g128 = 2.
- Калибровки: per-носительная (X_carrier) — 3×2 = 6 GPTQ-запусков (~200 с/режим ≈ 20 мин);
  общая (X_base для flat/cheat) — УЖЕ есть в store (не пересчитывать, только сверить).
- Всего: 6 GPTQ + 3× активации (128×128 = 16384 ток/носитель, ~2–5 мин) + 6× PPL
  (32 док × 128 ток) + κ' (dry-run E-39a на квантованных строках) ≈ 1.5–3 ч.

## 5. Оценка времени

- Активации: 3 носителя × 128 док × 128 ток (T4, 0.8B) ≈ 3 × 3 мин = 9 мин.
- GPTQ: 6 × ~200 с (ранбук) = 20 мин (Hessian [V,D]-чанки, fp32).
- PPL: 6 × 32 док × 128 ток ≈ 6 × 5 мин = 30 мин.
- κ' (dry-run E-39a): 6 × ~1 мин = 6 мин.
- Загрузка/модель/разное ≈ 15 мин.
- **Итого ≈ 1–1.5 ч ≤ 4 ч** (бюджет с запасом; T4-лимит 12 ч — впритык не будет).

## 6. Агрегация и артефакт

- **Артефакт** `results/exp39m_per_carrier_calib.json`:
  - `machine: exp39m_per_carrier_calib, machine_subrevision: r1`
  - `verdict` + `verdict_rule` (дословно §1)
  - `carriers`: per-носитель {kappa_fp, kappa_q per режим, ppl_fp, ppl_q per режим,
    ΔPPL per-карриер (inc_pct + ci95), Δ vs base, delta_vs_common}
  - `order`: ΔPPL-порядок (4 бит) + (3 бит)
  - `sanity`: якоря κ' (base/flat/cheat) — воспроизведены? (STOP-гейт)
  - `params`: {model, V, D, bits, group, damp, calib_set (C4 skip 8192 128×128),
    ppl_set (C4 holdout skip 4096 32×128), carriers (sha256 файлов), B_boot, seed,
    device, transformers version}
  - `provenance`: {script_path, script_sha256, git_commit, started_at, finished_at,
    duration_s, status, store sha256 (exp39m_flat_ptq_quant.json), log_md5 (null+note)}
  - `allow_nan=False`; вытаскивается после прогона.
- **Лог**: маркеры STARTED_AT=/STAGE:/FINISHED_AT=/STATUS: + [OK]/[FAIL] (backfill
  trackio; прецедент B2/B3). Крах — не молча (try/except → STATUS: crash + [FAIL]).

## 7. Само-аудит (перед пушем, локально)

1. `_quantize_gptq` — верифицировать импорт и сигнатуру (W [V,D], X, bits, group,
   damp, device) против exp39f_full_tied (grep + локальный вызов на tiny-W [64,16]).
2. Per-носительная X: локальный смоук — загрузить tiny W-носитель, снять 2 дока
   активаций, сравнить с base-активациями (должны отличаться; drift ~ E-39m 0/+1.6 %/
   +32.3 % по порядку — не численно, только знак/масштаб).
3. PPL-шкала: сверить `ppl_docs_of`/`ppl_from` с exp39m (skip 4096, 32×128 — НЕ 30.47).
4. Bootstrap: `_boot_ci` дословно exp39m (парный по документам).
5. CJK-гейт на ядре.
6. STOP-гейты (κ' якоря) — exec на синтетике (если κ' != якорь → VOID-ветка работает).

## 8. Прогон

- `kaggle kernels push kaggle_kernel/kernel-exp39m-pcc` (self-reference на
  e-39m-flat-carrier-vs-ptu для носителей; dataset_sources — как v6).
- Мониторинг: status poll; BUSY/QUEUE = ждать; ERROR — читать лог.
- После COMPLETE: лог в git, артефакт → results/, sanity (якоря), hours → сводка.

## 9. Выходные для заказчика (RESULT-файл)

- Таблица: носитель × режим × (общая vs per-карриер) → ΔPPL.
- Вердикт: flat_neutral_confirmed / calib_eats_effect / order_disrupted (с числами).
- Строки канона (правит заказчик): E-39m-карточка (ref-exp) — пометка «per-носительная
  калибровка: ...»; paper (flat-носитель-блок) — по итогам.

## 10. Стоп-условия

- Носители не в self-reference (output пропал) → VOID + сообщение (не train заново).
- κ' носителя ≠ якорю E-39d (±толеранс) → VOID (носитель сломан).
- OOM/краш T4 → STATUS: crash, [FAIL], читать лог.
- Время > 4 ч без STAGE-прогресса > 30 мин → CANCEL, ревизия (P=16 док).
