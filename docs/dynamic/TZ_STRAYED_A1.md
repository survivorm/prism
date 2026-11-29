# TZ STRAYED A1: E-0.1 — метки F/3F для C_b, сверка докстринга, cos_p_mean

Статус: draft v1.1 (2026-11-28; v1.0 — TZ-ревью). Runbook: docs/
dynamic/STRAYED_RUNBOOK.md §A1.
Машина: e01_labels_F3F r1. Протокол: disk-only реанализ (без модели):
2 артефакта E-0.1 + null-реестр N1 + чтение кода exp01_coherence.py.

## 0. Scope (runbook §A1 дословно)

«Входы: results/exp01_coherence_v6.pinned.json, results/
exp01_coherence_v6.unpinned.json. Шаги: (1) метки на F/3F для C_b L6/12/18/22
в двух каналах; (2) свести E-0.1 ↔ E-27.5/27.6: одно определение F (N1),
один ряд чисел, обе метки; (3) сверить докстринг exp01_coherence.py:40–41 с
кодом :489–498 и сообщить расхождение (правит заказчик); (4) проверить
cos_p_mean: если скаляр размножен по слоям — найти продюсера, пересчитать из
сырья или предложить метку invalid. Артефакт: results/e01_labels_F3F.json:
таблица 4 слоя × 2 канала × 2 ряда меток, C_b/F, cos_p_mean_check ∈
{scalar_broadcast, per_layer_ok, invalid}. Приёмка: C_b/F = 0.17/3.4/20/17
(±округление); нигде нет 1/√D как пола матричного косинуса.»

## 1. Факты (проверены до TZ)

1. **N1 (results/_audit_checks/null_registry.json, id
   N1_matrix_cosine_floor_F):** F = 1/√(r_eff·(K+D−r_eff)), K=64, D=1024,
   r_eff ∈ [24.4, 31.6] (E-27.6 T6); null_value: r=16: 0.0076355902722690765,
   r=28: 0.005804543252657151, r=32: 0.005439926748615558. applies_to:
   [E-0.1, E-27.5/27.6, A1]. not_applies_to: «матричный косинус НЕ
   сравнивать с 1/√D = 0.03125 (это пол пары векторов, размерность не та;
   источник E-0.1 завышал вердикты в 4-8x)». **F для A1 = N1(r_eff = 28)**
   (середина диапазона [24.4, 31.6]; F(28) = 0.005804543252657151;
   3F = 0.017413629757971454) — выбор сверен с приёмкой: C_b_pinned/F(28)
   = 0.1773/3.3821/20.451/17.204 → 0.17/3.4/20/17 (сходится до округления).
2. **Правило меток (E-27.5/27.6, ref-exp.md «### E-27.5/27.6»):** C < F —
   ORTHOGONAL («<F»), F ≤ C < 3F — WEAK («[F,3F]»), C ≥ 3F — COHERENT
   («≥3F»). Одно определение F (та же формула, что в N1).
3. **Артефакт pinned (pool_fp e36a3157767d555f; K=64, N=8/домен, 4 домена):**
   C_b = 0.0010293/0.019629/0.11871/0.09986 (L6/12/18/22); C_a (pos-pk) =
   0.027311/0.07662/0.25116/0.13025; cos_p_mean = 0.18980849519118692 —
   ОДИНАКОВ на всех 4 слоях (побайто, 64 пары/слой); legacy verdict_b
   (через 1/√D = 0.03125, WEAK < 0.15): ORTHOGONAL/ORTHOGONAL/WEAK/WEAK.
4. **Артефакт unpinned (v6, без pool_fp/cos_p/verdicts):** C_b =
   0.03257/0.06953/0.10947/0.12019; C_a (pos-pk) = 0.07734/0.09939/0.05916/
   0.22369.
5. **Докстринг vs код exp01_coherence.py (факт расхождения):**
   - докстринг L38-41: «Screening labels ONLY (thresholds calibrated to
     v3's projector-artifact scale — NOT a field-character verdict;
     recalibrate vs 1/sqrt(D) noise floor ~0.03 before interpreting):
     C_b>0.5 SMOOTH / >=0.1 WEAK / <0.1 & C_a>=0.3 FIBERED / <0.1
     FRACTAL-RISK» — 4 яруса v3 (SMOOTH/WEAK/FIBERED/FRACTAL-RISK),
     пороги 0.5/0.1/0.3, с участием C_a;
   - код L486-500: v6-verdict: 3 яруса ORTHOGONAL < 1/√D / WEAK < 0.15 /
     COHERENT, NOISE_FLOOR = 1/√D = 0.03125 (D = hidden_size = 1024),
     без C_a (комментарии 486-489, NOISE_FLOOR 491, def verdict 493-500).
   - Расхождение: докстринг описывает v3-метки, код реализует v6-метки;
     оба варианта пола не совпадают с N1 (1/√D = 0.03125 в 5.38× выше F =
     0.0058; v3-пороги 0.1/0.5 — в 17–86× выше). Сообщается заказчику;
     докстринг НЕ правится A1.
6. **Продюсер cos_p_mean (факт из кода):** exp01_coherence.py L263:
   `p = torch.softmax(f["logits"][-(pos + 1)], dim=-1)` — **логиты
   ПОСЛЕДНЕГО слоя** (fwd-вывод), используются для gauge на ВСЕХ слоях l
   (цикл `for l in layers` пересчитывает тот же pk); PK[(dom, si, l, pos)]
   не зависит от l → 64 cp_vals идентичны на всех слоях → cos_p_mean =
   скаляр, размноженный по слоям. Это **per-position (last-layer) cosinus
   p-распределений**, а не per-layer величина: пересчёт из сырья требует
   GPU-forward (вне disk-only скоупа A1) → решение: метка scalar_broadcast
   + продюсер + предложение (per-layer-представление невалидно; сама
   величина легитимна как per-position).

## 2. Метод (скрипт)

1. Прочитать оба артефакта (paths из §0) + null_registry (N1 — читать
   ПЕРВЫМ, p.6 AGENTS; assert F(28) = 1/√(28·(64+1024−28)) = 0.005804543252657151
   с точностью 1e-12 — иначе STOP).
2. Per слой L ∈ {6,12,18,22} × канал ch ∈ {pinned, unpinned}:
   - C_b[L,ch] = layers[L].C_at_sigma_d_b;
   - C_b_F = C_b / F(28);
   - label_b = "<F" | "[F,3F]" | ">=3F" (правило §1.2, F и 3F — из N1);
   - C_a[L,ch] = layers[L].C_at_sigma_d_a (pos-pk — каноническая конвенция);
   - C_a_F = C_a / F(28); label_a — то же правило;
   - legacy_verdict_b[L,pinned] = verdict_b из артефакта (unpinned: null —
     поля нет в v6);
   - ratio_1sqrtD_vs_F = 0.03125 / F(28) = 5.383713866839507... (константа, публикуется
     один раз — «в 5.38× выше F»).
3. **cos_p_mean_check:** сравнить cos_p_mean по 4 слоям в pinned-артефакте
   (exact equality на float): все равны → "scalar_broadcast"; иначе
   "per_layer_ok". Значение + продюсер (строка кода, цитата) — в
   артефакте. (unpinned: поля нет — note.)
4. **docstring_discrepancy:** структурированная запись расхождения §1.5
   (цитаты докстринга L38-41 и кода L486-500, что не совпадает, что НЕ
   правится — правит заказчик).
5. **Сводка E-0.1 ↔ E-27.5/27.6 (шаг 2 runbook):** один ряд чисел (C_b
   pinned) + обе метки (label_b по F/3F; legacy verdict_b) + указание, что
   E-27.5/27.6 C_a (K=128, 8–41×F по карточке) и E-0.1 C_a (K=64,
   §2.2) — одна и та же метрика (pos-pk, gauge-free), одно определение F
   (N1); C_a_F (pinned) = 4.70/13.20/43.27/22.44.
6. Стоп-условия: N1 assert (п.1); оба артефакта читались, поля
   C_at_sigma_d_b/C_at_sigma_d_a присутствуют в каждом из 4 слоёв (иначе
   STOP); C_b не NaN (иначе STOP).

## 3. Вердикт-гейты (пре-регистр)

- **G1 ACCEPTANCE (приёмка runbook):** |C_b_F(pinned) − [0.17, 3.4, 20,
  17]| ≤ max(0.01, 0.05 × target) для L6/12/18/22 («±округление» =
  округление записанного значения: 0.17 → ±0.005 ≈ 0.01, 20 → ±0.5, 17 →
  ±0.5; F(28): фактические 0.177/3.382/20.451/17.204 — все в допуске;
  v1.0 было абсолютное ±0.05 — неверно для 20/17, исправлено до прогона).
- **G2 NO_1SQRTD_FLOOR:** в артефакте A1 пол матричного косинуса — только
  F (N1); 1/√D публикуется ТОЛЬКО как (a) legacy-зона verdict_b (приводится
  из артефакта E-0.1, не пересчитывается A1) и (b) ratio_1sqrtD_vs_F —
  констатация расхождения; 1/√D НИГДЕ не используется как пол для
  вычисления меток/вердиктов A1. (Проверка: все label_*/C_*_F в артефакте
  выводятся из F(28); grep артефакта.)
- **G3 COS_P_BROADCAST:** cos_p_mean_check = "scalar_broadcast" (факт §1.3:
  4 значения побайто равны) И продюсер зафиксирован (строка кода + цитата).
  (Если значения окажутся разными — "per_layer_ok" и G3 = FAIL с разбором.)
- **VERDICT** = G1 ∧ G2 ∧ G3 → «e01_F3F_labels_assigned» (с таблицей);
  любой FAIL → STOP + NOTES.

## 4. Формат артефакта

results/e01_labels_F3F.json (через tools/artifact_io.dump_json_atomic,
allow_nan=False):
```
{
 "params": {layers: [6,12,18,22], channels: [pinned, unpinned],
            K: 64, D: 1024, n_samples: 8, domains: 4},
 "F": {value: 0.005804543252657151, three_F: 0.017413629757971453,
       formula: "1/sqrt(r_eff*(K+D-r_eff))", r_eff: 28,
       r_eff_range: [24.4, 31.6], source: "N1_matrix_cosine_floor_F
       (results/_audit_checks/null_registry.json)",
       ratio_1sqrtD_over_F: 5.383713866839507},
 "table": {L: {ch: {
   "C_b": …, "C_b_over_F": …, "label_b": "<F"|"[F,3F]"|">=3F",
   "C_a_pospk": …, "C_a_over_F": …, "label_a": …,
   "legacy_verdict_b": str|null}}},
 "cos_p_mean_check": "scalar_broadcast",
 "cos_p_mean_value": 0.18980849519118692,
 "cos_p_producer": {"file": "experiments/e01_10/exp01_coherence.py",
                    "line": 263, "quote": "p = torch.softmax(f[\"logits\"]"
                    "[-(pos + 1)], dim=-1)",
                    "note": "логиты последнего слоя для всех l: PK не зависит
                    от слоя → 64 cp_vals идентичны; per-position величина,
                    per-layer-представление невалидно; пересчёт из сырья —
                    GPU-forward (вне disk-only A1)"},
 "docstring_discrepancy": {
   "file": "experiments/e01_10/exp01_coherence.py",
   "docstring_L38_41": "…цитата…",
   "code_L486_500": "…цитата…",
   "diff": "докстринг = v3 4-ярус (SMOOTH/WEAK/FIBERED/FRACTAL-RISK,
            пороги 0.5/0.1/0.3, с C_a); код = v6 3-ярус
            (ORTHOGONAL/WEAK/COHERENT, пол 1/√D, без C_a); оба пола не
            совпадают с N1 (1/√D = 5.38× F)",
   "action": "сообщено заказчику; докстринг правит заказчик (не A1)"},
 "consolidation_e01_e27": {"note": "одно определение F (N1); один ряд чисел
   (C_b pinned); обе метки (F/3F label_b + legacy verdict_b); C_a E-0.1
   (K=64) и C_a E-27.5/27.6 (K=128) — одна метрика (pos-pk, gauge-free),
   C_a_over_F (pinned) = [4.70, 13.20, 43.27, 22.44] vs карточка E-27.5/27.6
   «8–41×F» (K=128, 6 слоёв — разный K и выборка)"},
 "meta": {machine: "e01_labels_F3F", machine_subrevision: "r1",
          machine_note, started_at, finished_at, script_sha256, git_commit,
          sources: {pinned: {path, sha256}, unpinned: {…}, null_registry:
          {…}, exp01_script: {path, sha256}}},
 "verdict": {G1: bool, G2: bool, G3: bool, verdict: "…"}
}
```
Сводка: docs/dynamic/STRAYED_A1_RESULT.md (таблица 4×2×2 ряда + вердикт +
расхождение докстринга + cos_p + что НЕ доказано).

## 5. Правила

- Только чтение: 2 артефакта E-0.1, null_registry, exp01_coherence.py.
  НЕ править: exp01_coherence.py (докстринг правит заказчик), артефакты.
- N1 читается первым, assert формулы (p.6 AGENTS).
- Числа только из артефактов/N1; расхождение докстринга — цитатами, не
  пересказом.
- CJK-гейт на все новые файлы перед коммитом.
- Коммит: TZ + ревью + ответки + скрипт + артефакт (git add -f, решение
  заказчика 2026-11-28) + сводка.

## 6. Чек-лист

1. TZ-ревью (внешний, чистый файл).
2. Ответка; TZ v1.1 (если замечания).
3. Скрипт: self-audit (AGENTS p.1-10): статистика на обеих сторонах (оба
   канала, оба ряда меток); ветки/guard'ы (STOP-ветки — exec-тест);
   каскад; json.dump (float-касты, allow_nan=False); калибровки первыми
   (N1 assert); числа артефакта = код.
4. Смоук: --smoke (stdout, без записи).
5. Прогон: ./run_one.sh a1_e01_labels_F3F «python3
   experiments/trackio_run.py a1_e01_labels_F3F_r1 --rev r1 --seed 0
   --device cpu --model none -- .venv/bin/python
   experiments/_audit_checks/a1_e01_labels_F3F.py» (setsid nohup, <1 мин).
6. Само-ревью артефакта (независимый пересчёт C_b/F + гейты).
7. Внешнее артефакт-ревью (чистый файл).
8. Ответка; коммит.

TZ_STRAYED_A1_DONE
