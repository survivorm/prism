# Артефакт-ревью: STRAYED A1

Ты — внешний ревьюер артефакта эксперимента STRAYED A1 (prism,
/home/survivor/work/prism). Эксперимент: disk-only реанализ 2 артефактов
E-0.1 + N1 (метки F/3F для C_b, сверка докстринга, cos_p_mean). Проводится
ПОСЛЕ само-ревью заказчика. Лимит — 12 минут.

## Читаешь (только эти файлы)
1. results/e01_labels_F3F.json — проверяемый артефакт.
2. experiments/_audit_checks/a1_e01_labels_F3F.py — генератор.
3. docs/dynamic/TZ_STRAYED_A1.md — TZ (v1.2): §1 (факты), §2 (метод),
   §3 (гейты), §4 (формат).
4. results/exp01_coherence_v6.pinned.json и .unpinned.json — исходники
   (C_at_sigma_d_b/a, cos_p_mean, verdict_b, pool_fp).
5. results/_audit_checks/null_registry.json — N1 (и N2 для контраста).
6. experiments/e01_10/exp01_coherence.py — строки 37-41 (докстринг),
   255-272 (PK-продюсер), 485-500 (v6-verdict): сверка цитат в артефакте.
7. docs/ref-exp.md — ТОЛЬКО «### E-27.5/27.6» (правило меток C < F /
   [F,3F] / >=3F).

НЕ читать: .trackio, git log, /data, /tmp, docs/dynamic/*REVIEW*.md,
другие results/*.

## Чек-лист
1. **Независимый пересчёт (exec, python3)**:
   (a) F = N1(r=28) = 1/√(28·1060) — сверить с артефактом F.value
   (1e-12); 3F = 3×F (не 1 ulp от старого хардкода);
   (b) per слой × канал: C_b_over_F = C_at_sigma_d_b / F — пересчитать все
   8 значений из исходников;
   (c) метки: правило E-27.5/27.6 (C < F → <F; F ≤ C < 3F → [F,3F];
   C ≥ 3F → >=3F) — пересчитать все 16 label_b/label_a;
   (d) cos_p_mean: 4 значения pinned побайто равны? → scalar_broadcast;
   (e) G1: |C_b_over_F(pinned) − [0.17,3.4,20,17]| ≤ max(0.01,
   0.05×target) — 4 слоя.
   Расхождение > 1e-9 (числа) / любая неверная метка = MAJOR.
2. **Продюсер**: quote в артефакте = фактическая строка L263
   exp01_coherence.py (побайто); note логичен (last-layer logits →
   per-position, не per-layer).
3. **Докстринг**: docstring_L38_41 и code_L486_500 — цитаты побайто из
   файла; diff описан точно (v3 4-ярус vs v6 3-ярус; оба пола ≠ N1);
   action = «правит заказчик».
4. **G2**: в артефакте 1/√D встречается ТОЛЬКО в F.ratio_1sqrtD_over_F и
   legacy_verdict_b (цитаты); label_*/C_*_F — все из F. Проверить
   (grep артефакта + пересчёт).
5. **Провенанс**: sources (4 файла, sha256), machine r1, machine_note,
   started_at/finished_at.
6. **Сводка** docs/dynamic/STRAYED_A1_RESULT.md: таблица 8 строк =
   артефакту; F/3F/ratio; cos_p; докстринг; гейты; «Что НЕ доказано» не
   выходит за пределы артефакта.
7. **Формат (TZ §4)**: все поля на месте; нет NaN; «4 слоя × 2 канала ×
   2 ряда меток» — согласуется (label_b + label_a = 2 ряда на (L,ch)).

## Формат
Файл: docs/dynamic/A1_artifact_review.md
- ВЕРДИКТ: PASS | REVISE | FAIL (дословно)
- По пунктам 1-7: PASS/ISSUE + MAJOR/MINOR/NIT + конкретика
- Ponytail: 1-2 строки
- Последняя строка: A1_ARTIFACT_REVIEW_DONE

Маркер — в конце вывода И в файле.
