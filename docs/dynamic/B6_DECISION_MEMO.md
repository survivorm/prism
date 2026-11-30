# B6-решение: эксп. exp19 — какой ядро ре-ранить на Kaggle TPU

Зафиксировано 2026-11-30. Блокер Kaggle-волны (позиция 3 в очереди B2→B3→B6→K1).
Нужно решение заказчика (не могу решить сам: store = единственный источник, правило
«не перепускать store ради смены вердикта», «не менять правило задним числом»).

## Факты (проверены, git)

- **Store** `results/exp19_destruction.json` (v2, K=256, norm_dJ*): sha 3e2d64bd,
  **бит-в-бит = 72a50df** (проверено: `git show 72a50df:results/exp19_destruction.json |
  sha256sum` = 3e2d64bd). Закоммичен, tracked. Это «единственный источник», не трогается.
- **Продюсер store** = 72a50df (experiments/exp19_destruction.py, sha afb9b737) — git-археология
  (B6, `results/exp19_provenance.json`): schema-match 10/14, 4 ключа (norm_dJ/norm_dJ_gauge/
  norm_dJ_diff/note) реконструированы из TPU-лога (72a50df:52). 72a50df-коммит дословно:
  «exp19 TPU COMPLETE … + reconstruct JSON from log (device crash) + fix source device->str(device)».
- **HEAD-ядро** (kaggle_kernel/kernel-exp19-tpu/exp19_destruction.py) = **v7** (fd83896
  «exp19 v6 rebuilt as proper TPU script kernel (v7) and queued»), sha bd950aef. Это **dose sweep**
  (0.1/1/10/100/500/1000 × 4 directions, early-stop collapse) — **другая схема** (doses/directions/
  collapse), не v2-store-схема (dose_norm/norm_dJ*/ranking_by_damage).
- **Причина «device crash»:** v7-ядро (прошлый прогон этой сессии) упало на финальном
  `json.dump` → `TypeError: Object of type device is not JSON serializable`. Числа досчитаны,
  2652-байтный partial-файл (v2-схема, save_partial) сохранён, но v7-final-схема не записана.
  72a50df уже фиксил `device->str(device)` в source, но v7 (переписанный с нуля) в финальном
  result-словаре несёт device-объект (не str) — баг вернулся.
- **Путь:** v7-ядро пишет финальный `result` в тот же путь `exp19_destruction.json` — **перезапишет
  v2-store** (разные схемы) — нарушает «store не перепускается».

## Варианты (одно из трёх)

**A. Ре-ран продюсера (72a50df) на Kaggle TPU — рекомендация.**
Совпадает с уже зафиксированным решением «перезапуск — Kaggle TPU (per-token Якобианы 4B→0.8B,
K=256)» (B6-RESULT): продюсер = тот самый per-token K=256. Механика: восстановить 72a50df-ядро в
**новом** kernel-каталоге (не трогая HEAD v7), пуш, прогон, артефакт в **новый** путь
`results/exp19_destruction_rerun.json` (store не трогать). Даёт: (1) воспроизведение store
(детерминизм: rerun-числа = 3e2d64bd-числа, в т.ч. baseline bridge 0.599982738494873 и gate
Δ=1.77e-05), (2) чистый TPU-лог (без «reconstruct from log»). **Не** меняет вердикт (store —
источник; rerun — подтверждение).
- Риск: 72a50df-ядро — notebook-era? Нет, это script-ядро (kernel_type=script, exp19_destruction.py).
  Но оно **не** переписано под transformers 5.15.1 (v7 переписан именно под это). Возможно
  потребуется портировать (но тогда это уже не «продюсер 1:1», а новая ревизия — фиксировать).

**B. Фикс device-бага в v7 + прогон dose sweep.**
Новый артефакт (v6/v7-схема, doses/directions), новый путь `exp19_destruction_v7.json`. Это
**новый эксперимент** (dose sweep), не «re-run продюсера». Выходит за рамки B6-задачи
(«восстановить продюсера/перезапуск v6» — v6 = dose sweep? нет, v2-store = single dose 0.1).
Только если заказчику нужен dose sweep.

**C. VOID.** Store полный и верифицирован (3e2d64bd = 72a50df, gate pass, B6-RESULT «артефакт
бит-в-бит = 72a50df»). Ре-ран не нужен — B6 закрыт provenance-артефактом. Но это противоречит
зафиксированному решению «перезапуск — Kaggle TPU».

## Рекомендация
**A** (ре-ран продюсера 72a50df в новом каталоге + новый путь, store не трогать). Если 72a50df-ядро
не поднимется на transformers 5.15.1 без правок — это уже новая ревизия: зафиксировать diff и
переспросить (не делать молча).

## Что я подготовлю после решения
- A: `kaggle_kernel/kernel-exp19-rerun-72a50df/` (восстановленное 72a50df-ядро + metadata
  `voroninmichael/prism-exp19-rerun-72a50df`), артефакт-путь `exp19_destruction_rerun.json`.
- B: фикс device-бага в v7 (найди и `str(device)`-оберни) + новый путь.
- C: ничего (B6 уже закрыт).

Ожидание: 1 буква (A/B/C) + уточнение по пути артефакта. Пока решение не пришло — B6 не
лончится (один kernel за раз, слот нужен B2/B3).

B6_DECISION_MEMO_DONE
