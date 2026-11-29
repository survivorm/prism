# TZ-РЕВЬЮ STRAYED B1 (E-2: argmin-стабильность)

Роль: внешний ревьюер ТЗ (prism-reviewer). Проверять АКТУАЛЬНЫЕ файлы на
диске. Итог — файл `docs/dynamic/TZ_STRAYED_B1_REVIEW.md` с VERDICT
(PASS/REVISE/FAIL) и финальным маркером `TZ_B1_REVIEW_DONE` в конце вывода И
файла.

## Проверяемый файл
`docs/dynamic/TZ_STRAYED_B1.md` (v1.0).

## Источники сверки
- Runbook: `docs/dynamic/STRAYED_RUNBOOK.md` (задача B1 №20; жёсткие правила
  п.0; «Kaggle-бюджет: порядок B2→B3→B6→K1»).
- Карточка E-2: `docs/strayed_experiments.md` (запись E-2 — «лучшая пара
  слоёв решена внутри нуля/шума; K=8 ниже порога сходимости», рекомендация (2)).
- Карточка E-4: `docs/strayed_experiments.md` (запись E-4 — «сходимость по K
  встроена в оценщик»; порог K≥32).
- S1: `results/_audit_checks/s1_self_bridge.json` (floor), сводка
  `docs/dynamic/STRAYED_S1_RESULT.md`; S1B: `s1b_weight_path.json`
  (verdict), сводка `docs/dynamic/STRAYED_S1B_RESULT.md`.
- Скрипт S1: `experiments/_audit_checks/s1_self_bridge.py` (эталон метрики
  jacobian_gap).
- jcache: `/data/prism_kernels/exp27b/results/exp27b_jcache_L{6,12,18,22,23}.pt`
  (структура: JR[(dom,doc,t)]=(128,1024), P128=(128,), U128 — 128 токен-ид,
  4096 позиций = 4 домена × 8 доков × 128 t; U128 идентичен по слоям —
  проверено).
- Метрика: `prism/bridge.py` (`jacobian_gap`).
- Прецедент A2 (cross-model 4B Jacobians не кэшированы → STOP/Kaggle):
  `docs/dynamic/STRAYED_A2_RESULT.md`.

## Чек-лист
1. **Соответствие runbook/карточке.** B1 = «по полю S1 — стабильность выбора
   «лучшей пары слоёв» (bootstrap по документам: как часто argmin тот же);
   K=8 vs порог сходимости (E-4/C-пакет)». TZ покрывает: K-свип, bootstrap по
   докам, argmin, K=8 vs K≥32, ссылка на S1-пол. (E-2 rec (2): фикс. U128-базис
   + равные веса — есть в TZ §1.)
2. **Выбор интерпретации (self-bridge vs cross-model).** E-2 — cross-model
   (4B→0.8B). B1 — self-bridge (0.8B, disk-only). TZ обязан ЯВНО: (а) почему
   cross-model исключён (4B Jacobians не кэшированы — прецедент A2), (б) что
   self-bridge-аналог НЕ доказывает/опровергает кросс-модельное
   соответстивие E-2 (ограничение §5), (в) spec кросс-модельной версии для
   Kaggle в сводке. Проверить, что TZ не переобещает («E-2 подтверждён» — НЕ
   должно быть).
3. **Метрика (равные веса).** TZ требует uniform-веса по K-токенам (НЕ
   P128-softmax) — это требование E-2 rec (2) «равные веса». Сверить с
   `jacobian_gap` (принимает ли uniform-веса; S1B verdict weight_path_alive —
   weighted-ветка жива, но B1 по E-2 использует uniform). Убедиться, что
   uniform-вариант действительно считается (S1 уже делал weighted + uniform
   control — проверить в s1_self_bridge.json/script).
4. **K-свип {8,32,64,128}.** K=256 недоступен (в кэше 128 U128-токенов) — TZ
   честно это отмечает (§5). Порог E-4 (K≥32) покрыт K=64/128. Правило выбора
   K-подмножества детерминировано (первые K строк U128, один для всех) —
   проверить, что это даёт «фикс. базис + равные веса» (E-2 rec).
5. **Аргмин «лучшей пары слоёв».** TZ: для каждого (dom,doc,t) и якорного слоя
   l_a — argmin over l_b≠l_a self-bridge gap. Это cross-layer в одной модели
   (аналог E-2). Проверить, что определение argmin не вырождено (например,
   если l_a==l_b исключено — да; 5 якорных × 4 кандидата). Связь с «окном» E-2
   (окно из 3 кандидатов) — TZ использует всех 4 других слоя как кандидатов;
   это УШИРЕНИЕ окна E-2 — отметить как отличие (не ошибка).
6. **Bootstrap по документам.** Юнит = документ (32 юнита), B=2000, seed 0,
   перцентили 2.5/97.5; stability_K,l_a = P(argmin_пересэмпл = argmin_base).
   Проверить корректность (документ — единственная обмениваемая юнит; per-
   (dom,doc,t) пары не пересекают документы).
7. **S1-пол (ссылка).** `floor.L{L}.same_doc.bridge_median` из
   s1_self_bridge.json — как null/потолок: cross-layer min gap не ниже пола.
   Проверить, что поле существует в артефакте S1 и интерпретация
   «не ниже пола» корректна (self-bridge floor = same-layer t1≠t2; cross-
   layer min может быть ниже/выше — TZ обязан дать чёткий критерий, что
   считать «артефактом»).
8. **Приёмка (§4).** 6 пунктов: K-свип×слои, min-vs-floor, verdict,
   provenance, self-test, JSON+сводка+маркер. Сверить с runbook-правилами
   (dump_json_atomic, assert, CJK, маркер B1_DONE, git-дифф).
9. **Запреты (§6).** Не править канон; стор не перепускать; disk-only (без
   forward); STOP если cross-layer self-bridge не считается из кэша.
   Проверить, что запреты не противоречат §1 (например, «без forward» vs
   необходимость E-матрицы — E из HF-кэша, не forward — ок).
10. **Провенанс/воспроизводимость.** sha256 jcache (5), S1/S1B, script_sha,
    git_commit, seed, K-правило. Детерминизм (seed 0 bootstrap, детермин.
    K-подмножество).
11. **Честность о мощности.** n=32 доков, порог stability ≥ 0.8 — TZ обязан
    отметить, что это порог, не строгий тест (§5).

## Формат ответа
`docs/dynamic/TZ_STRAYED_B1_REVIEW.md`: заголовок, VERDICT, чек-лист 1–11 с
✓/✗ и exec-доказательствами, замечания (MAJOR/MINOR/NIT), финальный маркер
`TZ_B1_REVIEW_DONE`.

ПРАВИЛА: только чтение + exec-проверки (без мутаций); все числа — из файлов;
сомнение → зафиксировать в замечаниях, не додумывать.

---
## Ревизия v1.1 (2026-11-29): ре-ревью после фиксов

TZ обновлён до v1.1 (REVISE r1: MAJOR-1/2, MINOR-1..4, NIT-2). Закрыто:
- MAJOR-1: S1B verdict = `weight_path_dead` (все 3 упоминания заменены;
  обоснование uniform через S1-primary_arm = uniform);
- MAJOR-2: критерий min-vs-floor в ЕДИНЫХ единицах (bridge_min ≥
  floor.bridge_median; сравнение gap с bridge_median запрещено);
- MINOR-1: вердикт-правила квантифицированы (stability ≥ 0.8 для ≥3 из 5,
  flip_rate ≤ 0.2 для ≥3 из 5, bridge_min ≥ floor для ≥3 из 5);
- MINOR-2: правило агрегации argmin (argmin среднего gap по 4096 позициям +
  tie-break по порядку слоёв);
- MINOR-3: окно 4 кандидатов шире окна E-2 (3) — помечено в §1;
- MINOR-4: источник E (HF-кэш) в provenance §4.4;
- NIT-2: git diff --numstat в приёмке §4.6.
Проверить: применились ли все 7 пунктов; нет ли новых противоречий
(особенно: uniform-обоснование после замены alive→dead, bridge-критерий
в §1/§2/§4 согласованность).

---
## Ревизия v1.2 (2026-11-29): ре-ревью после фиксов R2

TZ обновлён до v1.2. Закрыто (по R2):
- M-1: §3 строка — `weight_path_alive` → `weight_path_dead` (полное
  закрытие MAJOR-1 r1);
- N-1: полный путь `results/_audit_checks/s1b_weight_path.json`;
- M-2: правило агрегации bridge_min в §1 — «bridge_min(K, l_a) = 1 −
  min_l_b mean_{(dom,doc,t)} g(l_a→l_b) (та же агрегация, что базовый
  argmin — сначала среднее по 4096 позициям, потом min по l_b)»;
- N-2: «kэша» → «кэша».
Проверить: 4 пункта применились; grep «alive» — только в контексте
«не alive»; нет новых противоречий.
