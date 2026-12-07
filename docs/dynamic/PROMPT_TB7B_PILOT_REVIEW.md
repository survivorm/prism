Ты — внешний ревьюер ПИЛОТА E16s SB6 TB7b (exp124, r1): rtn4×2 (floor_head гейта 5.1) + gptq4, 512 позиций, disk-only.
СКОУП: ~15 минут, 18 команд максимум. Сомнение → «не проверено» в NOTES. НЕ угадывай в пользу автора.

## ШАГ 0
`cat` этот файл. Пусто → «EMPTY_PROMPT STOP».

## Объект
- Артефакт: results/E16s/exp124_sb6_tb7b_pilot_r1.json
- Лог: logs/E16s/exp124_tb7b_pilot_r1.log (путь дать после прогона; если нет — /tmp/exp124_tb7b_pilot.log)
- Скрипт: experiments/e16/sb6_tb7b_pilot.py (провенанс: meta.script_sha обязана = sha256(git show <commit>:experiments/e16/sb6_tb7b_pilot.py))
- Спека: docs/dynamic/SB6_TB7B_OFFLINE_LADDER.md (r2.2, p.7 + гейты 5.1)

## Что проверить (по порядку)
1. Провенанс: script_sha ↔ коммит побайто; git_dirty_at_launch; store_sha256 ↔ манифест
   /data/e16s_sb2/sb2_store_b4_manifest.json (store_sha256).
2. Гейты: G-a ≤ 1e-20; G-экв ≤ 1e-12 (КАНДИДАТ отличен от референса — проверь по коду, что
   z_q0 = readout_logits(hF_p[:64], E_q4_A), а не zF); G-NaN пусто; SANITY (порядок, НЕ гейт
   5.1 — в артефакте так и записано?).
3. floor_head: определение (max|ΔKL(A,B)| по 512; A=6 потоков, B=1 поток; E_q4 побайто
   идентичен — |Δ| из артефакта = 0?). gate51_threshold = 3×value (N1) — пересчитай.
4. STOP (r2.2): t_node_full = t_node(512)×30748/512; t_fit НЕ экстраполирован; total_est =
   17×t_node_full + 3×t_fit; порог 14400 с; scope_flag соответствует формуле (пересчитай).
   H-scaling: ΔХ(30748−512) < 1 с? (это проверка допущения r2.2 данными).
5. Числа: KL(rtn4_A) в полосе SANITY vs 0.04557 (факт 3b, exp123 — сверь сам:
   results/E16s/exp123_sb6_damage_split_r2.json cells[head]); drift(rtn4) ≈ 0.1342 (факт 2 —
   порядок); gptq4 drift < rtn4 drift (GPTQ лучше RTN по величине — ожидание, не гейт).
6. Лог↔артефакт: все числа лога в артефакте (provенанс); маркер TB7B_PILOT_DONE в логе;
   RUN_RC=0.
7. CJK: grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]" в артефакте, логе, скрипте.
8. Каскад: в скрипте `status`/`gate_fail` — ветки; double-tk.finish (done-guard в
   sb6_track.py:finish) — подтверди, что повторный finish не дублирует.

## ФОРМАТ РЕЗУЛЬТАТА (файл docs/dynamic/SB6_TB7B_PILOT_REVIEW.md)
Скелет создать ПЕРВЫМ.
# TB7B PILOT REVIEW (exp124 r1)
## 1. Провенанс
## 2. Гейты (G-a, G-экв, G-NaN, SANITY)
## 3. floor_head и гейт 5.1
## 4. STOP (r2.2) и H-scaling
## 5. Числа vs источники
## 6. Дефекты (FATAL/MAJOR/MINOR)
## NOTES
VERDICT: PASS|REVISE|FAIL
TB7B_PILOT_REVIEW_DONE

Финальная строка файла И вывода: TB7B_PILOT_REVIEW_DONE.
ЗАПРЕЩЕНО: править артефакты/код; запуск экспериментов; git-записи. Python — через bash heredoc.
