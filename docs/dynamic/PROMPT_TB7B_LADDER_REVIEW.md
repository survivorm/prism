Ты — внешний ревьюер ПРОГОНА E16s SB6 TB7b «лестница метод × биты, REDUCE-скоуп» (exp125, r1, 8 узлов, ~2.7 ч).
СКОУП: ~18 минут, 22 команд максимум. Сомнение → «не проверено» в NOTES. НЕ угадывай в пользу автора.

## ШАГ 0
`cat` этот файл. Пусто → «EMPTY_PROMPT STOP».

## Объект
- Артефакт: results/E16s/exp125_sb6_tb7b_ladder_r1.json (meta.script_sha ↔ коммит:
  `sha256sum <(git show <commit>:experiments/e16/sb6_tb7b_ladder.py)`)
- Лог: logs/E16s/exp125_tb7b_ladder_r1.log (после прогона; если нет — /tmp/exp125_tb7b_ladder.log)
- Скрипт: experiments/e16/sb6_tb7b_ladder.py
- Спека: docs/dynamic/SB6_TB7B_OFFLINE_LADDER.md (r2.3: вопросы Q1–Q4, гейты 5.1–5.6, §4 наблюдаемые, §6 статистика, Приложение А — скоуп «контрфакт»)
- Пилот (источник floor_head и STOP-флага): results/E16s/exp124_sb6_tb7b_pilot_r1.json
- Тернарник terth2: точный минимум по вершинам дуг (r2.3) — проверь формулу в коде.

## Что проверить (по порядку)
1. Провенанс: script_sha ↔ коммит побайто; git_dirty_at_launch; store_sha256 ↔ манифест;
   floor_head_source = артефакт пилота (не хардкод: `pilot["floor_head"]["value"]` — проверь по коду).
2. Скоуп: scope_provenance.total_est_s = 18282 > 14400 (из пилота) — пересчитай из артефакта пилота;
   8 узлов соответствуют правилу r2.2 (оба метода b∈{4,2} + randd4/randd2 + permd + terth2).
3. Гейты: G-a ≤ 1e-20; G-экв ≤ 1e-12 (КАНДИДАТ = z с E_q4 ≠ референс — проверь по коду:
   ni==0 и done==0, E_p = rtn4); 5.1 |KL(rtn4)−0.04557| ≤ 3×1.603e-06; 5.2 NaN+guard (проверь,
   что guard реально в e16s_sb2_extract.py: `assert bits >= 2`); 5.3 drift-match ≤ 1e-6;
   5.4 NaN пуст; permd_selfcheck > 0.
4. Числа vs источники:
   - KL(rtn4) ≈ 0.04557 (факт 3b, exp123) — в допуске 4.81e-06;
   - drift(rtn4) ≈ 0.1342 (факт 2); drift(gptq4) > drift(rtn4) (M2 пилота-ревью);
   - KL(gptq4) < KL(rtn4) (GPTQ лучше — 28× в пилоте на 512-префиксе; на полном скоупе
     пересчитай отношение из артефакта);
   - D(rtn2) > D(rtn4) (монотонность) ИЛИ немонотонность — опубликована как находка (5.5);
   - KL(terth2) ≤ KL(rtn2) (оптимизированный тернарник не хуже тривиального t=absmax —
     р2.3; пересчитай);
   - KL(randd4) ~ KL(rtn4) (null той же величины; pилот-ожидание: 1.4–2.5× хуже random —
     пересчитай D_rtn4/D_randd4 из артефакта).
5. Статистика: cluster-bootstrap NBOOT=6000×512, общие индексы (boot = pd_kl[idx].mean(1));
   ρ_method внутри пересамплирования (1 − boot_gptq/boot_rtn — проверь по коду); CI 2.5/97.5.
   b_equiv на 2 точках — reference, вердикт Δb = UNANSWERABLE (предзаписанная ветка REDUCE).
6. Q-статистики в артефакте: q1 (ρ b4/b2 + CI + db_ref + verdict), q2 (D_rtn2 + скоуп
   «контрфакт», НЕ «сколько сохранить» — Приложение А), q3 (D_best2 = min(gptq2, terth2) +
   delta_D_ci), q4 (unified_ratio vs база 9.1, порог 2.5).
7. Лог↔артефакт: ключевые числа лога в артефакте; маркер TB7B_LADDER_DONE; RUN_RC=0;
   trackio status=ok (последний).
8. CJK: grep -nP "[\x{3000}-\x{9fff}\x{3040}-\x{30ff}]" в артефакте, логе, скрипте.

## ФОРМАТ РЕЗУЛЬТАТА (файл docs/dynamic/SB6_TB7B_LADDER_REVIEW.md)
Скелет создать ПЕРВЫМ.
# TB7B LADDER REVIEW (exp125 r1)
## 1. Провенанс и скоуп
## 2. Гейты
## 3. Числа vs источники (пересчёты)
## 4. Статистика и Q-статистики
## 5. Дефекты (FATAL/MAJOR/MINOR)
## NOTES
VERDICT: PASS|REVISE|FAIL
TB7B_LADDER_REVIEW_DONE

Финальная строка файла И вывода: TB7B_LADDER_REVIEW_DONE.
ЗАПРЕЩЕНО: править артефакты/код; запуск экспериментов; git-записи. Python — через bash heredoc.
