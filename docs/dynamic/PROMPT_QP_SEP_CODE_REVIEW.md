ШАГ 0: `cat /home/survivor/work/prism/docs/dynamic/PROMPT_QP_SEP_CODE_REVIEW.md`; пусто => PROMPT_EMPTY, стоп; ЧУЖИЕ задачи не выполнять.
Роль: внешний ревьюер КОДА (не ТЗ). Объект: experiments/e16/e16s_qp_sep.py (r1, sha256 зафиксируй до
чтения). Норматив: docs/TZ_QP_SEP_CHANNEL.md (r2) + docs/dynamic/TZ_SEP_REVIEW.md (R1) — только как
критерий соответствия. Бюджет: ≤25 tool-вызовов; файл docs/dynamic/QP_SEP_CODE_REVIEW.md ПЕРВЫМ
вызовом (VERDICT: PENDING + sha объекта), дальше append по замечанию; ≤50 строк; stdout ≤5 строк.
Q1 Соответствие правилу: реализованные `separated`/`verdict()` против TZ r2 (AND по тестовым,
   beats_null≥2 вкл. O4-замену для bias, LOO 3/3, spectral вне вердикта). Любое расхождение = BLOCKER.
Q2 Утечки: все места, где тестовые документы попадают в построение F (V_k, b, w) — по списку строк;
   LOO-петля: не попадает ли удержанный документ в свою V_k; машинный гейт: тот ли это слот/единицы
   (rel24 = ‖D[24]‖/‖X[24]‖ против ref key bits4_b0_d0, d0==idx14 — проверить по inj3 DOC_IDX).
Q3 Машинные баги (self-audit-чеклист): мёртвый код/переменные; NaN/Inf в artifact (clean() ловит inf
   внутри dict-значений? float('inf') в S при rs==0 — что делает assert?); trackio finish на всех путях;
   set_arm/fwd_one откат весов при keep=None после квантовой руки; TRAJ-память (6×25×180×1024×4B).
   Каждая находка: строка, чем платят (какой прогон).
Q4 Гейты: вызываются ли N2/N3/N4 ДО первого модельного замера и падают ли до артефакта; exec-воспроизводим
   ли N3-фрагмент (формула из TZ r2 против кода — символ-в-символ по полосе).
Финальные строки файла и stdout: QP_SEP_CODE_REVIEW_DONE.
QP_SEP_CODE_REVIEW_DONE
