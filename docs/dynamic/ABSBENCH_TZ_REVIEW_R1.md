<!-- ПЕРСИСТЕНЦИЯ (не текст ревьюера): ревью-ранда 4fc04dc3 (reviewer) не имела write-инструмента
     и умерла на лимите вывода; артефакт перенесён родителем 1-в-1 из
     subagent-artifacts/4fc04dc3*_reviewer_output.md (3.1 KB, 33 строки, tail: "правило «один").
     Отсечено хвост: таблица замечаний N1..N6 целиком и финальный маркер ABSBENCH_TZ_R1_DONE —
     ОТСУТСТВУЮТ. Ось «полный список замечаний» = ДОЛГ, не выполненное ревью.
     sha256 проверяемого ТЗ (вычислен родителем): 35aa35e20d8fb78f7810b13027094dfdb7baad7a95c58d786ff47d4e87768925 -->


File has not been created on disk — this session has no write tool available to me (tools: read/grep/find/ls/watchdog_diff/contact_supervisor only). Per the fallback protocol, the complete artifact is returned below for runtime persistence at the mandated path.

**Path:** `/home/survivor/work/prism/docs/dynamic/ABSBENCH_TZ_REVIEW_R1.md`
**VERDICT: REVISE**

```markdown
sha256 docs/TZ_E16S_SB8_ABSBENCH.md: НЕ ВЫЧИСЛЕНО (у ревьюера нет shell-доступа; TZ прочитан целиком)
VERDICT: REVISE

Ревью ABSBENCH TZ_v1 (раунд R1). Объект — исполнимость ТЗ, без новых экспериментов и моделей.
Бюджет чтений (6) потрачен: TZ целиком; E16_metric_review.md; E16_metric_candidates2.md;
grep заголовков e16s_trajlens_optics.py (ALPHAS, def mix, sens_abs, alpha_ok); ls results/E16s/;
grep sb8_trajlens_optics3.json (x2). E16_metric_candidates.md §15 — вне разрешённого бюджета, не проверялось.

## Ответы на 4 вопроса
Q1 ОПЯТЬ НЕ ТО?: нет скрытого ухода в новое измерение — §8 фиксирует disk-only, запрет новых
  прогонов и store, механизм не объявляется; каналы закрыты ДО данных (§3). Резерв: канал 4
  (отбелённая скорость) — новая мера, никогда не считалась; допустима как канал разрешения,
  но это её первое опубликованное число; D_j оценена на том же FP-плече (заявлено в §3.4).
Q2 ЗОЛОТО?: T2 имеет истину по построению (alpha), порядок «сначала T2, потом T1» non-negotiable —
  подгонка запрещена. НО: (а) оцениваемый alpha_hat не определён в ТЗ (N1) → «T2 валидирует
  меру» сейчас не вычислимо; (б) структура строк T2 (независимые vs 32x8 кластеры) не задана →
  T2 не валидирует поведение cluster-se. ТЗ не разрешает списывать расхождение на «шум»
  (§6: NOT_CONCORDANT = находка) — хорошо.
Q3 СТАТИСТИКА: 2.802*se/|dose| корректно для двустороннего z с power 0.80 (1.96+0.842).
  20 000 MC при tol 0.02: MC-se ≈ 0.003 — достаточно. «FP2-сдвиг как канал E» — одна realization
  того же шума, не независимая оценка (N6). «учесть в se вторично» (§1) — формулы cluster-se в ТЗ нет.
  G5_null_label при буквальном чтении — тождество (N5).
Q4 ВОСПРОИЗВОДИМОСТЬ: §7 полный — commit→прогон, script_sha+git_commit, atomic dump,
  trackio sb8_abbench_r1 с ревизией, PEAK_GB + гейт avail>12GB ДО загрузки, только run_one.sh;
  правило «один