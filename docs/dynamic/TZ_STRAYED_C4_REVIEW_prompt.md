# Ревью ТЗ STRAYED C4 (до запуска) — Р2, компактный

Ты — внешний ревьюер ТЗ. У тебя НЕТ памяти сессии. Все правды — на диске.
**Время-бокс: 15 минут. Читай ТОЛЬКО файлы из списка ниже (не репо, не MARKERS.md,
не config моделей). Пиши отчёт ФАЙЛОМ ПО МЕРЕ ПРОВЕРКИ (перезапиши текущую шапку-заглушку,
создай файл сразу).** Если не успеваешь — заверши хотя бы пункты 1–6 + VERDICT (на
непроверенных пунктах пиши «не проверено» — это лучше, чем таймаут без файла).

## Файлы (полный список — ничегоне читать)
- TZ: /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_C4.md (sha256 в шапку)
- Runbook C4: /home/survivor/work/prism/docs/dynamic/STRAYED_RUNBOOK.md — блок
  «### C4 — E-32r.3» (~строка 158, ~15 строк)
- Карточка: /home/survivor/work/prism/docs/ref-exp.md — строки 853–875 (E-32r.3)
- Q1/Q5: /home/survivor/work/prism/docs/strayed_experiments.md — строки 1022–1050 (E-32r.3)
- N7: /home/survivor/work/prism/results/_audit_checks/null_registry.json — nulls[6]
  (N7_angle_random_1d_subspaces)
- Код оригинала: /home/survivor/work/prism/experiments/e31_40/exp32r3_layer_profile.py
  (только: строки 55–75 константы, 155–185 fit_all, 271–340 doc_layer_metrics,
  316–324 quad_frac)
- Структуры данных (проверить наличие полей): results/exp32r3_checkpoint.pt
  (torch.load: per_doc_layer → quad_frac_median; 192 записей) и
  results/exp32r3_layer_profile.json (layers.L.d3_by_r.gf.1, layers.L.quad_frac,
  meta.eps_rel/eps_canon)

## Таблица 1..10 (№ | пункт | статус | что нашёл)
1. **Runbook-шаги в TZ**: quad при 15 % И по Фробениусу И старый (5 %, row) рядом;
   MC 10⁴ пар; N7; оба значения (набл + нуль) + зазор %; приёмка; имя артефакта.
2. **Математика**: per-row формула TZ §3(3) = код оригинала (c1 = a1 + 2.0*a2*(ε·norms)
   [:,None,None]; s1 = norm(a1, axis=-1); quad = (s1−s2)/|s2|); Фробениус-версия
   (per t: ||a1_t||_F, a1_t [K,K]) самосогласованна (ε→0 ⇒ quadF→0; норма по (i,j)).
3. **Кросс-сверка**: per-doc vs checkpoint (192 записей, допуск 1e-3, STOP) —
   поле quad_frac_median реально есть (проверить torch.load); fp32 T4→CPU: допуск
   1e-3 реалистичен?
4. **Null/MC**: default_rng(0), 10⁴ пар u,v~N(0,I_D) → normalize → arccos(u·v):
   E[arccos] = π/2, σ ≈ 1/√D = 0.0313 — согласуется ли с N7 (1.5708142, 0.0312547)?
   Сверка |MC−N7| < 3·sd_MC (sd_MC = sd/√10⁴ ≈ 3.1e-4); z_single — sd одиночного
   угла, obs — медиана 128 пар: примечание о консервативности в TZ есть?
5. **Протокол перепуска = оригинал**: 16 eps (logspace 0.05..0.70, round 6),
   Jn = JR/||JR||_row, inject f32, forward rmsnorm(eps)+g+W_U (W_U = lm_head[U128]),
   dz32 f32, fit f64 lstsq. Отличия (n_threads, batch) — влияют на fp32-результат
   в пределах допуска?
6. **Провенанс/trackio**: meta-поля (script_sha256, sources+sha, git_head, machine r1,
   crosscheck, mc, null_N7); dump_json_atomic; trackio-обёртка в TZ §7
   (run name, stage-точки per слой — СКРИПТ сам пишет в trackio (прецедент
   at2b_diag_c2c1_r1), finish — обёртка); C1-урок (перепуск без trackio = нарушение).
7. **Вердикт-правило пре-рег** (TZ §4): определимо по числам, не подгоняется;
   quad без verdict (публикация) — согласуется с runbook.
8. **Ресурсы/STOP**: память (2.2 GB jcache + ~1.4 GB h_inj + 512 MB a1/a2) < avail
   (проверить free); STOP-критерии числовые и полные.
9. **Канон не тронут** (TZ §9: paper/ref-exp/strayeds).
10. **Формат/гигиена**: имя артефакта = runbook, C4_DONE, CJK-гейт, sweep >48ч.

## Критерии
MAJOR = формулы ≠ оригиналу; runbook-шаг пропущен; вердикт подгоняем; trackio нет;
кросс-сверка нереалистична. MINOR = провенанс/формат. NIT = косметика.

## Формат отчёта
Файл: /home/survivor/work/prism/docs/dynamic/TZ_STRAYED_C4_REVIEW.md (ПЕРЕЗАПИСАТЬ
текущую заглушку; шапка: sha256 TZ, дата, «R2»). Таблица 1..10. «Замечания».
«VERDICT: PASS | REVISE | FAIL».
ПОСЛЕДНЯЯ строка файла и stdout: TZ_C4_REVIEW_R1_DONE
