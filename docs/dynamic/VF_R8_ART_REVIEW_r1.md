VERDICT: PASS

Артефакт results/E16s/vf_gen_r8_bank7.json сверен с логом logs/E16s/vf_gen_r8_bank7.log
(sha bbc4388a…, == /tmp/r8bank7.log), скриптом (git f97d134) и TZ r8/r8.1–r8.5. P1/P2 нет; ниже P3.

Проверено и СОШЛОСЬ (кратко, с числами):
1. Числа = лог = пересчёт с аму: S_fp=51; fp 51/51 (loop=6), b4 35/51 (loop=5), b2 0/51 (loop=0) —
   пересчитано из gens.<card>.correct/ok/trunc/loop; n_break b4=16 b2=51; binom_p_upper b4
   =P(X≥16|Bin(51,.5))=0.9976993451 (артефакт 0.997699), b2 =2^-51≈4.44e-16 (артефакт 0.0).
   AGREE: b4 7 AGREE + 3 QUANT_ONLY из 10 флипов на 18 (n_correct_on_unstable=8); b2 0 AGREE /
   18 QUANT_ONLY — пересчитано по fold-правилу r8.1 P2-3/P2-4 (ё→е, seeds 1..3, ''⇒QUANT_ONLY).
2. HIDMET: ВСЕ 28 group-cells (stable33/unstable18/break_vs_rest × D_prompt/D_cont/FR_prompt/
   FR_cont × 2 карты) + 3 own_traj-cells пересчитаны из hidmet.primary_fp_greedy per-item =
   точное совпадение med/q1/q3/n. Метод квартилей = Tukey hinges (медиана половинок) — код
   строка ~561 vf_gen_r8_bank7.py; numpy-linear и statistics-inclusive НЕ совпадают (0.361285
   vs 0.361144 на stable33 D_prompt) — метод выбран верно и воспроизведён.
3. AUC: b4->break_b4=0.6455 (n_pos=16,n_neg=35), b4->unstable18=0.5589 (18/33),
   b2->unstable18=0.399 (18/33), b2->break=None (n_neg=0) — Mann-Whitney со средними рангами
   на связках пересчитан = точное совпадение. Permutation p (10k, seed=20261213, порядок
   items int-sorted) воспроизведены: 0.0971 / 0.5009 / 0.2509 — дословно.
4. b2=0/51 глазами (8 предметов, включая num gold i=1/20/22 и да/нет i=4/5): первая строка —
   многоязычный мусор («gst科尔pureensk…», «uzziliation», «yps扑…») или пустое извлечение
   (i=7/20/22 ans=''). Парсер P1 не съедал верные ответы — коллапс реальный.
5. r8.5 correct:=ok: замер настоящий — vf_bank7_seeds_profile.json rows: seed=0 trunc=True
   51/51; правило заменено ДО данных полного рана (TZ r8.5 «полный прогон не стартан»),
   machine_subrevision несёт r8.5, S_fp=51 = тот же состав, что greedy-замер. Это задокументированная
   реактивная ревизия машины (п.10), не тихая смена правила — нарушение предрегистрации НЕ найдено.
6. Провенанс: script_sha 9df6b406… == git show f97d134:experiments/e16/vf_gen_r8_bank7.py |
   sha256sum; bank_sha256 14777d88… == data/vfacet/bank_v7_simple.json; seeds_artifact_sha256
   8ea8586a… == results/E16s/vf_bank7_seeds_profile.json. machine_subrevision содержит r8.2/r8.3/r8.5.
   meta: peak_est_gb=8.5, min_avail_gb=10.5, peak_rss_gb=10.0 (лог: peak_rss=10.0G ✓).
7. Ловушки: (а) смешения единиц нет — rel_l2=‖Hq−H0‖/(‖H0‖+1e-12) (код строка ~345 = формула
   TZ r8.3), FR = доля позиций flip top-1 ∈[0,1]; D≈0.37 и FR≈0.29 — разные величины. (б)
   AUC(b2->unstable18)=0.399<0.5 — не инвертированный ранг: D_cont(b2) реально ЧУТЬ НИЖЕ на
   нестабильных (mean 1.4329 vs 1.4353), p=0.2509 n.s., описательно. (в) b2 FR=1.0000 —
   физически правдоподобно (D~1.41, top-1 везде сбит), см. P3-1.
8. JSON: json.load чистый, NaN/Infinity=0 (walk по всем значениям), ключи verdicts/hidmet/gens/
   meta/f8_determinism_ok=True присутствуют; rows=153=51×3; hidmet.cross=207 траекторий
   (51×3 + 54 fp_seed — совпадает с логом HIDMET_BUILD); D_cont=None: 0 предметов, n_cont=64 везде.

P3-1. Проза коммита f97d134: «FR=1.0000 на 100% позиций» — не дословно: i=12 FR_cont=0.9844,
i=23 FR_prompt=0.9762 (hidmet.primary_fp_greedy.12/.23.b2blk128). Таблицы артефакта (med/q1/q3=1.0)
при этом верны: 2 из 51 не сдвигают квартили.

P3-2. Метод квартилей (Tukey hinges) не назван ни в TZ r8.3 («медиана + [Q1,Q3]»), ни в артефакте:
пересчёт numpy-linear'ом даёт расхождение в 3-м знаке (q1 0.361285 vs 0.361144) и выглядит как баг,
пока не найдёшь строку 561 скрипта. В следующую ревизию — «q1/q3 = Tukey hinges» в TZ/манифест.

P3-3. binom_p b2 опубликован как 0.0 (артефакт verdicts.Q1_b2blk128.binom_p и лог VERDICT),
а не 2^-51≈4.44e-16: потеря информации (0.0 читается как «не вычислен»). Число из формулы
sign-test при n=51, k=51 — можно опубликовать и точное значение.

P3-4. Permutation p воспроизводятся ТОЛЬКО при порядке items int-sorted (первый пересчёт в
произвольном порядке set'а дал 0.0979/0.5002/0.2375 — MC-шум другого перестановочного потока).
Порядок списка не зафиксирован в TZ r8.3 — дописать («items в порядке возрастания i»).

Итог: все заявленные числа артефакта = лог = независимый пересчёт; machine-версии и провенанс
восстанавливаются; интерпретационные метки (SINGLE_METHOD, альтернативы в peer_auc.status,
«механизм не утверждается») на месте. Реализовать P3 не обязательно для вердикта.

VF_R8_ART_REVIEW_R1_DONE
