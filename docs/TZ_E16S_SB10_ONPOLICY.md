# TZ: E16s SB10 — on-policy (policy-matched) mean-dose repair в живой greedy-генерации Q4

## 0. Ссылки и мотив
- Цель линии (оператор, 16.12): «чувствительная траекторная машина,
  траекторная починка разными методами и их комбинациями». Машина (LOPO)
  закрыта (ANSWER_YES). Ремонт в hidden-space на носителе Q4 сходится к
  NEGATIVE по 4 экспериментам (синтез в `docs/ref-exp.md`, SB9-RF-карточка):
  SB7 dense S+E(i) = NO; SB9 dose-subtraction RQ = NO (a)F/(b)T; SB9-RF dose-
  subtraction RF = NO (a)F/(b)F); rank-1 LOPO = отсечён экраном.
- Disk-only probe (p.14, `/tmp/sb10_probe_readout_interaction.py`, НЕ
  артефакт; stdout персистентен в `/tmp/sb10_probe_readout_interaction.log`):
  на статических строках sb2-стора dose-subtraction улучшает NLL под
  ОБОИМИ readout, при этом E_Q (квантованный) readout получает на ~23%
  больше (bias ratio EQ/EF = 1.228, dense_0.1 = 1.231). Т.е. dose-направление
  частично компенсирует readout-урон, но НЕ readout-исключительно.
  **Знак/конвенция (правка Q4 R1-ревью):** в probe `delta = NLL_raw −
  NLL_repaired`, так что положительный delta = УЛУЧШЕНИЕ (NLL снизился
  после ремонта): dense@EF статика `delta = +0.0427` (NLL raw 3.8770 →
  repaired 3.8344). В генерации SB9-RF контраст записан с противоположной
  конвенцией: `NLL_repaired − NLL_raw = 0.92556 − 0.810509 = +0.115` =
  УХУДШЕНИЕ (NLL вырос). Противоположные конвенции: «статика +0.0427
  улучшение vs генерация +0.115 ухудшение» = контраст «улучшение vs
  ухудшение», поэтому статический режим НЕ воспроизводит RF-generation-
  разворот ⇒ эффект генерации = траектория/off-policy, а не readout-
  specificity.
- **Вопрос SB10 (один, дискриминирующий):** SB9-нуль вызван **off-policy fit**
  (оценщик дозы подогнан на статических document-text строках и его направление
  неверно для свободных генерационных состояний) ИЛИ ремонт **принципиально
  не работает в генерации** независимо от фит-режима? Тест: подогнать оценку
  дозы на СОБСТВЕННЫХ генерационных состояниях Q4 (policy-matched) и
  применить в генерации.
- Политика честности (AGENTS п.15): on-policy фит на тех же 32 disc-промптах
  = in-sample; результат = мощность/механизм на носителе, НЕ holdout-
  подтверждение (пометка в артефакт, как в SB9).

## 1. Вопрос (один)
Уменьшает ли вычитание **генерационного среднего** дозы
`c_onpolicy = mean(h_Q_gen − h_F_on_Q4_tokens)` по позициям свободной
генерации (policy-matched, вместо document-text дозы SB9) расхождение
живой greedy-генерации Q4 с FP по сравнению с raw Q4 (M0-RQ)?

## 2. Наблюдаемые
- Носитель: Q4 конвенция B линии (все Linear numel>1 + embed_tokens tied,
  b=4 group=128, E_Q = fake_quant(E_F)); FP = оригинальный чекпойнт.
- Промпты: те же 32 disc-промпта (load_prefixes gen1-окно [0,32)),
  H = 32 токена, greedy (детерминированно).
- **Policy-matched dose (ключевой объект):** для каждого из 32 промптов:
  1. Q4-токены M0-RQ (greedy free generation; == токены SB9 M0 по K1
     детерминизму).
  2. Q4-состояния: teacher-forced forward Q4 на [prompt + m0_tokens],
     final hidden state (вход lm_head) в позициях, порождающих сгенерированные
     токены (32 позиции × 32 док = 1024 состояний, D = 1024). Teacher-forced
     воспроизводит генерационные состояния с точностью, верифицируемой K1
     (правка Q1 R1-ревью: «ТОЧНО» не гарантировано — float32 KV-cache vs
     полный пересчёт могут дать ULP-различия, переворачивающие argmax в
     близкой к тай-позиции; K1 = эмпирическая проверка на этом setup).
  3. FP-состояния: teacher-forced forward FP на [prompt + m0_tokens] (ТЕ ЖЕ
     Q4-токены, не FP-свои), те же 1024 позиций.
  4. `c_onpolicy = mean_over_1024(h_Q_state − h_F_state)` — вектор (1024,).
     Это «средняя доза в генерационном режиме» (policy = распределение
     сгенерированных Q4-токенов), в отличие от SB9 `c_static` (fit на
     document-text строках sb2-стора).
- Ремонт: `h'_t = h_t − c_onpolicy` на каждом шагу t живой генерации Q4
  (forward_pre_hook на lm_head, как SB9). Вариант **M_OP** (on-policy bias).
- Readout: **RQ** (свой E_Q) = основной (deployable); **RF** (lm_head = E_F)
  = вторичный (публикуется, в правило не входит).
- Метрики (vs FP-greedy): share_identical_tokens, first_div_step_mean
  (истинный LCP), cross-NLL nll_fp_on_V + nll_V_on_V.
- Референсы: FP-greedy (== SB9 FP по K1), M0-RQ (raw Q4).
- **Контраст K2 (ключевой, ДО данных):** публикация `c_onpolicy` vs `c_static`
  (SB9 bias, ‖c‖=19.603): (i) ‖c_onpolicy‖, ‖c_static‖, (ii) cos(c_onpolicy,
  c_static). Если cos мал (направления расходятся) ⇒ off-policy подтверждён
  направлением; если cos велик (направления близки), но on-policy работает а
  static нет ⇒ дело не в среднем векторе (следующий вопрос).

## 3. Контроли (зафиксированы ДО данных)
- К1 **Q4 teacher-forced == free generation:** argmax(logits Q4 teacher-forced
  на [prompt + m0_tokens[:k]]) в позиции k == m0_tokens[k] для всех k —
  greedy-консистентность (состояния teacher-forced = состояния free-gen).
- К2 **контраст доз:** c_onpolicy vs c_static — нормы + косинус (см. §2).
- К3 **FP-референс == SB9 FP:** FP-greedy побайтово == `fp_reference_tokens`
  из `results/E16s/sb9_trajrepair_gen_r1.json` (cross-experiment identity).

## 4. Гейты (ответы зафиксированы ДО данных)
1. **G0** fake_quant known-answer (копия gen1 G4: w=[7,-7] group=2, dev==0).
2. **G1** bias known-answer (синтетика: u = const c ⇒ estimator == c точно).
3. **G3** M0-hooked (c_onpolicy вычитание отключено / тождество) == M0 raw —
   побайтово по токенам (hook-pipeline не виноват).
4. **G4** FP-greedy ×2 == побайтово (детерминизм).
5. **G5** живость: медиана уникальных токенов/документ >= 5 (на M_OP и M0).
6. **G6** (только RF-вариант) lm_head == E_F стора побайтово + G7 logits-level
   (как SB9-RF) — для вторичного RF-readout.

## 5. Правило решения (ДО данных)
**Основной readout = RQ** (deployable). Главный вариант = **M_OP** (on-policy
mean-dose, RQ-readout).
- (a) `share_identical_tokens(M_OP vs FP) > share_identical_tokens(M0-RQ vs
  FP)`;
- (b) `nll_fp_on_M_OP < nll_fp_on_M0RQ`.
- **ANSWER_YES_SB10** = (a) И (b). **ANSWER_NO_SB10** = иначе.
- **Пре-объявленная механическая интерпретация (дискриминация H-i vs
  generation-fundamental):**
  - SB9-RQ NO + SB10-RQ YES ⇒ **off-policy подтверждён**: генерационное
    среднее дозы работает там, где document-text доза не переносится; ремонт
    в генерации возможен при policy-matched фите (положительный результат
    линии).
  - SB9-RQ NO + SB10-RQ NO ⇒ **ветвь mean-dose (bias) dose-ремонта закрыта
    в генерации** (static + on-policy фит) (правка Q2 R1-ревью: «семья
    dose-ремонта закрыта окончательно» — переоценка; SB10-RQ NO совместим с
    «mean-dose как оператор неэффективен в генерации», а on-policy
    diag/rankK/dense не тестировались — недоопределённость §8 — отдельный
    вопрос). Следующий вопрос линии: не mean-dose, а другой механизм/оценщик.
  - K2-контраст уточняет механизм: cos(c_onpolicy, c_static) мал = off-policy
    в направлении; велик = off-policy не в среднем (публикуется как факт).
- RF-readout M_OP — вторичный (таблица, в правило не входит).

## 6. Оси и статус (Р-правило)
- Ось A = token-идентичность vs cross-NLL (2 readout).
- Ось B = фит-режим (static vs on-policy) — это НЕ репликация, а смена
  объекта фита.
- Ось C = split-half even/odd документов (robustness).
- Данные = discovery-набор (32 промпта), in-sample on-policy фит — НЕ holdout
  (AGENTS п.15, пометка в артефакт). Статус не выше CONCORDANT_PARTIAL до
  p.11c-замера.

## 7. Машина
- Скрипт: `experiments/e16/e16s_sb10_onpolicy_gen.py` (новый; ревью ТЗ ДО
  кода). REVISION r1, track `exp16s_sb10_onpolicy_r1`, лог
  `/tmp/sb10_onpolicy_r1.log`, артефакт `results/E16s/sb10_onpolicy_gen_r1.json`
  (`dump_json_atomic(obj, path)`).
- Ядро: fake_quant/quant_targets/RepairHook/gen_greedy/gen_nll_on_text —
  побайтовые копии из `e16s_sb9_trajrepair_gen.py` / `e16s_sb9rf_gen.py`
  (один источник).
- Память (п.13, формула ДО загрузки; правка Q3 R1-ревью): Q4 3.2G +
  FP 3.2G (одновременно: FP для FP-состояний И nll_fp_on; Q4 для
  генерации) + E_F 1.0G (RF-вариант) + состояния 1024×1024×4B ≈ 0.004G
  + logits-транзиент ~0.7G = 8.104G по формуле. **PEAK_GB = 11.0** — по
  ИЗМЕРЕННОМУ peak_rss = 11.003G SB9-прогона с тем же residency-профилем
  (двойная загрузка моделей; аллокатор PyTorch + транзиенты загрузки не
  дотягиваются формулой до 11G, см. SB9 peak_est 9.5 vs measured 11.003),
  а не по формуле. MIN_AVAIL_GB = 4.0; FATAL до загрузки.
- Запуск: `setsid nohup ./run_one.sh sb10_onpolicy_r1 ".venv/bin/python -u
  experiments/e16/e16s_sb10_onpolicy_gen.py" &`. Коммит скрипта ДО прогона
  (G7). trackio обязательно (правило 7.2).

## 8. Ограничения (в артефакт)
- On-policy фит in-sample на discovery-32 промптах — мощность/механизм, НЕ
  holdout-подтверждение (AGENTS п.15).
- Mean-dose (bias) только — rankK/dense on-policy недоопределены при 1024
  парных состояниях (1024 < 1M params dense); это осознанный минимум,
  дискриминирующий H-i. Следующий вопрос (если YES): on-policy diag/rankK.
- Один срез readout (final state), один носитель, один Q4-пин.
- RQ = deployable; RF = диагностика.
- **Эффективный N дозы (правка Q3 R1-ревью):** 1024 парных состояний =
  32 траектории × 32 последовательные позиции, а hidden states внутри
  траектории сильно автокоррелированы ⇒ эффективный размер выборки << 1024
  (порядка 32–64 документных единиц). Это не мешает дискриминации (решающее
  правило поведенческое: токены/NLL M_OP vs M0 vs FP, а не тест на вектор
  дозы — шум оценщика лишь размывает направление), но **доверительные
  границы на cos(c_onpolicy, c_static) НЕ публикуются** (K2-контраст =
  факт, не CI).

## 9. STOP-критерий
G0/G1/G3/G4/G5 любой провал ⇒ прогон не интерпретируется (hook-pipeline/
генерация сломаны), новая ревизия. Если K1 (teacher-forced == free-gen)
провален ⇒ состояния teacher-forced НЕ = состояния free-gen ⇒ on-policy dose
определён неверно ⇒ STOP, разбираться. Если K3 (FP == SB9 FP) провален ⇒
прompты/модель/токенизатор изменились ⇒ STOP.

## 10. Ревью-история
- **R1** (`docs/dynamic/TZ_SB10_REVIEW_R1.md`, маркер TZ_SB10_REVIEW_R1_DONE):
  VERDICT: REVISE без блокеров (все 4 правки + 1 косметика применены в этой
  ревизии ДО кода). (Q1) «воспроизводит ТОЧНО» (teacher-forced vs free-gen) →
  «с точностью, верифицируемой K1» (ULP-различия float32 KV-cache vs полный
  пересчёт могут перевернуть argmax в близкой к тай-позиции; K1 = эмпирическая
  проверка). (Q2) §5 «семья dose-ремонта закрыта окончательно» → «ветвь
  mean-dose (bias) dose-ремонта закрыта в генерации (static + on-policy фит);
  on-policy diag/rankK/dense не тестировались (недоопределённость §8 —
  отдельный вопрос)» (SB10-RQ NO совместим с «mean-dose как оператор
  неэффективен», а не «ремонт не работает»). (Q3) PEAK_GB 10.5 → 11.0 по
  ИЗМЕРЕННОМУ peak_rss = 11.003G SB9 (формула 8.104G + slack не дотягивает);
  §8 добавлено «эффективный N дозы < 1024 (внутри-траекторная автокорреляция,
  ~32–64 документных единиц); CI на cos(c_onpolicy, c_static) не
  публикуются». (Q4) §0: персист probe-stdout в
  `/tmp/sb10_probe_readout_interaction.log` + явная конвенция знака: probe
  `delta = NLL_raw − NLL_repaired` (+0.0427 = улучшение), генерация SB9-RF
  `NLL_repaired − NLL_raw = +0.115` = ухудшение — противоположные конвенции,
  контраст «улучшение vs ухудшение». Обоснование: решающее правило, гейты
  G0-G6, K1/K2/K3 и STOP определены чётко и пре-регистрированы; все правки —
  формулировки/персистентность источника, ни одно не меняет наблюдаемых и
  правило.
