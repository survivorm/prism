# TZ: E16s SB10 — on-policy (policy-matched) mean-dose repair в живой greedy-генерации Q4

## 0. Ссылки и мотив
- Цель линии (оператор, 16.12): «чувствительная траекторная машина,
  траекторная починка разными методами и их комбинациями». Машина (LOPO)
  закрыта (ANSWER_YES). Ремонт в hidden-space на носителе Q4 сходится к
  NEGATIVE по 4 экспериментам (синтез в `docs/ref-exp.md`, SB9-RF-карточка):
  SB7 dense S+E(i) = NO; SB9 dose-subtraction RQ = NO (a)F/(b)T; SB9-RF dose-
  subtraction RF = NO (a)F/(b)F); rank-1 LOPO = отсечён экраном.
- Disk-only probe (p.14, `/tmp/sb10_probe_readout_interaction.py`, НЕ
  артефакт): на статических строках sb2-стора dose-subtraction улучшает NLL
  под ОБОИМИ readout, при этом E_Q (квантованный) readout получает на ~23%
  больше (bias ratio EQ/EF = 1.228, dense_0.1 = 1.231). Т.е. dose-направление
  частично компенсирует readout-урон, но НЕ readout-исключительно; статический
  режим НЕ воспроизводит RF-generation-разворот (SB9-RF: dense@EF статика
  +0.0427 vs генерация +0.115 ухудшение) ⇒ эффект генерации = траектория/
  off-policy, а не readout-specificity.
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
     токены (32 позиции × 32 док = 1024 состояний, D = 1024).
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
  - SB9-RQ NO + SB10-RQ NO ⇒ **ремонт принципиально не работает в
    генерации** независимо от фит-режима (семья dose-ремонта закрыта
    окончательно; следующий вопрос — не dose, а другой механизм).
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
- Память (п.13, формула ДО загрузки): Q4 3.2G + FP 3.2G (одновременно: FP
  нужен для FP-состояний И для nll_fp_on; Q4 для генерации) + E_F 1.0G (RF-
  вариант) + состояния 1024×1024×4B ≈ 0.004G (мало) + logits-транзиент
  ~0.7G = ~8.1G; measured-rss slack по SB9-RF (+~1.5G) ⇒ PEAK_GB = 10.5;
  MIN_AVAIL_GB = 4.0; FATAL до загрузки.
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

## 9. STOP-критерий
G0/G1/G3/G4/G5 любой провал ⇒ прогон не интерпретируется (hook-pipeline/
генерация сломаны), новая ревизия. Если K1 (teacher-forced == free-gen)
провален ⇒ состояния teacher-forced НЕ = состояния free-gen ⇒ on-policy dose
определён неверно ⇒ STOP, разбираться. Если K3 (FP == SB9 FP) провален ⇒
прompты/модель/токенизатор изменились ⇒ STOP.

## 10. Ревью-история
(пусто до R1)
