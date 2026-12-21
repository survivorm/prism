# PROMPT: T4.1-4 скрипт — ревью R1 (headless, obleth/ngenix-llm:low)

Ты — независимый ревьюер экспериментального скрипта (disk-only, CPU, без GPU).
Задача: **experiments/t4/t4_1_eigen_split.py** (1195 строк, sha256[:16] =
`d6976107c5a805be`, в /home/survivor/work/prism) против ТЗ
`docs/TZ_add_4-8.md` **v1.7** (§4.5 «T4.1-4 — data-driven eigen-сплит
ковариационного объекта u» + «Erratum v1.7-1 (a)-(k)» + §4.3 + §4.4).

## ШАГ 0 (первым действием)
`cat /home/survivor/work/prism/docs/dynamic/PROMPT_T414_SCRIPT_REVIEW_R1.md`

## Контекст (почему этот скрипт существует)
T4.1-2/T4.1-3 null-тестировали **model-driven** MA-split (W=16 тапы из теории
A5_canon) в двух пространствах (dot и cos). Исход T4.1-3 = (β): real cross(k)
системно на 3–4 % слабее generic в обоих пространствах ⇒ «MA-операционализация
не решает вопрос T4.1». TZ v1.6-2 (d) при исходе (β) регистрировал
**T4.1-4 — data-driven сплит из собственного ковариационного объекта u**
(отдельный пре-рег). Прог-замеры (21.12, все 64 дока) показали:
спектрально-полосной вариант degenerat по данным (S(DC)/median = 418×;
«50 %-полоса» = только среднее вектора ⇒ NaN) ⇒ инструмент = **eigen-сплит**.
Вопрос клетки: «меняет ли выбор сплита (model-driven MA vs data-driven из
собственной ковариансы u) вердикт T4.1?»

## Факты (не перепроверяй то, что уже измерено)
- Smoke-прогон (--smoke, 2 дока, B=20) пройден (21.12, после само-аудита
  F-S1..F-S8): self-test (a)-(g) PASS, G8′ max = 1.688e-16, G10 max = 3.911e-13,
  артефакт /tmp/t414_smoke/T4_1_EIGEN_SPLIT_smoke.json (sha256 b7980e66549c1851…)
  + маркер T4_1_EIGEN_SPLIT_DONE. Ключевые числа smoke: (a) G10-guard all 64 =
  6.480e-13; (b) A5-headline anchor (MA W16, ok36) cross(k=1) = −0.460602
  (|Δ| = 1.74e-07), cross(k=16) = 0.535472 (|Δ| = 2.44e-07); (c) constant series
  r* = 1, dropped 15/15; (d) block1 trivial (r* = 3 = D, abs_ok), block2 D=6
  r* = 2, rel dev r = 9.856e-16; (e1) surrogate-детерминизм = 0.0; (e2) paired
  realizations wiki_0 B=200 W∈{4,16} k=1..24 vs T4_1_FILTER_NULL.json = 0.0
  (бит-идентично); (f) sign-flips max|ΔP| = 0.0; (g) w_desc = [0.5, 0.3, 0.15,
  0.05] ⇒ r* = 3. Smoke-доки wiki_0/wiki_1 ОБА loopy (wiki_0 — хардкод в
  A5-функции loopy_flag, wiki_1 — по кривой) ⇒ headline fallback на 1 доку
  (механика smoke, записано в лог; полный прогон — ок-пул 36).
- Само-аудит: `docs/dynamic/T414_SELFAUDIT.md` (чек-лист RULES_EXPERIMENT
  1–23 + дефекты F-S1..F-S8 + deviation D-T414-1). Прочитай его и проверь, что
  записанные фиксы НА САМОМ ДЕЛЕ в скрипте (не на слово).
- Ядро: `prism/core/masplit.py` (cross_term_from_split: билинейный
  accounting R/R_s/R_r/C — второй экземпент логики, ma_cross_term делегирует;
  g8p_worst), `prism/core/surrogates.py` (fourier_surrogate),
  `prism/core/field.py` (smooth_ma, sha256_file). known-answer + мутационная
  пара в `prism/core/invariants.py` (30/30). Читай их.
- A5-pipeline (источник AST-сплайнов): `experiments/e61_70/exp64_A5_thread.py`
  (dcurve) и `experiments/e61_70/exp62_batt_lib.py` (curve_u) — закоммичены,
  shas в пинах скрипта (G1′, 8 пинов).

## КРИТИЧЕСКИЙ математический контекст (проверь САМ — центр раунда)
1. **Eigen-сплит (design (i)).** C_u = (1/T)Σ_t u_t u_tᵀ (T = 384, D = 1024,
   rank ≤ T); r*_doc = наименьшее r с суммарной энергией ≥ 0.90
   (`np.searchsorted(cum, 0.90, side="left") + 1` — проверь семантику края:
   cum[i] == 0.90 ТОЧНО ⇒ включается ли i-е собственное значение; «≥ 90 %»
   ⇒ должен включать); P* = V_r V_rᵀ (gauge-invariant); s_t = P*·u_t,
   r_t = u_t − s_t. P* строится из real-данных ЕДИНСТВЕННЫЙ раз и применяется
   ко всем B=200 суррогатам (s^b = P*·u^b) — проверь, что в run_doc P берётся
   из real u (не пересчитывается на суррогате — это было бы ДРУГОЙ машиной,
   data-driven на каждом суррогате, и TZ её НЕ регистрировал).
2. **G10-тождество.** Для фиксированного пространственного проектора P*:
   C_eig(k) = Σ_t [s_t·r_{t+k} + r_t·s_{t+k}] = Σ_t u_tᵀP*(I−P*)u_{t+k} ≡ 0
   (симметричность P*). Это НЕ статистика, а guard: max_k|C_eig(k)| ≤ 1e-9
   fail-loud. Проверь: (a) тождество действительно тождество (а не свойство
   наших данных); (b) порядок порога 1e-9 против измеренного ~1e-13 и
   масштаба R(k) (Erratum v1.7-1 (e) утверждает «≈3.4 порядка выше / ≈8
   ниже» — проверь арифметику против лога/артефакта).
3. **A5-объект и double-median.** per-doc: cross_doc_eig(k) =
   medcos_t(Vu)_k − medcos_t(Vs)_k − medcos_t(Vr)_k; headline (САМ
   A5-объект, то же, что T4.1-3): cross_headline(k) = med_ok(full)_k −
   med_ok(s)_k − med_ok(r)_k — медиана по ок-пулу (36 доков) на КАЖДЫЙ канал
   ОТДЕЛЬНО, потом разность (НЕ медиана по-доковых разностей). Self-test (b)
   воспроизводит T4.1-3 anchor (−0.460602/0.535472) на MA-split W16 — т.е.
   «full»-канал не зависит от сплита. Проверь, что headline_of делает именно
   double-median и что «full»-кривая в eigen-режиме не зависит от P*
   (тривиально? или нет? — ответь с аргументом).
4. **Headline null.** B пул-уровневых реализаций: для b = 0..B-1 — двойная
   медиана ок-пула по b-му суррогату каждого дока (seed = BASE_SEED + d·200 + b,
   d — индекс дока в ПОЛНОМ списке из 64). Проверь b/d-индексы и что
   store_headline включён только для ok-доков (loopy-доки не участвуют в
   headline).
5. **Paired/cross-instrument.** Те же B=200 и сид-расписание, что T4.1-2/T4.1-3
   (default_rng(20261218 + d·200 + b)) ⇒ одни и те же реализации оцениваются и в
   MA-split (артефакты T4.1-2/3), и в eigen-split (T4.1-4). Self-test (e2)
   сверяет dot-агрегаты wiki_0 бит-в-точности vs T4_1_FILTER_NULL.json.
   Оцени: достаточность сверки на ОДНОМ доке (прецедент T4.1-3 — там сверялись
   ВСЕ 64 в (c2); здесь в (e2) только wiki_0, а real C(k) eigen-сплита не
   сравним с dot-statistic T4.1-2 по построению — что именно гарантирует
   (e2) и чего не гарантирует?).
6. **Исходы (α)-(δ) — measurement-only.** (α) sign-flip: real·null_mean < 0;
   (β) тот же знак И |real|/|null_mean| ∈ [0.9, 1.1]; (γ) тот же знак, вне
   [0.9, 1.1]; вырожденный: |null_mean| < 0.01 И (α) не сработало (приоритет
   (α), Erratum (a)); (δ) loopy-паттерн: headline (β) И ≥ 50 % loopy-доков со
   sign-flip per-doc. Скрипт обязан публиковать ВХОДЫ (branch_inputs_K1:
   sign_product, abs_ratio, degenerate_null_mean + loopy_split_K1
   sign_flip_frac_k1) и НЕ объявлять исход. Проверь, что в коде НЕТ ветки
   «if outcome == ...» с интерпретацией.
7. **NaN-политика (Erratum (g)).** Док с вырожденным каналом (curve_u
   отбрасывает все строки ⇒ dcurve NaN; структурно — rank-1 P*) ⇒ per-doc
   статистика = null (JSON), исключается из loopy-медиан, счёт публикуется
   (n_degenerate_excluded, degenerate_docs). Ok-док с вырождением = STOP
   (fail-loud, «нужен erratum»). Частичная дегенерация среди суррогатов
   (0 < n_deg < B) = STOP («TZ молчит»). Проверь каскад None (нет ли
   None−None / median([None]) / None-сравнения).

## Задания
1. Eigen-сплит и семантика r* (контекст 1): независимо перепроверь
   searchsorted-край, gauge-invariance, design (i) (P из real, не из
   суррогата). Ошибки = MAJOR.
2. G10-тождество и порядок порога (контекст 2): арифметика Erratum (e).
3. A5-объект, double-median, «full»-независимость от P* (контекст 3).
4. Headline null b/d-индексы, ok-пул (контекст 4). Ошибки = MAJOR.
5. Paired-дизайн и достаточность (e2) на одном доке (контекст 5).
6. Measurement-only: входы исходов опубликованы, исходов НЕТ (контекст 6).
7. NaN-политика и None-каскад (контекст 7) + фиксы F-S6/F-S8 из само-аудита
   (n_degenerate_excluded для пула "full"; z = None при std = 0) — на месте ли
   и корректны ли.
8. Соответствие ТЗ v1.7 §4.5: объект, r90 = 0.90, design (i), G8′ (R = R_s +
   R_r + C, tol 1e-12), G10-guard, ключевые позиции K1(k=1)/K2(k=16
   дескриптор)/K3(median k=9..24), исходы (α)-(δ) + (δ)-входы, loopy-сплит
   secondary, дескрипторы r*/gap/λ₁, 8 G1′-пинов, имя машины
   t4_1-eigen-split-r1 / subrevision 1.0, артефакт-поля, trackio,
   interpretation = NOT_INTERPRETED.
9. Self-test (a)-(g) как «гейт операций, ответ по которым известен заранее»
   (RULES_EXPERIMENT 11d): достаточны ли? Есть ли пропущенный known-answer?
   (Напр.: eigen_split на входe с degenerat C_u (trace = 0)? cross_term_from_split
   на пустых s/r? dcurve на пустом V?) + deviation D-T414-1 — обоснована ли
   конструкция блока 2 и absolute-метрика.
10. Девиации от TZ: (i) self-test в smoke гонится на ПОЛНОМ пуле (64 дока) —
    обосновано? (ii) smoke-headline fallback на 1 (loopy) доку — механика или
    нарушение «ок-пул»? (iii) B_surr в meta = B фактического режима (20 в
    smoke) — ок для provenance?
11. Процесс: G7 (коммит до прогона — скрипт ещё НЕ коммичен, это следующий
    шаг), run_one.sh (flock + mem-гейт + тред-лимит) для полного прогона,
    артефакт ≠ stdout, mixed-script/hidden-unicode в скрипте и в доках
    (проверь: grep -nP «[а-я][a-zA-Z]{2,}|[\x{4e00}-\x{9fff}]»).

## Формат ответа
Файл: **docs/dynamic/T414_SCRIPT_REVIEW_R1.md** (имя с номером раунда —
ОБЯЗАТЕЛЬНО; не перепутай с T413_SCRIPT_REVIEW_R1.md).
Структура:
- Шапка: что ревьюится (путь + sha256[:16]), по какому ТЗ (v1.7), дата.
- `VERDICT: PASS|REVISE|FAIL` — в первой трети файла.
- Замечания по пунктам: MAJOR / MINOR / NIT, каждое с явкой на строку/функцию
  и с аргументом (не «похоже», а «строка N: <что>, почему это ошибка/не
  ошибка»). Чистое обосновывай проверкой (вычисли число).
- Финальный маркер в последнюю строку файла: `REVIEW_T414_R1_DONE`.
