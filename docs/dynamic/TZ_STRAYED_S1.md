# TZ STRAYED S1 — пол метрики моста (self-bridge), юнит = документ

> **Ревизия v3.1** (28.11): NIT-1 внешнего ревью артефакта
> (`docs/dynamic/S1_artifact_review.md`, VERDICT: PASS) — §5: имя артефакта сверено с диском
> (`s1_self_bridge.json` — исполненное имя; `s1_self_bridge_floor.json` в тексте v3 — опечатка,
> стор не перепускается).
> **Ревизия v3** (27.11): закрыты NIT-R2-1..4 из DELTA-ревью R2
> (`docs/dynamic/TZ_STRAYED_S1_REVIEW_R2.md`, VERDICT: PASS).
> Задача №2 очереди `docs/dynamic/STRAYED_RUNBOOK.md`. Закрывает **E-2** (минимумы 0.55–0.99,
> в runbook — 0.67–0.99, как «расстояние до пола») и **E-16b** (0.603→0.921). Само-достаточная спека (у исполнителя нет
> памяти сессии). Числа — только из артефакта. **Вход S1B** (плечи/веса): если S1B verdict =
> `weight_path_dead` — пол интерпретируется как **невзвешенный** (uniform) self-bridge.

## 0. Вопрос и цель
Bridge-метрика (E-2: 0.55–0.99; в runbook — 0.67–0.99; E-16b: 0.603→0.921) интерпретировалась
как «расстояние до пола».
S1 находит **пол** — значение self-bridge (модель→себя, **разные сэмплы**, тот же слой, тот же `E`):
свойство-нуль «насколько похож Якобиан той же модели в разных точках». Если пол (self-bridge bridge)
≥ 0.5 — динамический диапазон метрики сжат и интерпретация E-2/E-16b меняется.

## 1. Данные (проверено; точные пути)
- **Одна модель** `Qwen/Qwen3.5-0.8B`; эмбеддинги `E` (V=248320, D=1024), rank 1024:
  `~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B` (`embed_tokens.weight`).
- **jcache exp27b** по слоям **6/12/18/22/23** (19 исключён по runbook):
  `/data/prism_kernels/exp27b/results/exp27b_jcache_L{6,12,18,22,23}.pt`.
- Структура: **4096 позиций = 4 домена × 8 документов × 128 сэмплов (t)**;
  `JR[(dom,doc,t)]` = `(128, 1024)`; `P128[(dom,doc,t)]` = `(128,)`; `D=1024`,
  **n_docs_per_domain=8** (документов/домен), **n_docs=32** (т-сэмплов/документ = 128). **прогрев по сэмплам есть** (J считается per-t с контекстом
  — условие STOP не срабатывает).
- **Пулы пер-доменные (критично для пар):** `pool_fp` различается по доменам
  (`exp27b_pool_ids_L23.pt`: ids[dom] — 128 токен-ИД домена); `U128` = **индексы** в пул домена,
  НЕ глобальные токены. ⇒ **строка k = один и тот же токен только в пределах одного домена**.
  Кросс-доменные построчные пары **невалидны** (строка = разные токены) — исключаются (§3).
- **Эталон S1B (вход):** `results/_audit_checks/s1b_weight_path.json` → `verdict`.
  `primary_arm` **выводится из verdict по правилу §2** (alive→weighted, dead→uniform) —
  не читается из S1B (поля нет в спеке S1B). Если файла S1B нет — **STOP** (S1 выполняется
  после S1B).

## 2. Метрика (self-bridge, E_L=E_S=E)
`jacobian_gap(J_L=J[t1], J_S=J[t2], E, E, probs=P128[t1])`, `t1≠t2`. При rank(E)=1024:
`J_S_target = J[t1] @ P`, `P=(E^T E)@pinv(E^T E)` в **fp64** (assert `‖P−I‖_max<1e-9`;
тот же контроль, что в TZ S1B, §2/§9).
- Построчный `cos_k = cosine_similarity(J[t2][k], J_S_target[k])` (fp64), `mask` на нулевые нормы,
  `w=P128[t1][mask]/Σ`, `gap(t1,t2)=Σ_k w_k(1−cos_k)`.
- **`bridge(t1,t2) = 1 − gap`** (bridge = взвешенный cos, higher=better — как в E-2/E-16b).
- **Два варианта весов (оба считать всегда):** `weighted` (w из `P128[t1]`) — базовый вариант,
  и `uniform` (w=1/K, `gap=mean(1−cos_k)`) — контрольный. Основной для пола = `weighted`, если
  S1B verdict = `weight_path_alive`, иначе `uniform` (флаг в артефакт; runbook S1B: мёртвый
  путь ⇒ веса не несут сигнал).
- **Сверка:** на ≥5 пар сравнить `weighted` с официальной `jacobian_gap` (fp32),
  `|diff|<1e-5` (иначе STOP).
- **Эффективность:** per (домен, документ, слой, токен-индекс k) — матрица `J_k` (128×1024,
  строки = t): Грамиан `G_k = J_k @ J_kᵀ` (128×128 по t),
  `cos_k(t1,t2) = G_k[t1,t2]/(√G_k[t1,t1]·√G_k[t2,t2])` — быстро (BLAS). Кросс-документный
  cos (в пределах домена): `J_k(d1)ᵀ @ J_k(d2)` (128×128 на пару документов).

## 3. Два варианта пар (раздельно; только внутри домена)
Для каждого слоя L ∈ {6,12,18,22,23} и **каждого домена** (4):
- **`same_doc`** («разные сэмплы одного документа»): пары `(t1,t2)`, `t1≠t2`, **тот же**
  `(dom,doc)`. Все упорядоченные пары (t1 — large, t2 — small; веса из `P128[t1]`).
  128×127 пар/документ (N=128 t-сэмплов (позиций) на документ; runbook «N≥8» закрыт 128 t-позициями).
- **`diff_doc`** («разные документы»): пары `(t1,t2)` из **разных** документов **того же
  домена** (строка k = один и тот же токен — §1). 8×7 упорядоченных пар документов × 128×128
  пар позиций = **917 504** пары/слой/домен (авторитетный счётчик — `n_pairs` из артефакта).
- **Кросс-доменные пары — исключены** (пулы пер-доменные, строка = разные токены →
  построчное сравнение невалидно). Зафиксировано в артефакте `scope`.

## 4. Агрегация, пол, bootstrap
- **Пол (floor) = медиана `bridge` по парам** (per слой, per вариант; вариант — основной
  weighted/uniform по S1B, §2). Публиковать также `gap` = 1−floor (для соответствия
  «jacobian_gap model→itself») и оба варианта весов (weighted/uniform) в артефакте.
- **Юнит бутстрапа = документ** (32 юнита; **не** сырая пара) — по runbook. **2000** ресэмплов
  документов с заменой, явный `seed`; CI = 2.5/97.5 перцентили ресэмплированных медиан.
  (Сэмплы внутри документа коррелированы — документ = независимый юнит.)
- `n_docs`, `n_pairs` (per слой/вариант) — в артефакт.

## 5. Артефакт — `results/_audit_checks/s1_self_bridge.json`
Только `tools/artifact_io.dump_json_atomic` (`allow_nan=False`). Схема:
```
meta: {script_sha256, seed, n_boot, sources: [5 jcache-путей + E-путь], model, D,
       scope: "только внутри домена (пулы пер-доменные; кросс-доменные строки = разные токены)",
       s1b_verdict: "weight_path_alive|dead", primary_arm: "weighted|uniform",
       identity: {p_max_abs_diff, passed}, crosscheck: {n_pos, max_abs_diff_vs_jacobian_gap},
       started_at, finished_at, status, git_head}
floor:   # per слой (6/12/18/22/23), агрегат по 4 доменам
  L6:  {same_doc: {bridge_median, gap_median, ci95_bridge, n_pairs, n_docs},
        diff_doc: {bridge_median, gap_median, ci95_bridge, n_pairs, n_docs}}
  ... L12, L18, L22, L23
by_domain: {per слой: {wiki: {same_doc, diff_doc}, math: {...}, code: {...}, chat: {...}}}  # детали
verdict_floor: "floor_ge_0.5" | "floor_lt_0.5"   # max over layers/variants of bridge_median
weights: {L6: {weighted: {same_doc_median, diff_doc_median},
               uniform: {same_doc_median, diff_doc_median}},
          ... L12, L18, L22, L23}   # оба варианта, per слой
null_registry_refs: ["N2"]   # 1/sqrt(D)=0.03125 — пол ПОСТРОЧНОГО (векторного) косинуса
null_note: "runbook ссылался на N1 (матричный косинус F=1/sqrt(r_eff*(K+D-r_eff))); метрика
            jacobian_gap — ПОСТРОЧНАЯ (per-token) взвешенная, поэтому корректный нуль = N2;
            расхождение с runbook зафиксировано для заказчика"
```

## 6. Сводка — `docs/dynamic/STRAYED_S1_RESULT.md`
- Пол per слой/вариант с CI (**только из артефакта**).
- **Если floor ≥ 0.5** (любой слой/вариант) — явно: **«смена интерпретации E-2/E-16b»** +
  какие именно числа E-2 (0.67–0.99) / E-16b (0.603→0.921) теперь читаются относительно пола.
- Строка с `id` нуля: `N2` (и note про N1 из runbook).
- Если S1B = `weight_path_dead` — флаг «пол = uniform (невзвешенный)».
- `git diff --numstat`; **последняя строка: `S1_DONE`**.

## 7. Приёмка
- Пол объявлен числом с CI per слой/вариант; `n_docs`/`n_pairs` в артефакте.
- `identity.passed=true`; `crosscheck.max_abs_diff<1e-5`.
- Сводка со ссылкой на N2 (+note N1); если floor≥0.5 — явная «смена интерпретации».
- CJK-гейт по своим файлам → пусто.

## 8. STOP
- Нет файла S1B (`results/_audit_checks/s1b_weight_path.json`) → STOP (S1 после S1B).
- Нет прогрева по сэмплам в кэше (J не per-t) → STOP, описать, что есть. (Проверено: есть.)
- `identity.passed=false` / `crosscheck≥1e-5` → STOP.
- NaN/inf → STOP.
- Сомнение в постановке → STOP (не «досчитывать на глаз»).

## 9. Жёсткие правила (runbook §0)
- **Не править канон**; воркер: скрипт `experiments/_audit_checks/s1_self_bridge.py`,
  артефакт `results/_audit_checks/`, сводка `docs/dynamic/STRAYED_S1_RESULT.md`.
- Только `dump_json_atomic`; numpy→`float()`/`int()`; числа из артефакта; assert на источник.
- Стор не перепускается. Долгие прогоны — `setsid nohup ./run_one.sh … &`.
- Маркер `S1_DONE` в конце вывода и сводки. RC=0 без маркера = не выполнено.

## 10. Запуск
- `setsid nohup ./run_one.sh s1_self_bridge '.venv/bin/python experiments/_audit_checks/s1_self_bridge.py' &`
  (реанализ, trackio не обязателен; лог `/tmp/s1_self_bridge.log`).
- Ожидаемое время: ~2–5 мин (загрузка 5 кэшей ≈11 GB + Грамианы). Память: пик ≈13–15 GB
  (**гейт run_one.sh avail≥10 GB; если avail<15 GB — запускать по одному слою/документу
  или ждать**, не урезать N).
- **После S1B** (использует verdict S1B) и **не параллельно с CPU-прогоном S1B** (одна
  CPU-задача за раз).
