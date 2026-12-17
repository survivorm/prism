# prism/ — карта ядра: какие файлы за что отвечают

Файл обязан прочитаться **до** написания новой функции. Если нужное здесь есть — берёшь
отсюда; если нет — добавляешь сюда (и дописываешь строку в §Д), а не копируешь в скрипт.
Правило продвижения повторяющегося кода в ядро — `AGENTS.md` («повторяемое уносится в ядро»).

Замер adoption сделан 2026-12-16, перемерен 2026-12-17 (числа карты — на дату перемера), команда:
`grep -rlE "prism\.<mod>([^a-zA-Z0-9_]|$)|from prism import .*<mod>" --include='*.py' experiments/ tools/ | wc -l`
(счёт файлов, не вызовов; `import prism` без обращения к символу не считается — определение в
`docs/TZ_PRISMCORE_STATS_KERNEL.md` §0.1). Граница после `<mod>` обязательна: без неё
`prism.cache` схлопывает `cache_io` (сырой подсчёт `cache` = 10, реальные импортеры
`cache.py` = 4). Raw-совпадения в фикстурах `tools/gate_core_import.py` — не вызовы
(для `explog` сырой = 13, реальные вызывающие = 12). Torch-флаг: модуль тянет `torch`,
значит не едет в лёгкий бандл.

## А. Маршрут «хочу → иди»

| Хочу | Куда | Зовут | Зависит |
|---|---|---|---|
| написать лог/провенанс прогона | `explog.py` (класс `ExpLog`) | 12 | pure |
| сохранить артефакт (NaN→ошибка, атомарно) | `json_utils.py` (`dump`) | 10 | pure |
| нули, перестановки, CI, пороги, floor | `nulls_and_stats.py`, `permutation.py`, `noise.py` | 17 / **0** / **0** | pure / pure / torch |
| тождества и само-тесты операторов | `invariants.py` (`INVARIANTS`, `run_invariants(seed)`) | 1 | pure+scipy (lazy `scipy.linalg.expm`, строка 116) |
| диспетчер CPU↔iGPU (matmul/eigh/svd_top) | `backend.py` (`PRISM_BACKEND`) | **0** | torch |
| загрузка данных, токенизация, layer mapping | `calibration.py` | 71 | torch |
| сам Якобиан | `jacobian.py` | 53 | torch |
| gauge-оператор `P(p)=diag(p)−ppᵀ`, его алгебра | `p_algebra.py` | 1 | pure |
| доли оператора, две нули-редукции, `c`, `s`, `O1` | `operator_checks.py` | 1 | pure |
| метрики по уже посчитанным J/Gramian'ам | `spectral.py` | 5 | torch |
| порезать J в `UΣVᵀ` + метаданные | `svd_bundle.py` | **0** | pure |
| перенос между ортонормированными базисами | `transport.py` (Procrustes) | 1 | pure+scipy (`scipy.linalg.logm`, `scipy.optimize.linear_sum_assignment`) |
| мост через словарь, loss | `bridge.py` | 22 | torch |
| ESG (чувствительность в tok'ен-пространстве) | `esg.py` | 8 | torch |
| канонический оценщик серии AT | `field.py` (гейт G1′) | 1 | pure |
| правки модели (`EditSpec`) | `interventions.py` | 4 | torch |
| числа в документах ↔ артефакт (гейт G8) | `docs_number_gate.py` | 1 | pure |
| кэш целей/промежутков, Kaggle-mount | `cache.py`, `cache_io.py` | 4 / 6 | torch / pure |
| правила выбора слоёв | `layer_selection.py` | 2 | pure |
| голономия, топология, кинетический SVD | `holonomy.py`, `topology.py`, `kinetic.py` | 4 / **0** / 2 | torch / pure / pure |
| структурные примитивы L23-gauge (`M_K`, `û_t^⊥`, `w = αû + βv⊥`) | `jstruct.py` | 6 | torch |
| атомарный dump JSON-артефакта | `artifact_io.py` (`dump_json_atomic`) | 7 (raw = 8, из них shim `tools/artifact_io.py`) | pure |
| leave-one-prompt-out проекционная машина | `lopo.py` | 3 | pure |
| `ChannelTag` — паспорт результата (ТЗ E40_math_core §II.1) | `tag.py` | 1 | pure |
| per-layer bridge-loss heatmaps | `diagnostics.py` | 1 | torch+matplotlib |
| L23 readout-J factorization (общее для E-38h/i) | `exp38_hi_common.py` | 2 | torch |
| оценщик дозы u = h_Q − h_F: `Bias`/`Diag`/`RankK`/`DenseRidge` (+`fit_dense`/`solve_spd`/`dense_apply`), dose-subtraction repair линии E16s | `dose.py` (документ-происхождение: TZ SB9 §7 «Ядро», 17.12) | 1 (машина SB9 r2; known-answer тесты `tests/test_dose.py`) | torch (не в лёгком бандле) |

## Б. Уровень употребления (то, что решает, а не наличие)

Из 35 модулей (замер 16.12 — 33; в тот же день после замера добавлены `lopo.py`,
commit 24641c3f, и `artifact_io.py`, commit 95f318aa): **9 с нулём вызывающих**,
15 вызываются 1–4 раза, ≥5 — 11.
Полностью с нулём (`prism/…`, зовут 0): `backend`, `behavior`, `cheap_invariants`, `noise`,
`permutation`, `pipeline`, `profiles`, `svd_bundle`, `topology`.

Числа по верху: `calibration` 71, `jacobian` 53, `bridge` 22, `nulls_and_stats` 17,
`explog` 12, `json_utils` 10, `esg` 8, `artifact_io` 7, `jstruct` 6, `cache_io` 6, `spectral` 5.
Torch-зависимых модулей 14 из 35 (`lopo` и `artifact_io` — без torch). Scipy тянут 3 —
по §Д они **не входят в лёгкий бандл** (Kaggle/TPU, CPU-only статистика): `behavior`
(`scipy.stats.spearmanr`), `transport` (`scipy.linalg.logm`, `scipy.optimize.linear_sum_assignment`),
`invariants` (`scipy.linalg.expm`, lazy). Без torch И без scipy — 18 из 35: только они
реально едут в лёгкий бандл.

## В. Известные дефекты ядра (замерено, а не «на глаз устарело»)

**В1. (закрыто 17.12, Запрос 22) `permutation.py::generate_null` — до-фиксовая
семантика ленты случайных чисел.** Перестановка `b` теперь тянется из СВОЕЙ ленты
`np.random.default_rng(seed + b)` — перестановка `b` не зависит от перестановок `0..b−1`
(формула TZ §14.5 п.4 r5.2/ревью A2, из `experiments/_audit_checks/sb6_damage_map.py:296-304`;
API не изменилось — `seed` теперь база расписания). Known-answer закреплён в
`tests/test_permutation.py::test_generate_null_independent_stream_schedule`: строка `b` ==
статистика по знакам из `default_rng(seed+b)` (полный вектор — свёртка по сумме схлопала бы
16 паттернов знаков в 5 значений) + мутационная половина: старая одноленточная схема
НЕ воспроизводит строки `1..B−1` (строка 0 идентична в обеих схемах — первые
четыре числа `default_rng(seed)`; замер мутации: 95/100 строк расходятся с расписанием). История
дефекта: все `B` перестановок тянулись из одной ленты: `rng = np.random.default_rng(seed)`
(`permutation.py:160` до фикса), поэтому перестановка `k` зависела от `0..k−1`. Ровно этот
дефект зафиксирован и починен в скриптах: `experiments/_audit_checks/sb6_damage_map.py:296-303`
(«r5.1: одна лента `default_rng(20261207)` — перестановка k зависела от перестановок
0..k−1», починка по TZ §14.5 п.4 r5.2/ревью A2: лента `seed_base + k` на каждую
перестановку). Вызывающих у ядровой функции = 0 (§Б), поэтому опубликованные артефакты
не зависят от старой семантики; вывод о том, что неиспользуемое ядро стагнирует быстрее
скриптов, остаётся в силе.
Не путать семантику нулей: `generate_null` — парный обмен меток (coin flip), рукописный —
перестановка строк `X`. Это разные нули; `drop-in` не предполагается, но свойство независимости
ленты обязано быть в обоих.

**В2. Нулевой adoption у `noise.py`, `profiles.py`, `svd_bundle.py`, `topology.py`, `backend.py`**
при том, что `backend` — заявленный единый вход в CPU↔iGPU-алгебру (AT2c). Причина «почему не
зовут» по каждому не измерена; правдоподобная (не проверено) — отсутствие маршрута: модуль
есть, но в него некуда посмотреть, кроме кода; этот файл — попытка закрыть именно это.

**В3. (закрыто 16.12) `dump_json_atomic` перенесён в ядро.** Commit 95f318aa
(16.12 17:26, через 27 минут после коммита карты): реализация — `prism/artifact_io.py`
(33 строки), `tools/artifact_io.py` стал тонким shim (17 строк,
`from prism.artifact_io import dump_json_atomic`; оба стиля импорта работают, поведение
байт-в-байт — на эти байты опираются опубликованные артефакты). Импортеры не тронуты:
174 = сейчас 97 `from tools.artifact_io import …` + 77 `from artifact_io import …`
(в замере 16.12 было 96/78 — один файл сменил стиль). Новые скрипты импортируют ядро
напрямую: `from prism.artifact_io import dump_json_atomic` (4 E16s-скрипта).

## Г. Правила, которые делают карту живой

1. **Повторяемое — в ядро.** Одна и та же логика во **втором** скрипте = перенос в `prism/`
   в том же коммите, а не третий экземпляр. Замер 17.12: `spearman` из ядра (явно
   импортируют `spearman` из `prism.nulls_and_stats`) зовут 9 файлов; свою `def *spear*(`
   имеют 34; свои `def *bootstrap*(` — 13 файлов (14 строк) против 10 файлов, зовущих
   `paired_bootstrap` (17 строк вызовов). Замер 16.12 давал 12/35/38/10; «38»
   (рукописный бутстрап) не воспроизведено ни одним определением (def-подсчёт = 13,
   упоминания bootstrap = 123) — заменено на def-подсчёт.
2. **В ядро — с известным ответом.** Каждая переносимая функция получает known-answer-кейс и
   мутационную пару (подмена константы обязана менять результат). Реестр уже есть:
   `invariants.py::INVARIANTS`, вход — `run_invariants(seed)`; новые проверки добавляются туда,
   а не в хвост эксперимента.
3. **Опубликовавший артефакт скрипт не правится** (п.10 AGENTS): перенос — в новую ревизию,
   иначе `script_sha` перестаёт восстанавливаться из git.
4. **Новый экспериментальный скрипт обязан импортировать `prism`** (гейт в `tools/gate_all.sh`,
   скоуп — файлы, изменённые после даты внедрения; известные нарушения — в allowlist с
   причиной; allowlist только уменьшается).

## Д. Если нужной функции здесь нет

Добавить в `prism/` (не в скрипт): чистые функции без путей и модели; зависимость от `scipy`
разрешена решением оператора 2026-12-16, но модуль с `scipy` помечать в §Б как не входящий в
лёгкий бандл. Обязательны: docstring с источником (ТЗ/§), known-answer-кейс с ответом,
зафиксированным до данных, строка в этой карте. Дальше — перенос вызывающих мест; старые
опубликовавшие скрипты остаются как есть.
