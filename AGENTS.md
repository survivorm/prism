# Project rules (эксперименты prism)

**Роутер (расщепление 17.12, Запрос 23).** Каждое правило живёт ровно в одном
файле — два источника правил неизбежно расходятся, и расходятся молча. Здесь
только указатели «задача → файл» + правила, обязательные всегда (полный текст —
по ссылке). Полная версия до расщепления — в git-истории
(`git log --follow AGENTS.md`; последний коммит с полным текстом: 4d892e52).

## Задача → файл

| Фаза | Файл |
|---|---|
| Пишешь ТЗ / пре-рег | `docs/RULES_TZ.md` (индекс правил, обязывающих на этой фазе) |
| Пишешь экспериментальный код (само-аудит чек-лист), локальные прогоны, trackio | `docs/RULES_EXPERIMENT.md` |
| Ревьюишь код, интерпретируешь и публикуешь результаты | `docs/RULES_REVIEW.md` |
| Делегируешь субагенту (вкл. «вертолёт», headless-воркеры) | `docs/RULES_SUBAGENTS.md` |
| Работа с ядром `prism/` | `docs/RULES_CORE.md` (+ карта ядра `prism/review.md`) |
| Git, коммиты, артефакты, гигиена доков, терминология | `docs/RULES_GIT.md` |

## Всегда (полный текст — по ссылке)

1. **Число — извлечённое из артефакта, а не припомненное**; рядом с любым числом
   в доке — источник `артефакт:ключ` (`docs/RULES_EXPERIMENT.md`, пункт 11b).
2. **Нет статуса = нет числа**: утверждение валидно при ≥3 ортогональных
   каналах (`docs/RULES_REVIEW.md`, Р-ПРАВИЛО).
3. **Вопрос закрывается только как** `ANSWER_YES` / `ANSWER_NO` /
   `UNANSWERABLE`; `NOT_RESOLVED` = долг с `next_step` + `budget`
   (`docs/RULES_REVIEW.md`, Q-CLOSURE).
4. **Ревью существует только как файл на диске**: перед правками по замечаниям
   `sha256sum` файла + наличие `VERDICT: PASS|REVISE|FAIL` + финального маркера
   (`docs/RULES_EXPERIMENT.md`, пункт 8).
5. **Единица наблюдения — «документ»**, сленг запрещён в коде, комментариях,
   печати, артефактах (`docs/RULES_GIT.md`, Терминология).
6. **Сначала коммит, потом прогон** (G7) — иначе `git_commit` ссылается в
   никуда (`docs/RULES_GIT.md`).
7. **До любого запуска — суммарная смета RAM** (`free` + `ps --sort=-rss` по
   ВСЕМ резидентам), а не только своя (`docs/RULES_EXPERIMENT.md`, пункт 12).

## SYCL-библиотека (sycl_prism/ — прибор на iGPU: gemm/eigjac/eigtop/eigbot/svd_top)
- Где/что: `sycl_prism/` — C ABI (`src/prism_sycl.cpp`) + python (`py/prism_sycl.py`, ctypes);
  сборка `cd sycl_prism/build && make` (icpx -fsycl); устройство — iGPU (Level-Zero):
  `LD_LIBRARY_PATH` обязан включать `/opt/intel/oneapi/2026.0/lib` (иначе «No device»).
- Тесты: `cd sycl_prism && python -m pytest py/test_new_ops.py -q` (без GPU — автоскип, DEVICE_OK-guard).
- Диспетчер: `PRISM_BACKEND=cpu|sycl` (дефолт cpu) + `prism/backend.py` — AT2c: `B.matmul/B.eigh/B.svd_top`
  (один вызов в обоих режимах).
