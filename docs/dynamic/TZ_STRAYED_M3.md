# TZ STRAYED M3 — гейт CL6 (артефакт о себе, мёртвые ссылки карточек)

**Ревизия v1.0** (2026-11-29). Ранбук: `docs/dynamic/STRAYED_RUNBOOK.md`
(задача M3, табл. №28 — «гейт CL6 (артефакт о себе)»). Протокол: AGENTS.md.

## 0. Цель
Класс CL6: «артефакт, на который ссылается карточка strayed, не существует
или не говорит о себе». Скрипт по `docs/strayed_experiments.md` (47 записей)
извлекает ВСЕ ссылки вида `results/…` (пути артефактов) и для каждого
уникального пути проверяет: (i) существует ли файл на диске; (ii) содержит
ли он self-meta (JSON: хотя бы одно из полей верхнего уровня
`meta`/`sources`/`machine`/`provenance` — «артефакт о себе»; **params-only —
НЕ self-meta** (MINOR-3: params — про эксперимент, не про себя) — отдельный
список `params_only`).
Вывод — таблица + список **мёртвых ссылок** (файл не существует).
**Правки артефактов/карточек НЕ делаем** (решение заказчика, CL6-политика:
инструмент только фиксирует).
**Out of scope (MINOR-1):** M3-обозначение в `docs/strayed_experiments_TZ.md` §5
(«smoke-run: tools/gate_repro_smoke.py») не покрывается этим TZ — ранбук
2026-11-27 переопределил M3 как dead-links-аудит; smoke-инструмента в репо
нет (exec: `ls tools/gate_repro_smoke.py` → нет).

## 1. Входы (disk-only)
- `docs/strayed_experiments.md` — единственный источник ссылок.
- Извлечение ссылок: regex `results/[A-Za-z0-9_./-]+` по всему файлу;
  нормализация: хвостовые символы вне класса regex не попадают в match (декларация);
  объединить дубли; пути, оканчивающиеся `/` (каталог, напр. `results/e94/`),
  и существующие каталоги без слэша (NIT-2: isdir-чек) — статус `dir` (не
  ссылка на файл — в отдельный список, не мёртвые).
- **Цитатный контекст (MINOR-2, exec-подтверждено):** ссылки внутри цитат
  команд/контекстов «не существует» (напр. `results/jcache`, md-строка 1688,
  «`ls results/jcache` → каталога нет» — absence и есть суть карточки E-24)
  ПОПАДАЮТ в `dead_links` (инструмент механический) — ручная триажа
  заказчика по строкам md обязательна (сводка помечает ложные ссылки-ловушки).
- Обрезанные/неполные пути (напр. `results/exp28_` — prefix-ссылка в прозе):
  если точный файл не существует, но существует ≥1 файл с таким префиксом —
  статус `prefix` (не мёртвая; зафиксировать найденные); 0 файлов — мёртвая.
- JSON-чтение: только `*.json`; `*.pt`/`*.npz`/`*.md` — проверка
  существования только (self-meta N/A — статус `exists_nonjson` / `missing`).

## 2. Само-мета (self-meta, JSON)
- Верхний уровень dict: содержит ли КЛЮЧ из набора
  `{meta, sources, machine, provenance}` (капитализация точная; machine/
  provenance — само-провенанс, обоснованное расширение ранбука).
  **`params` НЕ маркер self-meta** (MINOR-3): params — про эксперимент, не
  про себя; JSON с ТОЛЬКО `params` (без meta/sources/machine/provenance) —
  отдельный список `params_only` (meta_fields дампится).
- `self_meta = true/false`; файл существует, но не dict/не парсится —
  `self_meta = "unparseable"` (не мёртвая, но в таблицу; если JSON-файл не
  парсится — это тоже finding «артефакт о себе» — в отдельный список
  `unparseable`).

## 3. Артефакт
`results/_audit_checks/m3_dead_links.json` (dump_json_atomic):
- `machine = "strayed_dead_links"`, `machine_subrevision = "r1"`;
- `source`: docs/strayed_experiments.md (sha256);
- `total_refs`: int (уникальных ссылок на файлы, без dir);
- `links`: list `{path, status: exists|missing|prefix|dir, exists: bool,
  self_meta: true|false|unparseable|"n/a", meta_fields: [..]}`;
- `dead_links`: list (status=missing) — **ключевой результат**;
- `no_self_meta`: list (exists, self_meta=false) — для заказчика;
- `params_only`: list (JSON с только `params` из meta_fields — MINOR-3);
- `unparseable`: list;
- `provenance`: script_path, script_sha256, git_commit, started_at/
  finished_at, duration_s, device "cpu (disk-only)".

## 4. Скрипт `experiments/_audit_checks/m3_strayed_dead_links.py`
- Только чтение; stdlib (re/json/os/hashlib/subprocess) +
  tools/artifact_io.dump_json_atomic; без numpy/torch; ≤150 строк.
- CLI: `--source PATH --out PATH --root PATH` (дефолты — canonical).
- RC=0 всегда (отчёт, не гейт-блочер); findings — в JSON/сводку.

## 5. Запуск (официальный)
`./run_one.sh m3_dead_links "python3 experiments/trackio_run.py
strayed_dead_links_r1 --rev r1 --seed 0 --device cpu --model none --
.venv/bin/python experiments/_audit_checks/m3_strayed_dead_links.py"`
Run name без expNN — допущение для гейт-инструмента (прецедент M1, TZ §6).

## 6. Сводка `docs/dynamic/STRAYED_M3_RESULT.md`
- Вердикт: `dead_links_{N}_{M_no_self_meta}`;
- Таблица: dead_links (path → карточка-ссылка, строка md); no_self_meta;
  unparseable; prefix/dir — списком;
- **Строки для заказчика**: карточки, требующие правки (path в md: строка),
  + артефакты без self-meta (CL6 — добавить meta/provenance — заказчик);
- Провенанс + git-блок; маркер `M3_DONE` в конце.

## 7. Приёмка
1. `m3_dead_links.json` на диске; machine r1; все поля §3.
2. `total_refs` = уникальных путей (exec: grep | sort -u сверка).
3. Spot-check: 3 ссылки из `links` — ПЕРВЫЕ 3 в сортированном порядке (сид
   зафиксирован, NIT-3 — воспроизводимо) — existence/self_meta пересчитать
   вручную; + каждая `dead_link` — `ls` (не существует, exec).
4. Скрипт: CJK-гейт; без numpy/torch; ≤150 строк; dump_json_atomic.
5. Канон не тронут (docs/strayed_experiments.md — только чтение;
   git status — чистый).
6. Trackio-run `strayed_dead_links_r1` (status ok, revision r1, script_sha,
   model none).

## 8. Запреты
- Не править ни карточки, ни артефакты (только фиксировать).
- Не лезть в кэши (jcache/npz — проверка существования только, по ссылкам).
- Сомнение в интерпретации ссылки (prefix/dir/обрезка) → статус по §1,
  запись в сводку, не «как-нибудь».
