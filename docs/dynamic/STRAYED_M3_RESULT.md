# STRAYED M3 — результат (гейт CL6: мёртвые ссылки стрейд-карточек)

Machine: **strayed_dead_links r1** — disk-only отчёт-инструмент (RC=0 всегда).
Артефакт: `results/_audit_checks/m3_dead_links.json`. Trackio-run:
`strayed_dead_links_r1` (ok, rc 0, model none; run name без expNN — допущение
для гейт-инструмента, прецедент M1, TZ §5).

## Вердикт: `dead_links_1_49_no_self_meta`

- **Скоуп:** `docs/strayed_experiments.md` (47 записей) — 74 уникальные
  ссылки `results/…` (94 сырых); 73 file-refs (1 dir-ссылка
  `results/e94/` — в `dir_refs`, не мёртвые).
- **Существует:** 68 (63 .json + 5 nonjson: .pt×2, .md, .gz×2); **prefix-ссылок: 4**
  (`results/exp28_`, `results/exp29_`, `results/exp39b_kappa_`,
  `results/exp39m/exp39m_flat_ptq_` — точного файла нет, файлы с префиксом
  есть — не мёртвые, зафиксированы); **missing: 1**.
- **Ключевой результат — мёртвая ссылка (1):** `results/jcache` (md-строка
  1688). **Ложная ссылка-ловушка (MINOR-2):** это цитата команды в карточке
  E-24 — «`ls results/jcache` → каталога нет» — absence и есть суть карточки
  (скрипт-заглушка E-24 не создал кэш-машинерии). Инструмент механический —
  фиксирует; ручная триажа заказчика по строкам md обязательна. Реального
  «артефакт ссылается на несуществующий файл» — **0**.
- **Self-meta (CL6 «артефакт о себе»)**: из 63 .json: self_meta=true 14
  (meta/sources/machine/provenance); **no_self_meta: 27**; **params_only: 22**
  (MINOR-3: params — про эксперимент, не про себя — отдельный список, НЕ
  self-meta). Итого без self-meta: 49/63 (78%). unparseable: 0.
- **Примечание:** артефакты итерации 2 (`results/_audit_checks/*` — b1..m3,
  a4, c8, q1…) — с provenance (self_meta); no_self_meta — в основном
  артефакты v1-эры (до итерации 2).

## Таблица для заказчика (правки — заказчик, CL6-политика)
1. **Карточки:** правок не требуется — единственная «мёртвая» ссылка
   (`results/jcache`, E-24:1688) — осознанная цитата absence.
2. **CL6-кандидаты (arтефакты без self-meta, 49):** 27 no_self_meta +
   22 params_only — полный список в артефакте (`no_self_meta`, `params_only`).
   Если CL6-политика «артефакт обязан говорить о себе» — заказчик решает,
   какие из 49 доводят до provenance (механик: добавить `provenance`-блок).
3. **Prefix-ссылки (4):** в прозе карточек неполные пути (`results/exp28_` и
   т.д.) — если нужна точность ссылок — заказчик дополняет.

## Spot-checks (TZ §7.3, сид = первые 3 в сортированном порядке, NIT-3)
- `results/_audit_checks/audit_checks.json` — exists; keys: meta/checks/
  duration_s → self_meta **True** (meta) ✓ совпадает с артефактом.
- `results/_audit_checks/e45b_blocknull.json` — exists; keys: acf/audit/
  block_original/degeneracy/experiment/n_perm/null_calibration/per_block —
  нет meta/sources/machine/provenance → self_meta **False** ✓.
- `results/_audit_checks/null_registry.json` — exists; keys: registry/machine/
  machine_subrevision/… → self_meta **True** (machine) ✓.
- Dead link: `ls results/jcache` → No such file or directory ✓ (md:1688).

## Провенанс
- script_path: experiments/_audit_checks/m3_strayed_dead_links.py
- script_sha256: 2bae8591e4e0c94e41e6378791a9e8aef12736e4bbc04a706e4fa09677f66db4
- source (md) sha256: в артефакте (`provenance.source_sha256`)
- git_commit: a65af05 (на момент прогона)
- started/finished: 2026-11-29T22:32:25+0300 / 2026-11-29T22:32:26+0300 (0.7s;
  trackio started 22:32:23 — инициализация обёртки до t0 скрипта)
- trackio: strayed_dead_links_r1 (status ok, rc 0, model none);
  log_md5: trackio log_md5=null

## Отчёт о диффе (runbook п.10)
Канон (paper/ref-exp/strayed_experiments/strayed_TZ) не тронут. Свои файлы:
`experiments/_audit_checks/m3_strayed_dead_links.py`,
`results/_audit_checks/m3_dead_links.json`, эта сводка,
TZ + ревью-файлы (docs/dynamic/TZ_STRAYED_M3*).

M3_DONE
