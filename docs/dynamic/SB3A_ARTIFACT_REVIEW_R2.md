# Внешнее ревью R2 — АРТЕФАКТ SB3a: верификация 3 MINOR-фиксов R1 (SB3A_ARTIFACT_REVIEW_R2)

Ревьюер: тот же (автор R1). Перепуск `--analyze` (диск-онли) на финальном коде. Краткая проверка.

## Прочитано (sha256 сверены)

| файл | sha256 | статус |
|---|---|---|
| `results/E16s/sb3a_layers.json` (новый финал) | `c628e00f7460aee3136a0eadb42c77fe4780dffda4fd0069c32121db3a33fd8f` | совпадает с заданием; `status: ok`, маркер `E16S_SB3A_DONE` в JSON и в логе |
| `experiments/e16/e16s_sb3a_layers.py` (финальный код) | `f8bd7fee44659e3fc3ceb86a2c2e167721ed626302ba3b72248eedf5dae78dbb` | совпадает с заданием |
| `/tmp/sb3a_layers_prev.json` (копия R1-артефакта) | `65f86508cc3c4e1a11073f09d07ad0fad5d01e77ce670138d673231c4ffda8aa` | совпадает с `65f86508…` из R1 |
| `logs/E16s/e16s_sb3a_layers_r1.log` (346 строк) | — | финальный сегмент 01:37:30–01:42:30, `E16S_SB3A_DONE`, `rc=0` |
| `.trackio/prism.db` (48 МБ; `trackio.db` — 0 байт) | — | читается, см. [ЗАКРЫТ 1] |
| `results/E16s/sb3a_selfcheck_r1.json` | — | `status: ok`, `finished_at 01:37:22` (до финального прогона) |

## VERDICT: PASS

## [ЗАКРЫТ 1] — MINOR 1 (trackio_run)

`manifest.trackio_run = "exp111_e16s_sb3a_layers_r1_analyze"` — теперь указывает на фактический
ок-ран (в R1 было `exp111_e16s_sb3a_layers_r1`, под которым 4 `--all`-конфига, все crash). В
trackio DB (`prism.db`): у этого имени 4 конфига (поведение 0.45.1 при повторном init), последний
— `script_sha=f8bd7fee…`, `started_at=2026-12-04T01:37:30.254792`, `store_sha256_at_start=e0bc8a39…`;
его финальная точка: `{"status":"ok","t":298.6,"t_s":296.4,"finished_at":"2026-12-04T01:42:30.521492","deviations":[]}`.
Читатель, шедший по манифесту, теперь находит ok-ран; stage-точки финала (`grams` @1.4,
`profile` @2.3) в этом же ране. Закрыто.

## [ЗАКРЫТ 2] — MINOR 2 (started_at)

`meta.started_at = 2026-12-04T01:37:30.254654` — старт прогона (main): строка `[01:37:30] start:`
в канон-логе, trackio-config `started_at` на 0.14 мс позже (тот же момент, init после start).
`finished_at − started_at = 298.04 s`, `t_s = 296.4` — Δ = 1.64 s (в пределах «несколько с»);
`t_s` считается от старта profile-этапа (лог `stage profile` 01:37:34; точка-финал 01:42:30.702
минус 296.4 = 01:37:34.30 — совпадает). Сдвиг R1 (0.5 s, момент вызова analyze) устранён:
started_at теперь = main, а не analyze. Закрыто.

## [ЗАКРЫТ 3] — stage в канон-логе

`logs/E16s/e16s_sb3a_layers_r1.log` (канон, не /tmp-дубль) несёт в финальном сегменте:
`[01:37:33] stage grams` и `[01:37:34] stage profile`. Закрыто.

## [ЧИСЛА]

Пофольдовый diff нового (c628e00f) против `/tmp/sb3a_layers_prev.json` (65f86508):
`layers, candidates, gates, checks, diagnostics, maps, claim` — **ТОЧНО идентичны** (disk-only
детерминизм подтверждён). Различия только там, где обязаны быть при перепуске:
`meta.{started_at, finished_at, t_s, script_sha, script_sha_start}` и
`manifest.{log_md5, trackio_run}`.

Пересчёт тождеств из пофолдовых SSE нового артефакта:
1. `rescue_disk(l=1) = 1 − Σsse_loo/Σsse_identity` = 0.5787179832475131: |Δ| = **0.0**.
2. `r2_loo(l=24) = 1 − Σsse_loo/(rms_F²·n_pos·1024)` = 0.9241305024980639: |Δ| = **0.0**.
Оба ≤ 1e-9. (Кросс-чек: Σsse_identity(l=24)/sst = rel_gap = 0.12035029738410413, Δ ≤ 1e-15.)

## [ПРОВЕНАНС]

- `script_sha == script_sha_start == f8bd7fee…` == файл на диске (код не менялся во время прогона;
  в логе `[01:37:30] start: … script_sha_start=f8bd7fee44659e3f…`).
- `tz_sha256 = f574e0acb51939f8b7c5fb65ad7c8c381155743484619f544d4ae5d6bea4cee9` ==
  `docs/TZ_E16S_SB3A.md` на диске (TZ r4).
- `manifest.log_md5 = 19873f771cb1dc65e5ede5bfa6d5454e` — **пересчитан**: md5 префикса канон-лога
  до строки «артефакт:» (включая newline строки «карта l=24», 01:42:28) = ровно `19873f77…`.
- `store.sha256 = e0bc8a39aec40cf13d1dee2aac3cefe78ffb638070f163e7c15044683bfca01f` ==
  `/data/e16s_sb3a/sb3a_layers.pt` (3 148 611 885 B) — пересчитан с диска; совпадает с
  `store_sha256_at_start` в trackio-конфиге финального рана.
- Маркер: `E16S_SB3A_DONE` в канон-логе (01:42:30) и в `meta.marker`; строка «артефакт:» несёт
  sha c628e00f…, `status=ok`, `deviations=[]` — совпадает с `meta.deviations = []` и с
  trackio-финалом.
- Карты: sha256 всех 4 файлов `results/E16s/sb3a_map_l{1,2,16,24}.pt` на диске == записи
  `maps.*.sha256` (пересчитаны).

## [ДОПОЛНИТЕЛЬНО (R2-B)]

- `results/E16s/sb3a_map_l23.pt` **удалён** (на диске только l1/l2/l16/l24; в `maps` ключа 23 нет).
- `sb3a_selfcheck_r1.json` несёт `script_sha = f8bd7fee…` (финальный код), `status: ok`,
  `finished_at 01:37:22` — до старта финального прогона (01:37:30).

## Итог

Все 3 MINOR R1 закрыты (trackio_run указывает на фактический ok-ран, started_at = старт main,
stage-строки в канон-логе); числа финального перепуска побитово идентичны R1-артефакту
(тождества Δ=0.0), провенанс (код/ТЗ/лог-md5/стор/карты/маркер) и R2-B-правки (l23-карта,
selfcheck script_sha) сверены с диском — PASS.

SB3A_ARTIFACT_REVIEW_R2_DONE
