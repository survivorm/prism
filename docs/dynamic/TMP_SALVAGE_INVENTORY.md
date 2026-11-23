# Инвентарь спасённого из /tmp (уникальные артефакты, которых нет в репо)

Дата: 2026-11-20. Источник: `/tmp` (временный каталог, не переживает чистку). Правило отбора: файл **отсутствует**
в репо (сверка по basename с `git ls-files` + `results/`, `docs/`, `experiments/`, `logs/`), размер 1.5K–3M, JSON
с ключами провенанса (`claim/verdict/machine/manifest/results/gates/...`).

Скопировано **44** файлов, 4075 КБ → `results/tmp_salvage/` (имя = путь в /tmp с `__`).

| файл (из /tmp) | размер | sha256[0:16] |
|---|---|---|
| `/tmp/Q2_backup_pre_minors.json` | 531527 | `afc2cd489d600408` |
| `/tmp/q3cpu_smoke.json` | 351115 | `1d660faeb3e4ef53` |
| `/tmp/q3cpu_r2/Q3cpu_r2.json` | 350811 | `0847602011ae9094` |
| `/tmp/Q3cpu.backup.json` | 350811 | `f466f3bd626b68ce` |
| `/tmp/e94q3cpu_head.json` | 260755 | `0a210fdfb1190c24` |
| `/tmp/art_cpu_r2.json` | 215507 | `15aa0ba6719557d8` |
| `/tmp/art_cpu_r1.json` | 215507 | `c0e54cd0dcb12adc` |
| `/tmp/det_run0.json` | 196951 | `dee36cc16e9e13a8` |
| `/tmp/det_cpu_r3.json` | 196951 | `dee36cc16e9e13a8` |
| `/tmp/det_cpu_r2.json` | 196951 | `dee36cc16e9e13a8` |
| `/tmp/det_cpu_r1.json` | 196951 | `dee36cc16e9e13a8` |
| `/tmp/AT0_2b_RA_pretty.json` | 126172 | `225128675fc4fbc5` |
| `/tmp/at03_r31_claim.json` | 85882 | `819e19cc46604e95` |
| `/tmp/smoke1.json` | 67042 | `84434941ae05c191` |
| `/tmp/s4pp_t/S4pp_noop_third.json` | 62402 | `614463ceab03ac76` |
| `/tmp/s4pp_t/S4pp_undec.json` | 60713 | `3564e1c30454ce07` |
| `/tmp/s4pp_t/S4pp_noop_out.json` | 57536 | `34a34f1557937494` |
| `/tmp/s4pp_t/S4pp_M1.json` | 57155 | `b29d274dcf347c98` |
| `/tmp/s4pp_t/S4pp_drift.json` | 56121 | `c4937d81e55d2a35` |
| `/tmp/s4pp_t/S4pp_wide.json` | 55915 | `cfcec06aa0a66825` |
| `/tmp/s4pp_t/S4pp_invalid.json` | 55358 | `7704cebd9d22b5cc` |
| `/tmp/S4pp_r0.json` | 46395 | `7601626f184c7c65` |
| `/tmp/S4pp_nocaveat.json` | 39925 | `247fe6ac0b21c62d` |
| `/tmp/s4pp_t/S4pp_M1_die7.json` | 34474 | `00c624ee00e41f28` |
| `/tmp/s4pp_t/S4pp_crash.json` | 24761 | `d6ced98a5bcb363f` |
| `/tmp/at08_out/results/AT0_8_THRESHOLD.json` | 23095 | `b2923d74324e9180` |
| `/tmp/at08_smoke/store/e97004c6de5acfef.json` | 13885 | `7d77351c4542cc5b` |
| `/tmp/e94_conv/verify_conv.json` | 12946 | `29f000f0ba6ea6a1` |
| `/tmp/at08_smoke/store/ca23a8d97488168a.json` | 12514 | `fb33b6b8d8f25e24` |
| `/tmp/at08_smoke/store/f1d003984497c41a.json` | 12001 | `ab752f9506a6cd3b` |
| `/tmp/at08_smoke/store/5b88b9779ef12ade.json` | 12001 | `a435b3175eafc43c` |
| `/tmp/at08_smoke/store/ae8db6ec7bf94894.json` | 11945 | `ec2f5c4cf486f858` |
| `/tmp/claim_r2c_before.json` | 11735 | `dfb07662bdaebb8b` |
| `/tmp/e94_s5_smoke3b.json` | 9500 | `a4efb19536f63475` |
| `/tmp/claim_r2b_before.json` | 9452 | `c6bf88a472d28f63` |
| `/tmp/at08r2_dry2/AT0_8_THRESHOLD_v2.json` | 8580 | `03f9f97aa3e11aa4` |
| `/tmp/at08r2_dry/AT0_8_THRESHOLD_v2.json` | 8488 | `5b71c543c6e2271a` |
| `/tmp/e94_s5_smoke3.json` | 8177 | `b2931b8f4ed1aca8` |
| `/tmp/at08_smoke/AT0_8_SMOKE.json` | 8090 | `96ac822a30328ed2` |
| `/tmp/s5_smoke.json` | 5992 | `0ad5fd3c9da7f8e6` |
| `/tmp/trackio_smoke_report.json` | 3874 | `d7de4b6a4b8fad71` |
| `/tmp/claim_before_r2.json` | 3424 | `48e9963bec663dd7` |
| `/tmp/discarded_Q3cpu_smoke.json` | 2813 | `9690dcbb5113e13d` |
| `/tmp/claim_before.json` | 2472 | `4ee13163bfd1ddaa` |

## НЕ спасено (осознанно)

| объект | размер | почему |
|---|---|---|
| `/tmp/at3_E_f32.npy` | 1.0G | якобиан-кэш AT3 (248320×1024 f32), регенерируется скриптом серии |
| `/tmp/at02_store.pkl`, `/tmp/at02_allcells.pkl` | 100M+100M | pickl-кэш клеток AT0-2, регенерируется |
| `/tmp/jac4_par_r{1,2,3}_{A,V}.bin` | 74M всего | якобиан-кэш, регенерируется |
| `/tmp/recovered/AT2c/AT2c_r{1,2,4}.json` | 73M всего | версии AT2c уже в `results/AT2c/` (store — источник) |
| `/tmp/trackio_*/prism.db`, `/tmp/*.db` | ~50M | trackio DБ = регенерируемый кэш от логов (AGENTS.md) |
| `pi-bash-*.log`, `/tmp/recovered/experiments/*.py` | ~200M | логи оболочки; скрипты все есть в репо |

## Как пользоваться

- Это **не источник чисел** для paper: числа берутся из артефактов с провенансом (store/лог), а эти файлы —
  улики промежуточных стадий AT-серии (варианты `det_cpu_r1..r3`, `art_cpu_r1..r2`, `s4pp_*`, `q3cpu_*`), которые
  иначе исчезли бы. При ссылке на них — указывать путь `results/tmp_salvage/...` + sha.

TMP_SALVAGE_DONE
