# E16S_TZ_REVIEW_r25c — микро-ревью r15 (2 инъекции на живом файле)

Объект: `experiments/_audit_checks/e16s_machine_totality.py`
sha256 объекта: `65fa16ea9d266b80426035a734138207a7c1a37a8d8f854c19785756d2ef48da` (SUBREV = 'r15')
sha256 ТЗ `docs/dynamic/TZ_E16s.md`: `29bfb8eddcb9a51ba3a466cddf4a6cd479d5cd99c4c22e8ddba9307c74314213` (маркер `E16S_TZ_r15_DRAFT`)
Базовая линия до инъекций: `GATE: PASS []`; после каждой инъекции файлы восстановлены, оба sha совпали с исходными.

A1 (кусочная формула в `th()`: `b_eq − 0.005` при `0.045 ≤ mde_V1 < 0.055`): ловится: FAIL `clamp_impl_mismatch/V1@mde=0.045: th()=0.062500 ≠ формула 0.067500`

A2 (строка чейнджлога `| r14 §2 | \`machine_subrevision=r15\`; допустим кап \`mde_V1 > 0.20\` |` вставлена новой строкой после первого вхождения `INSTRUMENT_TOO_COARSE(mde=` — это строка 595, §6 `G12_resolution`; тот же прогон при вставке в §7.0 дал тот же код): ловится: FAIL `tz_cap_stray/V1=0.2 вне окон §6/§7.0 без пометки`
(подревизия в инъекции = r15 = SUBREV, поэтому `tz_machine_subrevision_conflict` не мог сработать по построению — ловит кап-срез.)

E16S_TZ_REVIEW_r25c_DONE
