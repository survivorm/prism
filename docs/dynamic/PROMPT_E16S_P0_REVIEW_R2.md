# PROMPT: внешнее ревью r2 — код P0-прибора E-16s (все 5 скриптов + 6 артефактов)

Ты — внешний ревьюер (read-only для репо; работаешь в /tmp/rev_p0_r2). Единственное, что ты
пишешь в репо — файл ревью; все эксперименты — только в /tmp/rev_p0_r2. НЕ грузи 4B-модель
(CPU-машина занята прогоном; 0.8B — разрешён, если нужен, — но только в /tmp и только
кратковременно).

## Объекты (pinned — сверь sha256 ПЕРЕД прочтением)
Скрипты:
- `experiments/_audit_checks/e16s_p0_student.py` — ad1005d391c6...
- `experiments/_audit_checks/e16s_p0_teacher.py` — c2190db61d42...
- `experiments/_audit_checks/e16s_p0_bridge.py` — 22ab94073f31...
- `experiments/_audit_checks/e16s_p0_retention.py` — 3a85ed071b08...
- `experiments/_audit_checks/e16s_p0_uniform.py` — 5e0240f3b8e8...
Артефакты (results/E16s/):
- p0_student_probe_r1.json — 5b4f27908ffa...
- p0_teacher_probe_r1.json — e58b815520e9...
- p0_bridge_probe_r1.json — 735c7fd2d3d6...
- p0_uniform_probe_r1.json — f1201244a559...
- p0_retention_teacher_r1.json — f86c16a4766f...
- p0_retention_student_r1.json — f4f3aee8a65e...
(Полные 64-гексные pinned — в блоке P0 `experiments/_audit_checks/e16s_machine_totality.py`.)

## Контекст: находки ревью r1 (`docs/dynamic/E16S_P0_REVIEW_r1.md`, REVISE) — закрыты ли
r1 смотрело ТОЛЬКО teacher+bridge (старые sha). После r1 все скрипты правились; проверь на
ЖИВЫХ файлах:
1. **MAJOR-1 (r1)**: targets-cache /tmp/e16s_p0_teacher_targets.pt не имел sha256 в артефактах.
   Теперь: `p0_teacher_probe_r1.json:targets_cache.sha256` (60769c29...448ab1) и
   `p0_bridge_probe_r1.json:targets_cache` (sha256 + sha256_matches_teacher_artifact). Проверь
   арифметику и что mismatch → fail-closed (bad[] в bridge).
2. **MAJOR-2 (r1)**: G6_mask и G11_units не измерялись и не декларировались. Теперь: G6_mask в
   bridge (per-doc ids_sha/mask_sha, s=0/s=1) и в uniform (8 ранов, mask_kind); G11_units —
   декларация в teacher-артефакте (applies_from P3, λ=1). Проверь, что гейты исполняемы
   (не только текст): в uniform — bad[] при разных ids/mask; в bridge — при несогласованных
   sha.
3. **MINOR-ы r1, затронувшие измерения**: (a) fused_j_norm материализовал [D,D] — заменено
   P0S.fused_j_s (проверь, что [D,D] больше нигде не строится: grep `diag(`, `eye(`); (b) G4
   teacher — 3 позиции (63/7/20); (c) G16b — отклонение от §6 зафиксировано в артефакте; (d)
   G17 — ru_maxrss + is_true_peak=False; (e) .partial.json удаляется при успехе; (f) dубли
   softmax_jacobian — импорт из prism.jacobian.
4. **НОВОЕ с момента r1 (главный фокус)**:
   - `e16s_p0_student.py`: блок `h_convention` (хуки на слои 22/23, x23, J_one/J_two,
     rel_fro_J_one_norm_vs_two_norm=9.27, hs_n_equals_norm_of_x23_max_abs=0.0). Проверь:
     корректность хук-логики (захват ВЫХОДА слоя, removal хуков, утечки), что J_one — норма в
     точке x23 (не в точке norm(x23)), что числа артефакта согласованы с кодом; есть ли
     state-leak между блоками (arms-состояние до/после).
   - `e16s_p0_uniform.py`: mask-dict фикс (create_causal_mask + dict {'full_attention','linear_attention'},
     same_code_control ≤1e-3). Проверь, что маска реально проходит (не None), что
     repeat_kv обработан, что G6_mask хеширует 4-D маску в обоих режимах.
   - `e16s_p0_retention.py`: teacher|student режимы отдельными процессами, p_L-кэш,
     minimal-prefix k, G14/G13.
5. **Честность артефактов**: каждое опубликованное число найдено в коде (source key); нет
   NaN; gate.bad=[] согласуется с числами; elapsed/rss правдоподобны.
6. **Toy-тест (обязательно)**: в /tmp/rev_p0_r2 сделай мини-версию fp64 транспорта
   (J_U [256,D] × M [D,D_S] reassociated vs chunked literal) на случайных данных — rel ≤ 1e-14;
   и fused_j_s против явного r·diag(g)·(I − x̂x̂ᵀ/D) на случайном x (rel ≤ 1e-15).

## Формат ответа
Файл `docs/dynamic/E16S_P0_REVIEW_r2.md`:
- sha256 всех прочитанных объектов (фактические)
- по пунктам 1–6: ВЫДЕРЖКА + заключение (OK / НАЙДЕНО: ...)
- инъекции/toy-тесты: что делали, результат
- в конце: `VERDICT: PASS|REVISE|FAIL` + обоснование
- финальная строка: `E16S_P0_REVIEW_R2_DONE`

Критерии: PASS = все MAJOR r1 закрыты, новых MAJOR/BLOCKER нет, toy-тесты зелёные.
REVISE = конкретные правки с номерами строк. FAIL = блокирующее. Сомнение в provenance →
STOP + запись в ревью (не додумывать).
