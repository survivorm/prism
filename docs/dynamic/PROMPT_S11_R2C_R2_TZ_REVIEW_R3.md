# PROMPT: S11 r2c.r2 — ревью TZ-ревизии, РАУНД R3 (финальная проверка)

Ты — внешний ревьюер ТЗ, раунд 3 (финальный). Раунд 2 (`docs/dynamic/TZ_S11_R2C_R2_REVIEW_r2.md`,
VERDICT: REVISE) закрыл все 15 находок r1 и дал 2 новые MINOR (NEW-A, NEW-B) — обе устранены
в текущем тексте. Проверь:

1. **NEW-A**: в §2 теперь «floor_frac(pair34, pair25) = 0.0 — критерий STOP-3; остальные плеч
   0.0–0.75 по артефакту». Сверь с артефактом `results/local_probe/s11_pilot_r2c_dim2.json`
   (поле per_model.*.platform.*.floor_frac): pair34/pair25 = 0.0 у всех 3 моделей × 2 платформы;
   диапазон остальных плеч — 0.0–0.75.
2. **NEW-B**: в §0.3 теперь «dev = 0.25–0.997 по 20 seed'ов × 3 scale (ревью C1: min 0.25 /
   max 0.997)». Сверь с C1 в `docs/dynamic/TZ_S11_R2C_R2_REVIEW_r1.md` (строка с «20 seed'ов»).
3. **Общий прогон** по текущему тексту (`docs/TZ_S11_fix_r2c_r2.md`, sha256
   a767ba0e966f112e1c15c531a638c3aa4d67f4cbdb954b1cc93ebd2af2598cd8): нет ли новых
   противоречий/несоответствий с артефактами и кодом (быстрые проверки: §0 факты, §1 механизм
   vs код, §2 статус dim-2, §4 STOP-точки/самозапроверка, §5/§6/§7). Модели не грузить.

Файл результата: `docs/dynamic/TZ_S11_R2C_R2_REVIEW_r3.md` (инкрементально:
`## F-NEW-A ... RESOLVED|NOT-RESOLVED`, `## F-NEW-B ...`, `## F-GLOBAL ... PASS|FAIL`).
Финал: `VERDICT: PASS|REVISE|FAIL` и маркер `TZ_R2_REVIEW_DONE` ПОСЛЕДНЕЙ строкой.
Правила: файлы не менять (кроме /tmp); сомнение → STOP + NOTES.
