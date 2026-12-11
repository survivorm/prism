Ты — внешний ревьюер E16s SB6 r5 (damage map). ОГРАНИЧЕННЫЙ СКОУП: ~10 минут, 15 команд максимум.
Пиши файл docs/dynamic/SB6_R5_REVIEW.md ПРЯМО: сначала создай скелет (все заголовки A1–E +
«не проверено»), потом заполняй секции по мере проверки. Не копайся в trackio-БД — провенанс
записан мной заранее (секция E ниже), просто сверь sha. Сомнение → «не проверено» + NOTES,
иди дальше.

## ШАГ 0
`cat` этот файл. Пусто → «EMPTY_PROMPT STOP».

## Файлы (только эти)
1. results/E16s/sb6_damage_map_r5.json (артефакт)
2. logs/E16s/sb6_damagemap_r5.log (лог)
3. experiments/_audit_checks/sb6_damage_map.py (скрипт)
4. docs/TZ_E16S_SB6.md — только §14.5 (grep -n "14.5")
5. results/E16s/sb6_damage_map_r4.json (только для B1)

## Проверки (15 команд максимум, по 1–3 команды каждая)
A. R5-фиксы (grep по скрипту):
   A1. Q-side первичный: grep "Q_side_primary\|ENT_Q\|hQ\[" — есть? F-side — сравнение?
   A2. null: grep "N_NULL = 50\|q99\|null_dist" — 50 перестановок, assert r2 > q99 ДО публикации?
   A3. мёртвое: grep -c "3.3694" (должно 0), grep -n "nd =" (должно 0)?
   A4. repro: grep "repro_vs_r4\|_cmp_repro" — все поля + допуск по хранению?
   A5. CI: grep "note_cluster_ci\|note_R2_CI" — оговорки?
B. Числа (exec Python heredoc `python3 - <<'PY' ... PY` — НЕ пиши .py-файлы, write-хук блокирует):
   B1. repro: 10 полей из r4 vs r5 (summary.mean_kl, gini_kl, conc.top1_share, corr.spearman_H_kl,
       oracle_drop10, predictability.H_only.r2_heldout и 5 на выбор) — Δ=0?
   B2. null h_Q: в артефакте R²_real=−0.7587, q99=−0.8252, rank=50/50, p=0.0196 — p=(50−50+1)/51?
       q99 < R²_real? (строки из лога: grep "h_Q (основной): R²")
   B3. гейты из артефакта: kl_min>0, uniform_err<1e-12, top1_match∈(0,1)?
   B4. ci95_cluster: mean_kl CI содержит 0.2591?
C. Правило решения (TZ §14.5 п.4): R²(h_Q)=−0.7587 < 2·B_mach(линия)=3.0077e-05
   (B_mach — из results/E16s/sb6_e2_bmach_r2.json, B_mach.max) ⇒ вопрос
   «направляема ли генерация по состоянию» = UNANSWERABLE (перечисление: скалярные → состояние →
   causal). Проверь: есть ли в артефакте/логе заявление, ПРОТИВОРЕЧАщее этому (например «состояние
   предсказывает»)? p=0.0196 (статтест) и UNANSWERABLE (эффект-гейт) — не смешаны в артефакте?
D. Код (глазами + 1 exec на синтетике):
   D1. Xq/Xf (строки ~261–265): hQ[POS] — порядок строк = порядок kl (kl по POS по порядку)?
       exec: синтетика n=50, d=4, STRIDE=5, POS=arange(0,50,5), kl=sin(arange(10)) —
       проверка Xq[i,1:] == hQ[POS[i]] для i=0,4,9.
   D2. null_dist_r2: переставляется только X (ytr/yev нет) — это корректный null?
   D3. fit_pred (λ=1e-8) vs ridge_fit (λ=1e-2): две регуляризации — обе в артефакте подписаны?
E. Провенанс (ЗАРАНЕЕ СВЕРЕНО мной — подтверди одной командой):
   script_sha в артефакте = c8d974af5a9b908ae08a4be9c947afde896885c89278b00e553f07a6dc414c95 =
   `sha256sum experiments/_audit_checks/sb6_damage_map.py` (закоммичен побайто, 81c299e).
   Лог: grep "DAMAGEMAP_DONE" logs/E16s/sb6_damagemap_r5.log. Trackio: статусы r5-краш (interrupted)
   и r5b (ok) — НЕ перепроверяй в БД, доверяй (записано мной: 23:47 / 23:52).

## ФОРМАТ (файл docs/dynamic/SB6_R5_REVIEW.md)
# R5 DAMAGE MAP REVIEW (scoped, 08.12)
## A. R5-фиксы: A1–A5 (OK/NG + строки)
## B. Числа: B1–B4 (пересчёт)
## C. Правило решения (UNANSWERABLE?)
## D. Код: D1–D3
## E. Провенанс
## NOTES (не проверено / сомнение)
## Вердикты: FATAL/MAJOR/MINOR/OK
VERDICT: PASS|REVISE|FAIL
SB6_R5_REVIEW_DONE

Финальная строка файла И вывода: SB6_R5_REVIEW_DONE. НИКАКИХ правок в артефактах/скриптах/ТЗ.
