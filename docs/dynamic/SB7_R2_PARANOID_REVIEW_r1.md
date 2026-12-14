VERDICT: REVISE
sha256(sb7_qcorr.json): 7f775d40b6af53c51976c8ae8979eda0023c6d07540c4a14e727ded1b0b81187
sha256(лога r2): a9c5b00ee79e9dc0ab1e4937e67ef83a05a1b2bb7022b9182dca02c53e9c1d9a

П1: [ОК] meta.status="ok", meta.deviations=null (топ-уровневый deviations=[]), duration_s=12495.1 < 14400. Ложной метки в r2 НЕТ.
  (Контекст: в R1-дампе status="ok" + deviations="budget: BUDGET_TOTAL_S превышен на карте q3c" + duration_s=15091.8>14400 —
   ровно тот status-bug, который r2-скрипт зафиксировал как исправленный (main(): status не перезаписывается поверх
   "interrupted"). R1-дамп = исторический артефакт с известным браком метки, не финальный.)
П2: [ОК] 7 карт лог==артефакт: fp 51/51 t51 l6; q2 0 t51 l0; q3 0 t51 l1; q4 41 t51 l4; q2c 0 t51 l0; q3c 0 t51 l0; q4c 0 t51 l0 —
   строки CARD_DONE лога r2 (строки 20/27/34/41/48/55/62) побайтово = generation[card] (correct/trunc/loop/n=51).
П3: [ОК] rows=357 = 51×7; поля i/card/gold/ans/ok/correct/trunc/loop(+gtype) у всех 357; на каждой карте i=1..51 уникальны,
   дублей 0; суммы correct/trunc/loop по rows == generation[card] для всех 7 карт; ok==correct во всех строках.
П4: [ОК] G3: per-item ans fp(r2) == vf_gen_r8_bank7.json gens.fp.<i>.ans: 51/51 совпадений. gates.G3_g_fp_card:
   n_correct=51, per_item_mismatch=[], ok=true; лог "G3 ok: fp correct=51/51 mismatch=0". (VF r8 не хранит gold —
   по-предметная сверка gold невозможна, TZ §4 G3 определена по ans/correct.)
П5: [ОК] gates.G5_g_identity.n_mismatch=0, ok=true; лог "G5 ok: mismatch=0/51 1518s" = артефакт.
П6: [ОК] Независимый пересчёт из rows: q2 W=0 L=0; q3 W=0 L=0; q4 W=0 L=41 — совпадает с verdicts.GEN_HELP.
   W_items/L_items совпадают (q4: 41 элементов, flips.keys()==L_items, все direction="L").
   T в артефакте = TZ §6 определение "T = W+L": q2 T=0, q3 T=0, q4 T=41 ✓.
   ВОЗРАЖЕНИЕ ПО ПРОМТУ: формула ревью-промпта "T (обе=1 или обе=0 — НЕ флип)" противоречит TZ §6 (T=W+L);
   TZ (пре-рег, r3 PASS) авторитетна — артефакт последователен именно TZ-определению.
   p_one_sided по TZ ("при T>0: p=Σ_{k≥W} C(T,k)·2^(−T)"): q4 W=0,T=41 ⇒ p=1.0 ✓ (=артефакт); q2/q3 T=0 ⇒ p не
   определена — в артефакте null (TZ формулирует "публикуется n/a" — null вместо строки "n/a", косметика).
   Метки: q2 NO_GAIN (W==L) ✓, q3 NO_GAIN ✓, q4 NEGATIVE (L>W) ✓. c_raw/c_corr: (W−L)/51 = c_corr−c_raw (q4: −0.803921…) ✓.
П7: [ОК] r1-дамп vs r2 (карты, выполненные в обоих: fp q2 q3 q4 q2c): correct/trunc/loop совпадают во всех 5
   (51/51/6; 0/51/0; 0/51/1; 41/51/4; 0/51/0). ОГРАНИЧЕНИЕ (зафиксировано): в r1-дампе НЕТ rows ⇒ per-item
   воспроизводимость проверялась только correct-числами + G3-эталон VF r8, не по-предметно.
   R1 verdicts={} (пусто — рун прерван budget'ом на q3c до вычисления вердиктов; согласуется с deviations).
П8: [ОК] script_sha=aa6da630… == sha256(файл на диске) == sha256(git show 919e97b:…) == sha256(git show HEAD:…).
   git_commit=919e97bab1d7dfde01b4041cf618db58933e1a2e существует в git (ancestor of HEAD fa5f021; это и есть
   коммит "E16s SB7 r2: фикс status-bug + re-run stage C"). bank_sha256=14777d88… ✓ диск; sb3a_store_sha256=e0bc8a39…
   ✓ диск (/data/e16s_sb3a/sb3a_layers.pt); vf8_artifact_sha256=531482a3… ✓ диск; pin_sha256=b10d053d… ✓ диск;
   tz_sha256_at_launch=d673d0b4… == sha256(docs/TZ_E16S_SB7.md) сейчас ✓.
П9: [РАЗНОГЛАСИЕ] Для гейтов, присутствующих в обоих источниках — совпадает: G8 ok ✓; G7 guard=True sst=5.09e+05
   (=508788.838…) sse_id=−5.82e-11 nan=0 ✓; F8 item 1 ✓; G3 ✓; G5 ✓; G-P1 9/9 ✓; G-ext 14 ✓.
   НО gates{} финального артефакта НЕ содержит G1/G2/G4/G6 (TZ §10: "gates{G1..G8} с числами и pass/fail") —
   stage-C-only re-run их не воспроизводит по дизайну main(); значения существуют только в логе r1
   (G1 q2/q3/q4 ok, G2 max|h0Q−h0F|=0, G4 diff=0.0 ×7 слоёв, G6 anchor_ok pos_anchor=460 n_pos=30748). → F3.
П10: [ОК] Реальных NaN/Infinity нет (единственный "NaN" в обоих JSON — словесный в G7 detail "не NaN").
   null: только meta.deviations=null + p_one_sided=null в q2/q3 (оправдано T=0). Дубликатов ключей нет
   (object_pairs_hook). rows без i или card: 0. Хвост лога: маркер E16S_SB7_DONE; VERDICT-строки лога == артефакт.

НАХОДКИ (структура/провенанс финального артефакта против TZ §10; числа вердиктов НЕ затрагивает):
F1 [P2] meta не несёт sha256 трёх SB7-сторов (TZ §10: "shas: pin / bank / sb3a-стор / 3 новых стора");
   верхнеуровневого "stores" в финальном артефакте нет — shas (q2 ac268df1…, q3 8dbc3ad8…, q4 ab1cf9db…)
   только в r1-дампе.
F2 [P2] machine_subrevision утверждает "A-stores + B-maps на диске, sha-verified", но в логе r2 НОЛЬ строк
   верификации sha сторов/карт (только G-BANK) — утверждение не подкреплено числом в логe.
F3 [P2] gates{} финального артефакта без G1/G2/G4/G6 (см. П9) — нарушена структура TZ §10.
F4 [P2] analysis={} и derived={} пусты в финальном артефакте (TZ §10: analysis[q][ℓ] + derived{D1,D2,D3});
   значения — только в r1-дампе. Отклонение не записано в deviations[] (пусто).

ИТОГ: VERDICT: REVISE. Числа генерации/вердиктов целиком воспроизведены disk-only (П2–П7, П10 = ОК).
Счёт: 0 P1, 4 P2 (F1–F4), 0 сомнений; 3 косметических заметки (T-формула промпта vs TZ; null vs "n/a"; r1-метка).
Ремонт (disk-only, без регена): дописать в финальный артефакт stores-sha из r1-дампа/манифестов, G1/G2/G4/G6
значения из лога r1 (с источником), analysis/derived из r1-дампа, либо явно опубликовать deviations[] с
обоснованием stage-C-only скоупа — как новая ревизия машины (p.10), не тихая подмена.
SB7_R2_PARANOID_DONE
