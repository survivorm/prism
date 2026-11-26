# TZ REVIEW r6.6 — РАУНД 2 (верификация REVISE-фиксов)

## Контекст
Раунд 1 (docs/dynamic/AT2e_r66_tz_review.md, sha ниже) выдал **VERDICT: REVISE** с
1 MAJOR (M1) + 2 MINOR (m1, m2) + 2 NIT (n1, n2). Все замечания применены в working
tree. Эта задача — **верифицировать, что каждый фикс реально на диске и корректен**.

## Файлы (working tree, НЕ закоммичены)
1. `docs/AT2e_prereg.md` — r6.6-блок (переход в р6.6, ~строки 596–660) + правки r6.5-блока:
   - (б) m2-примечание (FIX MINOR-3): строки ~511–520 (A_real = A_transfer, величина
     пула, gain_tprime 171.5/346.1, max A_sham 137.97).
   - (б) cos_gate_r65 = GLOBAL p90 + «факт r6.5: recovery=0 ⇒ n=60» (FIX MINOR-2):
     строки ~536–541.
2. `experiments/at2/at2e_artifact_summary.py` — r6.5-блоки (sham_fpr/qfut, +126 строк)
   + **allow_nan=False** в main() (print + file) (FIX m2).
3. `results/AT2e_t4_main_r65_pulled/at2e_s1_r6_5_summary.json` — перегенерирована
   (byte-identical с f7cbc3d, 0 mismatch с артефактом).
4. `docs/ref-exp.md` — r6.6-строка + Доки (TZ r6.6, коммиты, summary-генератор).

## Что верифицировать (по каждому замечанию раунда 1)
- **M1 (MAJOR, атрибуция):** r6.6-блок ТЕПЕРЬ корректно атрибутирует реальные
  MINOR-2/3 + NIT из файла ревью (docs/dynamic/AT2e_artifact_review_r65.md, sha
  538398e1, VERDICT PASS): MINOR-2 (63→60 + GLOBAL p90), MINOR-3 (m2 A_real =
  A_transfer, величина пула), NIT (cos_sham_note «~63» — authorit. cos_sham_n=60,
  note устарел, фикс строки — r6.7). НЕ путает с machine_subrevision / GLOBAL p90.
- **m1 (MINOR, провенанс):** (б) говорит «блоки в working tree — закоммитить;
  перегенерация — верификация (no-op)»; (ж)/(е) явно: коммит r6.6 включает
  at2e_artifact_summary.py (+126 строк).
- **m2 (MINOR, allow_nan):** main() генератора — allow_nan=False в print И file
  (проверить строки).
- **n1 (NIT, имена полей):** TZ и генератор совпадают: cos_sham_n (не n_cos_sham),
  A_Q_distribution {min, median, max, n}.
- **n2 (NIT, промт-премисса):** промт обновлён (генератор в working tree УЖЕ имеет
  r6.5-поля).
- **Регрессия:** r6.5-артефакт НЕ модифицирован (sha256 f4099e0c… неизменен);
  verdict-машина r6.5 не меняется (0.3-гейт-драйвер не тронут); T4 НЕ запускается;
  вердикты не пересчитываются; CJK-гейт чист; синтаксис генератора OK; перегенерация
  byte-identical (0 mismatch с артефактом).

## STOP-правило
Сомнение/несуверенность → STOP + запись в NOTES, не угадывать.

## Формат
В конец файла:
```
VERDICT: PASS | REVISE | FAIL
[по каждому: M1/m1/m2/n1/n2 — закрыт/открыт + док-строка]
TZ_R66_REVIEW_R2_DONE
```

## Ограничение
Только ЧТЕНИЕ + запись ревью. НЕ менять артефакты/код/TZ.
