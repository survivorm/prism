# Диспозиция на VF_R6_TZ_REVIEW_r1 (sha файла 9888B, маркер VF_R6_TZ_REVIEW_DONE)

VERDICT ревьюера: REVISE (P1×4, P2×8). Все 4 P1 приняты — это недостающие строки TZ,
реализация не меняется. P2: 8/8 приняты (формулировки). Ничего не отклонено.

- P1 Q1.1 (знаменатель карт). ПРИНЯТО. Д1: acc_judged карты = (raw∨judged)/|S_fp|;
  acc_judged fp = /(n_bank−n_skipped_fp). Две формулы, две строки в TZ, не «одна формула».
- P1 Q1.2 (S_fp: raw или judged). ПРИНЯТО, выбор raw: S_fp = raw-correct AND not skipped.
  Обоснование: отбор остаётся машины-парсера, судья не входит в состав банка;
  вход судьи только внутри карточек → меньший DOF. Судейский S_fp_j публикуется
  чувствительностью (если расхождение меняет направление — так и пишем).
- P1 Q4.1 (fla-ядра). ПРИНЯТО. Д3: r6 на T4 идёт НАТИВНО (fla/Triton активен,
  трюк sys.modules['fla']=None — только CPU-наследие); hidden-каналы (PRED/NLL)
  cross-machine с r5-CPU НЕ сопоставимы; ось D валидна только для acc-readout.
- P1 Q5.1 (батарея не перечислена). ПРИНЯТО. Батарея зафиксирована файлом
  data/vfacet/judge_battery_v1.json, sha256=34c8db90116e0155…26a764e5, 16 пар
  (8 позитивов-вариантов / 8 near-miss), метки до данных; в r6-ран входит только
  выполнение, не состав. Формулировка гейта исправлена на «>=7/8 по каждой метке».
- P2 Q1.3 (D-axis tie-flips). ПРИНЯТО: оговорка в TZ + публикуем поштучную text-agree
  CPU/T4 по fp-картам (из инкрементальных дампов).
- P2 Q2.1 (формула монотонна вверх). ПРИНЯТО: назван СВОЙСТВОМ (щедрость к fp,
  консерватизм к n_break), не «симметрией».
- P2 Q2.2 (парс судьи). ПРИНЯТО: strip+upper, первая строка, старт с CORRECT/WRONG;
  иначе WRONG + item в man-аудит список.
- P2 Q2.3 (max_new=8). ПРИНЯТО: max_new=16 (запас на препамбл), направление оговорено.
- P2 Q2.4 (шаблон судьи не заморожен). ПРИНЯТО: шаблон заморожен ниже (D10), sha в артефакт.
- P2 Q3.3 (расшифровка rescued при ПРОХОДЕ гейта). ПРИНЯТО: n_rescued по фасетам +
  man-исход — в артефакт при любом исходе G-FP-v2.
- P2 Q4.2 (text-agree). ПРИНЯТО (см. Q1.3).
- P2 Q4.3 (провенанс-строка). ПРИНЯТО: артефакт несёт script_sha+git_commit+bank_sha+
  judge_weights_sha+judge_prompt_sha.
- P2 Q4.4 (VRAM-смета). ПРИНЯТО: последовательно judge fp16 ~8.0G, затем free+vram_empty_cache,
  затем генератор fp32 ~3.3G; пик ≤ ~9G < 15.8G T4; смета в артефакт до загрузки.
- Заметка Q1.4 (man-аудит несимметричен). ПРИНЯТО как объявлено: man — отдельный канал,
  симметрия судьи к нему не относится; смешения в вердиктах нет (man в вердикты не входит).

## Шаблон судьи (D10, заморожен; sha256 строки шаблона — в артефакт)
SYSTEM: You are a strict answer checker. You receive a question, the gold answer, and a
candidate response produced by another model. Decide whether the candidate response states
the gold answer. Morphological variants, synonyms, diminutives, periphrases and equivalent
names count as stating it. A different entity, a wrong number, a refusal or an unanswered
template placeholder do NOT. Output exactly one word: CORRECT or WRONG.
USER: Question: {q}\nGold answer: {gold}\nCandidate response: """{full_text}"""\nVerdict:

ИТОГ: TZ правится строками Д1–Д10 + батареей; повторный проход ревьюером (r2).
VF_R6_DISPOSITION_DONE

## Раунд 2 (VF_R6_TZ_REVIEW2_r1.md, VERDICT PASS, маркер на месте)
- P2-new1 (пара 34 q/gold нескладна). ПРИНЯТО: батарея v2 = v1 + q пары 34 →
  «Какая планета…самая большая?» (gold Юпитер остаётся); sha256 v2=
  7ce6e63f4b888cbec341c9c2f305d7783a1c4c3f087e5bedb02b9f654c92d4b2, вписан в TZ и скрипт.
- P2-new2 («высокая text-agree» без порога). ПРИНЯТО: порог 0.80, правило: |Δacc|>0.10 =
  находка только при внутри-рановой text-agree(fp,b2)<=0.80, иначе tie-flip приоритетно.
- Note (ё/е-покрытие): принято к сведению — «Ёжик.» покрывает ё/е+уменьшитель; цифра/слово
  («восемль»vs 8) остаётся на «equivalent names» D10, не переопределяем задним числом.
- АВТОРСКАЯ ПОПРАВКА в TZ (само-аудит, до ревью): «text-agree fp-карт CPU/T4 из дампов r6»
  неисполнима — тексты r5 потеряны; заменено на внутри-рановую text-agree fp-vs-карты.
VF_R6_DISPOSITION_R2_DONE
