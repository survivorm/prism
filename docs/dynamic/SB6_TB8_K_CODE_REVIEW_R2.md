VERDICT: REVISE
(транскрипция инлайн-артефакта родителя — ребёнок без write-тула вернул полный текст;
дословно сохранён в сессии, артефакт: subagent-artifacts/d8839cd9..._reviewer_output.md)
Q1: все замечания круга 1 исправлены по строкам, КРОМЕ обещанного «_crash.json с частичным
D» (D не попадал) и доставки аварийных артефактов (см. Q2B).
Q2 P1-A: PART["D"] исключался из crash-дампа (`if k != "D"`) — часовой труд терялся до вехи.
Q2 P1-B (блокер пуша): tools/kaggle_tb8.sh wait exit'ил на FAILED/CANCEL ДО kaggle kernels
output ⇒ при rc=2/крахе не скачивался ни один артефакт вопреки TZ §6; плюс статус *ERROR*
не считался терминальным, TB8_DEADLINE 14400 < BUDGET 25200.
Q2C-E: числа D/меток/гейтов не изменились (fake_quant/kl_shared/readout побитово эталонны);
память/время зонда приемлемы; E: allow_nan=False в дампе + except OSError ⇒ крах дампа мог
подменить оригинал.
Q3: готовность — всё сходится кроме B; sha файла и STORE_SHA_MATCH ревьюер принял на веру
(нет shell), перепроверено родителем.
Q4: предложен канал — labels C1map_cpu/MERGE_cpu + set_equal из уже посчитанного arg_cpu.
NIT1 (главный): правило согласия устройств НЕ пре-регистрировано (Р-ПРАВИЛО) — нужно в TZ
до данных. NIT2 «нелинейность» → «переносимость». NIT3 topk/.cpu() внутри wall_c1.
NIT4 pilot_s = не длительность. NIT5 дубль crash-блоков, except OSError. NIT6 open() без
with. NIT7 NO_CHEAP_FRONT недостижима. NIT8 n_boot=0 молча.
Маркер: TB8_K_CODE_REVIEW2_DONE
