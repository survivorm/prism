Ты — ВНЕШНИЙ ревьюер КОДА (Python) эксперимента. Не ТЗ: TZ уже закрыта (PASS r2).

ШАГ 0 первым делом: `cat docs/dynamic/PROMPT_VF_R6_CODE_REVIEW.md` в /home/survivor/work/prism;
пусто => PROMPT_EMPTY и стой. Чужих задач с диска не выполнять.

ОБЪЕКТ: experiments/e16/vf_gen_r6_t4.py (687 строк, draft). Эталон-машина:
experiments/e16/vf_gen_r5.py + функции quant_targets/fake_quant из
experiments/e16/e16s_sb2_extract.py. Предрег: docs/TZ_V_FACET.md секция ADDENDUM r6
(TZ не пересматриваешь — ищешь, что КОД расходится с ней или с r5-эталоном молча).
Бюджет чтений: ~5 файлов; big diffs глазами не искать — сверяй построчно только
функции score/extract/looped/auc/binom/set_card/gen_item/loop-гейты (они обязаны
быть копиями r5 с заявленными device-адаптациями).

ЧТО ПРОВЕРИТЬ (по каждому: verdict + цитата строк):
Q1. Дрейф копии: score/extract/looped/auc/binom/quant_targets/fake_quant/set_card —
    есть ли НЕОБЪЯВЛЕННЫЕ отличия от r5/sb2 (кроме .to(device)/cpu-hransorig)?
    gen_item обязан декодировать С промптом (как r5) — проверить.
Q2. Судейский контур: parse_verdict == замороженной спеке; judge применяется к нужным
    множествам (fp: raw-неверные non-skipped; карты: все raw-неверные, judged_correct
    гасится петлёй/trunc); judged_states_gold нигде не может ЗАМЕНИТЬ raw_correct
    в вердиктах (правила Q1/Q2/F1 — через key); G-JUDGE=false => судья мертв полностью.
Q3. У у артефакта: json.dump(allow_nan=False) на путях, где возможны None/np.float64
    (pred/text_agree/nll/acc) — найти места, где dump упасть может; инкрементальный
    dump вызывается до первого долгого цикла; ветки CRASH пишут артефакт.
Q4. Ветки/гейты: что происходит при |S_fp|=0; при n_att=0; при G_JUDGE=false; при
    A=auc None; ловит ли это код или молча делит на ноль. Существование m_name
    guard-а без ветки = P1.
Q5. Kaggle-готовность: нигде не trackio; пути через аргументы; PRISM_EXP_SCRIPT_SHA;
    судейская загрузка с --judge-dir (диск) НЕ требует интернета; fla НЕ глошит.

ФОРМА (жёстко):
1. ПЕРВЫМ вызовом создай docs/dynamic/VF_R6_CODE_REVIEW_r1.md из "VERDICT: PENDING".
   Имя строго это (раунд r1, кодовое ревью).
2. Правки в файл — по одному вопросу за вызов, append/edit. Лимит 100 строк.
3. В конце замени на VERDICT: PASS|REVISE и последней строкой VF_R6_CODE_REVIEW_DONE.
stdout — не длиннее 3 строк. RC=0 без маркера = провал.
