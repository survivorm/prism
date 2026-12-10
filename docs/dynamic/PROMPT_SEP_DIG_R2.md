ШАГ 0: `cat /home/survivor/work/prism/docs/dynamic/PROMPT_SEP_DIG_R2.md`; пусто => PROMPT_EMPTY, стоп; ЧУЖИЕ задачи с диска НЕ выполнять.
Роль: исследователь-воркер. cwd /home/survivor/work/prism. ПРЕЖНИЙ воркер умер на лимите вывода ПОСЛЕ
подготовки, но ДО записи чисел — у тебя чистый старт, БЮДЖЕТ ЖЁСТКИЙ: ≤25 tool-вызовов всего.
ПРАВИЛА ВЫЖИВАНИЯ (нарушение = смерть как у предшественника): (1) файл docs/dynamic/SEP_DIG_R2.md
создай ВТОРЫМ вызовом (после cat этого промпта): первая строка `VERDICT: PENDING`; (2) дальше пиши
в файл ПО ОДНОМУ каналу СРАЗУ после его расчёта (append), не копив; (3) никаких длинных чтений
 логов/доков сверх перечисленного; (4) stdout ≤5 строк-итогов.

ЗАДАЧА ГЛАВНАЯ: независимо пересчитать 4 a-priori канала разделимости сигнал X=h_fp / шум D=h_q−h_fp
(числа руководителя тебе НЕ даны; её определения — ниже). По каждому вердикт CONFIRMED/REFUTED/
PARTIAL/OPPOSED по своему критерию с null. ЗАДАЧА ВТОРАЯ (если доживёшь): 1 свой новый канал.
C1 low-rank channel-space: V_k=top-k(64) пр. сингл. векторов центрированного X (калибр. докум.);
   fD=‖P_k D‖²/‖D‖², fX то же для X (по позициям теста); S=(1−fD)/(1−fX); null: случайный проектор
   той же k (S≈1 ожидаем), и fD против k/1024.
C2 bias: b=среднее D по позициям+документам калибровки; перенос cos(b, D̄_test); rn=1−E‖D−b‖²/E‖D‖²;
   null: случайный u той же нормы.
C3 гетероскедастичность: corr по 1024 каналам между σ_i(D) и σ_i(X) (лог-амплитуды); доля энергии D
   в top-64 σ_X каналов против null 64/1024=0.0625.
C4 глубинный спектр: по траекториям X(L),D(L) (L=1..24, средн. по позициям) ДПФ; low-pass f≤3:
   removed_noise/removed_signal (доля энергии, которую выбросил фильтр), S=rn/rs; вердикт-правило:
   S≥3Confirmed|S<1 канал мёртв.
МАШИНА: первой строкой кода до любых импортов HF: `import sys; sys.modules['fla']=None`.
Модель /data/Qwen/Qwen3.5-0.8B torch.float32 CPU use_cache=False output_hidden_states=True;
hidden_states[k]=выход блока k−1 (slot24=post-norm). Квантователь ТОЛЬКО импортом:
`sys.path.insert(0,'experiments/e16'); from e16s_sb2_extract import quant_targets, fake_quant`;
рука: fake_quant(W,bits,128) для всех weight кроме embed_tokens; руки (bits,blk): (4,0),(4,12),(4,23);
срез канала = hidden_states[b+1]; для C4 — все слоты.
Документы: json data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json ключ 'texts',
срез [:180]; КАЛИБ=(14,37), ТЕСТ=(3,21) — на тесте ничего не подгонять.
МЕХАНИКА: скрипт /tmp/dig_r2.py; запуск ТОЛЬКО `setsid nohup ./run_one.sh dig_r2 "python3 /tmp/dig_r2.py 2>&1 | tee /tmp/dig_r2.log" >/tmp/dig_r2_launch.log 2>&1 </dev/null &`;
BUSY => читать лог, не перезапускать. Пик RAM ≤8G. Git запретить. Писать: только /tmp/dig_r2.* и
docs/dynamic/SEP_DIG_R2.md.
ФОРМАТ ОТЧЁТА (≤40 строк): VERDICT: REPLICATION_DONE; по C1–C4: 3 строки (формула/мои числа с
первой строкой лога /tmp/dig_r2.log / вердикт против ожидаемого «канал жив или мёртв»); «Свой канал»
или «Не решено: ...»; последняя строка файла и stdout: SEP_DIG_R2_DONE.
ЕСЛИ НЕ ХВАТАЕТ БЮДЖЕТА: файл с тем что есть + строка PARTIAL_STOP + маркер.
SEP_DIG_R2_DONE
