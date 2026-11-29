# B6 TZ v1.1 — re-check

TZ: `docs/dynamic/TZ_STRAYED_B6.md` (180 строк, v1.1). Все проверки disk-only
(grep/git, <30 с каждая).

- **П1 (MAJOR, v6-формулировка): PASS.** Остаточного «ни одного ключа» нет:
  `grep -in "ни одно"` → единственное вхождение, L33 «НЕ производятся НИ
  ОДНОЙ версией» — другое, допустимое контекстно. Новая формулировка на месте
  (фактически в §0, не «§2 п.5»): «из 14 ключей артефакта он пишет 6
  (description, status, baseline_bridge, baseline_KL, scenarios, params — с
  ДРУГИМ содержимым description/params), не пишет 8 (…); **Ни одна версия
  скрипта в git не пишет все 14 ключей** (максимум — 72a50df: 10/14,
  остальные 4 — ручные, §1.3)».
- **П2 (MINOR-1, §3 manual_evidence): PASS.** L133–137: (a) «TPU-лог 72a50df
  (kaggle_kernel/kernel-exp19-tpu/prism-exp19-destruction-tpu.log:52)» ✓;
  (b) «‖ΔJ‖=0.1521, ‖ΔJ_gauge‖=0.0000, ‖ΔJ_diff‖=0.1521 = norm_dJ*
  артефакта 1:1» ✓; (c) «сообщение 72a50df «reconstruct JSON from...»» —
  без «(device crash)» ✓ (полный вид «…+ reconstruct JSON from...» — §1.3
  L69; «device crash» в файлах репо отсутствует — проверено `git grep -l`
  на 72a50df и HEAD: пусто); (d) «params-дикт и description артефакта не
  совпадают с dump'ом скрипта» ✓ (точная формула «общий только device» —
  §1.3 L73).
- **П3 (MINOR-2, метод п.3): PASS.** §1 п.3 (L60–76): 4 поля (norm_dJ,
  norm_dJ_gauge, norm_dJ_diff, note) + TPU-лог :52 со значениями + сообщение
  72a50df «…+ reconstruct JSON from...» + директива «В артефакте
  зафиксировать: `manual_fields` + `manual_evidence`» (само поле специфицировано
  в §3).
- **П4 (MINOR-3, rerun_path): PASS.** §3 (L147–154): `run_command:
  "python3 exp19_v2.py --device xla --dose 0.1 --base-bridge 0.599965"` ✓;
  `params_hardcoded: {pair: "31_23 (last-layer, assert в скрипте)", K: 256
  ("len(token_set)"), n_samples: 4 ("2 if cpu else 4")}` ✓ (256/4); knee-
  lookup note в §1.5 (L101–103): «без --dose скрипт пойдёт по knee-lookup
  exp16, FATAL-ветка (прецедент beeaaf9…)» ✓.
- **П5 (NIT-2, команда git): PASS.** §1 п.3 (L60–64): `git log --all
  --format='%H' -S"norm_dJ"` (не rev-list как команда) + пометка «проверено в
  git 2.56.0: `rev-list -S` даёт RC=129 … берём явный `--format='%H'`» ✓.
- **П6 (NIT-4, пути): PASS.** L80: «сверить с docs/paper.md:597 (0.599965),
  docs/ref-exp.md:1360/1364» — полные пути ✓. (Микро-заметка, не блок: L88/L145
  — неформальное «paper.md:597» без префикса docs/.)
- **П7 (п.4.3 первого ревью, note 3da4486/72a50df + бит-в-бит): FAIL.**
  Замечания о 3da4486/72a50df и о бит-в-бит совпадении нигде нет: 3da4486
  только в timeline (L50); «бит-в-бит»/«совпадает» в смысле идентичности
  версии — отсутствуют; §1.6 «Провенанс артефакта» (L112–114) содержит лишь
  sha256/git_commit/script_sha/started/finished.
- **П8 (СВОЯ ПРОВЕРКА): PASS.** (1) `git show 72a50df --stat | grep exp19` →
  артефакт в коммите: `results/exp19_destruction.json | 64 +-` (+ kernel-копия,
  TPU-лог 178 +-, скрипт 4 +-); сабж: «exp19 TPU COMPLETE: all 6 scenarios …
  + reconstruct JSON from log (device crash) + fix source device->str(device)
  …». (2) TPU-лог, строка 52: `{"stream_name":"stdout","time":378.3269386,
  "data":"‖ΔJ‖=0.1521, ‖ΔJ_gauge‖=0.0000, ‖ΔJ_diff‖=0.1521\n"}` — номер
  строки и значения 1:1 совпадают с TZ; в артефакте (HEAD и 72a50df):
  norm_dJ=0.1521, norm_dJ_gauge=0.0, norm_dJ_diff=0.1521 ✓. Бонус: sha256
  72a50df:experiments/exp19_destruction.py = afb9b737… — совпадает с заявленным
  в TZ.

## СВОЯ ПРОВЕРКА (доп., для правки)
- **Артефакт** results/exp19_destruction.json@HEAD **бит-в-бит = 72a50df**:
  sha256 3e2d64bd71b78c9020bb9d01bb1ecc61ad23f819bffe69dfcd68889ccffcc218 на
  обоих (verify: `git show 72a50df:results/exp19_destruction.json |
  sha256sum`). Это корректная истина для note П7.
- Если «текущая версия» в п.4.3 означала **скрипт** — ложь: HEAD
  experiments/e11_20/… = 0113d05b… (v6 + d9c9102 «exp19 KL sum»),
  72a50df:experiments = afb9b737…, kernel-копия @72a50df = 2f8bab1f…,
  kernel @HEAD = bd950aef… — четыре разных sha256. Note формулировать
  именно про артефакт.

## Вердикт
VERDICT: REVISE

Правка 1 (единственная, P7): в §1.6 (Провенанс артефакта) добавить note:
«3da4486 (XLA-фаза) → 72a50df (продюсер, 09-10). Текущая версия артефакта
results/exp19_destruction.json бит-в-бит совпадает с версией 72a50df (sha256
3e2d64bd…, verify: `git show 72a50df:results/exp19_destruction.json |
sha256sum`) — артефакт не изменялся с коммита продюсера. Текст продюсерского
скрипта сохранён только в git: `git show 72a50df:experiments/
exp19_destruction.py` (afb9b737…); текущий experiments-скрипт НЕ бит-в-бит
с 72a50df (v6 + d9c9102, sha256 0113d05b…)».

B6_RECHECK_DONE
