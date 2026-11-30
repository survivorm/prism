# TZ-ревью B2 r5 (скриптованный) — TZ_KAGGLE_B2.md v1.1

Ты — внешний ревьюер ТЗ. Файл: `docs/dynamic/TZ_KAGGLE_B2.md` (v1.1). Результат — ФАЙЛ
`docs/dynamic/TZ_KAGGLE_B2_REVIEW.md` с `## VERDICT: PASS|REVISE|FAIL` и финальной строкой
`TZ_B2_REVIEW_DONE` (и в выводе, и в файле).

## ЖЁСТКИЕ ПРАВИЛА (нарушение = таймаут, 6 предыдущих попыток умерли)

1. **НИКОГДА не читать файлы целиком** (нет `cat`, нет `read` больших файлов, нет `sed -n`
   на широких диапазонах). Только `grep -n -m5` / `grep -c` / `grep -n | head`.
2. **≤6 bash-команд, ≤12 минут.** Никаких kaggle CLI. Не torch.load.
3. **Пиши ФАЙЛ ПЕРВЫМ ДЕЛО** (write с заголовком + пустыми секциями), потом 2–3 append.
   Если не уложишься — в NOTES «непроверено: ...» и всё равно VERDICT.
4. Каждая проверка — **одна** команда ниже (скопировать дословно). Не изобретай свои.

## Проверки (точные команды)

### 1. Формулы (1 команда)
```
cd /home/survivor/work/prism && grep -n -m8 "G_inv = \|J_L_proj\|J_S_target\|pinv\|E_S.float\|_project_to" prism/bridge.py | head -12; echo ---; grep -n -m6 "def random_orthogonal_matrix\|qr(M)\|diagonal(R) >= 0\|def jacobian_gap" experiments/e01_10/exp3_ablation.py | head -8
```
Сверка: TZ §1 corrected = `(J_L @ E_Lᵀ) @ E_S @ pinv(E_SᵀE_S)`; raw = без pinv;
A_RL = Rᵀ @ A_CL алгебра `(J L Rᵀ) E_Lᵀ = J (E_L R)ᵀ` (1 строка вывода — верно ли).
Записать: PASS/FAIL + что именно совпало.

### 2. Пары/слои (1 команда)
```
cd /home/survivor/work/prism && grep -n -m4 "small_2\|small_6\|small_12\|small_17\|small_22" docs/ref-exp.md | head -8; echo ---; grep -n -m3 "0→0, 6→4\|12→9\|18→13\|24→18\|30→22" docs/ref-exp.md | head -5; echo ---; grep -o "hidden_size': [0-9]*\|num_hidden_layers': [0-9]*\|vocab_size': [0-9]*" /home/survivor/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*/config.json | head -6
```
Сверка: P1 = (0,2),(8,6),(16,12),(24,17),(30,22) vs E-2 minimum-колонка;
P2 = (0,0),(6,4),(12,9),(18,13),(24,18),(30,22) vs E-4 Params; 4B = 32/D=2560/V=248320.

### 3. Данные (1 команда)
```
cd /home/survivor/work/prism && sha256sum /tmp/prism-b2-pool/exp27b_pool_ids_L23.pt /tmp/prism-b2-pool/u128_ids.json /tmp/prism-b2-pool/jcache_L23_subset.pt; echo ---; grep -o "ded634f7[0-9a-f]*\|pool_fp[^}]*" docs/dynamic/KAGGLE_B2B3_DATA_MANIFEST.json | head -8
```
Сверка: sha256 = манифесту; pool_fp (wiki 0cc16ec344e2 / math e71cc282c85d /
code 209e83b1898b / chat 2afac288344a) в манифесте = TZ §3.

### 4. Экономика/память (1 команда)
```
cd /home/survivor/work/prism && grep -c "bridge=" kaggle_kernel/kernel-exp19-tpu/prism-exp19-destruction-tpu.log; echo ---; grep -o "Scenario[^\\\\]*\|bridge=[0-9.]*" kaggle_kernel/kernel-exp19-tpu/prism-exp19-destruction-tpu.log | head -12; echo ---; grep -c "Loading 4B\|Loading small\|Small model: 24\|4B:" kaggle_kernel/kernel-exp19-tpu/prism-exp19-destruction-tpu.log
```
Сверка: exp19 гонял 4B + 0.8B на одном TPU v5 (факт загрузки из лога); сетка B2
(256 4B-J + 320 0.8B-J × 128 ток.) → TZ «5–7.5 ч ≤ 8 ч»; память 14–16GB (TZ §4) —
оценка честная (прецедент exp19 подтверждён логом?).

### 5. Механика (1 команда)
```
cd /home/survivor/work/prism && grep -c "def _run_prefix_pass\|def _extract_hidden_state\|def _run_decoder_pass\|def _deep_clone_cache\|def _clone_gdn_states_on_entry\|def _build_causal_masks\|def _compute_jacobian_rows\|def extract_embeddings" kaggle_kernel/kernel-exp19-tpu/exp19_destruction.py; echo ---; grep -n -m3 "start = layer_idx + 1\|for i in range(start, n_layers)" kaggle_kernel/kernel-exp19-tpu/exp19_destruction.py | head -4
```
Сверка: все 8 функций из TZ §2 существуют; decoder-pass для layer_idx=0:
start = layer_idx+1 = 1, decode через слои 1..23 — корректен ли.

## Формат (write + 2–3 append, компактно)
`## Проверки` (5 × PASS/FAIL + 1–2 строки), `## MAJOR`, `## MINOR`, `## NIT`,
`## NOTES`, `## VERDICT: PASS|REVISE|FAIL`, финальная строка `TZ_B2_REVIEW_DONE`.
PASS = 0 MAJOR. Файлы не править (кроме своего ревью).
