РОЛЬ: ты — внешний ревьюер (продолжение ревью; C1–C4 уже оценены, их НЕ повторять).
У ТЕБЯ НЕТ доступа к файлам и исполнению кода: доказательства — только из этого сообщения.
ОТВЕЧАЙ НАПРЯМУЮ по формату — БЕЗ THINKING-преамбулы (у тебя ограничен бюджет токенов).

ФОРМАТ (строго, по одному блоку на утверждение, 2–4 предложения):
C5: <VERDICT> — <обоснование со ссылкой на доказательства>
C6: ...
...
C14: ...
## Внутренние противоречия
<расхождения МЕЖДУ разделами отчёта и между C-утверждениями; пересчитай арифметику
(сборка t/док, часы на 512 доков, FLOP-оценки, доли в %). Если число в одном месте —
одно, в другом — другое, и пересчёт это подтверждает — это противоречие.>
## Недостаточные оговорки
<что заявлено как факт, но это оценка (и наоборот)>
## Итог
<2–4 предложения>
VERDICT: PASS|REVISE|FAIL
REVIEW_QWEN4_DONE

КРИТЕРИИ: PASS = существенных ошибок нет; REVISE = поправки к числам/формулировкам,
направление верное; FAIL = ключевое утверждение опровергнуто или арифметика не сходится.
Сомневаешься — PARTIAL/UNVERIFIABLE, не угадывай в пользу автора.

══════════════════ УТВЕРЖДЕНИЯ C5–C14 ══════════════════
C5: Для GPU-режима нужны 5 device-mismatch правок: (1) Mx→DEV в _mk_hook, (2) hF_row→DEV
    в _mk_oracle, (3) z→.cpu() в _run_fwd (для hybrid), (4) pairing-ref на DEV,
    (5) z_F-матмульти на DEV. decide()/boot_ci device-независимы (Python-lists).
C6: forward на T4 ≠ forward на CPU побитово (смена машины); fp64-метрики device-инвариантны
    до ~1e-15.
C7: Замеры (локально 12-core, load≈13): metric fp64 [60,248320]: 1t=0.469s, 2t=0.290s,
    6t=0.255s; matmul fp32 [60,1024]@[1024,248320]: 1t=0.401s, 2t=0.270s, 6t=0.268s;
    t_1doc=1.50s (preflight, 12t). Сборка: 13×1.5 + 16×0.27 + 12×0.26 ≈ 27 s/док.
    (ВНИМАНИЕ: в первом проходе C3=CONTRADICTED — метрик 15, не 12; пересчитай сборку.)
C8: Kaggle 2vCPU: ~70–110 s/док ⇒ 512 доков ≈ 10–15 ч.
C9: T4 (TU104): 8.1 TFLOPS FP32, 16 GB GDDR6 @ 320 GB/s, PCIe 3.0 x16 (~16 GB/s),
    bf16 tensor cores НЕТ (есть FP16 tensor).
C10: T4-оценки: форвард 0.8B×64 ток ≈ 1.0e11 FLOP ⇒ 0.3–0.7 s; z-матмульти ~1–2 ms;
     D2H 13×59.6 MB ≈ 775 MB/док ⇒ ~50 ms; fp64-метрика ~6–10 ms.
C11: Варианты для 512 доков: (a) CPU-only ~10–15 ч; (b) hybrid (fwd+mm на T4, fp64 на 2vCPU)
     ~9.5 s/док ⇒ ~1.3 ч; (c) full-GPU ~6.7 s/док ⇒ ~1 ч.
C12: r3 Kaggle-ран упал за 5 s: TypeError zeros() dtype=str; лог содержит SB5_SESSION_RC=1 t=5s
     и SB5_KAGGLE_SESSION_DONE. Т.е. r3 analyze никогда не исполнялся.
C13: canary v2–v4: GPU=Tesla T4 vram=14.56 torch=2.11.0+cu130 tf=5.20.2; датасет примонтирован
     (40 файлов + model_small/ папкой); crash в find_ds ДО загрузки модели.
C14: machine_sha 47801d2a = sha256 текущего e16s_sb5.py (первые 8 hex).

══════════════════ ОТЧЁТ (исследуемый) ══════════════════
# T4-GPU вопрос по SB5: что можно перенести и сколько это даёт (замеры 06.12)

Статус: ДАННЫЕ ЧАСТИЧНЫЕ — CPU-разложение замерено локально (чистый замер, min-of-5 + warmup);
T4-замеры ждут canary v5 (prism-sb5-t4canary, в очереди >3ч). v1–v4 — NO_DATASET-баги canary,
не машины; v2–v4 доказали: T4 + torch 2.11.0+cu130 + transformers 5.20.2 работают, датасет монтируется.

## Вопрос
«Даже если часть метрик на CPU — остальное можно на GPU? Проверяй, а не отписывайся.»

## 1. Структурно — ДА, split возможен (код прочитан, не угадано)
Пер-док цикл analyze (e16s_sb5.py, A_TRIO=[3,11,23], ARM=[base,chord,oracle,null_rand,null_wrong]):
- **13 форвардов**: 1 base + 3 слоя × (3 arms + 1 oracle) = 1+12.
  (В черновике было «12» — пересчёт по коду: line 936 base + line 967 arms-цикл ×3 + line 970 oracle ×3.)
- **16 full-матмультов** [n,1024]@[1024,248320], n≈60: 13 z (по одному в каждом _run_fwd: hs24@E_Q_Gᵀ)
  + 1 z_F (h_F[24]@E_F_Gᵀ) + 2 pairing-ref (ref0, ref_m1: h_Q[24]@E_Q_Gᵀ, ≤64 строк).
- **12 fp64-метрик** (_metric): log_softmax×2 + KL + agree + NLL + tolist на [n,248320].

- Форварды: `S3.fwd_hs(mQ_G, ids.to(DEV))` — уже параметризован DEV.
- GDN (18 слоёв, qwen3_5): fallback `torch_chunk_gated_delta_rule` (transformers, read с диска) —
  ВЕКТОРИЗОВАН: chunk-матмульты; Python-цикл идёт ПО ЧАНКАМ (T=64, chunk=64 ⇒ 1 итерация), не по
  позициям. НО: внутри чанка есть цикл по 64 индексам с small-матмультами ([B,H,i,i]×[B,H,i,D])
  ⇒ ≈18×64 ≈ 1152 small-матмультов на форвард — это реалистичный вклад в t_fwd на GPU
  (≈25–60 ms при 20–50 µs launch overhead). `causal_conv1d_fn` = один F.conv1d.
  recurrent-ветка (по позициям) — только single-token decode, не наш путь.
- Точки device-mismatch для GPU-режима (5 правок):
  1. `_mk_hook`: Mx → DEV (M.to(z.dtype) держит device; zs@Mᵀ упадёт CUDA/CPU).
  2. `_mk_oracle`: hF_row → DEV.
  3. `_run_fwd`: z → .cpu() перед возвратом (для hybrid-варианта; для full-GPU — метрики на DEV).
  4. pairing-ref: `h_Q[24].float() @ E_Q_G.T` — E_Q_G на DEV ⇒ ref-матмульты в DEV + .cpu().
  5. z_F-матмульти (h_F[24]@E_Fᵀ) — на DEV.
  decide()/boot_ci — по Python-lists (kl_pos.tolist()) — device-независимы, не трогаются.
- Числа: forward на T4 ≠ forward на CPU побитово (другие BLAS-ядра) ⇒ это СМЕНА МАШИНЫ
  (правило 10): новая ревизия, TZ-правка, ревью, пре-рег. fp64-метрики при этом — те же
  (элементарные fp64-опы, device-инвариантны до ~1e-15; сигнал 0.015–0.024, floor 0.045).

## 2. CPU-разложение t/док (локально, 12-core, n=60/doc, V=248320)
Чистый замер 06.12 (min-of-5 + warmup, load записан; предыдущие 1.85/1.47 s/оп — шумные
single-shot под load 30 — 7×-аутляйр 12.74 s на той же операции зафиксирован и отвергнут):
| операция | 1t | 2t | 6t | (load 1–5 мин) |
|---|---|---|---|---|
| metric fp64 [60,248320] | 0.469 s | 0.290 s | 0.255 s | ~13 |
| matmul fp32 [60,1024]@[1024,248320] | 0.401 s | 0.270 s | 0.268 s | ~13 |

t_fwd локально: t_1doc=1.50 s (preflight e16s_sb3a_layers_r1.log, 12t).
Сборка: 13×1.5 + 16×0.27 + 12×0.26 ≈ **19.5 + 4.3 + 3.1 ≈ 27 s/док** (локально, 6t).
Kaggle 2vCPU: метрики/матмульты ~×1.1–1.7 (1t→2t: 0.47→0.29, 0.40→0.27 — насыщение),
форвард ×~3–5 (12t→2t) ⇒ ~70–110 s/док ⇒ **512 доков ≈ 10–15 ч** (2 сессии по ~11h,
SESSION_BUDGET+resume на месте).

## 3. Что даёт GPU (оценки до canary; canary меряет факт)
- T4 (TU104): **8.1 TFLOPS FP32** (16 TFLOPS FP16-tensor; bf16-tensor НЕТ — Turing),
  **16 GB GDDR6 @ 320 GB/s** (НЕ HBM2), PCIe 3.0 x16 (~16 GB/s). [В черновике были числа A100.]
- Форвард 0.8B × 64 токена ≈ 1.0e11 FLOP ⇒ 8.1T×(0.25–0.45) + small-опсы (1152) ≈ **0.3–0.7 s**.
- z-матмульти: 3.0e9 FLOP ⇒ **~1–2 ms** штучно.
- D2H: z = 60×248320×4B ≈ 59.6 MB × 13 ≈ 775 MB/док ⇒ **~50 ms** (PCIe).
- fp64-метрика НА T4: data-movement ~1.2 GB/метрика / 320 GB/s ≈ 4 ms + fp64-ALU
  (0.25 TFLOPS, ~6e8 ops) ≈ 2.4 ms ⇒ **~6–10 ms** (против ~0.3 s на 2-vCPU CPU — ~40×).
- Варианты (512 доков):
  (a) CPU только (Kaggle 2vCPU): ~10–15 h (2 сессии).
  (b) HYBRID (форварды+матмульты на T4, fp64-метрики на 2-vCPU):
      ~13×0.5 + 0.02 + 0.05 + 12×0.29 ≈ 9.5 s/док ⇒ **~1.3 h** (ускорение ~7–10×).
  (c) FULL GPU (всё на T4): ~13×0.5 + 0.02 + 0.1 ≈ 6.7 s/док ⇒ **~1 h** (ускорение ~10–15×).
  ⇒ При T4-скоростях (b) и (c) близки; (c) проще по коду (все тензоры на DEV, один D2H не нужен),
  (b) даёт независимую fp64-проверку чисел на CPU. Сигнал 0.015–0.024 vs floor 0.045 —
  fp64-device-инвариантность 1e-15 заведомо безопасна.

## 4. Побочные находки (важнее GPU-вопроса)
1. **r3 «COMPLETE» Kaggle-ран никогда не исполнял analyze**: ядро упало за 5 s —
   `TypeError: zeros() received an invalid combination of arguments - got (int, int, int, dtype=str)`
   (манифест хранит 'torch.float16' строкой; Kaggle-torch 2.x не принимает str-dtype; локально
   путь не исполнялся — store брался mmap'ом). Лог: /tmp/ksb5_r3/prism-e16s-sb5-restore.log:
   `SB5_SESSION_RC=1 t=5s` + `SB5_KAGGLE_SESSION_DONE` (маркер есть, RC=1 — маркер обёртки,
   не успеха). Фикс в актуальном коде (_get_dtype, line 127–133, docstring зафиксировал
   «ловился только на ядре»); r4-ядро собрано с ним (machine_sha 47801d2a = sha256 текущего
   e16s_sb5.py — перепроверено 06.12).
2. Kaggle-T4 факт (canary v2–v4): `GPU=Tesla T4 vram=14.56, torch=2.11.0+cu130, tf=5.20.2`.
   Модель с Kaggle ещё НЕ грузилась (crash v2–v4 был в find_ds до загрузки) — canary v5 дойдёт
   до загрузки и форвардов.
3. Датасет prism-e16s-sb5 монтируется: /kaggle/input/datasets/voroninmichael/prism-e16s-sb5
   (40 файлов в корне + model_small/ ПАПКОЙ вместо model_small.tar) — canary v5 это обрабатывает.

## 5. Что дальше
- canary v5: t_fwd_gpu, t_fwd_cpu2t, t_z_matmul_gpu, t_metric64_gpu, t_metric64_cpu2t, t_d2h
  ⇒ таблица (b)/(c) становится замера, не оценки.
- Решение (твой выбор, не единоличничаю): (a) CPU r4 сейчас; (b) hybrid r5-машина;
  (c) full-GPU r5-машина. Любой из (b)/(c) = TZ-ревизия + ревью + пре-рег (смена машины).


══════════════════ ДОКАЗАТЕЛЬСТВО: код (для C5) ══════════════════
[def _mk_hook]
def _mk_hook(sl: slice, Mx):  # TZ §1: z_in' = z_in @ Mx на ВСЁМ входе блока (срез sl по оси T)
    def h(module, inputs):
        z = inputs[0]
        assert z.dim() == 3, f"hook: ожидан [B,T,D], получен {tuple(z.shape)}"
        if (sl.stop or z.shape[1]) - sl.start <= 1:
            raise RuntimeError(...)
        z_m = z[0, sl.start:sl.stop].float()
        # ... подстановка: z[0, sl] = (z_m @ Mx.T.to(z_m.dtype))  (карта в конвенции h @ A)
        ...
    return h

[def _mk_oracle]
def _mk_oracle(sl: slice, hF_row):
    def h(module, inputs):
        z = inputs[0]
        assert z.dim() == 3, f"oracle: ожидан [B,T,D], получен {tuple(z.shape)}"
        n = (sl.stop or z.shape[1]) - sl.start
        if hF_row.shape[0] != n: raise RuntimeError(...)
        ...  # подстановка z[0, sl] = hF_row (в float)
    return h

[def _run_fwd — ключевые строки]
    for l, Mx in (map_per_l or {}).items():
        hooks.append(core.layers[l].register_forward_pre_hook(_mk_hook(slv, Mx)))
    for l, H in (oracle_per_l or {}).items():
        hooks.append(core.layers[l].register_forward_pre_hook(_mk_oracle(slv, H)))
    hs = S3.fwd_hs(mQ_G, ids.to(DEV))
    hs24 = hs[24][0, M.ROWMIN:].float()
    z = hs24 @ E_Q_G.T
    return {l: z for l in src}, z

[per-doc цикл — pairing-ref и z_F строки]
    z_F = st["h_F"][24][sl].float() @ E_F_G.T
    ref0 = (st["h_Q"][24][int(base_off[di]): int(base_off[di]) + min(npos, 64)].float()
            @ E_Q_G.T)
    ref_m1 = (st["h_Q"][24][o_m1: o_m1 + min(npos, 64)].float() @ E_Q_G.T)
    # decide()/boot_ci работают по Python-lists: buf["kl_pos"].extend(kl.tolist())

══════════════════ ДОКАЗАТЕЛЬСТВО: canary-ячейка (C13) ══════════════════

import sys, time, json, hashlib, tarfile, os, transformers
sys.modules["fla"] = None
import torch

def timeit(f, reps=3, warmup=1):
    for _ in range(warmup):
        f()
    ts = []
    for _ in range(reps):
        s = time.time(); f(); ts.append(time.time() - s)
    return min(ts)

out = {"torch": torch.__version__, "transformers": transformers.__version__,
       "cuda_avail": torch.cuda.is_available()}
if not torch.cuda.is_available():
    print("T4CANARY_NO_CUDA"); sys.exit(1)
torch.cuda.init()
dev = torch.device("cuda")
p = torch.cuda.get_device_properties(0)
out["gpu"] = p.name
out["vram_GB"] = round(p.total_memory / 2**30, 2)
print(f"GPU={p.name} vram={out['vram_GB']}, torch={torch.__version__}, tf={transformers.__version__}")

def find_ds():
    for base in ["/kaggle/input/datasets", "/kaggle/input"]:
        for root, dirs, files in os.walk(base):
            if "MANIFEST.json" in files:
                return root
    raise SystemExit("T4CANARY_NO_DATASET")

ds = find_ds()
man = json.load(open(os.path.join(ds, "MANIFEST.json")))
dst = "/kaggle/working/model_rebuilt"
os.makedirs(dst, exist_ok=True)
b = man["model_bundle"]["bundle"]
tar_path = os.path.join(ds, b["file"])
if os.path.isfile(tar_path):
    with tarfile.open(tar_path) as tf:
        tf.extractall(path=dst, filter="data")
elif os.path.isdir(os.path.join(ds, "model_small")):
    for fn in os.listdir(os.path.join(ds, "model_small")):
        src = os.path.join(ds, "model_small", fn)
        if os.path.isfile(src) and not os.path.exists(os.path.join(dst, fn)):
            open(os.path.join(dst, fn), "wb").write(open(src, "rb").read())
else:
    raise SystemExit("T4CANARY_NO_MODEL_FILES")
for f, d in man["model_bundle"].items():
    if f == "bundle":
        continue
    outp = os.path.join(dst, f)
    if os.path.isfile(outp) and hashlib.sha256(open(outp, "rb").read()).hexdigest() == d["sha256_full"]:
        continue
    raw = b"".join(open(os.path.join(ds, pp["file"]), "rb").read() for pp in d["parts"])
    assert hashlib.sha256(raw).hexdigest() == d["sha256_full"], "склейка модели != оригиналу"
    open(outp, "wb").write(raw)
print("model rebuilt at", dst)

from transformers import AutoModelForCausalLM
s = time.time()
m = AutoModelForCausalLM.from_pretrained(dst, dtype=torch.float32).eval().to(dev)
out["t_model_load_gpu_s"] = round(time.time() - s, 1)
core = m.model

ids = torch.randint(0, 1000, (1, T), device=dev)

def fwd():
    with torch.no_grad():
        return core(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                    output_hidden_states=True)

out["t_fwd_gpu_s_64tok"] = round(timeit(fwd, reps=5, warmup=2), 3)
hs24 = torch.randn(T, D, device=dev)
E = core.embed_tokens.weight.detach().float()
out["t_z_matmul_gpu_s"] = round(timeit(lambda: hs24 @ E.T, reps=5, warmup=2), 4)
z = hs24 @ E.T
out["z_bytes_MB"] = round(z.numel() * 4 / 1e6, 1)
out["t_d2h_s"] = round(timeit(lambda: z.cpu(), reps=5, warmup=2), 4)

z_c = torch.randn(n, V, device=dev)
z_F = torch.randn(n, V, device=dev)
tg = torch.randint(0, V, (n,), device=dev)

def metric_gpu():
    lc = torch.log_softmax(z_c.double(), -1); lf = torch.log_softmax(z_F.double(), -1)
    pc = lc.exp()
    kl = (pc * (lc - lf)).sum(1)
    agree = (z_c.argmax(1) == z_F.argmax(1)).double()
    nll = -lc.gather(1, tg[:, None]).squeeze(1)
    return float(kl.sum()), float(agree.sum()), float(nll.sum())
out["t_metric64_gpu_s"] = round(timeit(metric_gpu, reps=5, warmup=2), 4)

z_c2, z_F2, tg2 = z_c.cpu(), z_F.cpu(), tg.cpu()
torch.set_num_threads(2)
def metric_cpu():
    lc = torch.log_softmax(z_c2.double(), -1); lf = torch.log_softmax(z_F2.double(), -1)
    pc = lc.exp()
    kl = (pc * (lc - lf)).sum(1)
    agree = (z_c2.argmax(1) == z_F2.argmax(1)).double()
    nll = -lc.gather(1, tg2[:, None]).squeeze(1)
    return float(kl.sum()), float(agree.sum()), float(nll.sum())
out["t_metric64_cpu2t_s"] = round(timeit(metric_cpu, reps=5, warmup=2), 3)
torch.set_num_threads(1)

m.cpu()
ids_c = torch.randint(0, 1000, (1, T))
torch.set_num_threads(2)
def fwd_cpu():
    with torch.no_grad():
        return core(input_ids=ids_c, attention_mask=torch.ones_like(ids_c), use_cache=False,
                    output_hidden_states=True)
out["t_fwd_cpu2t_s_64tok"] = round(timeit(fwd_cpu, reps=3, warmup=1), 3)
out["vram_peak_GB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)

print("SB5_T4CANARY_JSON=" + json.dumps(out))
print("T4CANARY_DONE")


══════════════════ ДОКАЗАТЕЛЬСТВО: логи (C12, C13) ══════════════════
[r3: /tmp/ksb5_r3/prism-e16s-sb5-restore.log]
stde Traceback (most recent call last):
stde   File "/kaggle/working/e16/e16s_sb5.py", line 1031, in <module>
stde     sys.exit(main())
stde   File "/kaggle/working/e16/e16s_sb5.py", line 1025, in main
stde     return analyze(tr, a.n_docs, a.n_eval_pos_cap)
stde TypeError: zeros() received an invalid combination of arguments - got (int, int, int, dtype=str), but expected one of:
stde   * (tuple of ints size, *, tuple of names names, torch.dtype dtype = None, torch.layout layout = None, torch.device device = None, bool pin_memory = False, bool requires_grad = False)
stdo SB5_SESSION_RC=1 t=5s
stdo SB5_KAGGLE_SESSION_DONE

[canary v4: /tmp/ksb5_t4c4/prism-sb5-t4canary.log]
stdo GPU=Tesla T4 vram=14.56, torch=2.11.0+cu130, tf=5.20.2
stdo DBG_DIR /kaggle/input n_files= 0 n_dirs= 1
stdo DBG_DIR /kaggle/input/datasets n_files= 0 n_dirs= 1
stdo DBG_DIR /kaggle/input/datasets/voroninmichael n_files= 0 n_dirs= 1
stdo DBG_DIR /kaggle/input/datasets/voroninmichael/prism-e16s-sb5 n_files= 40 n_dirs= 1
stdo DBG_DIR /kaggle/input/datasets/voroninmichael/prism-e16s-sb5/model_small n_files= 8 n_dirs= 0
stdo DBG_FILES .../model_small ['chat_template.jinja', 'config.json', 'merges.txt', 'model.safetensors.index.json', 'preprocessor_config.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json']
stde SystemExit: T4CANARY_NO_DATASET

[preflight: logs/E16s/e16s_sb3a_layers_r1.log]
[22:29:55] preflight: t_1doc=1.50s t_est=1846s (потолок 7200)

══════════════════ ДОКАЗАТЕЛЬСТВО: замеры (C7) ══════════════════
threads=1 load=13.46: metric min=0.469 med=0.523 s | matmul min=0.401 med=0.432 s
threads=2 load=12.62: metric min=0.290 med=0.295 s | matmul min=0.270 med=0.274 s
threads=6 load=12.17: metric min=0.255 med=0.272 s | matmul min=0.268 med=0.286 s
(metric = log_softmax×2 fp64 + KL + agree + NLL + tolist на [60, 248320];
 matmul = [60,1024] @ [1024,248320] fp32; min-of-5 + warmup)
[sha256sum experiments/e16/e16s_sb5.py | cut -c1-8 → 47801d2a]

══════════════════ ЧТО УЖЕ ОЦЕНЕНО В ПЕРВОМ ПРОХОДЕ (C1–C4) ══════════════════
C1: CONFIRMED (13 форвардов = 1 base + 3×(3 arms + 1 oracle)).
C2: CONFIRMED (16 матмультов = 13 z + 1 z_F + 2 pairing-ref ≤64 строк).
C3: CONTRADICTED — метрик 15, не 12 (3 base + 9 arms + 3 oracle).
C4: частично опровергнута по мотиву: цикл for i in range(1, chunk_size) — element-wise
    ops (clone + broadcast-mul + sum), НЕ small-матмульты; векторизация/чанк-цикл/conv1d
    подтверждены.
(Ниже — полный текст первого прохода для контекста)
THINKING:
Let me carefully review each claim C1-C14 against the evidence provided.

C1: "На док 13 форвардов: 1 base + 3 слоя × (3 arms + 1 oracle) = 1+12."

Evidence: The per-doc loop shows:
- `_, z_full = _run_fwd(core, ids_use, n_pos=n_use)` — 1 base forward
- For each l in A_TRIO (3 layers): for each arm in arms (chord, null_rand, null_wrong = 3 arms): `_run_fwd` — 3×3 = 9 forwards
- For each l in A_TRIO: oracle `_run_fwd` — 3 forwards
- Total: 1 + 9 + 3 = 13. ✓

The claim says "1 base + 3 слоя × (3 arms + 1 oracle) = 1+12" = 13. CONFIRMED.

C2: "На док 16 full-матмультов [n,1024]@[1024,248320], n≈60: 13 z (hs24@E_Q_Gᵀ в каждом _run_fwd) + 1 z_F (h_F[24]@E_F_Gᵀ) + 2 pairing-ref (ref0, ref_m1)."

Let me count matmuls in the per-doc loop:
- z_F: `st["h_F"][24][sl].float() @ E_F_G.T` — 1 matmul
- ref0: `st["h_Q"][24][...].float() @ E_Q_G.T` — 1 matmul
- ref_m1: `st["h_Q"][24][o_m1:...].float() @ E_Q_G.T` — 1 matmul
- base forward: `_run_fwd` returns z = hs24 @ E_Q_G.T — 1 matmul
- 9 arm forwards: each _run_fwd has 1 z matmul — 9 matmuls
- 3 oracle forwards: each _run_fwd has 1 z matmul — 3 matmuls

Total: 1 (z_F) + 2 (pairing refs) + 1 (base) + 9 (arms) + 3 (oracle) = 16. ✓

Wait, but the claim says "13 z (hs24@E_Q_Gᵀ в каждом _run_fwd)". There are 13 _run_fwd calls (1 base + 9 arms + 3 oracle), each with 1 z matmul = 13. Plus 1 z_F + 2 pairing refs = 16. ✓

But wait — the pairing refs use `min(npos, 64)` rows, so they're [≤64, 1024]@[1024, 248320], not [n,1024]@[1024,248320] with n≈60. The claim says "2 pairing-ref (ref0, ref_m1: h_Q[24]@E_Q_Gᵀ, ≤64 строк)" — actually the claim C2 says "16 full-матмультов [n,1024]@[1024,248320], n≈60" but then lists "2 pairing-ref" which are ≤64 rows. The report itself says "≤64 строк" for pairing refs. So the claim C2 as stated says all 16 are [n,1024]@[1024,248320] with n≈60, but 2 of them are ≤64 rows. Hmm, n≈60 and ≤64 are close. Actually n_av = npos - 1 where npos is the number of eval positions. The report says n≈60/doc. The pairing refs use min(npos, 64) rows. If npos ≈ 60, then min(60, 64) = 60. So they're also ~60 rows. OK so this is consistent.

Actually wait, let me re-read C2: "13 z (hs24@E_Q_Gᵀ в каждом _run_fwd) + 1 z_F (h_F[24]@E_F_Gᵀ) + 2 pairing-ref (ref0, ref_m1)". 13+1+2 = 16. ✓

But hold on — is the z matmul in _run_fwd really [n,1024]@[1024,248320]? In _run_fwd: `hs24 = hs[24][0, M.ROWMIN:].float()` then `z = hs24 @ E_Q_G.T`. hs24 has shape [T - ROWMIN, 1024] where T is the full sequence length of ids_use. ids_use = docs_all[di][:, :n_use + M.ROWMIN], so T = n_use + ROWMIN. Then hs24 = hs[24][0, ROWMIN:] has shape [n_use, 1024]. So z is [n_use, V]. n_use = n_av ≈ 60. So yes, [n,1024]@[1024,248320] with n≈60. ✓

But wait — the forward pass itself processes the full sequence (n_use + ROWMIN tokens), and the hidden states hs[24] would be [1, T, 1024] where T = n_use + ROWMIN. Then hs24 = hs[24][0, ROWMIN:] = [n_use, 1024]. So the z matmul is [n_use, 1024] @ [1024, V]. ✓

Hmm, but actually there's a subtlety: the claim says "13 z (hs24@E_Q_Gᵀ в каждом _run_fwd)". Each _run_fwd call does exactly one such matmul. There are 13 _run_fwd calls. ✓

So C2: 16 matmuls total. CONFIRMED.

Wait, but I should double check: are there any other matmuls in the per-doc loop? Let me scan... The per-doc loop code shows:
- z_F matmul
- ref0 matmul
- ref_m1 matmul
- base _run_fwd (contains z matmul)
- arms loop: 3 layers × 3 arms = 9 _run_fwd (each contains z matmul)
- oracle loop: 3 layers × 1 oracle = 3 _run_fwd (each contains z matmul)

Total _run_fwd calls: 1 + 9 + 3 = 13. Each has 1 z matmul. Plus 3 explicit matmuls (z_F, ref0, ref_m1). Total 16. ✓

C3: "На док 12 fp64-метрик (_metric: log_softmax×2 + KL + agree + NLL + tolist)."

Let me count _metric calls in the per-doc loop:
- `for l in A_TRIO: _metric(acc["base"][l], ...)` — 3 calls
- For each l in A_TRIO, for each arm (3 arms): `_metric(acc[arm][l], ...)` — 3×3 = 9 calls
- For each l in A_TRIO: `_metric(acc["oracle"][l], ...)` — 3 calls

Total: 3 + 9 + 3 = 15 calls to _metric.

Hmm, the claim says 12. Let me recount.

Actually wait. Let me re-read the code:

```python
for l in A_TRIO:
    _metric(acc["base"][l], z_full[:n_use], z_F, tg)
# послойно независимые forward: интервенция НА ОДНОМ слое ℓ (иначе атрибуция невозможна)
for l in A_TRIO:
    k = doc2fold[di]
    Wc = Wf[l][k]
    arms = {"chord": Wc,
            "null_rand": PM.distance_matched_null(Wc, Qrand[k]),
            "null_wrong": Wf[A_TRIO[(A_TRIO.index(l) + 1) % 3]][k]}
    for arm, Wmap in arms.items():
        got, _ = _run_fwd(core, ids_use, map_per_l={l: Wmap}, n_pos=n_use)
        _metric(acc[arm][l], got[l][:n_use], z_F, tg)
    got_o, _ = _run_fwd(core, ids_use, n_pos=n_use, oracle_per_l={
        l: st["h_F"][l][sl]})       # ТОТ ЖЕ срез sl (n_use строк) и та же n_pos
    _metric(acc["oracle"][l], got_o[l][:n_use], z_F, tg)
```

So:
- base: 3 _metric calls (one per layer)
- arms: 3 layers × 3 arms = 9 _metric calls
- oracle: 3 _metric calls

Total: 3 + 9 + 3 = 15 _metric calls per doc.

The claim C3 says 12. That's CONTRADICTED — it should be 15.

Wait, let me re-read the report: "**12 fp64-метрик** (_metric): log_softmax×2 + KL + agree + NLL + tolist на [n,248320]."

Hmm, but maybe the report is counting differently. Let me think... 12 = 3 layers × 4 arms? No, there are 5 arms (base, chord, oracle, null_rand, null_wrong). 3 × 5 = 15. Or maybe 12 = 3 layers × (3 arms + 1 oracle) = 12, forgetting the base? The base metric is also computed (3 calls). So 12 + 3 = 15.

Actually, wait. Let me re-read the claim more carefully. C3 says "На док 12 fp64-метрик". The report says "12 fp64-метрик (_metric)". But the code shows 15 _metric calls. So this is CONTRADICTED.

Hmm, but wait. Let me look at the assembly calculation in C7: "Сборка: 13×1.5 + 16×0.27 + 12×0.26 ≈ 27 s/док". If there are 15 metrics, then it should be 15×0.26 = 3.9, not 12×0.26 = 3.12. Let me check: 13×1.5 = 19.5, 16×0.27 = 4.32, 12×0.26 = 3.12. Total = 26.94 ≈ 27. If 15 metrics: 19.5 + 4.32 + 3.9 = 27.72. Still ≈27-28. So the assembly number is roughly the same, but the count of 12 is wrong.

Actually, hold on. Let me reconsider. Maybe the report counts "12 fp64-метрик" as the number of _metric calls excluding base? No, that doesn't make sense either. Or maybe the report is counting per-arm-per-layer metrics: 3 layers × 4 non-base arms = 12? But base is also a metric.

Actually, I think the report might have made an error. Let me count again very carefully:

Per doc:
1. base forward → _metric for each of 3 layers = 3 metrics
2. For each of 3 layers:
   - chord arm → _metric = 1
   - null_rand arm → _metric = 1
   - null_wrong arm → _1
   - oracle → _metric = 1
   So per layer: 4 metrics. 3 layers × 4 = 12.
3. Plus base: 3 metrics.

Total: 12 + 3 = 15.

So the report says 12 but the code shows 15. This is a contradiction. The report's "12 fp64-метрик" is wrong; it should be 15.

Wait, but maybe I'm miscounting. Let me look at the code structure again:

```python
for l in A_TRIO:
    _metric(acc["base"][l], z_full[:n_use], z_F, tg)
```
This is 3 calls (one per layer in A_TRIO).

```python
for l in A_TRIO:
    ...
    for arm, Wmap in arms.items():
        ...
        _metric(acc[arm][l], got[l][:n_use], z_F, tg)
    ...
    _metric(acc["oracle"][l], got_o[l][:n_use], z_F, tg)
```
This is 3 layers × (3 arms + 1 oracle) = 12 calls.

Total: 3 + 12 = 15.

So C3 is CONTRADICTED. The correct count is 15, not 12.

Hmm, but wait. Let me re-read the report section 1:

"- **12 fp64-метрик** (_metric): log_softmax×2 + KL + agree + NLL + tolist на [n,248320]."

And the assembly: "13×1.5 + 16×0.27 + 12×0.26 ≈ 19.5 + 4.3 + 3.1 ≈ 27 s/док"

If the correct count is 15, then the assembly should be 13×1.5 + 16×0.27 + 15×0.26 = 19.5 + 4.32 + 3.9 = 27.72 ≈ 28 s/док. The difference is small (27 vs 28), but the count is wrong.

Actually, wait. I need to be more careful. Let me re-read the claim C3: "На док 12 fp64-метрик (_metric: log_softmax×2 + KL + agree + NLL + tolist)."

Hmm, is it possible that the report is counting the number of distinct metric computations rather than the number of _metric calls? No, _metric is called 15 times.

Or maybe the report considers that base metrics are not "fp64-метрики" in the same sense? No, _metric uses .double() for all.

I think C3 is CONTRADICTED. The code shows 15 _metric calls per doc, not 12.

Wait, actually, let me reconsider one more time. Is it possible that the base _metric calls are outside the per-doc loop? Let me look at the code structure:

```python
        _, z_full = _run_fwd(core, ids_use, n_pos=n_use)             # base
        ...
        for l in A_TRIO:
            _metric(acc["base"][l], z_full[:n_use], z_F, tg)
```

This is inside the per-doc loop (the `for di in ...` loop). So yes, 3 base _metric calls per doc.

OK so C3 is CONTRADICTED: 15, not 12.

Hmm, but actually, wait. Let me reconsider the possibility that the report is correct and I'm wrong. Let me count the _metric calls one more time by looking at the exact code:

```python
for l in A_TRIO:
    _metric(acc["base"][l], z_full[:n_use], z_F, tg)
```
A_TRIO = [3, 11, 23], so 3 iterations. 3 _metric calls.

```python
for l in A_TRIO:
    k = doc2fold[di]
    Wc = Wf[l][k]
    arms = {"chord": Wc,
            "null_rand": PM.distance_matched_null(Wc, Qrand[k]),
            "null_wrong": Wf[A_TRIO[(A_TRIO.index(l) + 1) % 3]][k]}
    for arm, Wmap in arms.items():
        got, _ = _run_fwd(core, ids_use, map_per_l={l: Wmap}, n_pos=n_use)
        _metric(acc[arm][l], got[l][:n_use], z_F, tg)
    got_o, _ = _run_fwd(core, ids_use, n_pos=n_use, oracle_per_l={
        l: st["h_F"][l][sl]})
    _metric(acc["oracle"][l], got_o[l][:n_use], z_F, tg)
```

For each l in A_TRIO (3 iterations):
- arms dict has 3 entries: chord, null_rand, null_wrong
- for arm in arms: 3 _metric calls
- oracle: 1 _metric call
- Total per l: 4 _metric calls

3 layers × 4 = 12 _metric calls.

Plus the 3 base _metric calls = 15 total.

So yes, 15 _metric calls per doc. C3 says 12. CONTRADICTED.

Hmm, but wait. Actually, I want to be really careful here. Let me re-read the report's claim one more time:

"- **12 fp64-метрик** (_metric): log_softmax×2 + KL + agree + NLL + tolist на [n,248320]."

And then the assembly: "13×1.5 + 16×0.27 + 12×0.26 ≈ 19.5 + 4.3 + 3.1 ≈ 27 s/док"

Hmm, 12×0.26 = 3.12. And 13×1.5 = 19.5. 16×0.27 = 4.32. Total = 26.94 ≈ 27.

If it were 15 metrics: 15×0.26 = 3.9. Total = 19.5 + 4.32 + 3.9 = 27.72 ≈ 28.

So the assembly is slightly off but not dramatically. The key issue is the count of 12 vs 15.

Actually, hold on. I just realized something. Let me re-read the report more carefully. The report says:

"- **13 форвардов**: 1 base + 3 слоя × (3 arms + 1 oracle) = 1+12."
"- **16 full-матмультов** [n,1024]@[1024,248320], n≈60: 13 z (по одному в каждом _run_fwd: hs24@E_Q_Gᵀ) + 1 z_F (h_F[24]@E_F_Gᵀ) + 2 pairing-ref (ref0, ref_m1: h_Q[24]@E_Q_Gᵀ, ≤64 строк)."
"- **12 fp64-метрик** (_metric): log_softmax×2 + KL + agree + NLL + tolist на [n,248320]."

So the report claims 12 fp64 metrics. But the code shows 15. This is a clear contradiction.

Wait, unless... the report is counting only the non-base metrics? 3 layers × 4 (3 arms + 1 oracle) = 12. And the base metrics (3) are not counted? But the report says "12 fp64-метрик (_metric)" which implies all _metric calls. And the assembly uses 12×0.26.

Hmm, but actually, maybe the report is correct in a different way. Let me think about what "12 fp64-метрик" could mean. If we count per (layer, arm) pairs:
- base: 3 layers × 1 = 3
- chord: 3 layers × 1 = 3
- null_rand: 3 layers × 1 = 3
- null_wrong: 3 layers × 1 = 3
- oracle: 3 layers × 1 = 3
Total: 15.

Or maybe the report is counting per layer: 3 layers × 5 arms = 15. No.

Or maybe the report is counting 12 = 3 layers × 4 arms (excluding base)? That would be 12, but then the base metrics are missing.

I think the most likely explanation is that the report forgot to count the 3 base _metric calls. The correct count is 15.

So C3: CONTRADICTED. The code shows 15 _metric calls per doc (3 base + 12 arm/oracle), not 12.

Actually, wait. I need to reconsider. Let me re-read the claim C3 one more time: "На док 12 fp64-метрик (_metric: log_softmax×2 + KL + agree + NLL + tolist)."

Hmm, is it possible that the report is counting the number of _metric calls that involve fp64 computation? All _metric calls use .double(), so all 15 are fp64. No.

OK, I'm confident: C3 is CONTRADICTED. The correct count is 15.

But wait, this affects C7 as well. Let me check C7.

C7: "Замеры (локально 12-core, load≈13): metric fp64 [60,248320]: 1t=0.469s, 2t=0.290s, 6t=0.255s; matmul fp32 [60,1024]@[1024,248320]: 1t=0.401s, 2t=0.270s, 6t=0.268s; t_1doc=1.50s (preflight, 12t). Сборка: 13×1.5 + 16×0.27 + 12×0.26 ≈ 27 s/док."

The measurements match the evidence:
- metric: 1t=0.469, 2t=0.290, 6t=0.255 ✓
- matmul: 1t=0.401, 2t=0.270, 6t=0.268 ✓
- t_1doc=1.50s ✓

The assembly: 13×1.5 + 16×0.27 + 12×0.26 = 19.5 + 4.32 + 3.12 = 26.94 ≈ 27.

But if the correct metric count is 15 (not 12), then the assembly should be 13×1.5 + 16×0.27 + 15×0.26 = 19.5 + 4.32 + 3.9 = 27.72 ≈ 28.

So the assembly number is slightly off due to the wrong metric count. But the measurements themselves are correct.

Hmm, but wait. The claim C7 says "Сборка: 13×1.5 + 16×0.27 + 12×0.26 ≈ 27 s/док". The arithmetic: 13×1.5 = 19.5, 16×0.27 = 4.32, 12×0.26 = 3.12. Sum = 26.94 ≈ 27. The arithmetic is correct given the inputs. But the input "12" is wrong (should be 15).

So C7 is PARTIAL: the measurements are correct, but the assembly uses the wrong metric count (12 instead of 15), giving 27 instead of ~28.

Actually, wait. Let me reconsider. The report says "13×1.5 + 16×0.27 + 12×0.26 ≈ 19.5 + 4.3 + 3.1 ≈ 27 s/док". Let me check: 19.5 + 4.3 + 3.1 = 26.9 ≈ 27. The arithmetic is correct. But the "12" should be "15", giving 19.5 + 4.3 + 3.9 = 27.7 ≈ 28.

So the assembly is slightly off. But the direction is correct.

Hmm, but actually, I realize I should double-check my count of 15. Let me look at the code one more time.

Actually, I just realized something. The report says "12 fp64-метрик" and the assembly uses "12×0.26". But maybe the report is counting the number of _metric calls that are NOT base? Let me re-read:

"- **12 fp64-метрик** (_metric): log_softmax×2 + KL + agree + NLL + tolist на [n,248320]."

No, it says "12 fp64-метрик (_metric)" which implies all _metric calls. And the code shows 15.

OK, I'm going to go with C3: CONTRADICTED (15, not 12).

And C7: PARTIAL (measurements correct, but assembly uses wrong metric count).

Actually, wait. Let me reconsider C7 more carefully. The claim C7 says "Сборка: 13×1.5 + 16×0.27 + 12×0.26 ≈ 27 s/док". The arithmetic 13×1.5 + 16×0.27 + 12×0.26 = 19.5 + 4.32 + 3.12 = 26.94 ≈ 27 is correct. But the "12" is wrong. So the claim as stated has correct arithmetic but wrong input. I'll mark it PARTIAL.

Hmm, but actually, the claim C7 is about the measurements and the assembly. The measurements are correct. The assembly arithmetic is correct given the inputs. But the inputs are wrong (12 instead of 15). So the final number (27) is wrong (should be ~28). I'll mark it PARTIAL.

Wait, but actually, I need to reconsider. Is the difference between 27 and 28 significant? The report says "≈ 27 s/док". If the correct number is 28, then "≈ 27" is still roughly correct. But the count of 12 is definitely wrong.

OK, let me move on.

C4: "GDN-fallback векторизован: Python-цикл идёт ПО ЧАНКАМ (T=64, chunk=64 ⇒ 1 итерация), не по позициям; causal_conv1d_fn = один F.conv1d; внутри чанка цикл по 64 индексам с small-матмультами ⇒ ≈18×64 ≈ 1152 small-матмультов на форвард."

Evidence: The GDN fallback code shows:
- `causal_conv1d_fn` uses `F.conv1d` — one call. ✓
- `torch_chunk_gated_delta_rule` has a loop `for i in range(0, total_sequence_length // chunk_size)` — this is the chunk loop. With T=64 and chunk_size=64, total_sequence_length = 64 + pad_size. pad_size = (64 - 64 % 64) % 64 = 0. So total_sequence_length = 64. Loop: range(0, 64 // 64) = range(0, 1) = 1 iteration. ✓
- Inside the chunk loop, there's no loop over 64 indices. Wait, let me re-read.

Actually, looking at the code:
```python
for i in range(0, total_sequence_length // chunk_size):
    q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
    attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
    v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
    v_new = v_i - v_prime
    attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
    core_attn_out[:, :, i] = attn_inter + attn @ v_new
    last_recurrent_state = (...)
```

This is the chunk loop. With T=64, chunk=64, there's 1 iteration. Inside this loop, there are several matmuls:
- `q_i @ k_i.transpose(-1, -2)` — [B,H,64,D] @ [B,H,D,64] = [B,H,64,64]
- `(k_cumdecay[:, :, i]) @ last_recurrent_state` — [B,H,64,D] @ [B,H,D,V] = [B,H,64,V]
- `(q_i * ...) @ last_recurrent_state` — [B,H,64,D] @ [B,H,D,V] = [B,H,64,V]
- `attn @ v_new` — [B,H,64,64] @ [B,H,64,V] = [B,H,64,V]
- `(k_i * ...).transpose(-1, -2) @ v_new` — [B,H,D,64] @ [B,H,64,V] = [B,H,D,V]

So about 5 matmuls per chunk iteration. With 1 iteration, that's 5 matmuls per GDN layer.

But the claim says "внутри чанка цикл по 64 индексам с small-матмультами ⇒ ≈18×64 ≈ 1152 small-матмультов на форвард".

Wait, where is the "цикл по 64 индексам"? Let me re-read the code.

Oh, I see. There's another loop:
```python
for i in range(1, chunk_size):
    row = attn[..., i, :i].clone()
    sub = attn[..., :i, :i].clone()
    attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
```

This is a loop over `range(1, chunk_size)` = range(1, 64) = 63 iterations. Inside this loop, there are operations like `row.unsqueeze(-1) * sub` and `.sum(-2)`, which are element-wise operations, not matmuls. Wait, `row.unsqueeze(-1) * sub` is [B,H,i,1] * [B,H,i,i] = [B,H,i,i], and `.sum(-2)` is [B,H,i]. These are element-wise, not matmuls.

Hmm, but the claim says "цикл по 64 индексам с small-матмультами". Let me re-read the claim:

"внутри чанка цикл по 64 индексам с small-матмультами ([B,H,i,i]×[B,H,i,D]) ⇒ ≈18×64 ≈ 1152 small-матмультов на форвард"

Wait, the claim says the loop is over 64 indices with small matmuls [B,H,i,i]×[B,H,i,D]. But looking at the code, the loop `for i in range(1, chunk_size)` does element-wise operations, not matmuls. The shapes mentioned [B,H,i,i]×[B,H,i,D] don't match the code.

Actually, let me re-read the code more carefully:

```python
for i in range(1, chunk_size):
    row = attn[..., i, :i].clone()
    sub = attn[..., :i, :i].clone()
    attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
```

`row` is [B,H,i], `sub` is [B,H,i,i]. `row.unsqueeze(-1)` is [B,H,i,1]. `row.unsqueeze(-1) * sub` is [B,H,i,i]. `.sum(-2)` is [B,H,i]. So this is element-wise multiplication and sum, not a matmul.

So the claim about "small-матмультами" inside the chunk loop is not supported by the code. The loop does element-wise operations, not matmuls.

But wait, the claim says "≈18×64 ≈ 1152 small-матмультов на форвард". 18 layers × 64 = 1152. But the code shows 63 iterations of element-wise operations per chunk, not 64 matmuls.

Hmm, but actually, maybe the claim is referring to a different part of the code. Let me re-read the claim:

"внутри чанка цикл по 64 индексам с small-матмультами ([B,H,i,i]×[B,H,i,D]) ⇒ ≈18×64 ≈ 1152 small-матмультов на форвард"

The shapes [B,H,i,i]×[B,H,i,D] suggest a matmul between [B,H,i,i] and [B,H,i,D]. But I don't see this in the code. The code has element-wise operations.

Wait, maybe the claim is referring to the `attn @ v_new` operation? `attn` is [B,H,64,64] and `v_new` is [B,H,64,V]. That's a matmul, but it's not inside the `for i in range(1, chunk_size)` loop.

Or maybe the claim is referring to the `q_i @ k_i.transpose(-1, -2)` operation? That's [B,H,64,D] @ [B,H,D,64] = [B,H,64,64]. But that's inside the chunk loop, not inside the `for i in range(1, chunk_size)` loop.

I think the claim about "1152 small-матмультов" is not supported by the code. The code shows:
- 1 chunk loop iteration (with T=64, chunk=64)
- Inside the chunk loop: ~5 matmuls
- A `for i in range(1, chunk_size)` loop with 63 iterations of element-wise operations

So the claim about "1152 small-матмультов" seems wrong. The actual number of matmuls per GDN layer forward is much smaller.

But wait, the claim says "≈18×64 ≈ 1152 small-матмультов на форвард". Maybe the claim is counting the element-wise operations



ПРОДОЛЖАЙ РЕВЬЮ: C5–C14 по формату, затем разделы, затем VERDICT и REVIEW_QWEN4_DONE.
