РОЛЬ: ты — внешний ревьюер. Твоя задача — проверить РЕЗУЛЬТАТЫ (утверждения и числа)
автора, приведённые ниже. У ТЕБЯ НЕТ доступа к файлам и исполнению кода: ты видишь ТОЛЬКО
доказательства, приведённые в этом сообщении. Всё, чего нет в доказательствах, — UNVERIFIABLE.

ПРАВИЛА:
1. По каждому утверждению C1–C14: вердикт CONFIRMED / CONTRADICTED / PARTIAL / UNVERIFIABLE
   + обоснование 1–3 предложениями со ссылкой на конкретную строку/число из доказательств.
   CONFIRMED — только если доказательства прямо поддерживают. Если цифра в таблице не сходится
   с арифметикой — CONTRADICTED, покажи свой пересчёт.
2. ВНИМАНИЕ на арифметику: пересчитай все суммы/доли/оценки самостоятельно (t/док, часы на 512
   доков, FLOP-оценки). O(1)-оценки проверяй на порядок.
3. После списка — раздел «Внутренние противоречия»: расхождения МЕЖДУ разделами отчёта
   (если число в одном месте 12, а в другом 13 — это противоречие).
4. Раздел «Недостаточные оговорки»: что заявлено как факт, но по доказательствам — оценка
   (и наоборот).
5. Строго: сомневаешься — пиши PARTIAL/UNVERIFIABLE, не угадывай в пользу автора.
   Твоя работа — ловить ошибки, а не хвалить.

ФОРМАТ ФИНАЛЬНОГО ВЫВОДА (строго):
<по C1–C14>
## Внутренние противоречия
<список или «не найдено»>
## Недостаточные оговорки
<список или «не найдено»>
## Итог
<2–4 предложения>
VERDICT: PASS|REVISE|FAIL
REVIEW_QWEN4_DONE

PASS = существенных ошибок нет (незначительные стилистические — не блокируют).
REVISE = есть поправки к числам/формулировкам, но направление верное.
FAIL = ключевое утверждение опровергнуто доказательствами или арифметика не сходится.

════════════════════════════════════════
УТВЕРЖДЕНИЯ (из отчёта)
════════════════════════════════════════
C1: На док 13 форвардов: 1 base + 3 слоя × (3 arms + 1 oracle) = 1+12.
C2: На док 16 full-матмультов [n,1024]@[1024,248320], n≈60: 13 z (hs24@E_Q_Gᵀ в каждом _run_fwd)
    + 1 z_F (h_F[24]@E_F_Gᵀ) + 2 pairing-ref (ref0, ref_m1).
C3: На док 12 fp64-метрик (_metric: log_softmax×2 + KL + agree + NLL + tolist).
C4: GDN-fallback векторизован: Python-цикл идёт ПО ЧАНКАМ (T=64, chunk=64 ⇒ 1 итерация),
    не по позициям; causal_conv1d_fn = один F.conv1d; внутри чанка цикл по 64 индексам с
    small-матмультами ⇒ ≈18×64 ≈ 1152 small-матмультов на форвард.
C5: Для GPU-режима нужны 5 device-mismatch правок: (1) Mx→DEV в _mk_hook, (2) hF_row→DEV в
    _mk_oracle, (3) z→.cpu() в _run_fwd (для hybrid), (4) pairing-ref на DEV, (5) z_F-матмульти
    на DEV. decide()/boot_ci device-независимы (Python-lists).
C6: forward на T4 ≠ forward на CPU побитово (смена машины); fp64-метрики device-инвариантны
    до ~1e-15.
C7: Замеры (локально 12-core, load≈13): metric fp64 [60,248320]: 1t=0.469s, 2t=0.290s,
    6t=0.255s; matmul fp32 [60,1024]@[1024,248320]: 1t=0.401s, 2t=0.270s, 6t=0.268s;
    t_1doc=1.50s (preflight, 12t). Сборка: 13×1.5 + 16×0.27 + 12×0.26 ≈ 27 s/док.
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

════════════════════════════════════════
ОТЧЁТ (исследуемый документ)
════════════════════════════════════════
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


════════════════════════════════════════
ДОКАЗАТЕЛЬСТВО 1: код e16s_sb5.py (выдержки)
════════════════════════════════════════
[константы, строки 55–74]
# r3-артефакт НЕ затирается (правило 10: оба вердикта остаются в доках): r4 — другой скрипт ⇒
# другой script_sha ⇒ другой scope_hash ⇒ чекпоинты r3/r4 не пересекаются.
TRACKIO_RUN = f"exp113_e16s_sb5_restore_{REV}"
A_TRIO = [3, 11, 23]        # входы full-attention блоков (TZ §0), GDN-контроль [4,12,20]
GDN_TRIO = [4, 12, 20]
K_FOLDS = M.K_BLOCKS if hasattr(M, "K_BLOCKS") else 8
ROWMIN = M.ROWMIN
PAIR_OFF = 0        # смещение стор-строки относительно форвард-строки (r4, §2)
PAIRING_REL: dict = {}   # замер гейта pairing (пишется на первом доку)
D = 1024
SEED = 0
N_SELF = 4000               # синт. позиций в self_check
CK_EVERY = 5                # checkpoint/resume: писать чекпоинт каждые N доков
# Kaggle-сессия: id дельты-чекпоинта и мягкий потолок времени сессии (сек). Сессия обязана
# закончить СВОИМ выходом до хард-тайма Kaggle, иначе чекпоинт теряется вместе с убитым ядром.
SESSION_ID = os.environ.get("SB5_SESSION", "local")
SESSION_BUDGET = float(os.environ.get("SB5_SESSION_BUDGET", "0")) or None
BUDGET_ANALYZE = 21600.0    # TZ §8a (r2): пересчитан ДО данных; r1-значение 5400 было замером на битом механизме
ARM = ["base", "chord", "oracle", "null_rand", "null_wrong"]
torch.manual_seed(SEED)

[def _get_dtype]
def _get_dtype(name: str) -> torch.dtype:
    """dtype из манифеста ('torch.float16'|'float16'). torch.zeros(dtype=str) — TypeError,
    локально этот путь не исполнялся (store брался mmap'ом), поэтому ловился только на ядре."""
    dt = getattr(torch, str(name).replace("torch.", ""), None)
    if not isinstance(dt, torch.dtype):
        raise RuntimeError(f"манифест: dtype_store={name!r} не является torch.dtype")
    return dt


def _load_export_store() -> dict:
    """Собрать стор из срезов датасета; побитовая сверка с оригиналом гарантирует, что Kaggle-прогон
    видит ровно те же числа, что локальный (store_src.sha256 из манифеста стора).
    Слой поднимается лениво: весь стор 0..24 в памяти не нужен, а недоступность слоя обязана
    падать громко, а не молча нулями (так нули превращались в «результат»)."""
    man = _exp_manifest()
    src = man["store_src"]
    if Path(src["path"]).is_file() and sha256_file(Path(src["path"])) != src["sha256"]:
        raise RuntimeError("export: локальный стор-оригинал изменился после экспорта")
    have_local = Path(src["path"]).is_file()
    n_pos = int(man["n_pos"])
    exp = {k: [int(x) for x in v] for k, v in (man.get("layers_exported") or {}).items()}
    if not exp:
        raise RuntimeError("export: в манифесте нет layers_exported — экспорт собран старой версией")
    need = set(int(x) for x in man["layers_trio"]) | {int(man["layer_h24"])}
    for key in ("h_F", "h_Q"):
        if not need <= set(exp.get(key, [])):
            raise RuntimeError(f"export: {key} нет слоёв {sorted(need - set(exp.get(key, [])))}")
        for l in exp[key]:
            if f"{key}_l{l}" not in man["tensors"]:
                raise RuntimeError(f"export: в манифесте нет среза {key}_l{l}")
    dt = _get_dtype(man["dtype_store"])
    out = {"T_d": list(man["T_d"]), "layers": sorted(set().union(*exp.values()))}
    names = {key: {l: f"{key}_l{l}" for l in exp[key]} for key in ("h_F", "h_Q")}

    class _Layers:
        """Ленивое чтение срезов + обязательная сверка shape/dtype/sha256 (и с оригиналом, если он рядом)."""

        def __init__(self, key):
            self.key = key
            self.cache = {}
            self.ref = (torch.load(src["path"], map_location="cpu", mmap=True, weights_only=True)
                        if have_local else None)

        def __getitem__(self, idx):
            # локальный стор — тензор, и потребители пишут и st[k][l], и st[k][l, :n]:
            # обёрка обязана держать оба, иначе Kaggle-путь падает на локально-рабочем коде
            if isinstance(idx, tuple):
                l, slc = idx
                return self[int(l)][slc]
            l = int(idx)
            if l in self.cache:
                return self.cache[l]
            if l not in exp[self.key]:
                raise RuntimeError(f"export: слой {self.key}[{l}] не экспортирован (есть {exp[self.key]})")
            name = names[self.key][l]
            t = _load_tensor(name)
            info = man["tensors"][name]
            if tuple(t.shape) != (n_pos, D):
                raise RuntimeError(f"export {name}: shape {tuple(t.shape)} != ({n_pos},{D})")
            if str(t.dtype) != str(info["dtype"]):
                raise RuntimeError(f"export {name}: dtype {t.dtype} != {info['dtype']}")
            if t.dtype != dt:                                   # ядру нужен dtype оригинального стора
                t = t.to(dt)
            if self.ref is not None:      # локальный гейт: тот же побитовый контроль, что и задуман
                ref = self.ref[self.key][l]
                if not torch.equal(t, ref.to(t.dtype)):
                    raise RuntimeError(f"export {name} != срез стора-оригинала")
                del ref
            self.cache[l] = t
            return t

        def __len__(self):
            return len(exp[self.key])

        # те же атрибуты, что у локального тензора-стора (логи/проверки их читают)
        @property
        def shape(self):
            return (len(exp[self.key]), n_pos, D)

        @property
        def dtype(self):
            return dt

        @property
        def device(self):
            return torch.device("cpu")

        def __repr__(self):
            return f"<ExportLayers {self.key} {exp[self.key]}>"

    for key in ("h_F", "h_Q"):
        out[key] = _Layers(key)
    if len(out["T_d"]) != int(man["n_docs"]):
        raise RuntimeError("export: n_docs != len(T_d)")
    log(f"export-стор: docs={len(out['T_d'])} n_pos={n_pos} layers={exp} dtype={dt} "
        f"(сверка с оригиналом: {'есть' if have_local else 'нет — только shape/dtype'})")
    return out


def export_docs() -> list[torch.Tensor]:
    """Токены из датасета. Длины обязаны совпасть с T_d стора — иначе стор и токены разъехались."""
    man = _exp_manifest()
    ids = _load_tensor("ids")
    docs = [ids[i][ids[i] >= 0].long().unsqueeze(0) for i in range(ids.shape[0])]
    lens = [int(d.shape[1]) for d in docs]
    if lens != list(man["T_d"]):
        bad = sum(a != b for a, b in zip(lens, man["T_d"]))
        raise RuntimeError(f"export: длины доков != T_d стора (расхождений {bad})")
    if PIN.is_file():                                            # тот же пин ⇒ токены побитово те же
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(str(_model_dir()))
            texts = json.loads(PIN.read_text(encoding="utf-8"))["texts"]
            for i, t in enumerate(texts[:min(len(docs), 64)]):
                ref = tok(t, return_tensors="pt", truncation=True, max_length=CAP).input_ids[0]
                if not torch.equal(ref, docs[i][0][:ref.shape[0]]):
                    raise RuntimeError(f"export: токены дока {i} != токенизация пина (дрейф токенизатора)")
        log(f"export-токены: {len(docs)} доков, побитово совпали с пином (выборка 64)")
    return docs


def _model_dir() -> Path:
    """Собрать каталог модели из датасета (мелкие файлы из tar + склейка шардов)."""
    man = _exp_manifest()
    dst = CKPT_DIR / "model_rebuilt"
    dst.mkdir(parents=True, exist_ok=True)
    b = man["model_bundle"].get("bundle")
    if b:
        import tarfile
        with tarfile.open(EXPORT_DIR / b["file"]) as tf:
            for m in tf.getmembers():
                if m.isfile() and not (dst / m.name).is_file():
                    tf.extract(m, path=dst, filter="data")
    for f, d in man["model_bundle"].items():
        if f == "bundle":
            continue
        out = dst / f
        if out.is_file() and sha256_file(out) == d["sha256_full"]:
            continue
        raw = b"".join((EXPORT_DIR / p["file"]).read_bytes() for p in d["parts"])
        if hashlib.sha256(raw).hexdigest() != d["sha256_full"]:
            raise RuntimeError(f"export: склейка модели {f} != оригиналу")
        out.write_bytes(raw)
    return dst


# ------------------------------------------------------------ checkpoint / resume
def ckpt_status() -> int:
    """Для обёртки Kaggle: что уже сделано (между сессиями), без загрузки модели."""
    import glob
    files = sorted(f for f in glob.glob(str(CKPT_DIR / f"sb5_ckpt_{REV}_*.json"))
                   if "_s" not in Path(f).name.split(f"_{REV}_")[1])
    if not files:
        print("SB5_STATUS none")
        return 0
    for f in files:
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        td = sorted(d.get("t_per_doc") or [])
        med = td[len(td) // 2] if td else 0.0
        n_done = len(d.get("done", []))
        sc = d.get("scope", {})
        print(f"SB5_STATUS file={Path(f).name} scope={d['scope_hash']} docs={n_done}/"
              f"{sc.get('n_eval_docs')} cap={sc.get('n_pos_cap')} dev={sc.get('dev')} "
              f"t_med={med:.1f}s left={int(sc.get('n_eval_docs', 0)) - n_done} "
              f"eta_s={med * max(int(sc.get('n_eval_docs', 0)) - n_done, 0):.0f} "
              f"written={d.get('written')}")
    print("SB5_STATUS_DONE")
    return 0


def ckpt_path(scope: str) -> Path:
    return CKPT_DIR / f"sb5_ckpt_{REV}_{scope}.json"


def scope_hash(n_eval_docs: int, n_pos_cap: int) -> tuple[str, dict]:
    """Отпечаток скоупа прогона. Resume обязан совпасть всем, иначе чекпоинт с других чисел."""
    man = _exp_manifest() if EXPORT_DIR is not None else None
    sc = {"rev": REV, "script_sha": script_sha(), "seed": SEED, "a_trio": A_TRIO,
          "k_folds": K_FOLDS, "n_eval_docs": n_eval_docs, "n_pos_cap": n_pos_cap,
          "bits": M.BITS, "group": M.GROUP, "rowmin": ROWMIN, "cap": CAP, "dev": str(DEV),
          "store_sha": (man or {}).get("store_src", {}).get("sha256") or sha256_file(STORE3A),
          "tau": None}
    h = hashlib.sha256(json.dumps(sc, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
    return h, sc


def ckpt_load(scope: str) -> dict | None:
    """Шапка чекпоинта + все дельта-файлы сессий (sb5_ckpt_<rev>_<scope>_s*.json), с merge.
    Каждый файл проверяется по scope_hash: подмешать числа с другим script_sha/стором нельзя."""
    p = ckpt_path(scope)
    if not p.is_file():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("scope_hash") != scope:
        raise RuntimeError(f"чекпоинт {p.name}: scope_hash != текущего скоупа — resume запрещён")
    import glob as _g
    for f in sorted(_g.glob(str(CKPT_DIR / f"sb5_ckpt_{REV}_{scope}_s*.json"))):
        e = json.loads(Path(f).read_text(encoding="utf-8"))

[def _mk_hook]
def _mk_hook(sl: slice, Mx):  # TZ §1: z_in' = z_in @ Mx на ВСЁМ входе блока (срез sl по оси T)
    def h(module, inputs):
        z = inputs[0]
        assert z.dim() == 3, f"hook: ожидан [B,T,D], получен {tuple(z.shape)}"
        if (sl.stop or z.shape[1]) - sl.start <= 1:
            raise RuntimeError(f"hook: интервенция на {sl} = ≤1 позиция из T={z.shape[1]} "
                               "(дилюция эффекта; прецендент FATAL R1-ревью)")
        # ОРИЕНТАТА КАРТЫ (внешнее ревью №4 §2). Конвенция подгонки — `h @ A`
        # (PM.chord_fit: "A применяется как h @ A"; test_chord_orientation: ‖h@A−h_F‖ < ‖h@Aᵀ−h_F‖),
        # а PM.slice_transform по документированной семантике делает `z @ Mᵀ`. Без .Т боевой
        # путь применял ТРАНСПОНИРОВАННУЮ карту ко всем arms (chord/null_rand/null_wrong) —
        # т.е. все KL/D измерялись не на той карте. Прежний unit-test это НЕ ловил:
        # A = I·2 (симметрична, Aᵀ=A) и slice(3,4) (n=1≠D ⇒ вообще ветка подстановки).
        # Семантику slice_transform не меняем (её фиксирует tools/test_prism_map.py и oracle-
        # ветка), транспонируем здесь, на боевом входе.
        return (PM.slice_transform(z, sl, Mx.T if Mx.dim() == 2 else Mx),) + tuple(inputs[1:])
    return h


def _mk_oracle(sl: slice, hF_row):  # TZ §1: oracle = точные h_F[l][позиции] на ВСЁМ срезе sl

[def _mk_oracle]
def _mk_oracle(sl: slice, hF_row):  # TZ §1: oracle = точные h_F[l][позиции] на ВСЁМ срезе sl
    def h(module, inputs):
        z = inputs[0]
        assert z.dim() == 3, f"oracle: ожидан [B,T,D], получен {tuple(z.shape)}"
        n = (sl.stop or z.shape[1]) - sl.start
        if hF_row.shape[0] != n:
            raise RuntimeError(f"oracle: строк {hF_row.shape[0]}, а позиций в срезе {sl} — {n}: "
                               "подстановка часть последовательности = дилюция (FATAL R1-ревью)")
        if n <= 1:
            raise RuntimeError(f"oracle: срез {sl} короче 2 позиций (T={z.shape[1]})")
        # dtype: hF_row comes from a fp16 store; .float() is the source precision. NOTE the
        # asymmetry (замер composition-гейта, 06.12): the map arm is cast to the activation
        # dtype inside PM.slice_transform (fp32 here) while its coefficients are fitted in
        # fp64 — both arms therefore share fp32 application. Kept equal on purpose: if one
        # arm were fp64 and the other fp32, the arm comparison would carry a precision bias.
        return (PM.slice_transform(z, sl, hF_row.float()),) + tuple(inputs[1:])
    return h


def _metric(buf, z_c, z_F, tg):

[def _metric]
def _metric(buf, z_c, z_F, tg):
    lc = torch.log_softmax(z_c.double(), -1); lf = torch.log_softmax(z_F.double(), -1)
    pc = lc.exp()
    kl = (pc * (lc - lf)).sum(1)                      # KL(P_cand‖P_F) — как Acc.add
    agree = (z_c.argmax(1) == z_F.argmax(1)).double()
    nll = -lc.gather(1, tg[:, None]).squeeze(1)       # NLL истинного next-token ПОД КАНДИДАТОМ (arm-специфично)
    buf["kl"] += float(kl.sum()); buf["agree"] += float(agree.sum()); buf["nll"] += float(nll.sum())
    buf["n"] += kl.shape[0]; buf["kl_pos"].extend(kl.tolist())


def _run_fwd(core, ids, map_per_l=None, oracle_per_l=None, n_pos=None):

[def _run_fwd]
def _run_fwd(core, ids, map_per_l=None, oracle_per_l=None, n_pos=None):
    """1 forward. map_per_l: dict l→[D,D] карта (z@Mᵀ); oracle_per_l: dict l→[n,D], n = n_pos.
    Интервенция — на срезе eval-позиций дока [ROWMIN : ROWMIN+n_pos] = ровно те строки стора,
    что идут в метрику (r2: раньше была одна позиция slice(l,l+1) — REVIEW FATAL F1).
    Возврат ({l: logits_full}, base_logits). Каждый (arm,layer) — ОТДЕЛЬНЫЙ forward (атрибуция послойная)."""
    hooks = []; src = {}
    n_pos = int(ids.shape[1] - M.ROWMIN) if n_pos is None else int(n_pos)
    slv = slice(M.ROWMIN, M.ROWMIN + n_pos)
    for l, Mx in (map_per_l or {}).items():
        hooks.append(core.layers[l].register_forward_pre_hook(_mk_hook(slv, Mx))); src[l] = 1
    for l, H in (oracle_per_l or {}).items():
        hooks.append(core.layers[l].register_forward_pre_hook(_mk_oracle(slv, H))); src[l] = 1
    try:
        with torch.no_grad():
            hs = S3.fwd_hs(mQ_G, ids.to(DEV))
    finally:
        for hh in hooks:
            hh.remove()
    hs24 = hs[24][0, M.ROWMIN:].float()               # hs[24]=POST-norm final hidden (rms≈4)
    z = hs24 @ E_Q_G.T                                  # == model logits (сверено 6e-8); НЕ hook[23]out
    return {l: z for l in src}, z


def _assert_folds_partition(folds: list[dict], lens: list[int]) -> None:

[пер-док цикл analyze, строки ~915–1000]
            # а n_av=1 проходит структурный assert n_av ≥ npos−1 (при npos=1: 1 ≥ 0)
            # ⇒ явный skip короткого дока (внешнее ревью №5 §4): он вносит ≤2 позиции из ~460
            # на док — вклад в кластерную статистику пренебрежим, метка skip — в артефакте.
            log(f"doc={di}: skip — доступно {n_av} < 2 позиций (npos={npos})")
            globals().setdefault("N_DOCS_SKIPPED", 0)
            globals()["N_DOCS_SKIPPED"] += 1
            continue
        sl = slice(o0, o0 + n_av)
        z_F = st["h_F"][24][sl].float() @ E_F_G.T                 # ref полный F [n_av,V]
        tg = docs_all[di][0, M.ROWMIN + 1 + PAIR_OFF:
                         M.ROWMIN + 1 + PAIR_OFF + n_av].long()   # стор-строка m ↔ токен (3+m)
        assert tg.shape[0] == n_av == z_F.shape[0], (
            f"pairing: длины разошлись tg={tg.shape[0]} z_F={z_F.shape[0]} n_av={n_av}")
        # ОДНА длина на три стороны (кандидат / F-референс / oracle). causa: oracle-хук
        # требует hF_rows == длина среза, а n_av = npos−1 (next-token съедает позицию) ⇒
        # с n_pos=npos был бы RuntimeError. ids_use тоже по n_use, иначе срез и длины разойдутся.
        n_use = n_av
        # r3 OFF-BY-ONE (замер): стор хранит строки 2..T-1 (sb3a:151), строка j = hidden на позиции
        # (2+j), предсказывает токен (3+j). Было: tg[0]=token[3] ↔ z[1]=position 3 ⇒ pairing сдвинут
        # на 1 и теряется ПОСЛЕДНЯЯ позиция дока (−1 строк на док, 452 вместо 460 на 8 документах).
        ids_use = docs_all[di][:, :n_use + M.ROWMIN]
        _, z_full = _run_fwd(core, ids_use, n_pos=n_use)             # base
        # РЕШАЮЩИЙ ГЕЙТ ПАРИНГА (ревью №3 §2): форвард-строка m обязана совпадать со строкой
        # стора, из которой взят F-референс. Гейт проверяет ОБА кандидата смещения и требует,
        # чтобы победил ровно PAIR_OFF — иначе правка смещения молча разъедется с кодом.
        ref0 = (st["h_Q"][24][int(base_off[di]): int(base_off[di]) + min(npos, 64)].float()
                @ E_Q_G.T)          # E_Q_G — модульная (E_Q локальна для preflight: NameError)
        rel_here = float((z_full[:ref0.shape[0]] - ref0).norm() / ref0.norm())
        o_m1 = max(int(base_off[di]) - 1, 0)
        ref_m1 = (st["h_Q"][24][o_m1: o_m1 + min(npos, 64)].float() @ E_Q_G.T)
        rel_m1 = float((z_full[:ref_m1.shape[0]] - ref_m1).norm() / ref_m1.norm())
        assert rel_here < 1e-2 and rel_here <= rel_m1, (
            f"PAIRING BROKEN doc={di}: rel(PAIR_OFF={PAIR_OFF})={rel_here:.3e} vs "
            f"rel(−1)={rel_m1:.3e}")
        # Замер пишется с ПЕРВОГО дока, где base_off > 0: при base_off=0 оба смещения
        # (PAIR_OFF=0 и −1) дают o = max(0,0) = 0 ⇒ rel == rel_minus1 и детектор «какое
        # смещение победит» вакуумен (внешнее ревью №5 §4). assert выше при этом работает
        # на ВСЕХ доках (rel_here < 1e-2), только отчёт — с ненулевого off.
        if base_off[di] > 0 and not globals().get("PAIRING_REL"):
            globals()["PAIRING_REL"] = {"pair_off": PAIR_OFF, "rel": rel_here, "rel_minus1": rel_m1,
                                        "doc": int(di)}
            log(f"pairing_gate doc={di} (первый с base_off>0): rel@PAIR_OFF={rel_here:.3e} "
                f"rel@−1={rel_m1:.3e} (выбран PAIR_OFF={PAIR_OFF})")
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
        dpos += n_use
        for a in ARM:
            for l in A_TRIO:
                acc[a][l]["doc_pos"].append(int(tg.shape[0]))   # кластерная единица bootstrap (r3)
        # fail-closed: карта fold k НЕ должна была видеть eval-док di на обучении
        _td = set(mfolds[k]["test_docs"])
        holdout_ok = holdout_ok and (di in _td) and (di not in mfolds[k]["train_docs"]) and (doc2fold[di] == k)
        if di == 0 or (done_set and len(done_set) == 1 and di == max(done_set) + 1):
            t_est = (time.time() - t_start + sum(t_doc)) * n_eval_docs * 1.15 / max(len(done), 1)
            log(f"doc{di} npos={npos} t_est_eval={t_est:.0f}s (BUDGET={BUDGET_ANALYZE:.0f}) rss={S3.rss():.2f}G")
        if tr.on and (di + 1) % 10 == 0:
            tr.stage(f"doc{di+1}_pos{dpos}")
        if (di + 1) % 5 == 0:
            log(f"doc {di+1}/{n_eval_docs} pos={dpos} rss={S3.rss():.2f}G")
        done.append(di); t_doc.append(time.time() - t0_doc); n_new_done += 1
        session_new.add(di)
        if (di + 1) % CK_EVERY == 0 or di == n_eval_docs - 1:
            ckpt_save(s_hash, sc, acc, done, t_doc, session_new)
            tr.stage(f"ckpt_doc{di+1}_pos{dpos}")
    ckpt_save(s_hash, sc, acc, done, t_doc, session_new if len(done) < n_eval_docs else None)
    tr.stage("metrics")
    per = {l: {a: {"KLD": acc[a][l]["kl"] / max(acc[a][l]["n"], 1),
                   "agree@1": acc[a][l]["agree"] / max(acc[a][l]["n"], 1),
                   "PPL": math.exp(min(acc[a][l]["nll"] / max(acc[a][l]["n"], 1), 30)),
                   "n": acc[a][l]["n"]} for a in ARM} for l in A_TRIO}
    # Самодиагностика выравнивания (r3): метрика = CE по фактическому next-token, база обязана
    # быть порядков ~1..6 nat. Признак сдвиг строки↔токена — обвал базы к scale «KL той же
    # позиции Q vs F» (~0.4, см. A5 в sb5_verify) и agree>0.5 при квантовании b=4.

════════════════════════════════════════
ДОКАЗАТЕЛЬСТВО 2: GDN-fallback (transformers modeling_qwen3_5.py)
════════════════════════════════════════
[causal_conv1d_fn]
def causal_conv1d_fn(
    hidden_states: torch.Tensor,
    weight: nn.Parameter,
    bias: nn.Parameter | None = None,
    activation: str | None = None,
    **kwargs,
):
    _, hidden_size, seq_len = hidden_states.shape
    padding = weight.shape[-1] - 1

    out = F.conv1d(
        hidden_states.to(weight.dtype),
        weight=weight.unsqueeze(1),
        bias=bias,
        padding=padding,
        groups=hidden_size,
    )[:, :, :seq_len]
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)


def l2norm(x: torch.FloatTensor, dim: int = -1, eps: float = 1e-6):

[torch_chunk_gated_delta_rule]
def torch_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    **kwargs,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    # reshape to chunks
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    # chunk decay
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    # for each chunk
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


@use_kernel_func_from_hub_with_fallback("recurrent_gated_delta_rule", "fla")
def torch_recurrent_gated_delta_rule(

════════════════════════════════════════
ДОКАЗАТЕЛЬСТВО 3: canary-ячейка (T4-замеры, v5)
════════════════════════════════════════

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


════════════════════════════════════════
ДОКАЗАТЕЛЬСТВО 4: логи
════════════════════════════════════════
[r3-крах: /tmp/ksb5_r3/prism-e16s-sb5-restore.log]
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
stdo DBG_FILES /kaggle/input/datasets/voroninmichael/prism-e16s-sb5/model_small ['chat_template.jinja', 'config.json', 'merges.txt', 'model.safetensors.index.json', 'preprocessor_config.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json']
stde SystemExit: T4CANARY_NO_DATASET

[preflight: logs/E16s/e16s_sb3a_layers_r1.log]
[22:29:55] preflight: t_1doc=1.50s t_est=1846s (потолок 7200); h24_f=0.00e+00 (порог 0.001)

════════════════════════════════════════
ДОКАЗАТЕЛЬСТВО 5: чистые замеры 06.12 (min-of-5 + warmup, load записан)
════════════════════════════════════════
threads=1 load=13.46 23.29 18.28: metric min=0.469 med=0.523 s | matmul min=0.401 med=0.432 s
threads=2 load=12.62 22.95 18.19: metric min=0.290 med=0.295 s | matmul min=0.270 med=0.274 s
threads=6 load=12.17 22.68 18.13: metric min=0.255 med=0.272 s | matmul min=0.268 med=0.286 s
(операции: metric = log_softmax×2 fp64 + KL + agree + NLL + tolist на [60, 248320];
 matmul = [60,1024] @ [1024,248320] fp32)

[проверка machine_sha: sha256sum experiments/e16/e16s_sb5.py | cut -c1-8 → 47801d2a]

НАЧАНИ РЕВЬЮ. Пиши по формату выше, закончи строкой REVIEW_QWEN4_DONE.
