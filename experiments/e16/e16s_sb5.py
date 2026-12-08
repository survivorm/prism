#!/usr/bin/env python
"""E16s SB5 — восстановление Q→F по ОБЪЕКТИВНОЙ метрике (KLD/PPL/agree к fp32), наблюдаемая=инструмент.

Спека: docs/TZ_E16S_SB5.md (r4, PASS R4; ревью-луп R1→R4 закрыт). Носитель — SB3a store
/data/e16s_sb3a/sb3a_layers.pt (h_F,h_Q [25,30748,1024] fp16, 512 доков, CAP=64, ROWMIN=2).
F=Qwen3.5-0.8B fp32, Q=тот же RTN b4 g128. Карта absolute W (hid_params), применяемая W_folds[k]
per-position (held-out). Отклик = KL(P_R‖P_F) полный словарь (Acc.add), PPL, agree@1. Метки только
по объективному отклику + нулям механизма (N1/N2 оператора).

Маркер: E16S_SB5_DONE (analyze), E16S_SB5_SELFCHECK_DONE (self_check), E16S_SB5_PREFLIGHT_* (preflight).
r5 (TZ §8c): T4 full-GPU — DEV=cuda, fp64-метрики на GPU, G-parity (sb5_parity_check.py),
BUDGET 3600 s c STOP (RC=2), G1 в гейте preflight.
Логи: stdout (+ tee в logs/E16s/e16s_sb5_<mode>_r1.log). Тяжёлый прогон — только ./run_one.sh.
"""
from __future__ import annotations
import argparse, hashlib, io, json, math, os, random, sys, time
from pathlib import Path

sys.modules["fla"] = None
import torch

# r5 (TZ §8c.1): форс full-fp32 matmul на GPU (T4). Замер 07.12: на v8 (T4) value-anchor на
# ~180× расходится с CPU при fp32-модели на обеих и идентичном сторе (rms_store=5.254e-02 на
# обеих) ⇒ не dtype и не BLAS. Главная причина — квант на устройстве (фикс _load_q_model);
# сюда же: "high" в set_float32_matmul_precision РАЗРЕШАЕТ TF32, надо "highest".
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
try:
    torch.set_float32_matmul_precision("highest")
    # порядок важен: set_float32_matmul_precision сам выставляет allow_tf32 ⇒ повторный сброс
    torch.backends.cuda.matmul.allow_tf32 = False
except (AttributeError, TypeError):
    pass

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))
import e16s_sb2_sweep as M
from e16s_sb2_extract import CAP, quantize_model_, quant_targets
import e16s_sb3a_layers as S3
import prism_map as PM
from artifact_io import dump_json_atomic
from sb6_track import provenance as _provenance   # G7: отпечаток обязан быть восстанавливаемым

MODEL = Path(os.environ.get("SB5_MODEL", "/data/Qwen/Qwen3.5-0.8B"))
PIN = Path(os.environ.get("SB5_PIN", str(ROOT / "data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json")))
STORE3A = Path(os.environ.get("SB5_STORE", "/data/e16s_sb3a/sb3a_layers.pt"))
# Kaggle-датасет (sb5_export_kaggle.py): если задан — стор/токены/пин/модель берутся из него,
# /data не нужен. Манифест датасета обязателен и сверяется побитово (см. _load_export).
EXPORT_DIR = Path(os.environ["SB5_EXPORT"]) if os.environ.get("SB5_EXPORT") else None
OUT_DIR = Path(os.environ.get("SB5_OUT", str(ROOT / "results/E16s")))
try:                                   # в ядре каталог может быть read-only (/kaggle/input)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
except OSError as _e:
    raise SystemExit(f"SB5_FATAL OUT_DIR={OUT_DIR} недоступен на запись: {_e} "
                     f"(нужен SB5_OUT в записуемом пути)")
CKPT_DIR = Path(os.environ.get("SB5_CKPT", str(OUT_DIR)))
try:                                   # в ядре working записуем, input — нет
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
except OSError as _e:
    raise SystemExit(f"SB5_FATAL CKPT_DIR={CKPT_DIR} недоступен на запись: {_e}")
# Гейт SB5_ALLOW_CUDA — defense-in-depth (r5: TZ §8c — T4 full-GPU это законный случай; canary v7:
# t_metric64_gpu=17.2 ms, быстрее 2vCPU в 28×). Без env — cuda запрещена, числа не меняются молча.
DEV = torch.device(os.environ.get("SB5_DEV", "cpu"))
if DEV.type == "cuda":
    if os.environ.get("SB5_ALLOW_CUDA") != "1":
        raise RuntimeError("SB5_DEV=cuda требует SB5_ALLOW_CUDA=1 (fp64-метрика на T4 = смена чисел/памяти)")
# Kaggle-сессия: id дельты-чекпоинта (нужен ДО REV: trackio-run получает суффикс сессии).
SESSION_ID = os.environ.get("SB5_SESSION", "local")
REV = "r6"   # r6 (07.12): СТАТИСТИКА r5 БЕЗ ИЗМЕНЕНИЙ — добавлены только поля провенанса
# (script / git_commit / git_dirty_at_launch) по гейту G7, и это новый script_sha ⇒ новый
# scope_hash ⇒ чекпойнты r6 не пересекаются с r5 (правило 10: вердикты r5 остаются в доках,
# пересчёт — disk-only, машина версионируется). Цель r6 — сбор per-doc/per-position значений
# (kl_pos, doc_pos в ckpt) для TB4: полосы cluster-CI как функции n_docs.
# r5 (TZ §8c, PASS R5/R5.1): T4 full-GPU — DEV=cuda, fp64-метрики на GPU, G-parity,
# BUDGET 3600 s с RC=2, G1 в гейте preflight. r4 (machine_sha 47801d2a) — откат-путь
# (rule 10: вердикты r1/r3 остаются в доках; r4-CPU-прогона не было). Новый script_sha ⇒
# новый scope_hash (плюс dev в нём) ⇒ чекпоинты r5-cuda не пересекаются с r3/r4.
TRACKIO_RUN = f"exp113_e16s_sb5_restore_{REV}" + (f"_{SESSION_ID}" if SESSION_ID != "local" else "")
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
# Kaggle-сессия: мягкий потолок времени сессии (сек). Сессия обязана закончить СВОИМ выходом до
# хард-тайма Kaggle, иначе чекпоинт теряется вместе с убитым ядром.
SESSION_BUDGET = float(os.environ.get("SB5_SESSION_BUDGET", "0")) or None
BUDGET_ANALYZE = 3600.0    # TZ §8c.4 (r5, переопределяет r4-значение 21600): canary v7 ~1.1 s/док ⇒
# 512 доков ≈ 10–15 мин; 3600 s — потолок. Превышение = STOP (RC=2), не «дотягиваем» (R5 MAJOR-1).
ARM = ["base", "chord", "oracle", "null_rand", "null_wrong"]
torch.manual_seed(SEED)

def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


_SCRIPT_SHA_AT_LAUNCH: str | None = None


def script_sha() -> str:
    """Провенанс кода машины, **запиненный на старте процесса**.

    Прежняя версия хэшировала файл в момент ЗАПИСИ артефакта: правка исходника посреди
    часового прогона записала бы sha, которому не соответствует ни один исполненный байт —
    артефакт соврал бы, а G7-P2 честно не нашёл бы такой blob в git. Хэшируем один раз и
    предупреждаем, если файл с тех пор изменился (правило 7: числа артефакта против кода).
    Kaggle-ядро: __file__ = .ipynb (обёртка-драйвер), там sha передаётся env SB5_SCRIPT_SHA."""
    global _SCRIPT_SHA_AT_LAUNCH
    ov = os.environ.get("SB5_SCRIPT_SHA")
    if ov:
        return ov
    now = sha256_file(Path(__file__))
    if _SCRIPT_SHA_AT_LAUNCH is None:
        _SCRIPT_SHA_AT_LAUNCH = now
    elif now != _SCRIPT_SHA_AT_LAUNCH:
        log(f"ВНИМАНИЕ: {Path(__file__).name} изменён после старта прогона "
            f"(launch={_SCRIPT_SHA_AT_LAUNCH[:16]}, сейчас={now[:16]}): в артефакт пишется "
            f"launch-sha, он описывает исполненный код")
    return _SCRIPT_SHA_AT_LAUNCH


# r5 (замер v8): квантованные веса обязаны быть побитово тем же множеством чисел, из которого
# собран стор (стор: квант на CPU, e16s_sb2_extract). Отпечаток = sha256 от (имя, байты fp32)
# по порядку M.quant_targets — детерминирован, device-чувствителен. Пин = значение, снятое
# локально на CPU (SB5_QUANT_PIN для сверки других окружений). `or`, а не default-аргумент .get:
# пустой env (`SB5_QUANT_PIN=`) обязан НЕ выключать гейт (ревью R6 MAJOR-1: `.get(k, pin)` при
# пустом значении даёт "" и assert-ветка молча не исполнялась).
QUANT_PIN = os.environ.get("SB5_QUANT_PIN") or "1a73ca54dbcf2a5e"

# r6 (ревью R6, minor-2/F-6): цепочка доверия стора замыкается пином на самом манифесте
# (пер-шард sha сверяются с ним, но раньше он читался без проверки) и бит-пробой стора.
# rms_store — один скаляр на слой: не ловит ни перестановку строк, ни sign-flip.
MANIFEST_SHA = (os.environ.get("SB5_MANIFEST_SHA")
                or "d6d512ab16a68af2712fb93282b38ae6bb031310577147beb2645dfc7e6e51a1")
STORE_PROBE_SHA = os.environ.get("SB5_STORE_PROBE_SHA") or "0149141e9b9aae95"  # h_Q[3][:200]+h_F[0][:200] fp16
TAU_PARITY = 5e-3   # TZ §8c.5, пре-рег; после данных НЕ расширяется (гейт ниже это проверяет)
assert QUANT_PIN and MANIFEST_SHA and STORE_PROBE_SHA, "SB5_FATAL: пустой пин — env обнулил fail-closed гейт"


def _store_probe(st, where: str = "") -> None:
    """Бит-проба стора (R6 F-6): sha256 от реальных байтов слайса, 400 КБ. Побитово один тест
    на локальном .pt и на Kaggle-шардах (стор собран из .pt, пер-шард sha в манифесте)."""
    def _h(t):
        return hashlib.sha256(t.detach().to("cpu").numpy().tobytes()).hexdigest()
    comb = _h(st["h_Q"][3][:200]) + _h(st["h_F"][0][:200])
    got = hashlib.sha256(comb.encode()).hexdigest()[:16]
    assert got == STORE_PROBE_SHA, (f"SB5_FATAL store_probe{where}: sha={got} != пин {STORE_PROBE_SHA} — "
                                    f"байты стора не те (rms_store такое бы не поймал)")
    log(f"store_probe{where}: {got} OK (h_Q[3][:200]+h_F[0][:200])")


def _require_parity(n_docs: int, where: str = "") -> None:
    """R6 MAJOR-2: r5-вердикт на GPU — ДРУГАЯ машина (rule 10): forward/логиты/интервенции/
    fp64-метрики считаются на DEV (побитового совпадения с CPU нет). Полный GPU-вердикт
    публикуется ТОЛЬКО с пройденным S4-parity. Fail-closed: нет файла / не OK / дельта или
    расширенный τ = STOP, артефакт вердикта не пишется."""
    if DEV.type != "cuda" or n_docs <= 8:
        return
    p = os.environ.get("SB5_PARITY_ART", "")
    if not p or not Path(p).exists():
        raise SystemExit(f"SB5_FATAL parity-гейт: GPU-full-run без артефакта S4 "
                         f"(SB5_PARITY_ART={p!r}) — вердикт другой машины не публикуется (R6 MAJOR-2)")
    art = json.loads(Path(p).read_text(encoding="utf-8"))
    md, tau_art = float(art.get("max_abs_delta", float("inf"))), float(art.get("meta", {}).get("tau_parity", 0.0))
    ok = art.get("SB5_PARITY") == "OK" and md <= TAU_PARITY and 0 < tau_art <= TAU_PARITY
    assert ok, (f"SB5_FATAL parity-гейт: {p} SB5_PARITY={art.get('SB5_PARITY')} max_abs_delta={md:.6f} "
                f"tau_art={tau_art} — GPU-машина не доверена (τ={TAU_PARITY}, пре-рег), S5 не идёт (TZ §8c.8)")
    log(f"parity-гейт OK{where}: max_abs_delta={md:.6f} ≤ τ={TAU_PARITY} (τ_арт={tau_art}) {Path(p).name}")


def quant_fp(m) -> dict:
    """Детерминированный отпечаток квантованных весов (порядок quant_targets)."""
    hh = hashlib.sha256()
    n = 0
    with torch.no_grad():
        for name, w in quant_targets(m):
            hh.update(name.encode("utf-8"))
            hh.update(w.detach().to("cpu").numpy().tobytes())
            n += 1
    return {"sha256": hh.hexdigest()[:16], "n": n}


def _load_q_model(tag: str = ""):
    """Q-модель: fp32-загрузка на CPU → RTN-квант СТРОГО на CPU → перенос на DEV.

    Порядок здесь — часть определения машины. Квант на устройстве — ДРУГАЯ модель: fp32
    amax/деление/rounding на CUDA дают свои 1-ulp, а шаг кванта b4 велик, так что 1-ulp на
    границе округления двигает вес на целый шаг. Замер: v8 (T4, квант на GPU) value-anchor
    rms=1.948e-3 при rms_store=5.254e-02 (3.7% отн., константно по всем слоям) против
    1.092e-5 (0.02% = пол fp16-хранения стора) на CPU; стор и доки при этом идентичны.
    Fail-closed: квант не на CPU или отпечаток не из пина = STOP."""
    m = _load_causal()
    _dev = {p.device.type for p in m.parameters()}
    assert _dev == {"cpu"}, (f"SB5_FATAL квант: модель до кванта не на CPU: {_dev} — квант обязан "
                             f"идти на CPU (как при сборке стора), иначе это другая модель")
    q = quantize_model_(m, M.BITS)
    fp = quant_fp(m)
    if QUANT_PIN:
        assert fp["sha256"] == QUANT_PIN, (
            f"SB5_FATAL quant_fp: отпечаток квантованных весов {fp['sha256']} != пин {QUANT_PIN} "
            f"({tag}) — веса не те, что у стора; вердикт считается не на той модели")
    log(f"quant_fp{tag}: {fp} pin={QUANT_PIN or '(не задан)'} DEV->{DEV}")
    return m.to(DEV), q



# ------------------------------------------------------------ Kaggle-датасет (sb5_export_kaggle.py)
def _read_ds(name: str, info: dict) -> bytes:
    if info["kind"] == "single":
        raw = (EXPORT_DIR / info["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != info["sha256"]:
            raise RuntimeError(f"export {name}: sha цельного файла != манифесту")
        return raw
    buf = []
    for p in info["parts"]:
        raw = (EXPORT_DIR / p["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != p["sha256"]:
            raise RuntimeError(f"export {name}: sha шарда {p['file']} != манифесту")
        buf.append(raw)
    return b"".join(buf)


EXP_MAN = None


def _exp_manifest() -> dict:
    global EXP_MAN
    if EXP_MAN is None:
        raw = (EXPORT_DIR / "MANIFEST.json").read_bytes()
        got = hashlib.sha256(raw).hexdigest()
        assert got == MANIFEST_SHA, (f"SB5_FATAL MANIFEST.json sha={got[:16]} != пин {MANIFEST_SHA[:16]}: "
                                     f"манифест — источник пер-шард sha, а сам не проверен; цепочка "
                                     f"доверия стора оборвана (R6 minor-2)")
        EXP_MAN = json.loads(raw.decode("utf-8"))
    return EXP_MAN


def _load_tensor(name: str) -> torch.Tensor:
    man = _exp_manifest()
    info = man["tensors"][name] if name in man["tensors"] else man["ids"]
    return torch.load(io.BytesIO(_read_ds(name, info)), map_location="cpu", weights_only=True)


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
    else:
        # m-16 (R5-ревью): явный лог, что гейт дрейфа токенизатора НЕ исполнялся на ядре
        # (пин — только локальный). Не «молча мимо» — факт в логе.
        log(f"export-токены: пин {PIN.name} отсутствует на ядре — гейт дрейфа токенизатора "
            f"не исполнялся (m-16: явный лог, не молчаливый skip)")
    return docs


def _model_dir() -> Path:
    """Собрать каталог модели из датасета (мелкие файлы из tar + склейка шардов)."""
    man = _exp_manifest()
    dst = CKPT_DIR / "model_rebuilt"
    dst.mkdir(parents=True, exist_ok=True)
    b = man["model_bundle"].get("bundle")
    if b:
        tar_path = EXPORT_DIR / b["file"]
        # Kaggle сам распаковывает .tar в каталог (model_small.tar -> model_small/): сам .tar
        # в датасете уже не файл. Локальный export — tar-файл. Оба случая обязаны работать.
        extracted_dir = EXPORT_DIR / b["file"].replace(".tar", "")
        if tar_path.is_file():
            import tarfile
            with tarfile.open(tar_path) as tf:
                for m in tf.getmembers():
                    if m.isfile() and not (dst / m.name).is_file():
                        tf.extract(m, path=dst, filter="data")
        elif extracted_dir.is_dir():
            import shutil
            for m in sorted(extracted_dir.iterdir()):
                if m.is_file() and not (dst / m.name).is_file():
                    shutil.copy2(m, dst / m.name)
        else:
            raise SystemExit(f"SB5_FATAL model bundle: нет ни {tar_path}, ни {extracted_dir} — "
                             f"мелкие файлы модели отсутствуют в export")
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
          "store_sha": (man or {}).get("store_src", {}).get("sha256") or sha256_file(STORE3A)}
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
        if e.get("scope_hash") != scope:
            raise RuntimeError(f"дельта {Path(f).name}: scope_hash != текущего скоупа")
        have = set(d["done"])
        for di in e["done"]:
            if di in have:
                raise RuntimeError(f"дельта {Path(f).name}: док {di} уже в чекпоинте (дубль-сессия?)")
        for a in ARM:                                       # kl пересчитывается из kl_pos — не склейиваем
            for l in A_TRIO:
                s, t = d["acc"][a][str(l)], e["acc"][a][str(l)]
                s["agree"] += t["agree"]; s["nll"] += t["nll"]; s["n"] += t["n"]
                s["kl_pos"] = list(s["kl_pos"]) + list(t["kl_pos"])
                s["doc_pos"] = list(s.get("doc_pos") or []) + list(t.get("doc_pos") or [])
                s["kl"] = sum(s["kl_pos"])
        d["done"] = sorted(set(d["done"]) | set(e["done"]))
        d["t_per_doc"] = list(d.get("t_per_doc") or []) + list(e.get("t_per_doc") or [])
        d["n_done"] = len(d["done"])
    log(f"resume: чекпоинт {len(d.get('done', []))} доков готово "
        f"(позиций {max((d['acc']['base'][k]['n'] for k in d['acc']['base']), default=0)})")
    return d


def ckpt_save(scope: str, sc: dict, acc: dict, done: list[int], t_per_doc: list[float],
              session_new: set[int] | None = None) -> Path:
    kl = {a: {l: acc[a][l]["kl_pos"] for l in A_TRIO} for a in ARM}
    dp = {a: {l: acc[a][l]["doc_pos"] for l in A_TRIO} for a in ARM}
    agg = {a: {l: {"agree": acc[a][l]["agree"], "nll": acc[a][l]["nll"], "n": acc[a][l]["n"]}
               for l in A_TRIO} for a in ARM}
    body = {"kind": "head", "n_docs_new": len(session_new) if session_new is not None else 0,
            "scope_hash": scope, "scope": sc,
            # G7: провенанс кладётся ОТДЕЛЬНО от scope, иначе git_commit попал бы в scope_hash и
            # каждый коммит делал бы чекпойнт «чужим» (resume сломался бы на первом же коммите).
            "provenance": prov_fields(),
            "done": sorted(done), "acc": {a: {l: {**agg[a][l],
            "kl_pos": kl[a][l], "doc_pos": dp[a][l]} for l in A_TRIO} for a in ARM}, "t_per_doc": t_per_doc,
            "written": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_done": len(done)}
    p = ckpt_path(scope)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)                                  # атомарно: полупичанный чекпоинт = битый прогон
    if session_new:
        _ckpt_delta_save(scope, sc, acc, sorted(session_new), t_per_doc)
    return p


def _ckpt_delta_save(scope: str, sc: dict, acc: dict, new_docs: list[int], t_doc: list[float]) -> Path:
    """Дельта ТЕКУЩЕЙ сессии отдельным файлом — это то, что обёртка забирает из ядра.
    В лог ядра печатается только дельта (~сотни КБ на сессию), а не накопленный чекпоинт:
    логи Kaggle обрезаны, пихать в stdout мегабайты = тихая потеря чисел."""
    if not new_docs:
        return ckpt_path(scope)
    body = {"kind": "delta", "scope_hash": scope, "scope": sc, "provenance": prov_fields(),
            "done": sorted(new_docs),
            "acc": {a: {str(l): {"agree": acc[a][l]["agree"], "nll": acc[a][l]["nll"],
                                 "n": acc[a][l]["n"], "kl": acc[a][l]["kl"],
                                 "kl_pos": acc[a][l]["kl_pos"], "doc_pos": acc[a][l]["doc_pos"]}
                        for l in A_TRIO} for a in ARM},
            "t_per_doc": [t_doc[i] for i in new_docs if i < len(t_doc)],
            "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    p = CKPT_DIR / f"sb5_ckpt_{REV}_{scope}_{SESSION_ID}.json"   # SESSION_ID включает префикс s (s1,s2…): не "sb5_..._ss1"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)
    return p


def build_docs(tok, n_docs: int):
    """Пин → токенизированные доки (как sb3a: CAP truncation). tok — готовый AutoTokenizer.
    SB5_EXPORT: токены из датасета (сверка с пином побитово, см. _load_export), не перетокенизация."""
    if EXPORT_DIR is not None:
        docs = export_docs()
        if len(docs) < n_docs:
            raise RuntimeError(f"export: доков {len(docs)} < запрошенных {n_docs}")
        return docs[:n_docs], [int(d.shape[1]) for d in docs[:n_docs]], None
    texts = json.loads(PIN.read_text(encoding="utf-8"))["texts"]
    docs = [tok(t, return_tensors="pt", truncation=True, max_length=CAP).input_ids for t in texts[:n_docs]]
    lens = [int(d.shape[1]) for d in docs]
    return docs, lens, texts


def position_folds(n_pos: int, k: int) -> list[dict]:
    """Фолды строк-позиций [0,n) как у M.kfold (k непрерывных блоков), но над самими позициями.
    Для self_check hid_params (у которого folds[i]['test'] — строки h_Q)."""
    b = [round(i * n_pos / k) for i in range(k + 1)]
    folds = []
    for i in range(k):
        te = torch.arange(b[i], b[i + 1])
        tr = torch.cat([torch.arange(b[j], b[j + 1]) for j in range(k) if j != i])
        folds.append({"test": te, "train": tr, "test_docs": [i], "train_docs": [j for j in range(k) if j != i]})
    return folds


# ------------------------------------------------------------------ §10 self-check (синтетика, без модели)
def self_check() -> int:
    ok = True
    dev = torch.Generator().manual_seed(SEED)

    def rm(m): return torch.randn(m, generator=dev, dtype=torch.float64)

    # (1) kfold doc-disjointness + per-position W_folds holdout (TZ §1 G-holdout)
    docs = [torch.arange(1, T + 1) for T in (7, 5, 9, 6, 8, 4, 10, 3)]
    folds = M.kfold(docs, 4)
    d2f = M.doc_to_fold(folds, len(docs))
    for k, f in enumerate(folds):
        assert set(f["test_docs"]).isdisjoint(f["train_docs"]), "фолд: test∩train≠∅"
        assert d2f[f["test_docs"][0]] == k, "doc_to_fold не соответствует test_docs"
    log("self_check[1] kfold/doc_to_fold disjoint — OK")

    # (2) hid_params: absolute W (pred=h_Q·W≈h_F) + ориентация на held-out (W лучше Wᵀ)
    n, d = 6000, 32
    h_Q = rm((n, d))
    W_true = 0.9 * torch.eye(d, dtype=torch.float64) + 0.4 * torch.eye(d, dtype=torch.float64) + rm((d, d)) * 0.05
    h_F = h_Q @ W_true + rm((n, d)) * 0.02
    folds2 = position_folds(n, 4)  # фолды строк (как kfold), hid_params индексирует f["test"]
    hp = M.hid_params(h_Q.float(), h_F.float(), folds2, d)
    W_in = hp["W_in"].double()
    rel_W = float((h_Q @ W_in - h_F).norm() / h_F.norm())
    rel_Wt = float((h_Q @ W_in.T - h_F).norm() / h_F.norm())
    r2 = hp["r2_loo"]
    if not (r2 > 0.5):
        ok = False; log(f"self_check[2] FAIL r2_loo={r2:.3f} ≤0.5")
    if not (rel_W < rel_Wt):
        ok = False; log(f"self_check[2] FAIL ориентация rel_W={rel_W:.3f} ≥ rel_Wᵀ={rel_Wt:.3f}")
    if not (abs(float(hp["lam"]) ) > 0):
        ok = False; log("self_check[2] FAIL lam")
    log(f"self_check[2] absolute-W hid_params r2_loo={r2:.3f} rel_W={rel_W:.3f} < rel_Wᵀ={rel_Wt:.3f} — {'OK' if ok else 'FAIL'}")

    # (3) distance-matched null: ‖null−I‖_F == ‖W−I‖_F (Q ортогональная)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=dev, dtype=torch.float64))
    null = torch.eye(d, dtype=torch.float64) + (W_in - torch.eye(d, dtype=torch.float64)) @ Q
    nA = float((null - torch.eye(d, dtype=torch.float64)).norm())
    nW = float((W_in - torch.eye(d, dtype=torch.float64)).norm())
    if not (abs(nA - nW) / max(nW, 1e-9) < 1e-6):
        ok = False; log(f"self_check[3] FAIL null dist-match ‖null−I‖={nA:.4f} ≠ ‖W−I‖={nW:.4f}")
    else:
        log(f"self_check[3] null distance-matched ‖·−I‖={nA:.4f}=={nW:.4f} — OK")

    # (4) Acc.add: KL(x,x)=0, KL(x,y)>0, top1(x,x)=1
    zf = torch.randn(256, 1000, dtype=torch.float64)
    plf = torch.log_softmax(zf, dim=-1)
    a0 = M.Acc(); a0.add(zf.clone(), zf.clone(), plf)
    a1 = M.Acc(); a1.add(torch.randn(256, 1000, dtype=torch.float64), zf.clone(), plf)
    if not (a0.kl / a0.n < 1e-9 and a0.top1 / a0.n > 0.999):
        ok = False; log(f"self_check[4] FAIL KL(x,x)={a0.kl/a0.n:.2e} top1={a0.top1/a0.n:.3f}")
    if not (a1.kl / a1.n > 1e-3):
        ok = False; log(f"self_check[4] FAIL KL(x,y)={a1.kl/a1.n:.2e}")
    log(f"self_check[4] Acc.add KL(x,x)={a0.kl/a0.n:.2e} KL(x,y)={a1.kl/a1.n:.4f} — OK")

    # (5) transposition trap: W=argmin ridge ⇒ на FIT-позициях rel_W ≤ rel_Wᵀ (vacuous in-sample, TZ R3-M3)
    if not (rel_W <= rel_Wt + 1e-9):
        ok = False; log("self_check[5] FAIL ridge не транспон-инвариантен?")
    log("self_check[5] ridge-argmin транспон-инвариантен на fit (vacuity подтверждена) — OK")

    # (6) правило вердикта: та же decide() обязана уметь сказать YES на починяемом, NO на null
    # и NO на ухудшении (sandwich). Без этого SB5_RESTORE_NO неотличим от «прибор всегда NO».
    if not selftest_decide():
        ok = False
        log("self_check[6] FAIL decide(): SYNTH-YES/sandwich-гейты не отработали")
    else:
        log("self_check[6] decide(): synth-YES + null-NO + worse-NO (cluster-единицы активны) — OK")

    log(f"SELF_CHECK result: {'PASS' if ok else 'FAIL'}")
    print("E16S_SB5_SELFCHECK_DONE" if ok else "E16S_SB5_SELFCHECK_FAIL")
    return 0 if ok else 2


# ------------------------------------------------------------------ preflight: валидация опасной машинерии
def build_tokenizer():
    from transformers import AutoTokenizer
    src = _model_dir() if EXPORT_DIR is not None else MODEL
    return AutoTokenizer.from_pretrained(str(src))


def _load_causal():
    """fp32 eval-модель на CPU из того источника, который задан (локальный чекпоинт или датасет).

    r5 (замер v8): устройство НЕ применяется здесь — Q-модель обязана быть исквантована
    на CPU (см. _load_q_model), и только потом перенесена на DEV. Стор h_Q собран квантом,
    исполненным на CPU (e16s_sb2_extract), поэтому квант на GPU = другая модель.
    Численное следствие device-precision (fp32-матмулы) не утверждается (rule 11)."""
    # r5 (TZ §8c.4): память-гейт ПЕРЕД каждой загрузкой модели (модель 3.2 GB идёт через CPU-RAM
    # до .to(DEV)); 6 GB — пре-рег. порог. Fail-closed (M-1): недоступный /proc/meminfo = STOP,
    # а не молчаливый пропуск.
    _mav = None
    try:
        with open("/proc/meminfo") as _f:
            for _ln in _f:
                if _ln.startswith("MemAvailable"):
                    _mav = int(_ln.split()[1]) // 1024  # MB
                    break
    except OSError:
        pass
    if _mav is None:
        raise SystemExit("SB5_FATAL память: /proc/meminfo недоступен — гейт 6 GB (TZ §8c.4) "
                         "нельзя проверить — STOP (fail-closed)")
    if _mav < 6 * 1024:
        raise SystemExit(f"SB5_FATAL память: MemAvailable={_mav} MB < 6144 MB перед загрузкой "
                         f"модели (TZ §8c.4) — STOP")
    from transformers import AutoModelForCausalLM
    src = _model_dir() if EXPORT_DIR is not None else MODEL
    m = AutoModelForCausalLM.from_pretrained(str(src), dtype=torch.float32).eval()
    # BF16-исходник (замер 07.12): чекпоинт Qwen3.5-0.8B — 452 BF16 тензора из 488 (не true-fp32).
    # На GPU kwarg dtype=torch.float32 может игнорироваться (версионно-зависимое имя параметра) ⇒
    # модель молча в BF16 ⇒ forward на ~100× отклоняется от CPU-стора (S1_PREFLIGHT v6: value_anchor
    # 1.94e-3 vs 1.09e-5). Явный .float() на CPU перед .to(DEV) гарантирует fp32-cast-BF16 на обеих
    # платформах — ровно то, из чего посчитан стор (CPU, dtype=float32). На CPU .float() — no-op.
    _orig_dt = {str(p.dtype) for p in m.parameters()}
    m = m.float()
    _dt = {str(p.dtype) for p in m.parameters()}
    log(f"_load_causal: исходный dtype={_orig_dt} → после .float()={_dt} (остался на CPU)")
    # M-5 (TZ §8c.1): пост-проверка dtype — при игноре kwargs модель молча уедет в нативный dtype
    # чекпоинта, и G-parity это НЕ поймает (обе стороны равны). Fail-closed.
    assert _dt == {"torch.float32"}, (
        f"SB5_FATAL dtype: модель не полностью fp32 после .float(): {_dt} "
        f"(TZ §8c.1) — вердикт считается не на той точности")
    return m


def _load_store():
    """Стор: локальный /data (mmap) или сборка из Kaggle-датасета с побитовой сверкой."""
    if EXPORT_DIR is not None:
        return _load_export_store()
    return torch.load(STORE3A, map_location="cpu", mmap=True)


def check_export() -> int:
    """Локальный гейт Kaggle-пути: собрать стор из срезов датасета и сверить каждый
    экспортированный слой с mmap-оригиналом. Раньше этот путь исполнялся только на ядре
    (и умирал там за секунды) — теперь это обязательная проверка перед push."""
    if EXPORT_DIR is None:
        print("FAIL нужен SB5_EXPORT=<каталог экспорта>")
        return 1
    t0 = time.time()
    st = _load_export_store()
    need = sorted(set(int(l) for l in A_TRIO) | {int(_exp_manifest()["layer_h24"])})
    for key in ("h_F", "h_Q"):
        for l in need:
            t = st[key][l]
            print(f"  {key}[{l}] shape={tuple(t.shape)} dtype={t.dtype} "
                  f"rms={float(t.float().pow(2).mean().sqrt()):.4f} сверен=bit")
    print(f"CHECK_EXPORT_OK layers={st['layers']} n_docs={len(st['T_d'])} t={time.time() - t0:.0f}s")
    return 0


def preflight(n_docs: int = 3) -> int:
    """Загрузка Q + квант + value-anchor + G1 + сборка логитов, на n_docs. Пишет калибры τ.
    НЕ метка. Валидирует: хуки, slice↔блок (value-anchor), tied-head-сборку, G1 (W=I)."""
    log(f"preflight n_docs={n_docs}; store={STORE3A}")
    # Диагностика precision matmul (v8: value-anchor на T4 на ~100× — причина в precision matmul?).
    try:
        _mp = (f"tf32_matmul={torch.backends.cuda.matmul.allow_tf32} "
               f"tf32_cudnn={torch.backends.cudnn.allow_tf32} "
               f"fp32_matmul_precision={torch.get_float32_matmul_precision()}")
    except (AttributeError, TypeError):
        _mp = "(get_float32_matmul_precision недоступен)"
    log(f"matmul_precision: {_mp} (DEV={DEV})")
    st = _load_store()
    if list(st["layers"]) != list(range(25)):
        raise SystemExit(f"SB5_FATAL store layers != 0..24: {list(st['layers'])[:5]}…{list(st['layers'])[-2:]}")
    log(f"store keys={list(st.keys())} h_Q={tuple(st['h_Q'].shape)} dtype={st['h_Q'].dtype}")
    _store_probe(st, "(preflight)")

    # LT fail-closed из text_config (TZ R2-M1). r5: на Kaggle — из _model_dir() (config.json
    # в model_small.tar), как в analyze (L875); локально — из MODEL (r4-баг: MODEL не существует на T4)
    cfg = json.loads(((_model_dir() if EXPORT_DIR is not None else MODEL) / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    LT = tc.get("layer_types")
    assert LT is not None and len(LT) == 24, f"G-type fail-closed: layer_types len={None if LT is None else len(LT)}"
    fa = [i for i, t in enumerate(LT) if "full" in t]
    assert fa == [3, 7, 11, 15, 19, 23], f"full_attn blocks={fa}"
    for l in A_TRIO:
        assert "full" in LT[l], f"G-type: блок {l} не full_attention"
    log(f"G-type LT ok; full_attn={fa}; A_TRIO={A_TRIO} all full — OK")

    tok = build_tokenizer()
    docs, lens, _ = build_docs(tok, n_docs)
    log(f"доков {len(docs)} lens={lens}")

    mQ, q = _load_q_model("preflight")
    core = mQ.model
    E_Q = core.embed_tokens.weight.detach().clone()
    # E_F: fp32 tied (из fp32 модели — но tie ⇒ embed; грузим fp32 embed отдельно, mQ уже квант)
    mF = _load_causal()
    E_F = mF.model.embed_tokens.weight.detach().clone().to(DEV)
    del mF
    log(f"E_Q={tuple(E_Q.shape)} E_F={tuple(E_F.shape)} quant={json.dumps(M.san(q), ensure_ascii=False)[:120]}")

    # value-anchor: вход блока l (pre-hook) == store h_Q[l] на позициях [ROWMIN:] того же дока
    va = {l: [] for l in A_TRIO + GDN_TRIO}
    handles = []

    def mk_hook(l):
        def h(module, inputs):
            va[l].append(inputs[0][0, ROWMIN:].float().detach().clone())  # [n_pos_doc, D]
        return h

    for l in A_TRIO + GDN_TRIO:
        handles.append(core.layers[l].register_forward_pre_hook(mk_hook(l)))
    try:
        for ids in docs:
            with torch.no_grad():
                S3.fwd_hs(mQ, ids.to(DEV))
    finally:
        for hh in handles:
            hh.remove()

    # сравнить с concat store по тем же позициям (первые n_docs доков)
    va_max = {}
    for l in A_TRIO + GDN_TRIO:
        cat = torch.cat(va[l], dim=0)                      # [sum(npos), D] fp32
        npos = cat.shape[0]
        store_l = st["h_Q"][l, :npos].float().to(DEV)      # r5: на DEV (CPU — no-op)
        rms = float((cat - store_l).pow(2).mean().sqrt())
        scale = float(store_l.pow(2).mean().sqrt())
        va_max[l] = rms
        log(f"value-anchor l={l}: rms(hook−store)={rms:.3e} rms_store={scale:.3e}")
    # соседний срез как sanity сдвига (value-anchor ловит): ||h_Q[l] − h_Q[l+1]|| по rms
    neigh = float((st["h_Q"][A_TRIO[0]][:200].float() - st["h_Q"][A_TRIO[0] + 1][:200].float()).pow(2).mean().sqrt())
    log(f"sanity rms(h_Q[l]−h_Q[l+1]) l={A_TRIO[0]} = {neigh:.3e} (≫ rms(hook−store) ⇒ якорь различает сдвиг)")

    # G1 forward-vs-forward (W=I noop ⇒ logits равны) + hook_fire_count==n_forwards
    fire = {"c": 0}
    def noop(module, inputs):
        fire["c"] += 1
        return None
    hg = core.layers[A_TRIO[0]].register_forward_pre_hook(noop)
    zA, zB = None, None
    try:
        ids = docs[0]
        for passno in (0, 1):
            cap = {}
            def hook_last(module, inp, out):
                cap["x"] = (out[0] if isinstance(out, tuple) else out).detach()
            hl = core.layers[-1].register_forward_hook(hook_last)
            with torch.no_grad():
                S3.fwd_hs(mQ, ids.to(DEV))
            hl.remove()
            z = (core.norm(cap["x"])[0, ROWMIN:] @ E_Q.T).float()
            if passno == 0:
                zA = z
            else:
                zB = z
    finally:
        hg.remove()
    rel_g1 = float((zA - zB).norm() / zA.norm())
    hook_ok = fire["c"] == 2
    log(f"G1 forward-vs-forward: rel‖zA−zB‖/‖z‖={rel_g1:.3e}; hook_fire={fire['c']}==2? {hook_ok}")

    # сборка логитов: logits = hs[24]·Eᵀ БЕЗ доп. core.norm (hs[24] — УЖЕ пост-norm final hidden; preflight
    # sb3a пинит norm(hook[23])==hs[24], sb2_sweep считает z=hF@E_Fᵀ). forward z_base(Q) ≈ store·E_Qᵀ — sanity
    npos0 = lens[0] - ROWMIN
    z_disk = st["h_Q"][24][:npos0].float().to(DEV) @ E_Q.T
    zb = zA[:npos0]
    zrel = float((zb - z_disk).norm() / z_disk.norm())
    # fp32-эталон: z_F_full = h_F[24]·E_Fᵀ (без norm)
    z_F = st["h_F"][24][:npos0].float().to(DEV) @ E_F.T
    zqf = float((zA - z_F[:zb.shape[0]]).norm() / z_F.norm()) if z_F.shape[0] >= zb.shape[0] else float("nan")
    log(f"head-сборка: rel‖z_base−h_Q[24]·E_Qᵀ‖={zrel:.3e} (tied-head, hs24=post-norm); "
        f"‖z_base−z_F‖/‖z_F‖={zqf:.3e} (damage-базис)")

    log(f"PREFLIGHT_SUMMARY: value_anchor_rms={va_max} g1_rel={rel_g1:.2e} hook_ok={hook_ok} "
        f"head_sanity={zrel:.2e} τ_val_calib={max(va_max.values()):.2e}")
    # G1 — ГЕЙТ, не диагностика (TZ §8c.6 S1, R5 MAJOR-2): ожидание по пре-регу — два
    # идентичных форварда дают rel ~0..1e-6 (факт — в строке rel_g1 ниже); 1e-3 — пре-рег. верх.
    # В r4 rel_g1 был только в логе.
    g1_ok = bool(rel_g1 < 1e-3)
    ready = hook_ok and zrel < 1e-2 and all(v < neigh / 3 for v in va_max.values()) and g1_ok
    log(f"PREFLIGHT_GATES: hook_ok={hook_ok} zrel<1e-2={zrel < 1e-2} "
        f"value_anchor={all(v < neigh / 3 for v in va_max.values())} g1<1e-3={g1_ok} (rel_g1={rel_g1:.2e})")
    print("E16S_SB5_PREFLIGHT_OK" if ready else "E16S_SB5_PREFLIGHT_WARN")
    return 0 if ready else 2


# ------------------------------------------------------------------ analyze (полная машина)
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
        # r5 (TZ §8c): карта на устройстве активации — на CPU no-op; на GPU карты пре-мещаются
        # один раз в analyze (Wf_dev/nulls_dev) ⇒ здесь тоже no-op (без per-док H2D).
        Mx_use = (Mx.T if Mx.dim() == 2 else Mx).to(z.device)
        return (PM.slice_transform(z, sl, Mx_use),) + tuple(inputs[1:])
    return h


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
        # Асимметрия dtypes (замер composition-гейта, 06.12): карта приводится к dtype
        # активаций внутри PM.slice_transform (fp32 здесь), хотя коэффициенты фитаются в
        # fp64 — оба плеча применяются в fp32. Численное следствие возможной разницы
        # fp32/fp64 между плечами не замерялось (rule 11) — фиксируем только факт
        # приведения к одному dtype.
        # r5 (TZ §8c): hF_row из CPU-стора ⇒ на устройство активации (CPU — no-op).
        return (PM.slice_transform(z, sl, hF_row.float().to(z.device)),) + tuple(inputs[1:])
    return h


def _metric(buf, z_c, z_F, tg):
    # r5 (TZ §8c): tg (CPU int64) → на устройство логитов (CPU — no-op); gather требует совпадения.
    tg = tg.to(z_c.device)
    lc = torch.log_softmax(z_c.double(), -1); lf = torch.log_softmax(z_F.double(), -1)
    pc = lc.exp()
    kl = (pc * (lc - lf)).sum(1)                      # KL(P_cand‖P_F) — как Acc.add
    agree = (z_c.argmax(1) == z_F.argmax(1)).double()
    nll = -lc.gather(1, tg[:, None]).squeeze(1)       # NLL истинного next-token ПОД КАНДИДАТОМ (arm-специфично)
    buf["kl"] += float(kl.sum()); buf["agree"] += float(agree.sum()); buf["nll"] += float(nll.sum())
    buf["n"] += kl.shape[0]; buf["kl_pos"].extend(kl.tolist())


def _run_fwd(core, ids, map_per_l=None, oracle_per_l=None, n_pos=None):
    """1 forward. map_per_l: dict l→[D,D] карта (z@Mᵀ); oracle_per_l: dict l→[n,D], n = n_pos.
    Интервенция — на срезе eval-позиций дока [ROWMIN : ROWMIN+n_pos] = ровно те строки стора,
    что идут в метрику (r2: раньше была одна позиция slice(l,l+1) — REVIEW FATAL F1).
    Возврат ({l: logits_full}, base_logits). Каждый (arm,layer) — ОТДЕЛЬНЫЙ forward (атрибуция послойная)."""
    hooks = []; src = {}
    # m-4 (ревью r5): хуки вешаются на core.layers, а форвард идёт по глобалу mQ_G — при
    # расхождении объект интервенции ≠ объект форварда ⇒ плечо молча обнуляется. Явный assert.
    assert core is mQ_G.model, (
        "SB5_FATAL _run_fwd: core is not mQ_G.model (хуки повиснут не на том объекте, "
        "эффект плеча обнулится молча)")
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
    """F2 (R1-ревью): kfold обязан получать ГЛОБАЛЬНЫЕ строки стора, иначе все фолды сводятся
    к первым ~max(T_d−ROWMIN) строкам (стор 30748 строк, локальный arange дока ≤ 62) и карта
    фитится по одному доку при зелёном holdout-ассерте. Сигнатура бага в логе: r2_loo=1.0000 и
    идентичные dist_I по всем фолдам. Проверяем: дизъюнктность + покрытие всего стора + то, что
    каждый фолд берёт ПОЛНОМУ диапазону своих доков."""
    n_pos = sum(T - M.ROWMIN for T in lens)
    te = torch.cat([f["test"] for f in folds])
    assert te.numel() == n_pos, f"фолды: позиций {te.numel()} != {n_pos} в сторе"
    u = torch.unique(te)
    assert u.numel() == n_pos, f"фолды: пересечение/дубли — уникальных {u.numel()} != {n_pos}"
    assert int(u.min()) == 0 and int(u.max()) == n_pos - 1, \
        f"фолды: диапазон [{int(u.min())},{int(u.max())}] != [0,{n_pos - 1}] — локальные индексы?"
    off = [0]
    for T in lens:
        off.append(off[-1] + (T - M.ROWMIN))
    for k, f in enumerate(folds):
        lo = min(off[j] for j in f["test_docs"]); hi = max(off[j + 1] for j in f["test_docs"])
        tmin, tmax = int(f["test"].min()), int(f["test"].max()) + 1
        assert tmin == lo and tmax == hi, (
            f"фолд {k}: test ⊂ [{tmin},{tmax}) != диапазон доков [{lo},{hi}) — локальные индексы")
        assert not set(f["test"].tolist()) & set(f["train"].tolist()), f"фолд {k}: test∩train≠∅"
    log(f"folds_partition OK: {len(folds)} фолдов, {n_pos} строк стора, дизъюнктны и полны")


def boot_ci(x, y, nboot=1000):
    rng = random.Random(SEED); d = [a - c for a, c in zip(x, y)]; m = len(d)
    if m == 0:
        return (0.0, 0.0, 0.0)
    srt = sorted(sum(d[rng.randrange(m)] for _ in range(m)) / m for _ in range(nboot))
    return srt[int(0.025 * nboot)], srt[int(0.975 * nboot)], sum(d) / m


def prov_fields():
    """Поля провенанса для meta. Git обязателен локально; на Kaggle-кернеле его нет — тогда
    пишем причину вместо того, чтобы уронить часовой прогон на последней миле."""
    try:
        return _provenance(str(Path(__file__).resolve()))
    except Exception as exc:
        return {"script": Path(__file__).name, "script_sha": script_sha(),
                "git_commit": None,
                "provenance_note": "git недоступен (%s) — sha сверять по логу сборки" % str(exc)[:80]}


def boot_ci_cluster(base_kl, other_kl, doc_pos, nboot=1000):
    """Кластерный bootstrap ПО ДОКАМ (ресемпл документов с возвращением, оценка — ratio-of-totals,
    т.е. взвешивание по фактическим длинам; среднее равными весами по документам было бы со смещением).
    Закрывает SB5_STAT_REVIEW_R1 FATAL-2: позиционный boot_ci при ICC>0 не учитывает между-доковую
    дисперсию. Замер на реальных данных: ICC(base)=+0.050 (review: 0.0526), ICC(Δ=base−chord)=+0.021
    ⇒ DE≈2.2; на симуляции cluster-CI шире позиционного в ~1.2–1.5×. Предел: n_eff → n_docs."""
    rng = random.Random(SEED)
    cuts = [0]
    for c in doc_pos:
        cuts.append(cuts[-1] + int(c))
    k = len(cuts) - 1
    if k < 1 or cuts[-1] == 0:
        return (0.0, 0.0, 0.0, 0)
    tot = []
    for i in range(k):
        a, b = cuts[i], cuts[i + 1]
        tot.append((sum(base_kl[a:b]), sum(other_kl[a:b]), b - a))
    dp = float(cuts[-1])
    est = (sum(t[0] for t in tot) - sum(t[1] for t in tot)) / dp
    ds = sorted((sum(p[0] for p in pick) - sum(p[1] for p in pick)) / float(sum(p[2] for p in pick))
                for pick in ([tot[rng.randrange(k)] for _ in range(k)] for _ in range(nboot)))
    return ds[int(0.025 * nboot)], ds[int(0.975 * nboot)], est, k


def decide(base_kl, chord_kl, null_kl, oracle_kld, base_kld, doc_pos=None, eps=1e-6):
    """ЕДИНСТВЕННОЕ правило вердикта SB5 по слою (общий код analyze и само-проверки YES).
    r3: YES ⇔ oracle<base И null_rand не бьёт base И sandwich TZ §3 (oracle ≤ chord ≤ base)
    И CI(D_chord)>0 И CI(D_null)>0 И D_null≥0 — ПОЗОВОЙ CI И КЛАСТЕРНЫЙ ПО ДОКАМ (оба),
    т.к. позиционный CI при ICC>0 — не обобщение на популяцию доков (STAT_REVIEW FATAL-2)."""
    lo1, hi1, mch = boot_ci(base_kl, chord_kl)
    lo2, hi2, mnl = boot_ci(null_kl, chord_kl)
    clo1, chi1, cmch, nd = boot_ci_cluster(base_kl, chord_kl, doc_pos or [])
    clo2, chi2, cmnl, _ = boot_ci_cluster(null_kl, chord_kl, doc_pos or [])
    mean = lambda v: sum(v) / len(v) if v else 0.0
    gates_ok = (oracle_kld < base_kld) and (mean(null_kl) >= base_kld - eps) and (mnl >= 0.0)
    ceil_ok = oracle_kld <= mean(chord_kl) + 1e-9          # КАНОН TZ: oracle — потолок для chord
    sand_ok = bool(oracle_kld <= mean(chord_kl) + 1e-9 and mean(chord_kl) <= base_kld + 1e-9)
    both_ci = bool(lo1 > 0 and lo2 > 0 and clo1 > 0 and clo2 > 0)      # positional И cluster
    yes = bool(gates_ok and ceil_ok and sand_ok and mch > 0 and cmch > 0 and both_ci)
    return {"yes": yes, "gates_ok": gates_ok, "ceil_ok": ceil_ok, "sandwich_ok": sand_ok,
            "ci_chord": [lo1, hi1], "D_chord": mch, "ci_null": [lo2, hi2], "D_null": mnl,
            "ci_chord_cluster": [clo1, chi1], "D_chord_cluster": cmch,
            "ci_null_cluster": [clo2, chi2], "n_docs_cluster": nd}


def selftest_decide() -> bool:
    """Печатает ли машина YES на заведомо починяемом и NO на null — её же правилом decide.
    Ответ известен by-construction. Без этого SB5_RESTORE_NO неотличим от «прибор всегда NO»."""
    rng = random.Random(0)
    base = [0.5 + 0.3 * rng.random() for _ in range(200)]
    bmean = sum(base) / len(base)
    dpos = [50, 50, 50, 50]                                     # 4 «дока» — кластерная единица r3
    chd = [b - 0.05 for b in base]; nul = [b + 0.02 for b in base]    # oracle<chord<base<null ⇒ YES-канон
    y = decide(base, chd, nul, oracle_kld=bmean - 0.08, base_kld=bmean, doc_pos=dpos)
    chd2 = [b + 0.02 for b in base]; nul2 = [b - 0.05 for b in base]  # null бьёт chord/base ⇒ NO
    n = decide(base, chd2, nul2, oracle_kld=bmean, base_kld=bmean, doc_pos=dpos)
    # sandwich-гейт (TZ §3): chord ВЫШЕ base — не «ремонт», а ухудшение; обязан быть NO
    chd3 = [b + 0.05 for b in base]                              # хуже base, лучше не становится
    s = decide(base, chd3, nul, oracle_kld=bmean - 0.08, base_kld=bmean, doc_pos=dpos)
    ok = bool(y["yes"] and y["sandwich_ok"] and not n["yes"] and not s["yes"]
              and not s["sandwich_ok"] and y["n_docs_cluster"] == 4)
    log(f"SELFTEST decide: synth-YES={y['yes']}(pos_low={y['ci_chord'][0]:+.4f} cl_low="
        f"{y['ci_chord_cluster'][0]:+.4f} ndocs={y['n_docs_cluster']} sandwich={y['sandwich_ok']}) "
        f"synth-NULL-NO={not n['yes']} synth-WORSE-NO={not s['yes']}(sandwich={s['sandwich_ok']}) -> {ok}")
    return ok


def analyze(tr, n_eval_docs: int, n_eval_pos_cap: int) -> int:
    global mQ_G, E_Q_G, E_F_G
    t_start = time.time(); tr.stage("load")
    _require_parity(n_eval_docs, "(S5)")     # R6 MAJOR-2: GPU-full-run только с пройденным S4
    st = _load_store()
    lens = st["T_d"]; n_all = len(lens)
    log(f"store docs={n_all} n_pos={sum(T-M.ROWMIN for T in lens)}")
    _store_probe(st, "(S5)")
    mfolds = M.kfold(M.doc_slices(lens), K_FOLDS)      # r2: ГЛОБАЛЬНЫЕ строки стора (F2: был arange)
    _assert_folds_partition(mfolds, lens)
    doc2fold = M.doc_to_fold(mfolds, n_all)
    Wf, dist_I, lam = {}, {}, {}
    I64 = torch.eye(D, dtype=torch.float64)
    for l in A_TRIO:
        hQ = st["h_Q"][l]; hF = st["h_F"][l]
        fg = [PM.fold_grams(hF, hQ, f["test"]) for f in mfolds]
        Al, lam_l, r2 = PM.chord_fit(fg)                         # fp64-дельта-карты [D,D], применение h@A
        Wf[l] = Al; lam[l] = lam_l
        dist_I[l] = [round(float((A - I64).norm() / math.sqrt(D)), 3) for A in Al]  # ‖Δ̂‖_F/√D
        log(f"fit l={l} (chord/PM) r2_loo={r2:.4f} lam={lam_l:.1e} dist_I(folds)={dist_I[l]}")
    gq = torch.Generator().manual_seed(SEED)
    Qrand = {k: torch.linalg.qr(torch.randn(D, D, generator=gq, dtype=torch.float64))[0] for k in range(K_FOLDS)}
    # r5 (TZ §8c): карты на DEVICE — один H2D на старт (3×8×2×8.4 MB ≈ 0.4 GB), не per-док
    # (иначе ~134 MB/док H2D разнесло бы бюджет 1.1 s/док). CPU-путь: .to(cpu) — no-op.
    Wf_dev = {l: [W.to(DEV) for W in Wf[l]] for l in A_TRIO}
    nulls_dev = {(l, k): PM.distance_matched_null(Wf[l][k], Qrand[k]).to(DEV)
                 for l in A_TRIO for k in range(K_FOLDS)}

    tok = build_tokenizer()
    mQ_G, _q_an = _load_q_model("analyze")
    core = mQ_G.model; E_Q_G = core.embed_tokens.weight.detach().float()
    mF = _load_causal()
    E_F_G = mF.model.embed_tokens.weight.detach().float().to(DEV); del mF
    cfg = json.loads(((_model_dir() if EXPORT_DIR is not None else MODEL) / "config.json").read_text(encoding="utf-8"))
    LT = cfg.get("text_config", cfg)["layer_types"]
    assert [i for i, t in enumerate(LT) if "full" in t] == [3, 7, 11, 15, 19, 23] and len(LT) == 24
    tr.stage("eval")
    acc = {a: {l: {"kl": 0.0, "agree": 0.0, "nll": 0.0, "n": 0, "kl_pos": [], "doc_pos": []}
               for l in A_TRIO} for a in ARM}
    holdout_ok = True; dpos = 0
    # checkpoint/resume: сессия (локальная или Kaggle) может оборваться — готовые доки не пересчитываются;
    # resume по чужому скоупу запрещён (scope_hash = script_sha + стор + скоуп + DEV)
    s_hash, sc = scope_hash(n_eval_docs, n_eval_pos_cap)
    ck = ckpt_load(s_hash)
    done: list[int] = []
    t_doc: list[float] = []
    if ck:
        done = list(ck["done"])
        t_doc = list(ck.get("t_per_doc") or [])
        for a in ARM:
            for l in A_TRIO:
                s = ck["acc"][a].get(str(l)) or ck["acc"][a].get(l)
                acc[a][l] = {"kl": sum(s["kl_pos"]), "agree": s["agree"], "nll": s["nll"], "n": s["n"],
                             "kl_pos": list(s["kl_pos"]), "doc_pos": list(s.get("doc_pos") or [])}
        dpos = max(acc["base"][l]["n"] for l in A_TRIO)
        log(f"resume: {len(done)}/{n_eval_docs} доков из чекпоинта (pos={dpos}), t/док медиана "
            f"{sorted(t_doc)[len(t_doc) // 2] if t_doc else 0.0:.1f} s")
    done_set = set(done); n_new_done = 0
    session_new: set[int] = set()                        # дельта этой сессии (её забирает обёртка)
    t_deadline = (time.time() + SESSION_BUDGET) if SESSION_BUDGET else None
    docs_all, _, _ = build_docs(tok, n_all)
    base_off = [0]
    for T in lens:
        base_off.append(base_off[-1] + (T - M.ROWMIN))
    for di in range(n_eval_docs):
        if di in done_set:
            continue
        # r5 (TZ §8c.4, R5 MAJOR-1): машинный бюджет — STOP, не resume-дотягивание (r4: только лог).
        # m-17 (R5-ревью): НАКОПЛЕННЫЙ бюджет — сумма доковых времён по ВСЕМ сессиям
        # (t_doc аккумулируется в чекпоинте), а не только текущая сессия: исключает
        # «дотягивание» прогона за BUDGET через resume (MAJOR-1 формально).
        if time.time() - t_start > BUDGET_ANALYZE or sum(t_doc) > BUDGET_ANALYZE:
            ckpt_save(s_hash, sc, acc, done, t_doc, session_new)
            log(f"SB5_BUDGET_EXCEEDED: session={time.time() - t_start:.0f}s, "
                f"cumulative={sum(t_doc):.0f}s > BUDGET_ANALYZE={BUDGET_ANALYZE:.0f}s на доке {di}: "
                f"сохранено {len(done)}/{n_eval_docs}, STOP (RC=2)")
            tr.finish({"status": "budget_exceeded"})
            return 2
        if t_deadline is not None and time.time() > t_deadline:
            ckpt_save(s_hash, sc, acc, done, t_doc, session_new)
            log(f"SB5_SESSION_BUDGET_HIT: сессионный потолок {SESSION_BUDGET:.0f}s на доке {di}: "
                f"сохранено {len(done)}/{n_eval_docs}, STOP (RC=3; resume по чекпоинту, НЕ успех)")
            tr.finish({"status": "session_budget_hit"})
            return 3
        t0_doc = time.time()
        full_n = lens[di] - M.ROWMIN
        if full_n <= 0:
            continue
        npos = min(full_n, n_eval_pos_cap - dpos)
        if npos <= 0:
            break
        k = doc2fold[di]
        # PAIRING (r4, внешнее ревью №3 §2). Индексы по буквам: стор хранит строки 2..T−1,
        # строка m = hidden на позиции (2+m) и предсказывает токен (3+m); _run_fwd возвращает
        # hs24[ROWMIN:], т.е. его строка m = позиция (2+m) ⇒ предсказывает токен (3+m).
        # ⇒ стор-строка m и форвард-строка m — ОДНА И ТА ЖЕ позиция, смещение 0 (как и в
        # preflight: z_disk = h_Q[24][:npos0] против zA[:npos0], zrel<1e-2).
        # ПРЕЖНИЙ код брал o0 = base_off−1: (а) при di>0 строка m=0 была ПОСЛЕДНЕЙ СТРОКОЙ
        # ПРЕДЫДУЩЕГО дока, (б) F-референс оказывался на позиции (1+m) против (2+m) у
        # кандидата, т.е. KL считался между РАЗНЫМИ позициями. Косвенное подтверждение —
        # полоса приёмки 1..8 nat была настроена на раздутую величину (disk-only KL(P_Q‖P_F)
        # на тех же позициях = 0.4686).
        o0 = int(base_off[di]) + PAIR_OFF                         # смещение 0, без −1
        # r4 сдвинул tg на +1 вперёд ⇒ для ПОЛНОГО npos не хватает одной последней позиции
        # (наблюдение 07.12; прежний −1 эту нехватку не показывал — без замера причины).
        # Усечение явное и ОДНО для трёх сторон, иначе F-сторона
        # и кандидат обрезались бы по-разному (тот же класс ошибки, что и §2).
        n_av = min(npos, int(docs_all[di].shape[1]) - (M.ROWMIN + 1 + PAIR_OFF),
                   int(st["h_F"][24].shape[0]) - o0)
        # ВНЕШНЕЕ РЕВЬЮ №5 CODE-A FATAL-1 (замер 06.12, 4 дока 232/323/325/506: T_raw 15/18/21/19):
        # структурно n_av = npos−1 для КАЖДОГО дока (next-token: tg стартует с ROWMIN+1 ⇒
        # последняя строка дока недоступна) — прежний assert ≥0.95·npos ложился на короткие
        # доки (0.95·13=12.35 > 12) и убивал полный прогон на doc=232. Инвариант —
        # n_av ≥ npos−1 (реальный офсетный баг уменьшает n_av на ≥2; семантику смещения
        # ловит гейт PAIRING_REL ниже), экстремум n_av<2 — явный skip (ревью №5 §4).
        assert n_av >= npos - 1, (
            f"doc={di}: доступно {n_av} строк из {npos} — pairing-срез короче, чем на 1")
        if n_av < 2:
            # Хук при ≤1 позиции бросает RuntimeError на весь прогон (дилюция, FATAL R1-ревью),
            # а n_av=1 проходит структурный assert n_av ≥ npos−1 (при npos=1: 1 ≥ 0)
            # ⇒ явный skip короткого дока (внешнее ревью №5 §4): он вносит ≤2 позиции из ~460
            # на док — вклад в кластерную статистику пренебрежим, метка skip — в артефакте.
            log(f"doc={di}: skip — доступно {n_av} < 2 позиций (npos={npos})")
            globals().setdefault("N_DOCS_SKIPPED", 0)
            globals()["N_DOCS_SKIPPED"] += 1
            continue
        sl = slice(o0, o0 + n_av)
        z_F = st["h_F"][24][sl].float().to(DEV) @ E_F_G.T       # ref полный F [n_av,V] (r5: на DEV)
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
        # r5 (смок 07.12): длина рефов = n_av (ОДНА длина на три стороны): r4 брал min(npos,64),
        # но z_full = n_av = npos−1 (next-token съедает позицию) ⇒ 62 vs 61 = краш (r4-ядро
        # никогда не исполнялось — баг латентный; пойман локальным смоком).
        ref0 = (st["h_Q"][24][int(base_off[di]): int(base_off[di]) + n_av].float().to(DEV)
                @ E_Q_G.T)          # E_Q_G — модульная (E_Q локальна для preflight: NameError)
        rel_here = float((z_full[:ref0.shape[0]] - ref0).norm() / ref0.norm())
        o_m1 = max(int(base_off[di]) - 1, 0)
        ref_m1 = (st["h_Q"][24][o_m1: o_m1 + n_av].float().to(DEV) @ E_Q_G.T)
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
            Wc = Wf_dev[l][k]
            arms = {"chord": Wc,
                    "null_rand": nulls_dev[(l, k)],
                    "null_wrong": Wf_dev[A_TRIO[(A_TRIO.index(l) + 1) % 3]][k]}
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
    # быть порядка ~1..6 nat (ожидание, не константа). Признак сдвиг строки↔токена — обвал базы к scale «KL той же
    # позиции Q vs F» (~0.4, см. A5 в sb5_verify) и agree>0.5 при квантовании b=4.
    bm0 = per[A_TRIO[0]]["base"]["KLD"]; ag0 = per[A_TRIO[0]]["base"]["agree@1"]
    # ПОЛОСА 1..8 nat была настроена на ВЕЛИЧИНУ, измеренную при неверном pairing (см. §2):
    # после r4-починки ожидается, что base-KLD изменится (падение); факт — по первому
    # r4-прогону, и до него полоса носит статус «не проверена», а не «гейт провален».
    align_ok = bool(1.0 < bm0 < 8.0)
    out_pairing = {"pair_off": PAIR_OFF, "pairing_rel": PAIRING_REL}
    if not align_ok:
        log(f"ВНИМАНИЕ: base-KLD={bm0:.4f} вне поля 1..8 nat — подозрение на сдвиг строка↔токен "
            f"(agree={ag0:.3f})")
    log(f"metric_scale: base-KLD={bm0:.4f} agree={ag0:.3f} align_ok={align_ok} "
        f"(A5 disk-only KL(P_Q‖P_F)=0.4686 — ДРУГАЯ метрика, не сравнимо)")

    labels, yes_layers = {}, 0
    for l in A_TRIO:
        # H1 (SB5I, внешнее ревью №4 §6): разрешимость канала = null − IDENTITY/base,
        # а НЕ null − chord (decide() ищет «ремонт», H1 — «канал вообще живой»).
        # Отдельный артефакт в метках: решение по null−chord H1 не закрывает.
        lo_ni, hi_ni, m_ni, nd_ni = boot_ci_cluster(
            acc["null_rand"][l]["kl_pos"], acc["base"][l]["kl_pos"], acc["base"][l]["doc_pos"])
        d = decide(acc["base"][l]["kl_pos"], acc["chord"][l]["kl_pos"], acc["null_rand"][l]["kl_pos"],
                   per[l]["oracle"]["KLD"], per[l]["base"]["KLD"], doc_pos=acc["base"][l]["doc_pos"])
        labels[l] = {"KLD_base": per[l]["base"]["KLD"], "D_chord": d["D_chord"], "ci_D_chord": d["ci_chord"],
                     "D_chord_cluster": d["D_chord_cluster"], "ci_D_chord_cluster": d["ci_chord_cluster"],
                     "n_docs_cluster": d["n_docs_cluster"], "sandwich_ok": d["sandwich_ok"],
                     "D_null": d["D_null"], "ci_D_null": d["ci_null"], "ci_D_null_cluster": d["ci_null_cluster"],
                     "null_minus_identity": {"mean": float(m_ni), "ci_cluster": [float(lo_ni), float(hi_ni)],
                                             "n_docs": int(nd_ni)},
                     "ceil_ok": d["ceil_ok"],
                     "gates_ok": d["gates_ok"], "SB5_RESTORE": "YES" if d["yes"] else "NO"}
        yes_layers += int(d["yes"])
    # m-7 (ревью r5): holdout_ok — ГЕЙТ, а не только мета-поле. Если карта фолда видела
    # eval-док на обучении — вердикт невалиден (утечка) ⇒ fail-closed, а не «RC=0 + DONE».
    if not holdout_ok:
        log(f"SB5_HOLDOUT_BROKEN: holdout_ok=False (карта фолда видела eval-док на обучении) — "
            f"вердикт невалиден, STOP (RC=4)")
        tr.finish({"status": "holdout_broken"})
        return 4
    verdict = "SB5_RESTORE_YES" if yes_layers >= 2 else "SB5_RESTORE_NO"
    out = {"meta": {"machine": "e16s_sb5", "revision": REV,
                    "machine_subrevision": "full_gpu_t4" if DEV.type == "cuda" else "cpu",
                    "script_sha": script_sha(),
                    **prov_fields(),
                    "tz": "TZ_E16S_SB5.md", "seed": SEED,
                    "model": (str(EXPORT_DIR) + " (export)" if EXPORT_DIR is not None else str(MODEL)),
                    "dev": str(DEV),
                    "platform": "kaggle" if EXPORT_DIR is not None else "local",
                    "scope_hash": s_hash, "n_docs_new": n_new_done, "n_docs_resumed": len(done) - n_new_done,
                    "align_ok": align_ok, "n_docs_skipped": int(globals().get("N_DOCS_SKIPPED", 0)),
           "metric": "KL(P_arm(·|pos i) ‖ P_F(·|pos i)) по токену (3+i); r4: pairing = смещение 0 + гейт pairing_rel (r3-«починка» сдвинула F-сторону на −1, правильное починку не нашло — внешнее ревью №3 §2)",
                    "A_TRIO": A_TRIO, "n_eval_docs": n_eval_docs, "n_eval_pos": dpos, "holdout_ok": bool(holdout_ok)},
           "calibration": {"dist_I_folds": dist_I, "lam": lam,
                           "tau_val_ref": 6.64e-5,
                           "tau_val_note": "м-8: справочный τ_val из preflight (value-anchor), НЕ "
                                            "измерен в этом analyze-прогоне (value-anchor тут не гонится)"},
           "per_layer": per, "labels": labels, "verdict": verdict, "status": "ok"}
    # n_eval_pos = фактическое число сопоставленных позиций (кластерная единица = doc_pos),
    # а не Σ npos: r3 сообщал на «число доков» больше (ревью №3 §2, «мелочь того же класса»).
    n_eval_actual = int(sum(acc["base"][A_TRIO[0]]["doc_pos"]))
    assert abs(dpos - n_eval_actual) <= (n_eval_docs + 2), (
        f"n_eval_pos={dpos} рассогласован с фактическим {n_eval_actual}")
    out["meta"]["n_eval_pos"] = n_eval_actual
    out["meta"]["n_eval_pos_cap_sum"] = int(dpos)
    out["meta"]["pair_off"] = PAIR_OFF
    out["meta"].update(out_pairing)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dump_json_atomic(out, OUT_DIR / f"sb5_restore_{REV}.json")
    log(f"verdict={verdict} yes_layers={yes_layers}/3 n_pos={dpos} holdout_ok={holdout_ok} t={time.time()-t_start:.0f}s")
    for l in A_TRIO:
        log(f"l={l} KLD base={per[l]['base']['KLD']:.4f} chord={per[l]['chord']['KLD']:.4f} "
            f"oracle={per[l]['oracle']['KLD']:.4f} null={per[l]['null_rand']['KLD']:.4f} "
            f"wrong={per[l]['null_wrong']['KLD']:.4f} agree base/chord={per[l]['base']['agree@1']:.3f}"
            f"/{per[l]['chord']['agree@1']:.3f} | {labels[l]['SB5_RESTORE']} ci_chord={labels[l]['ci_D_chord']}")
    tr.finish({"verdict": verdict, "status": "ok"})
    print("E16S_SB5_DONE")
    return 0


def sensitivity(n_docs: int = 8) -> int:
    """Чувствительность/точность прибора (TZ §3 гейт N2: null-контроль САМОГО механизма).
    Позитивный контроль = head-swap (Q-тело + fp32 tied-head = реальная починка одного компонента,
    большой эффект) гонится через ТОТ ЖЕ bootstrap-CI что и вердикт: ловит → прибор чувствителен.
    Специфичность: карта I → Δлогитов==0 (механизм identity-безопасен), 0-map → Δ>0 (активен).
    Точность: ширина CI на base−base == 0; орakл даёт минимальный ловимый эффект."""
    global mQ_G, E_Q_G, E_F_G
    t0 = time.time(); log(f"SENSITIVITY старт n_docs={n_docs}")
    st = _load_store()
    lens = st["T_d"]; n_all = len(lens)
    mf = M.kfold(M.doc_slices(lens), K_FOLDS)          # r2: ГЛОБАЛЬНЫЕ строки (F2)
    _assert_folds_partition(mf, lens)
    Wf = {}
    for l in A_TRIO:
        fg = [PM.fold_grams(st["h_F"][l], st["h_Q"][l], f["test"]) for f in mf]
        Al, lam_l, r2 = PM.chord_fit(fg); Wf[l] = Al[0]; log(f"fit l={l} r2_loo={r2:.4f}")
    tok = build_tokenizer()
    mQ_G, _q_sens = _load_q_model("sensitivity")
    core = mQ_G.model; E_Q_G = core.embed_tokens.weight.detach().float()
    mF = _load_causal()
    E_F_G = mF.model.embed_tokens.weight.detach().float().to(DEV); del mF
    base_off = [0]
    for T in lens:
        base_off.append(base_off[-1] + (T - M.ROWMIN))
    docs_all, _, _ = build_docs(tok, n_all)
    base = {l: [] for l in A_TRIO}; chd = {l: [] for l in A_TRIO}; orc = {l: [] for l in A_TRIO}
    hd = []; n_pos = 0; dI = None; dZ = None; sens_docpos = []
    # r3 (INSTRUMENT_REVIEW_R1 M1): null для dec_head — distance-matched случайная карта, она же
    # прогоняется через forward (ниже, di==0); тривиальный «base+0.001» сравнивал бы chord с шуткой
    gq = torch.Generator().manual_seed(SEED + 1)
    Wnull = PM.distance_matched_null(Wf[A_TRIO[0]], torch.linalg.qr(
        torch.randn(D, D, dtype=torch.float64, generator=gq))[0])
    kl_dm = []
    for di in range(n_docs):
        npos = lens[di] - M.ROWMIN
        if npos <= 0:
            continue
        ids = docs_all[di][:, :npos + M.ROWMIN]
        o = int(base_off[di]) + PAIR_OFF                    # r4: то же смещение, что и в analyze (§2)
        # s2: hs_q — ПОЗИЦИОННЫЙ тензор, его надо резать границей в позиционном пространстве.
        # ПРЕЖНИЙ срез [ROWMIN : o + npos] подставлял ГЛОБАЛЬНЫЙ индекс стора как правую
        # границу: при di>0 он обрезался до T, при di=0 давал неверную длину, и всё это
        # маскировалось n = min(...) (ревью №3 §2, «мелочь того же класса»). r5: ids на DEV.
        hs_q = S3.fwd_hs(mQ_G, ids.to(DEV))
        zh = hs_q[24][0, M.ROWMIN:M.ROWMIN + npos].float() @ E_F_G.T
        z_F = st["h_F"][24][o:o + npos].float().to(DEV) @ E_F_G.T
        _, zb = _run_fwd(core, ids)
        assert hs_q[24].shape[1] >= M.ROWMIN + npos, (
            f"sensitivity: позиционный срез шире форварда (T={hs_q[24].shape[1]}, нужно "
            f"{M.ROWMIN + npos}) — молча усекать нельзя")
        n = min(zb.shape[0], zh.shape[0], z_F.shape[0])
        assert n >= npos - 1, (
            f"sensitivity: сопоставлено {n} из {npos} позиций (структурно n=npos; "
            f"< npos-1 — офсетный баг, тот же класс, что и analyze r5, m-5)")
        lf = torch.log_softmax(z_F[:n].double(), -1)
        kl = lambda z: (lambda lo: (lo.exp() * (lo - lf)).sum(1).tolist())(torch.log_softmax(z[:n].double(), -1))
        hd += kl(zh)
        # специфичность карты (первый док): identity → Δ==0; zero-map → Δ>0
        if dI is None:
            gI, _ = _run_fwd(core, ids, map_per_l={A_TRIO[0]: torch.eye(D, dtype=torch.float64)})
            gZ, _ = _run_fwd(core, ids, map_per_l={A_TRIO[0]: torch.zeros(D, D, dtype=torch.float64)})
            dI = float((gI[A_TRIO[0]] - zb).norm() / zb.norm())
            dZ = float((gZ[A_TRIO[0]] - zb).norm() / zb.norm())
            log(f"specificity: relΔлогитов(I-map)={dI:.2e} relΔ(0-map)={dZ:.4f}")
        gn, _ = _run_fwd(core, ids, map_per_l={A_TRIO[0]: Wnull})
        kl_dm += kl(gn[A_TRIO[0]])[:n]          # для ВСЕХ доков: длина обязана совпадать с base/hd
        for l in A_TRIO:
            gd, _ = _run_fwd(core, ids, map_per_l={l: Wf[l]})
            go, _ = _run_fwd(core, ids, oracle_per_l={l: st["h_F"][l][o:o + npos]})
            base[l] += kl(zb); chd[l] += kl(gd[l]); orc[l] += kl(go[l])
        n_pos += n
        sens_docpos.append(int(n))
    lo_h, hi_h, m_h = boot_ci(base[A_TRIO[0]], hd)
    lo0, hi0, m0 = boot_ci(base[A_TRIO[0]], base[A_TRIO[0]])
    if dI is None or dZ is None:
        raise SystemExit("SB5_FATAL sensitivity: нет ни одного дока с npos>0 — "
                         "specificity (dI/dZ) не измерена (m-6: вместо NameError — явный STOP)")
    G_SPEC = bool(dI < 1e-6 and dZ > 1e-3)     # identity-безопасен + механизм активен
    G_NOISE = bool(abs(m0) < 1e-9)             # нет ложного разброса (детерминизм)
    # ★ YES-позитив-контроль ЕЮ ЖЕ decide() на РЕАЛЬНОМ forward (head-swap как «chord»-arm),
    # null — реальный forward с distance-matched случайной картой (r3), не константа.
    dec_head = decide(base[A_TRIO[0]], hd, kl_dm,
                      oracle_kld=min(orc[A_TRIO[0]]), base_kld=sum(base[A_TRIO[0]]) / len(base[A_TRIO[0]]),
                      doc_pos=sens_docpos)
    log(f"dec_head: D_chord={dec_head['D_chord']:+.4f} ci=[{dec_head['ci_chord'][0]:+.4f},"
        f"{dec_head['ci_chord'][1]:+.4f}] cluster={dec_head['D_chord_cluster']:+.4f} "
        f"ci_cl=[{dec_head['ci_chord_cluster'][0]:+.4f},{dec_head['ci_chord_cluster'][1]:+.4f}] "
        f"n_docs={dec_head['n_docs_cluster']} D_null_dm={dec_head['D_null']:+.4f} yes={dec_head['yes']}")
    selftest_ok = selftest_decide()
    per = {}
    min_oracle_ci = None
    min_oracle_ci_cl = None
    for l in A_TRIO:
        lo, hi, m = boot_ci(base[l], orc[l])
        clo, chi, cm, nd = boot_ci_cluster(base[l], orc[l], sens_docpos)
        per[l] = {"D_oracle": m, "ci_oracle": [lo, hi],
                  "D_oracle_cluster": cm, "ci_oracle_cluster": [clo, chi], "n_docs_cluster": nd}
        if min_oracle_ci is None or lo < min_oracle_ci:
            min_oracle_ci = lo
        if min_oracle_ci_cl is None or clo < min_oracle_ci_cl:
            min_oracle_ci_cl = clo
    # ГЕЙТ SENS (r3 sub1): ГЛАВНЫЙ positive-control — ORACLE-arm (подстановка h_F на срез через
    # тот же хук, т.е. тот же канал, что у chord). head-swap — контроль ВЫХОДНОГО пути (E_Q→E_F),
    # он не проверяет скрытосмещённую карту и при b=4/3 документах обязан быть слабым (замерено:
    # r2 «CI>0» был артефактом mispaired-метрики: D пал 0.0922→0.0332 после починки pairing).
    G_SENS = bool(min_oracle_ci > 0 and min_oracle_ci_cl > 0)      # positional И cluster, по всем 3 срезам
    hs_ok = bool(dec_head["yes"]) and bool(lo_h > 0)
    instr_ok = G_SENS and G_SPEC and G_NOISE and selftest_ok
    art = {"meta": {"machine": "e16s_sb5_sensitivity", "revision": REV,
                    **prov_fields(),
                    "machine_subrevision": "full_gpu_t4" if DEV.type == "cuda" else "cpu",
                    "dev": str(DEV),
                    "script_sha": script_sha(), "seed": SEED, "n_pos": n_pos, "A_TRIO": A_TRIO,
                    "gate_defs": {"G_SENS": "min CI(D_oracle)>0 по всем срезам, positional И cluster "
                                             "(канал = реальный хук, то же, что меряется в analyze)",
                                  "positive_control_head_swap": "secondary: выходной путь E_Q→E_F, "
                                             "не гейт (слабость при b=4/n_docs=3 — ожидаема)",
                                  "G_SPEC": "relΔlogits(I-map)=0 и relΔ(0-map)>1e-3",
                                  "G_NOISE": "base−base == 0 (детерминизм)"}},
           "positive_control_head_swap": {"D_KLD": m_h, "ci": [lo_h, hi_h], "CI_positive": bool(lo_h > 0),
                                          "decide_fires_YES": hs_ok, "role": "secondary_readout_path"},
           "selftest_decide_yes_reachable": selftest_ok,
           "specificity": {"rel_dlogits_I": dI, "rel_dlogits_zero": dZ, "ok": G_SPEC},
           "noise_base_base": {"D": m0, "ok": G_NOISE},
           "oracle_per_layer": per, "min_oracle_ci_low": min_oracle_ci,
           "min_oracle_ci_low_cluster": min_oracle_ci_cl,
           "INSTRUMENT_SENSITIVE": instr_ok,
           "note": ("прибор ловит ремонт по ORACLE-каналу (оба CI>0, 3/3 среза) ⇒ его NULL по "
                    "chord-срезу достоверен НА ЭТОМ SCOPE; разрешение = ширина cluster-CI, "
                    "не позиционная") if G_SENS else
                   ("прибор НЕ ловит oracle-ремонт (CI не положителен) — выводы по chord не "
                    "допускаются, нужна смена scope/наблюдаемой")}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dump_json_atomic(art, OUT_DIR / f"sb5_sensitivity_{REV}.json")
    log(f"head-swap(secondary) D={m_h:+.4f} CI=[{lo_h:+.4f},{hi_h:+.4f}] decide_YES={hs_ok} | "
        f"spec={G_SPEC} noise={G_NOISE} | oracle CI low: positional={min_oracle_ci:+.5f} "
        f"cluster={min_oracle_ci_cl:+.5f} | G_SENS(oracle-гейт)={G_SENS}")
    log(f"INSTRUMENT_SENSITIVE={instr_ok} t={time.time()-t0:.0f}s")
    print("E16S_SB5_SENSITIVITY_DONE" if instr_ok else "E16S_SB5_SENSITIVITY_WARN")
    return 0 if instr_ok else 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--status", action="store_true", help="что уже есть в чекпоинте (для resume-обёртки)")
    ap.add_argument("--check-export", action="store_true",
                    help="локальная проверка Kaggle-пути загрузки стора (нужен SB5_EXPORT)")
    ap.add_argument("--n-docs", type=int, default=3)
    ap.add_argument("--n-eval-pos-cap", type=int, default=2000)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    if a.status:
        return ckpt_status()
    if a.self_check:
        return self_check()
    if a.preflight:
        return preflight(a.n_docs)
    if a.sensitivity:
        return sensitivity(a.n_docs)
    if a.check_export:
        return check_export()
    if a.analyze:
        tr = M.Trackio(TRACKIO_RUN, {"device": str(DEV), "model": str(MODEL), "revision": REV,
                                     "script_sha": script_sha(), "seed": SEED,
                                     "platform": "kaggle" if EXPORT_DIR is not None else "local",
                                     "n_docs": a.n_docs, "n_pos_cap": a.n_eval_pos_cap})
        return analyze(tr, a.n_docs, a.n_eval_pos_cap)
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
