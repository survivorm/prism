#!/usr/bin/env python
"""E16s SB3a — послойный профиль переноса Q→F (диагностика, без метки).

Спека: docs/TZ_E16S_SB3A.md (r3, PASS R1→R2→R3). Машина r3/c1 не меняется и не перепускается
(правило 10): носитель — пин n512 (первые 512 доков, CAP=64, ROWMIN=2, n_pos=30748), F =
Qwen3.5-0.8B fp32, Q = та же модель после симметричного RTN b=4 group=128 (код из r3, импорт).

Карта «функция → §ТЗ»:
  extract()                  §2.1: store /data/e16s_sb3a/sb3a_layers.pt (25 × [n_pos,1024] fp16
                             на обе модели + T_d, doc_sha, round_err, rel_gap_fp32)
  preflight()                §6.2: 1 док → t_1doc, t_est = t_1doc·1024·1.2 > 7200 ⇒ STOP;
                             G-h24 на 1 доке (порог ДО данных); len(hidden_states)==25;
                             ‖norm(hook[23]) − hs[24]‖ == 0; строка «fla blocked: torch path»
  analyze()                  §2.2: диск-онли; оценщик id_dense (одна формула), 8 фолдов
                             (M.kfold), λ по pooled-LOO-R² (грамм-форма), метрики слоя;
                             §3 отбор кандидатов; §4 гейты/проверки; §5 артефакт
  sse_gramm()                §2.2 грамм-форма: SSE_k(A) = tr(G_Y,k) − 2·tr(AᵀB_k) + tr(AᵀG_kA);
                             тождество против SSE_predict — в self_check (прецедент c1)
  select_candidates()        §3: правило exec'ится self_check'ом (коллизия l=24, дубликаты)
  self_check()               §6.1: синтетика, 3 слоя; rel_gap/r2_loo против аналитики;
                             rescue_disk(I) == 0; отбор §3; guard → null (не NaN)

Маркер: E16S_SB3A_DONE (в логе и артефакте). При падении — status=crash в trackio (atexit)
и артефакт с status=crash (finally в main).
Логи: stdout + tee в logs/E16s/e16s_sb3a_layers_r1.log (канон; run_one пишет дубль в
/tmp/<name>.log с дополнительной строкой RUN_RC).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

sys.modules["fla"] = None  # G-fla (ТЗ §2.1): ДО импорта transformers; import fla падает ⇒ torch-путь

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))
import e16s_sb2_sweep as M  # noqa: E402  машина r3: kfold/doc_slices/gram/lam_abs/solve_ridge/deff/fake_quant/Trackio/san
from e16s_sb2_extract import CAP  # noqa: E402  носитель r3 (ТЗ §2.1: CAP=64); quantize_model_ — ленивый импорт в extract
from e16s_sb2c_relation import d_eff_ridge  # noqa: E402  машина c1 (§2.2: функция, не копия)
from artifact_io import dump_json_atomic  # noqa: E402  (ТЗ §5: allow_nan=False, атомарно)

MODEL = Path("/data/Qwen/Qwen3.5-0.8B")
PIN = ROOT / "data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json"
PIN_N8 = ROOT / "data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n8__min32__max64__plain.json"
PIN_N8_SHA = "2a34a08fda3c32467db97dfb12a53ebea236f8163f6adba57771da71691104d4"  # как в r3 (sb2_extract)
R3_STORE = Path("/data/e16s_sb2/sb2_store_b4.pt")
R3_MANIFEST = Path("/data/e16s_sb2/sb2_store_b4_manifest.json")
R3_STORE_SHA_PREFIX, R3_STORE_SHA_SUFFIX = "10a492ca", "55d80a"  # ТЗ §4 G-h24
T_D_ANCHOR = [64, 64, 42, 64, 64, 64, 50, 64]  # поле SB1 — якорь (как в r3)
N_POS_EXPECT = 30748
N_DOCS_EXPECT = 512
D = 1024
K_BLOCKS = 8
LAM_GRID_REL = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3)  # ТЗ §2.2 (то же, что c1 LAM_GRID_REL)
LAM_KEYS = [f"{x:g}" for x in LAM_GRID_REL]
TH_H24 = 1e-3        # ТЗ §4 G-h24 (проверяется preflight ДО данных)
TH_ROUND = 2e-3      # ТЗ §4 P-round (диагностика, не гейт)
TH_FP16 = 5e-4       # ТЗ §4 P-round fallable: |rel_gap_fp32 − rel_gap|
TH_POWER = 2000      # ТЗ §4 G-power: позиций в каждом фолде
BUDGET_EXTRACT = 7200.0   # ТЗ §6.2/§7 (extrapolation t_est)
BUDGET_ANALYZE = 1800.0   # ТЗ §7 (потолок analyze)
BUDGET_TOTAL = 7200.0     # ТЗ §7: STOP при t_s > 7200 (весь прогон)
TORCH_THREADS = 6
SEED = 0
REV = "r1"
MARKER = "E16S_SB3A_DONE"
LOG_REL = "logs/E16s/e16s_sb3a_layers_r1.log"
OUT = ROOT / "results/E16s"
OUT_NAME = "sb3a_layers.json"
STORE_DIR = Path("/data/e16s_sb3a")
STORE = STORE_DIR / "sb3a_layers.pt"
EXTRACT_MANIFEST = STORE_DIR / "sb3a_layers_manifest.json"
TZ_REL = "docs/TZ_E16S_SB3A.md"
TRACKIO_RUN = f"exp111_e16s_sb3a_layers_{REV}"

_LOGF = None


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _LOGF is not None:
        _LOGF.write(line + "\n")
        _LOGF.flush()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def rss() -> float:
    with open("/proc/self/statm", "r", encoding="ascii") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1024 ** 3


def malloc_trim() -> None:
    try:
        __import__("ctypes").CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def doc_sha_list(texts: list[str]) -> list[str]:
    return [hashlib.sha256(t.encode()).hexdigest()[:16] for t in texts]  # та же формула, что в r3


# ---------------------------------------------------------------- модель (ТЗ §2.1)
def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    m = AutoModelForCausalLM.from_pretrained(str(MODEL), dtype=torch.float32).eval()
    return tok, m


def fwd_hs(m, ids: torch.Tensor) -> list[torch.Tensor]:
    """Один форвард: 25 тензоров [1, T, D] fp32 (ТЗ §2.1: как есть, без нормировок)."""
    with torch.no_grad():
        o = m.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                    output_hidden_states=True)
    hs = o.hidden_states
    assert hs is not None and len(hs) == 25, \
        f"hidden_states: {None if hs is None else len(hs)} != 25 (ТЗ §4 G-h24 assert)"
    return hs


def layer_slice(hs: list[torch.Tensor], l: int) -> torch.Tensor:
    return hs[l][0, M.ROWMIN:].float()  # [n_pos_doc, D] fp32, позиции 2..T-1


# ---------------------------------------------------------------- preflight (ТЗ §6.2)
def preflight(mF, ids: torch.Tensor, r3f: torch.Tensor) -> dict:
    """1 док → t_1doc + G-h24 (до данных) + len(hs)==25 + norm(hook[23])==hs[24].

    Возврат: {"t_1doc": s, "t_est": s, "h24_f": rel, "ok": bool, "deviations": [...]}.
    Q-часть (h24_q) считается в extract после квантования, на том же 1 доке.
    """
    core = mF.model
    cap: list[torch.Tensor] = []
    hk = core.layers[-1].register_forward_hook(
        lambda mo, i, out: cap.append((out[0] if isinstance(out, tuple) else out).detach()))
    try:
        with torch.no_grad():
            fwd_hs(mF, ids)  # warmup (не в t_1doc)
        t0 = time.time()
        hs = fwd_hs(mF, ids)
        t_1doc = time.time() - t0
        ref = core.norm(cap[0])
        norm_diff = float((ref - hs[24]).norm())
        emb_diff = float((hs[0] - core.embed_tokens(ids)).abs().max())
    finally:
        hk.remove()
    # G-h24 на 1 доке (ТЗ §4): порог не подбирается после данных
    h3 = hs[24][0, M.ROWMIN:].double()
    r3f = r3f.double()
    h24_f = float((h3 - r3f).norm() / r3f.norm())
    t_est = t_1doc * 1024 * 1.2  # 512 доков × 2 модели × 1.2 (ТЗ §6.2)
    devs = []
    if t_est > BUDGET_EXTRACT:
        devs.append("budget_preflight")
    if h24_f > TH_H24:
        devs.append("h24_preflight")
    if norm_diff != 0.0:
        devs.append("norm_hook_mismatch")
    if emb_diff != 0.0:
        devs.append("hs0_not_embeddings")
    log(f"preflight: t_1doc={t_1doc:.2f}s t_est={t_est:.0f}s (потолок {BUDGET_EXTRACT:.0f}); "
        f"h24_f={h24_f:.2e} (порог {TH_H24}); ‖norm(hook[23])−hs[24]‖={norm_diff:.1e}; "
        f"maxdiff(hs0, emb)={emb_diff:.1e}")
    return {"t_1doc": t_1doc, "t_est": t_est, "h24_f": h24_f,
            "norm_hook_mismatch": norm_diff, "hs0_emb_maxdiff": emb_diff,
            "ok": not devs, "deviations": devs}


# ---------------------------------------------------------------- экстракция (ТЗ §2.1)
def extract(tr) -> int:
    """tr — внешний trackio (единый прогон в --all); finish вызывает вызывающий."""
    torch.set_num_threads(TORCH_THREADS)
    torch.manual_seed(SEED)
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    started = datetime.now().isoformat()

    # G-fla (ТЗ §2.1): блок поставлен в импорте (sys.modules["fla"] = None); проверяем, что он
    # сработал, и пишем обязательную строку в лог (G-fla читает её в analyze)
    try:
        import fla  # noqa: F401
        # ТЗ §4 G-fla: без блока модель падает на triton-драйвере — это STOP, а не флаки:
        # экстракцию не запускать (ветка, как preflight-STOP: return 2 → invalid)
        log("G-fla FAIL: import fla УСПЕШЕН — блок не сработал (ТЗ §4: STOP, не флаки) — invalid")
        return 2
    except ImportError:
        log("fla blocked: torch path")

    pin_sha = sha256_file(PIN)
    pin_n8_sha = sha256_file(PIN_N8)
    assert pin_n8_sha == PIN_N8_SHA, f"пин n8: {pin_n8_sha} != {PIN_N8_SHA}"
    texts = json.loads(PIN.read_text(encoding="utf-8"))["texts"]
    n8 = json.loads(PIN_N8.read_text(encoding="utf-8"))["texts"]
    assert texts[:8] == n8, "вложенность нарушена: texts[:8] != пин n8"
    r3m = json.loads(R3_MANIFEST.read_text(encoding="utf-8"))
    r3_sha = r3m["store_sha256"]
    assert r3_sha.startswith(R3_STORE_SHA_PREFIX) and r3_sha.endswith(R3_STORE_SHA_SUFFIX), \
        f"r3 store sha {r3_sha[:16]}… не совпадает с ТЗ G-h24 ({R3_STORE_SHA_PREFIX}…{R3_STORE_SHA_SUFFIX})"
    assert sha256_file(R3_STORE) == r3_sha, "r3 store: файл не совпадает с манифестом"
    r3 = torch.load(R3_STORE, map_location="cpu", weights_only=True)
    log(f"r3 store: {R3_STORE} sha256={r3_sha[:16]}… (h_F {tuple(r3['h_F'].shape)})")

    tr.stage("preflight")
    log(f"stage preflight")  # канон-лог (Trackio.stage — stdout; ревью R1)
    tok, mF = load_model()
    docs = [tok(t, return_tensors="pt", truncation=True, max_length=CAP).input_ids
            for t in texts[:N_DOCS_EXPECT]]
    lens = [int(d.shape[1]) for d in docs]
    n_pos = sum(T - M.ROWMIN for T in lens)
    log(f"доков {len(docs)} позиций {n_pos} rss={rss():.2f}G")
    assert len(docs) == N_DOCS_EXPECT, f"n_docs {len(docs)} != {N_DOCS_EXPECT} (G-pin)"
    assert n_pos == N_POS_EXPECT, f"n_pos {n_pos} != {N_POS_EXPECT} (G-pin)"
    assert lens[:8] == T_D_ANCHOR, f"G-pin: T_d[:8]={lens[:8]} != {T_D_ANCHOR}"
    # хвосты r3 для preflight G-h24 (1 док): маленький срез, большой store не держать в памяти
    n0 = lens[0] - M.ROWMIN
    r3f_pre = r3["h_F"][:n0].clone()
    r3q_pre = r3["h_Q"][:n0].clone()
    del r3
    malloc_trim()
    pf = preflight(mF, docs[0], r3f_pre)
    if not pf["ok"]:
        log(f"preflight STOP: {pf['deviations']} — полный прогон не запускается (ТЗ §6.2)")
        _write_extract_manifest(started, pin_sha, pin_n8_sha, lens, texts, pf, None,
                                status="invalid")
        log("E16S_SB3A_EXTRACT_INVALID")
        return 2

    # --- F: все 512 доков, 25 слоёв (ТЗ §2.1); fp32 в памяти (нужен для rel_gap_fp32 в Q-фазе)
    tr.stage("extract_F")
    log(f"stage extract_F")  # канон-лог (Trackio.stage — stdout; ревью R1)
    E_F = mF.model.embed_tokens.weight.detach().clone()
    HF16: list[list[torch.Tensor]] = [[] for _ in range(25)]
    HF32: list[list[torch.Tensor]] = [[] for _ in range(25)]
    rnum = [0.0] * 25
    rden = [1e-30] * 25
    t0 = time.time()
    for di, ids in enumerate(docs):
        hs = fwd_hs(mF, ids)
        for l in range(25):
            h = layer_slice(hs, l)          # fp32 [n_d, D]
            h16 = h.half()
            HF16[l].append(h16)
            HF32[l].append(h)
            rnum[l] = max(rnum[l], float((h - h16.float()).abs().max()))
            rden[l] = max(rden[l], float(h.abs().max()))
        del hs
        if (di + 1) % 64 == 0:
            malloc_trim()
            log(f"F {di + 1}/512 rss={rss():.2f}G t={time.time() - t0:.0f}s "
                f"t/doc={((time.time() - t0) / (di + 1)):.2f}s")
    log(f"extract_F: {time.time() - t0:.0f}s rss={rss():.2f}G")

    # --- Q: квантование (код r3, импорт) + G-bits (ТЗ §4)
    tr.stage("extract_Q")
    log(f"stage extract_Q")  # канон-лог (Trackio.stage — stdout; ревью R1)
    del mF
    malloc_trim()
    _, mQ = load_model()
    from e16s_sb2_extract import quantize_model_  # код r3 (ТЗ §2.1: не копируется)
    q = quantize_model_(mQ, M.BITS)
    E_Q = mQ.model.embed_tokens.weight.detach().clone()
    E_Q_re = M.fake_quant(E_F, M.BITS, M.GROUP)
    bits_diff = float((E_Q - E_Q_re).abs().max())
    bits_ok = bits_diff == 0.0
    log(f"G-bits: max|E_Q − fake_quant(E_F,4,128)|={bits_diff:.3e} ok={bits_ok} "
        f"quant rel_err: {json.dumps(M.san(q), ensure_ascii=False)}")
    del E_Q, E_Q_re
    # Q preflight: G-h24 для Q на том же 1 доке (до полного Q-прогона; «до прогона» ТЗ §4 =
    # до полного прогона данной модели — Q-модель существует только после квантизации, после F)
    hs = fwd_hs(mQ, docs[0])
    hq3 = hs[24][0, M.ROWMIN:].double()
    h24_q = float((hq3 - r3q_pre.double()).norm() / r3q_pre.double().norm())
    del r3q_pre, r3f_pre, hs
    log(f"preflight h24_q={h24_q:.2e} (порог {TH_H24})")
    if h24_q > TH_H24:
        log(f"preflight Q STOP: ['h24_preflight_q'] — полный Q-прогон не запускается")
        _write_extract_manifest(started, pin_sha, pin_n8_sha, lens, texts, pf,
                                {"bits_diff": bits_diff, "bits_ok": bits_ok, "h24_q": h24_q,
                                 "quant_rel_err": q},
                                status="invalid")
        log("E16S_SB3A_EXTRACT_INVALID")
        return 2

    t0 = time.time()
    QH16: list[list[torch.Tensor]] = [[] for _ in range(25)]
    sse32 = [0.0] * 25
    sst32 = [0.0] * 25
    for di, ids in enumerate(docs):
        hs = fwd_hs(mQ, ids)
        for l in range(25):
            qv = layer_slice(hs, l)
            f = HF32[l].pop(0)  # fp32 F того же дока — высвобождается по мере продвижения
            sse32[l] += float(((f - qv).double() ** 2).sum())
            sst32[l] += float((f.double() ** 2).sum())
            QH16[l].append(qv.half())
        del hs
        if (di + 1) % 64 == 0:
            malloc_trim()
            log(f"Q {di + 1}/512 rss={rss():.2f}G t={time.time() - t0:.0f}s")
    log(f"extract_Q: {time.time() - t0:.0f}s rss={rss():.2f}G")
    del mQ
    malloc_trim()

    # --- save store (ТЗ §2.1: fp16, ~3.1 ГБ, в git не кладётся — HF/artifacts)
    # 25 × [n_pos, D] → [25, n_pos, D]: stack по слою (cat дал бы [25·n_pos, D] — баг 03.12)
    H_F = torch.stack([torch.cat(HF16[l], 0) for l in range(25)], 0)
    H_Q = torch.stack([torch.cat(QH16[l], 0) for l in range(25)], 0)
    assert H_F.shape == (25, n_pos, D) and H_Q.shape == (25, n_pos, D), \
        f"store shape {tuple(H_F.shape)}"  # guard ДО записи (analyze-assert — вторая линия)
    round_err = [rnum[l] / rden[l] for l in range(25)]
    rel_gap_fp32 = [sse32[l] / sst32[l] for l in range(25)]
    del HF16, QH16, HF32, E_F
    malloc_trim()
    tmp = STORE.with_suffix(".tmp.pt")
    torch.save({
        "h_F": H_F, "h_Q": H_Q, "T_d": lens, "doc_sha": doc_sha_list(texts[:N_DOCS_EXPECT]),
        "layers": list(range(25)), "dtype": "float16",
        "round_err": torch.tensor(round_err, dtype=torch.float64),
        "rel_gap_fp32": torch.tensor(rel_gap_fp32, dtype=torch.float64),
    }, tmp)
    os.replace(tmp, STORE)
    store_sha = sha256_file(STORE)
    log(f"store: {STORE} sha256={store_sha[:16]}… bytes={STORE.stat().st_size}")
    _write_extract_manifest(started, pin_sha, pin_n8_sha, lens, texts, pf,
                            {"bits_diff": bits_diff, "bits_ok": bits_ok, "h24_q": h24_q,
                             "quant_rel_err": q},
                            status="ok", store_sha=store_sha)
    log("E16S_SB3A_EXTRACT_DONE")
    return 0


def _write_extract_manifest(started, pin_sha, pin_n8_sha, lens, texts, pf, qinfo,
                            status, store_sha=None) -> None:
    mani = {
        "machine": "e16s_sb3a_extract", "revision": REV, "started_at": started,
        "finished_at": datetime.now().isoformat(), "status": status,
        "pin": str(PIN), "pin_sha256": pin_sha, "pin_n8_sha256": pin_n8_sha,
        "n_docs": len(lens), "n_pos": sum(T - M.ROWMIN for T in lens),
        "cap": CAP, "rowmin": M.ROWMIN, "bits": M.BITS, "group": M.GROUP,
        "threads": TORCH_THREADS, "seed": SEED, "model": str(MODEL),
        "script_sha": sha256_file(Path(__file__)), "log": LOG_REL,
        "preflight": M.san(pf),
        "q": M.san(qinfo) if qinfo else None,
        "store": str(STORE) if store_sha else None,
        "store_sha256": store_sha, "store_bytes": STORE.stat().st_size if store_sha else None,
    }
    dump_json_atomic(M.san(mani), EXTRACT_MANIFEST)
    log(f"манифест экстракции: {EXTRACT_MANIFEST} status={status}")


# ---------------------------------------------------------------- анализ: примитивы (ТЗ §2.2)
def sse_gramm(A: torch.Tensor, G_k: torch.Tensor, B_k: torch.Tensor,
              sst_k: float) -> float:
    """Грамм-форма (ТЗ §2.2): SSE_k(A) = ‖Y − XA‖² = tr(G_Y,k) − 2·tr(AᵀB_k) + tr(AᵀG_kA),
    применение h @ A (строки X, предикт XA).

    tr(AᵀB_k) = Σ(A∘B_k); tr(AᵀG_kA) = Σ(Aᵀ∘(G_kA)ᵀ) = (A.T * (G_k @ A).T).sum() —
    один matmul 1024³ вместо предикта 3843×1024 (цель: 3.4 GFLOP против 12.8 TFLOP, ТЗ §2.2).
    (04.12: было (A*(G_k@A).T).sum() = tr(G_kAAᵀ) — квадратичный член транспонированной
    карты; для несимметричного A ≠ ‖XA‖² — поймано exec-проверкой против прямого ‖Y−XA‖².)
    """
    t1 = float((A * B_k).sum())                    # tr(AᵀB_k)
    t2 = float((A.T * (G_k @ A).T).sum())          # tr(AᵀG_kA) = ‖XA‖²
    return sst_k - 2.0 * t1 + t2


def fold_grams(HF_l: torch.Tensor, HQ_l: torch.Tensor, te: torch.Tensor) -> dict:
    """Test-грамма фолда (fp64, как M.gram): G_k, B_k + sst_k = ‖H_F(te)‖² (скаляр)."""
    hf, hq = HF_l[te].double(), HQ_l[te].double()
    return {"G": hq.T @ hq, "B": hq.T @ hf, "sst": float((hf ** 2).sum())}


def loo_select(G: torch.Tensor, B: torch.Tensor, folds: list[dict], d: int = D) -> dict:
    """λ_rel по pooled-LOO-R² (8 фолдов, критерий R² против H_F; конвенция loo_curve c1).

    Полные Граммицы G,B — сумма фолдовых test-грамм (замер 03.12: 8 test-грамм/матрица ≈
    полный Gram; отклонение ≤ fp64-округления, тождество проверено self_check'ом).
    Два прохода: 1) кривая r2_loo(λ) по всем λ; 2) пофолдовые SSE при лучшем λ —
    id_dense и zero_dense (тот же λ; ТЗ §2.2 «диагностика»). Возврат: {grid, best,
    sse_loo, sse_zero, sst}.
    """
    sst = sum(f["sst"] for f in folds)
    grid = {}
    for lam_rel in LAM_GRID_REL:
        sse = 0.0
        for f in folds:
            gtr = G - f["G"]
            btr = B - f["B"]
            W = M.solve_ridge(gtr, btr - gtr, lam_rel)   # id_dense: Δ̂ = (G+λI)⁻¹(B−G)
            sse += sse_gramm(W + torch.eye(d, dtype=torch.float64), f["G"], f["B"], f["sst"])
        grid[LAM_KEYS[LAM_GRID_REL.index(lam_rel)]] = 1.0 - sse / sst if sst > 0 else None
    best_key = max(grid, key=lambda kk: grid[kk] if grid[kk] is not None else -1e9)
    best = float(LAM_GRID_REL[LAM_KEYS.index(best_key)])
    sse_loo, sse_zero = [], []
    for f in folds:
        gtr = G - f["G"]
        btr = B - f["B"]
        W = M.solve_ridge(gtr, btr - gtr, best)
        W0 = M.solve_ridge(gtr, btr, best)              # zero_dense: (G+λI)⁻¹B, тот же λ
        sse_loo.append(sse_gramm(W + torch.eye(d, dtype=torch.float64), f["G"], f["B"], f["sst"]))
        sse_zero.append(sse_gramm(W0, f["G"], f["B"], f["sst"]))
    return {"grid": grid, "best": best, "sse_loo": sse_loo, "sse_zero": sse_zero, "sst": sst}


# ---------------------------------------------------------------- анализ (ТЗ §2.2)
def select_candidates(rescue_disk: dict[int, float]) -> dict:
    """ТЗ §3: три шага, каждый берёт один слой; коллизии — внутри своего диапазона.

    Правило exec'ится self_check'ом (коллизия l=24, дубликаты, tie → меньший l), не «глазами».
    """
    S: list[int] = []
    collisions: list[int] = []
    # последняя линия защиты (ТЗ §3): в прогоне guard ⇒ G-degenerate ⇒ функция не вызывается
    # (complete=False); достижима только при поломке данных или в self-check (R1-B MINOR 6)
    missing = [l for l in range(1, 25) if rescue_disk.get(l) is None]
    assert not missing, (
        f"rescue_disk нет на слоях {missing} — поломка данных (G-degenerate-путь, не обычный; "
        f"ТЗ §3 assert-инвариант)")
    for lo, hi in [(1, 24), (1, 12), (13, 23)]:
        cand = sorted((l for l in range(lo, hi + 1) if l not in S),
                      key=lambda l: (-rescue_disk[l], l))
        assert len(cand) >= 3, \
            f"инвариант мощности: {len(cand)} < 3 (диапазон [{lo},{hi}], 24/12/11 при ≤2 занятых)"
        lstar = cand[0]
        if lstar == 24:
            lstar = cand[1]
            collisions.append(24)
        S.append(lstar)
    rank = sorted(range(1, 25), key=lambda l: (-rescue_disk[l], l))
    return {"s": S, "ranges": [[1, 24], [1, 12], [13, 23]],
            "collisions": collisions, "rescue_disk_rank": rank}


def analyze_layer(HF_l: torch.Tensor, HQ_l: torch.Tensor, folds: list[dict],
                  n_pos: int, d: int = D) -> dict:
    """Один слой: пофолдовые test-граммы → λ (LOO) → метрики (ТЗ §2.2).

    Guard (до метрик): tr(G_Y)>0 и SSE(I)>0 — иначе {"guard": True, ...}; null публикует
    вызывающий, а G-degenerate ⇒ STOP (приоритет исходов, ТЗ §2.2). SSE пофолдам (id/zero)
    возвращаются — это и есть sse_loo_by_fold/sse_zero_by_fold артефакта (диск-онли ключи).
    """
    fg = [fold_grams(HF_l, HQ_l, f["test"]) for f in folds]
    G = sum(f["G"] for f in fg)          # полный Gram = сумма фолдовых (self_check: тождество)
    B = sum(f["B"] for f in fg)
    sst = sum(f["sst"] for f in fg)      # = tr(G_Y)
    trB = float(B.diagonal().sum())
    trG = float(G.diagonal().sum())
    sse_id_full = sst - 2.0 * trB + trG  # SSE(I) = ‖H_F−H_Q‖² (полный)
    if not (sst > 0.0 and sse_id_full > 0.0):
        return {"guard": True, "sst": sst, "sse_id_full": sse_id_full}
    sel = loo_select(G, B, fg, d)
    best = sel["best"]
    Im = torch.eye(d, dtype=torch.float64)
    A = Im + M.solve_ridge(G, B - G, best)     # pooled id_dense (ТЗ §2.2: по всем позициям)
    sse_id_by_fold = [f["sst"] - 2.0 * float(f["B"].diagonal().sum())
                      + float(f["G"].diagonal().sum()) for f in fg]
    sse_loo_tot = sum(sel["sse_loo"])
    sse_id_tot = sum(sse_id_by_fold)
    sse_zero_tot = sum(sel["sse_zero"])
    # пофолдовое деление: b = SSE(I, фолд) > 0 по построению — guard (sst>0 и SSE(I)_full>0)
    # + fp16-данные (нулевой фолд потребовал бы точного совпадения H_F/H_Q на ~3843×1024)
    v = [1.0 - a / b for a, b in zip(sel["sse_loo"], sse_id_by_fold)]
    v0 = [1.0 - a / b for a, b in zip(sel["sse_zero"], sse_id_by_fold)]
    lam_abs = M.lam_abs(G, best)
    return {
        "guard": False,
        "sst": sst, "trB": trB, "trG": trG, "sse_id_full": sse_id_full,
        "sse_id_by_fold": sse_id_by_fold, "sse_loo": sel["sse_loo"],
        "sse_zero": sel["sse_zero"],
        "rel_gap": sse_id_full / sst,
        "abs_gap": math.sqrt(max(sse_id_full, 0.0)) / math.sqrt(n_pos * D),
        "rms_F": math.sqrt(sst / (n_pos * D)),
        "r2_loo": 1.0 - sse_loo_tot / sst,
        "rescue_disk": 1.0 - sse_loo_tot / sse_id_tot,
        "rescue_disk_se": statistics.stdev(v) / math.sqrt(K_BLOCKS),
        "rescue_disk_zero": 1.0 - sse_zero_tot / sse_id_tot,
        "rescue_disk_zero_se": statistics.stdev(v0) / math.sqrt(K_BLOCKS),
        "r2_loo_grid": sel["grid"],
        "lam_rel": best, "lam": lam_abs,
        "lam_at_boundary": best in (LAM_GRID_REL[0], LAM_GRID_REL[-1]),
        "deff_ridge": d_eff_ridge(G, lam_abs),
        "deff_H_F": M.deff(HF_l.double()),
        "dist_I": float((A - Im).norm()) / math.sqrt(d),
        "A_pooled": A,
    }


def analyze(tr, script_sha_start: str, started_override: str | None = None,
          trackio_run_name: str = TRACKIO_RUN) -> int:
    """Диск-онли (ТЗ §2.2/§5): store + r3 store + пин + лог.

    Возврат: 0 ok / 2 invalid (STOP-гейт) / 3 interrupted (бюджет) или нет данных.
    finish trackio — здесь; артефакт пишется во всех исходах (ТЗ §5 status-поле).
    """
    torch.set_num_threads(TORCH_THREADS)
    started = started_override or datetime.now().isoformat()
    devs: list[str] = []

    if not (STORE.exists() and EXTRACT_MANIFEST.exists()):
        log(f"analyze: нет store/манифеста ({STORE}) — сначала --extract")
        tr.finish({"status": "crash"})
        return 3

    store = torch.load(STORE, map_location="cpu", weights_only=True)
    h_F, h_Q = store["h_F"], store["h_Q"]          # [25, n_pos, D] fp16
    T_d = [int(t) for t in store["T_d"]]
    doc_sha = [str(x) for x in store["doc_sha"]]
    round_err = [float(x) for x in store["round_err"]]
    rel_gap_fp32 = [float(x) for x in store["rel_gap_fp32"]]
    n_pos = int(h_F.shape[1])
    assert h_F.shape[2] == D and h_F.shape[0] == 25, f"store shape {tuple(h_F.shape)}"
    assert store["dtype"] == "float16", f"store dtype {store['dtype']}"
    emani = json.loads(EXTRACT_MANIFEST.read_text(encoding="utf-8"))

    # --- гейты, не требующие Граммиц (ТЗ §4)
    # stage-точка «grams» (ТЗ §6.4): старт analyze-фазы — гейты (pin/h24/fla/power/bits),
    # затем fused-луп (Граммы+профиль в одной фазе, R2-решение ТЗ)
    tr.stage("grams")
    log(f"stage grams")  # канон-лог (Trackio.stage — stdout; ревью R1)
    texts = json.loads(PIN.read_text(encoding="utf-8"))["texts"]
    exp_sha8 = doc_sha_list(texts[:8])
    pin_sha = sha256_file(PIN)
    g_pin = {
        "T_d_8": T_d[:8], "doc_sha_8": doc_sha[:8], "expected_doc_sha_8": exp_sha8,
        "n_pos": n_pos, "n_docs": len(T_d), "pin_sha256": pin_sha,
        "ok": (T_d[:8] == T_D_ANCHOR and doc_sha[:8] == exp_sha8
               and n_pos == N_POS_EXPECT and len(T_d) == N_DOCS_EXPECT),
    }
    log(f"G-pin: ok={g_pin['ok']} (T_d[:8], doc_sha[:8], n_pos={n_pos}, n_docs={len(T_d)})")
    r3 = torch.load(R3_STORE, map_location="cpu", weights_only=True)
    h3F, h3Q = r3["h_F"].double(), r3["h_Q"].double()
    rel_f = float((h_F[24].double() - h3F).norm() / h3F.norm())
    rel_q = float((h_Q[24].double() - h3Q).norm() / h3Q.norm())
    del r3
    malloc_trim()
    log(f"G-h24: rel_F={rel_f:.2e} rel_Q={rel_q:.2e} (порог {TH_H24})")
    logtext = (ROOT / LOG_REL).read_text(encoding="utf-8", errors="replace")
    fla_ok = "fla blocked: torch path" in logtext
    log(f"G-fla: строка в логе: {fla_ok}")
    docs = M.doc_slices(T_d)
    folds = M.kfold(docs, K_BLOCKS)
    fold_pos = [int(f["test"].numel()) for f in folds]
    g_power_ok = min(fold_pos) >= TH_POWER
    log(f"G-power: позиций в test-фолдах {fold_pos}, min={min(fold_pos)} (порог {TH_POWER})")
    bits_ok = bool((emani.get("q") or {}).get("bits_ok", False))
    bits_diff = (emani.get("q") or {}).get("bits_diff", None)
    log(f"G-bits: из манифеста экстракции ok={bits_ok} max|d|={bits_diff}")

    # --- профиль по слоям (ТЗ §2.2): Граммы → λ → метрики (fused-луп)
    # stage-точка «profile» (ТЗ §6.4): старт fused-лупа — на каждый слой: Граммы фолдов + λ + метрики
    tr.stage("profile")
    log(f"stage profile")  # канон-лог (Trackio.stage — stdout; ревью R1)
    layers: dict[int, dict] = {}
    deg_min_sst = float("inf")
    deg_min_sse = float("inf")
    interrupted = False
    t_analyze0 = time.time()
    for l in range(25):
        r = analyze_layer(h_F[l], h_Q[l], folds, n_pos)
        if r["guard"]:
            r["null_reason"] = "zero_denominator_l"
        else:
            deg_min_sst = min(deg_min_sst, r["sst"])
            deg_min_sse = min(deg_min_sse, r["sse_id_full"])
            # P-checks (ТЗ §4: публикуемые проверки, не STOP)
            if not (r["rel_gap"] > 0):
                devs.append(f"rel_gap_nonpos_l{l}")
            if r["lam_at_boundary"]:
                devs.append(f"lam_at_boundary_l{l}")
            # round_err: только диагностика — публикация в checks.round (ТЗ §4: не гейт, не
            # deviations — ревью R1-B MINOR 2)
            drel = abs(rel_gap_fp32[l] - r["rel_gap"])
            r["fp16_effect"] = drel
            if drel > TH_FP16:
                devs.append(f"fp16_effect_l{l}")
        layers[l] = r
        log(f"l={l}: " + (f"guard (sst={r['sst']:.2e}, sse_id={r['sse_id_full']:.2e})"
                          if r["guard"] else
                          f"rel_gap={r['rel_gap']:.5f} r2_loo={r['r2_loo']:.5f} "
                          f"rescue_disk={r['rescue_disk']:.5f} (se {r['rescue_disk_se']:.5f}) "
                          f"rescue0={r['rescue_disk_zero']:.5f} lam_rel={r['lam_rel']:g} "
                          f"deff_r={r['deff_ridge']:.2f} deff_F={r['deff_H_F']:.2f} "
                          f"dist_I={r['dist_I']:.5f}"))
        t_an = time.time() - t_analyze0
        t_run = tr.t()  # wall с начала прогона (--all: extract + analyze)
        if t_an > BUDGET_ANALYZE or t_run > BUDGET_TOTAL:
            interrupted = True
            devs.append("budget")
            log(f"STOP: t_analyze={t_an:.0f}s (потолок {BUDGET_ANALYZE:.0f}), "
                f"t_run={t_run:.0f}s (потолок {BUDGET_TOTAL:.0f}) — ТЗ §7; частичный профиль "
                f"(слои 0..{l}), status=interrupted")
            break

    # --- гейты (все, ТЗ §4); G-degenerate видит guard-события (приоритет исходов, ТЗ §2.2):
    # guard гасит арифметику → null → G-degenerate ⇒ STOP
    guard_l = [l for l in layers if layers[l]["guard"]]
    gates = {
        "pin": {"ok": g_pin["ok"], "rule": "doc_sha[:8]==sha16(pin_texts[:8]); T_d[:8]==T_D_ANCHOR; "
                                            "n_pos==30748; n_docs==512",
                "values": g_pin},
        "bits": {"ok": bits_ok, "rule": "max|E_Q − fake_quant(E_F,4,128)| == 0 (код r3, экстракция)",
                 "values": {"max_diff": bits_diff}},
        "h24_f": {"ok": rel_f <= TH_H24, "rule": f"‖H_F(24)−h_F^r3‖_F/‖h_F^r3‖_F ≤ {TH_H24} "
                                                 f"(sb2_store_b4.pt)", "values": {"rel_err": rel_f}},
        "h24_q": {"ok": rel_q <= TH_H24, "rule": f"‖H_Q(24)−h_Q^r3‖_F/‖h_Q^r3‖_F ≤ {TH_H24}",
                  "values": {"rel_err": rel_q}},
        "fla": {"ok": fla_ok, "rule": "в логе есть 'fla blocked: torch path' (ТЗ §2.1)",
                "values": {"line_found": fla_ok}},
        "power": {"ok": g_power_ok, "rule": f"позиций в каждом test-фолде ≥ {TH_POWER}",
                  "values": {"per_fold": fold_pos, "min": min(fold_pos)}},
        "degenerate": {"ok": (not guard_l) and (deg_min_sst > 0 and deg_min_sse > 0),
                       # бюджетный STOP — не degenerate (ТЗ §7: interrupted с частичным профилем;
                       # ревью R1-B MAJOR 2: `and not interrupted` делал ветку interrupted мёртвой)
                       "rule": "tr(G_Y(l))>0 и SSE(I,l)>0 для всех l",
                       "values": {"min_sst": deg_min_sst, "min_sse_id": deg_min_sse,
                                  "guard_l": guard_l}},
    }
    stop = [k for k, v in gates.items() if not v["ok"]]
    log(f"гейты: " + ", ".join(f"{k}={'ok' if v['ok'] else 'FAIL'}" for k, v in gates.items()))

    # --- кандидаты и карты (ТЗ §3/§5) — только если все 25 слоёв и нет STOP
    candidates, maps = None, None
    complete = (not interrupted) and (len(layers) == 25) and not stop
    if complete:
        rd = {l: layers[l]["rescue_disk"] for l in range(25)}
        candidates = select_candidates(rd)
        log(f"кандидаты §3: s={candidates['s']} collisions={candidates['collisions']} "
            f"rank[:6]={candidates['rescue_disk_rank'][:6]}")
        maps = {}
        keep = sorted(set(candidates["s"]) | {24})
        for l in keep:
            mp = OUT / f"sb3a_map_l{l}.pt"
            torch.save({"A": layers[l]["A_pooled"].float(), "lam": layers[l]["lam"],
                        "lam_rel": layers[l]["lam_rel"], "kind": "id_dense",
                        "n_pos": n_pos, "d": D}, mp)
            maps[l] = {"path": str(mp.relative_to(ROOT)), "sha256": sha256_file(mp),
                       "shape": [D, D], "dtype": "float32",
                       "fit": "pooled G,B по всем 30 748 при λ_l; применение h @ A (Estimator.apply)"}
            log(f"карта l={l}: {mp} sha256={maps[l]['sha256'][:16]}…")

    # --- статус, проверки, артефакт (ТЗ §5); t_s — весь прогон (trackio t0)
    # checks считается ПОСЛЕ статус-веток (layers_out определён — ревью R1-B MAJOR 1)
    t_s = tr.t()
    if stop:
        status = "invalid"
        layers_out = None
        candidates_pub, maps_pub = None, None
    elif interrupted:
        status = "interrupted"
        layers_out = {l: layer_pub(l, layers[l], n_pos) for l in layers}
        candidates_pub, maps_pub = None, None
    else:
        status = "ok"
        layers_out = {l: layer_pub(l, layers[l], n_pos) for l in layers}
        candidates_pub, maps_pub = candidates, maps
    checks = None
    if layers_out is not None:
        checks = {
            "round": {l: round_err[l] for l in layers_out},
            "fp16_effect": {l: layers[l].get("fp16_effect") for l in layers_out},
            "curve": {"rescue_disk_neg_l": [l for l in layers_out
                                            if not layers[l]["guard"]
                                            and layers[l]["rescue_disk"] < 0]},
        }

    diagnostics = None
    if layers_out:
        seq = [{"l": l, "rel_gap": layers_out[l]["rel_gap"], "abs_gap": layers_out[l]["abs_gap"],
                "rms_F": layers_out[l]["rms_F"], "r2_loo": layers_out[l]["r2_loo"],
                "rescue_disk": layers_out[l]["rescue_disk"],
                "deff_ridge": layers_out[l]["deff_ridge"],
                "deff_H_F": layers_out[l]["deff_H_F"]} for l in layers_out]
        cfg = json.loads((MODEL / "config.json").read_text(encoding="utf-8"))
        lt = cfg["text_config"]["layer_types"]
        rg = {l: layers_out[l]["rel_gap"] for l in layers_out if layers_out[l]["rel_gap"] is not None}
        rd2 = {l: layers_out[l]["rescue_disk"] for l in layers_out
               if layers_out[l]["rescue_disk"] is not None}
        diagnostics = {
            "seq": seq,
            "rel_gap_argmax": max(rg, key=rg.get) if rg else None,
            "rescue_disk_argmax": max(rd2, key=rd2.get) if rd2 else None,
            "layer_types": lt,
        }

    art = {
        "meta": {
            "machine": "e16s_sb3a", "revision": REV, "marker": MARKER,
            "tz": TZ_REL, "tz_sha256": sha256_file(ROOT / TZ_REL),
            "started_at": started, "finished_at": datetime.now().isoformat(),
            "status": status, "t_s": round(t_s, 1),
            "script_sha": sha256_file(Path(__file__)), "script_sha_start": script_sha_start,
            "threads": TORCH_THREADS,
            "reanalyze_cmd": f"python3 {Path(__file__).relative_to(ROOT)} --analyze",
            "store": {"path": str(STORE), "sha256": sha256_file(STORE),
                      "bytes": STORE.stat().st_size},
            "pins": {"pin_sha256": pin_sha, "pin_n8_sha256": sha256_file(PIN_N8)},
            "store_manifest": {"n_pos": n_pos, "n_docs": len(T_d),
                               "doc_sha_sha256": hashlib.sha256(
                                   "\n".join(doc_sha).encode()).hexdigest(),
                               "T_d": T_d},
            "layers": list(range(25)), "d": D, "k_blocks": K_BLOCKS,
            "lam_grid": list(LAM_GRID_REL),
            "thresholds": {"h24_rel": TH_H24, "round_err_max": TH_ROUND,
                           "fp16_effect_max": TH_FP16, "power_min_pos": TH_POWER,
                           "budget_extract_s": BUDGET_EXTRACT, "budget_analyze_s": BUDGET_ANALYZE},
            "deviations": devs,
        },
        "gates": gates,
        "checks": checks,
        "layers": layers_out,
        "maps": maps_pub,
        "candidates": candidates_pub,
        "diagnostics": diagnostics,
        "claim": {
            "status": "DIAGNOSTIC_NO_VERDICT",
            "selection": "noise-blind по §3",
            "next_step": "SB3b по 3 кандидатам §3",
            "budget": "SB3b: 1 базовый forward Q + 3 forward с хуком на Kaggle",
        },
        "manifest": {"log": LOG_REL, "log_md5": md5_file(ROOT / LOG_REL),
                     "log_md5_note": "md5 лога на момент записи артефакта (до финальных строк)",
                     "trackio_run": trackio_run_name},
    }
    dump_json_atomic(M.san(art), OUT / OUT_NAME)
    log(f"артефакт: {OUT / OUT_NAME} sha256={sha256_file(OUT / OUT_NAME)} status={status} "
        f"deviations={devs}")
    tr.finish({"status": status, "t_s": round(t_s, 1), "deviations": devs})
    if status == "ok":
        log(MARKER)
        return 0
    log(f"E16S_SB3A_{status.upper()}")
    return 2 if status == "invalid" else 3


def layer_pub(l: int, r: dict, n_pos: int) -> dict:
    """ТЗ §5: публикация слоя; guard ⇒ null в затронутых полях (не NaN, ТЗ §2.2)."""
    if r["guard"]:
        return {"rel_gap": None, "abs_gap": None, "rms_F": None, "r2_loo": None,
                "r2_loo_grid": None, "rescue_disk": None, "rescue_disk_se": None,
                "rescue_disk_zero": None, "rescue_disk_zero_se": None, "deff_ridge": None,
                "deff_H_F": None, "lam_rel": None, "lam": None, "lam_at_boundary": None,
                "dist_I": None, "n_pos": n_pos, "sse_loo_by_fold": None,
                "sse_identity_by_fold": None, "sse_zero_by_fold": None,
                "null_reason": r.get("null_reason")}
    return {
        "rel_gap": r["rel_gap"], "abs_gap": r["abs_gap"], "rms_F": r["rms_F"],
        "r2_loo": r["r2_loo"], "r2_loo_grid": r["r2_loo_grid"],
        "rescue_disk": r["rescue_disk"], "rescue_disk_se": r["rescue_disk_se"],
        "rescue_disk_zero": r["rescue_disk_zero"],
        "rescue_disk_zero_se": r["rescue_disk_zero_se"],
        "deff_ridge": r["deff_ridge"], "deff_H_F": r["deff_H_F"],
        "lam_rel": r["lam_rel"], "lam": r["lam"],
        "lam_at_boundary": r["lam_at_boundary"], "dist_I": r["dist_I"],
        "n_pos": n_pos,
        "sse_loo_by_fold": r["sse_loo"],
        "sse_identity_by_fold": r["sse_id_by_fold"],
        "sse_zero_by_fold": r["sse_zero"],
    }


# ---------------------------------------------------------------- self-check (ТЗ §6.1)
def _sc_folds(Ds: int, n_docs: int, Td: int, K: int):
    docs = M.doc_slices([Td] * n_docs)
    return M.kfold(docs, K)


def self_check() -> int:
    """ТЗ §6.1: синтетика, 3 слоя; rel_gap/r2_loo против аналитики; rescue_disk(I) == 0;
    отбор §3 (коллизия l=24, дубликаты, tie); guard → null; грамм-тождества. Быстро (<2 мин)."""
    torch.set_num_threads(TORCH_THREADS)
    torch.manual_seed(SEED)
    ok = True
    checks_out: list[dict] = []  # R1-B MINOR 10: результаты chk — на диске (не только stdout)

    def chk(name: str, cond: bool, detail: str = ""):
        nonlocal ok
        if not cond:
            ok = False
        checks_out.append({"name": name, "ok": bool(cond), "detail": detail})
        print(f"[self-check] {name}: {'OK' if cond else 'FAIL'} {detail}", flush=True)

    # --- синтетика: 3 «слоя» (D=64, 8 доков × 32 токена, K=8 — по 1 доку на фолд)
    Ds, n_docs, Td, K = 64, 8, 32, 8
    npos = n_docs * (Td - M.ROWMIN)
    folds = _sc_folds(Ds, n_docs, Td, K)
    HQ = torch.randn(npos, Ds, dtype=torch.float64)
    # слой 0: A_true = I + шум (известный σ)
    sigma_e = 0.01 * float(HQ.norm()) / math.sqrt(Ds)
    HF0 = HQ + torch.randn(npos, Ds, dtype=torch.float64) * sigma_e
    # слой 1: известный сдвиг, без шума: H_F = H_Q @ (I + 0.05·diag)
    HF1 = HQ @ torch.diag(1.0 + 0.05 * torch.ones(Ds, dtype=torch.float64))
    # слой 2: точное тождество (H_F = H_Q)
    HF2 = HQ.clone()

    # 1) rel_gap: грамм-формула против прямого ‖H_F−H_Q‖²/‖H_F‖²
    for name, HF in (("l0", HF0), ("l1", HF1), ("l2", HF2)):
        G = HQ.T @ HQ
        B = HQ.T @ HF
        sst = float((HF.double() ** 2).sum())
        rel_gramm = (sst - 2.0 * float(B.diagonal().sum()) + float(G.diagonal().sum())) / sst
        rel_direct = float(((HF - HQ) ** 2).sum()) / sst
        chk(f"rel_gap_gramm_{name}", abs(rel_gramm - rel_direct) < 1e-12,
            f"{rel_gramm:.6e} vs {rel_direct:.6e}")
    sst2 = float((HF2 ** 2).sum())
    sse2 = sst2 - 2.0 * float((HQ.T @ HF2).diagonal().sum()) + float((HQ.T @ HQ).diagonal().sum())
    chk("rel_gap_exact_identity",
        float(((HF2 - HQ) ** 2).sum()) == 0.0 and abs(sse2 / sst2) < 1e-12,
        "H_F=H_Q ⇒ rel_gap=0")

    # 2) r2_loo: слой 2 (точно) ⇒ 1; слой 1 (структура) > слой 0 (шум); все в [0,1]
    def loo_r2(HF):
        fg = [fold_grams(HF, HQ, f["test"]) for f in folds]
        G = sum(f["G"] for f in fg)
        B = sum(f["B"] for f in fg)
        sel = loo_select(G, B, fg, d=Ds)
        return 1.0 - sum(sel["sse_loo"]) / sel["sst"]
    r2_0 = loo_r2(HF0)
    r2_1 = loo_r2(HF1)
    r2_2 = loo_r2(HF2)
    chk("r2_loo_exact_identity", r2_2 > 1.0 - 1e-12, f"r2_loo(l2)={r2_2:.6e}")
    chk("r2_loo_bounds", 0.0 < r2_0 < 1.0 and 0.0 < r2_1 < 1.0,
        f"r2(l0)={r2_0:.5f} r2(l1)={r2_1:.5f}")
    chk("r2_loo_structure_beats_noise", r2_1 - r2_0 > 0.01,
        f"r2(l1)−r2(l0)={r2_1 - r2_0:.5f}")

    # 3) грамм-форма против прямого предикта (ТЗ §2.2: |SSE_gramm − SSE_predict| ≤ 1e-4·SSE)
    fg = [fold_grams(HF1, HQ, f["test"]) for f in folds]
    G = sum(f["G"] for f in fg)
    B = sum(f["B"] for f in fg)
    sel = loo_select(G, B, fg, d=Ds)
    best = sel["best"]
    te = folds[0]["test"]
    W = M.solve_ridge(G - fg[0]["G"], B - fg[0]["B"], best)
    A = W + torch.eye(Ds, dtype=torch.float64)
    sse_g = sse_gramm(A, fg[0]["G"], fg[0]["B"], fg[0]["sst"])
    pred = HQ[te] @ A
    sse_p = float(((HF1[te] - pred) ** 2).sum())
    sst0 = fg[0]["sst"]
    chk("sse_gramm_identity", abs(sse_g - sse_p) <= max(1e-8 * sst0, 1e-6),
        f"gramm={sse_g:.6e} predict={sse_p:.6e} |d|={abs(sse_g - sse_p):.2e}")
    # 3b) ЯВНО несимметричное A (регрессия 04.12: трасп-баг в t2 был < 1e-4·SSE на
    # fitted-A синтетике и не ловился старым порогом) — порог строгий, разница структурная
    An = torch.eye(Ds, dtype=torch.float64) + torch.randn(Ds, Ds, dtype=torch.float64)
    An = (An + 0.1 * An.T)  # гарантированно несимметрично (асимметрия O(1))
    sse_gn = sse_gramm(An, fg[0]["G"], fg[0]["B"], fg[0]["sst"])
    sse_pn = float(((HF1[te] - HQ[te] @ An) ** 2).sum())
    chk("sse_gramm_nonsym_A", abs(sse_gn - sse_pn) <= max(1e-8 * sst0, 1e-6),
        f"gramm={sse_gn:.6e} predict={sse_pn:.6e} |d|={abs(sse_gn - sse_pn):.2e} "
        f"(несимметрия ‖A−Aᵀ‖={float((An - An.T).norm()):.2e})")

    # 4) полный Gram = сумма фолдовых
    G_direct = HQ.T @ HQ
    B_direct = HQ.T @ HF1
    chk("gramm_sum_identity",
        float((G - G_direct).norm() / G_direct.norm()) < 1e-9
        and float((B - B_direct).norm() / B_direct.norm()) < 1e-9)

    # 5) rescue_disk(I) == 0 — реальная проверка (не 1−x/x): SSE_gramm(A=I, фолд) ≡ пофолдовому
    # SSE-компоненту (данные участвуют; ревью R1-B MINOR 1)
    sse_id = [f["sst"] - 2.0 * float(f["B"].diagonal().sum()) + float(f["G"].diagonal().sum())
              for f in fg]
    Id64 = torch.eye(Ds, dtype=torch.float64)
    ident_ok = all(abs(sse_gramm(Id64, f["G"], f["B"], f["sst"]) - se) < 1e-12
                   for f, se in zip(fg, sse_id))
    chk("rescue_disk_identity_zero", ident_ok)

    # 6) round_err: формула и аналитическая граница 2^-11 (RNE, без overflow)
    x = torch.randn(4096, dtype=torch.float32) * 3.0
    x16 = x.half()
    re = float((x - x16.float()).abs().max()) / float(x.abs().max())
    chk("round_err_bound", re <= 2 ** -11 + 1e-7, f"round_err={re:.3e} ≤ {2 ** -11:.3e}")

    # 7) отбор §3: exec правила (не глазами)
    dec = {l: float(100 - l) for l in range(1, 25)}          # убывание
    inc = {l: float(l) for l in range(1, 25)}                # возрастание ⇒ коллизия 24
    tie = {l: (5.0 if l in (3, 5) else 1.0) for l in range(1, 25)}
    r_dec = select_candidates(dec)
    r_inc = select_candidates(inc)
    r_tie = select_candidates(tie)
    chk("candidates_decreasing", r_dec["s"] == [1, 2, 13] and r_dec["collisions"] == [],
        f"s={r_dec['s']}")
    chk("candidates_collision_24",
        r_inc["s"] == [23, 12, 22] and r_inc["collisions"] == [24],
        f"s={r_inc['s']} collisions={r_inc['collisions']}")
    chk("candidates_tie_smaller_l", r_tie["s"] == [3, 5, 13], f"s={r_tie['s']}")
    chk("candidates_ranges", r_dec["ranges"] == [[1, 24], [1, 12], [13, 23]])
    chk("candidates_rank_len", len(r_dec["rescue_disk_rank"]) == 24)

    # 8) guard → null (не NaN): нулевой слой
    r_g = analyze_layer(torch.zeros(npos, Ds, dtype=torch.float16),
                        torch.zeros(npos, Ds, dtype=torch.float16), folds, npos)
    chk("guard_null", r_g["guard"] is True)
    pub = layer_pub(0, {**r_g, "null_reason": "zero_denominator_l"}, npos)
    chk("guard_pub_null_no_nan",
        all(v is None for k, v in pub.items() if k not in ("n_pos", "null_reason")))

    # 9) assert-инвариант отбора с None-слоями (защита: <3 кандидатов ⇒ assert)
    try:
        select_candidates({l: (None if l < 5 else float(100 - l)) for l in range(1, 25)})
        chk("candidates_assert_on_sparse", False, "assert не сработал")
    except AssertionError:
        chk("candidates_assert_on_sparse", True)

    # 10) раскладка стора: 25 × [n_pos, D] → [25, n_pos, D] (инвариант pack, баг 03.12)
    L_, N_, dd = 3, 7, 5
    HF16_ = [[torch.randn(N_, dd)] for _ in range(L_)]
    H_F_ = torch.stack([torch.cat(HF16_[l], 0) for l in range(L_)], 0)
    chk("store_layout_3d", tuple(H_F_.shape) == (L_, N_, dd), f"shape={tuple(H_F_.shape)}")

    # 11) полный путь analyze_layer на синтетике (fp16, как стор): все метрики считаются,
    # SE = sd/√8 пересчитывается из пофолдовых SSE (баг 03.12: std(ddof=) не ловился guard-тестом)
    r_full = analyze_layer(HF1.half(), HQ.half(), folds, npos, d=Ds)
    fields = ("guard", "sst", "rel_gap", "abs_gap", "rms_F", "r2_loo", "rescue_disk",
              "rescue_disk_se", "rescue_disk_zero", "rescue_disk_zero_se", "r2_loo_grid",
              "lam_rel", "lam", "lam_at_boundary", "deff_ridge", "deff_H_F", "dist_I",
              "sse_loo", "sse_id_by_fold", "sse_zero", "A_pooled")
    chk("analyze_layer_full", (not r_full["guard"]) and
        all(k in r_full for k in fields) and
        all(math.isfinite(r_full[k]) for k in
            ("sst", "rel_gap", "abs_gap", "rms_F", "r2_loo", "rescue_disk",
             "rescue_disk_se", "deff_ridge", "deff_H_F", "dist_I")),
        f"guard={r_full.get('guard')}")
    se_re = statistics.stdev([1.0 - a / b for a, b in zip(r_full["sse_loo"], r_full["sse_id_by_fold"])]) / math.sqrt(K_BLOCKS)
    chk("rescue_disk_se_recalc", abs(r_full["rescue_disk_se"] - se_re) < 1e-15,
        f"se={r_full['rescue_disk_se']:.6e} recalc={se_re:.6e}")
    rd_re = 1.0 - sum(r_full["sse_loo"]) / sum(r_full["sse_id_by_fold"])
    chk("rescue_disk_recalc", abs(r_full["rescue_disk"] - rd_re) < 1e-15,
        f"rd={r_full['rescue_disk']:.6e} recalc={rd_re:.6e}")

    outp = OUT / "sb3a_selfcheck_r1.json"
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"machine": "e16s_sb3a_selfcheck", "revision": REV, "status": "ok" if ok else "fail",
           "finished_at": datetime.now().isoformat(),
           "script_sha": sha256_file(Path(__file__)),  # ревью R2-B [НОВОЕ 3]: само-доказуемость
           "checks": checks_out}
    dump_json_atomic(M.san(res), outp)
    print(f"[self-check] итог: {'PASS' if ok else 'FAIL'} → {outp}", flush=True)
    return 0 if ok else 1


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--extract", action="store_true")
    g.add_argument("--analyze", action="store_true")
    g.add_argument("--self-check", action="store_true")
    g.add_argument("--all", action="store_true")
    a = ap.parse_args()

    global _LOGF
    torch.set_num_threads(TORCH_THREADS)
    if a.self_check:
        return self_check()

    (ROOT / LOG_REL).parent.mkdir(parents=True, exist_ok=True)
    _LOGF = open(ROOT / LOG_REL, "a", encoding="utf-8")
    script_sha_start = sha256_file(Path(__file__))
    started_main = datetime.now().isoformat()
    log(f"start: {a.__dict__} script_sha_start={script_sha_start[:16]}… threads={TORCH_THREADS}")

    def cfg_extra() -> dict:
        c = {"device": "cpu", "model": str(MODEL), "log": LOG_REL, "revision": REV,
             "script_sha": sha256_file(Path(__file__)), "script_sha_start": script_sha_start,
             "seed": SEED, "threads": TORCH_THREADS, "started_at": datetime.now().isoformat(),
             "md5": md5_file(ROOT / LOG_REL)}
        if STORE.exists():
            c["store_sha256_at_start"] = sha256_file(STORE)  # до extract (текущий пишется позже)
        else:
            c["store_sha256_at_start"] = None
        return c

    rc = 3
    art_written = False
    try:
        if a.all:
            tr = M.Trackio(TRACKIO_RUN, cfg_extra())
            rc = extract(tr)
            if rc == 0:
                rc = analyze(tr, script_sha_start, started_override=started_main,
                         trackio_run_name=TRACKIO_RUN)
                art_written = (OUT / OUT_NAME).exists()  # rc=3 (нет стора) — до артефакта не дошёл
            else:
                tr.finish({"status": "invalid" if rc == 2 else "crash"})
                log(f"E16S_SB3A_EXTRACT_FAIL rc={rc}")
        elif a.extract:
            tr = M.Trackio(f"{TRACKIO_RUN}_extract", cfg_extra())
            rc = extract(tr)
            tr.finish({"status": "ok" if rc == 0 else ("invalid" if rc == 2 else "crash"),
                       "rc": rc})
        elif a.analyze:
            tr = M.Trackio(f"{TRACKIO_RUN}_analyze", cfg_extra())
            rc = analyze(tr, script_sha_start, started_override=started_main,
                         trackio_run_name=f"{TRACKIO_RUN}_analyze")  # фактический run (ревью R1)
            art_written = (OUT / OUT_NAME).exists()  # rc=3 (нет стора) — до артефакта не дошёл
    except Exception:
        import traceback
        log("CRASH:\n" + traceback.format_exc())
        rc = 4
    finally:
        # артефакт с status=crash (прецедент c1): если основной не записан
        art_p = OUT / OUT_NAME
        if not art_written:
            try:
                st = "crash" if rc == 4 else ("invalid" if rc == 2 else "crash")
                art = {"meta": {"machine": "e16s_sb3a", "revision": REV, "marker": MARKER,
                                "tz": TZ_REL, "tz_sha256": sha256_file(ROOT / TZ_REL),
                                "status": st,
                                "started_at": None,
                                "finished_at": datetime.now().isoformat(),
                                "t_s": None,
                                "script_sha": sha256_file(Path(__file__)),
                                "script_sha_start": script_sha_start,
                                "threads": TORCH_THREADS,
                                "deviations": [f"no_main_artifact_rc{rc}"]},
                       "gates": None, "checks": None, "layers": None, "maps": None,
                       "candidates": None, "diagnostics": None,
                       "claim": None, "manifest": None}
                OUT.mkdir(parents=True, exist_ok=True)
                dump_json_atomic(M.san(art), art_p)
                log(f"заглушка-артефакт ({st}): {art_p}")
            except Exception as e:
                log(f"заглушка-артефакт не записана: {e}")
        log(f"rc={rc}")
        try:
            _LOGF.close()
        except Exception:
            pass
    return rc


if __name__ == "__main__":
    sys.exit(main())
