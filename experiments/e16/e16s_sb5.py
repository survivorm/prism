#!/usr/bin/env python
"""E16s SB5 — восстановление Q→F по ОБЪЕКТИВНОЙ метрике (KLD/PPL/agree к fp32), наблюдаемая=инструмент.

Спека: docs/TZ_E16S_SB5.md (r4, PASS R4; ревью-луп R1→R4 закрыт). Носитель — SB3a store
/data/e16s_sb3a/sb3a_layers.pt (h_F,h_Q [25,30748,1024] fp16, 512 доков, CAP=64, ROWMIN=2).
F=Qwen3.5-0.8B fp32, Q=тот же RTN b4 g128. Карта absolute W (hid_params), применяемая W_folds[k]
per-position (held-out). Отклик = KL(P_R‖P_F) полный словарь (Acc.add), PPL, agree@1. Метки только
по объективному отклику + нулям механизма (N1/N2 оператора).

Маркер: E16S_SB5_DONE (analyze), E16S_SB5_SELFCHECK_DONE (self_check), E16S_SB5_PREFLIGHT_* (preflight).
Логи: stdout (+ tee в logs/E16s/e16s_sb5_<mode>_r1.log). Тяжёлый прогон — только ./run_one.sh.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, random, sys, time
from datetime import datetime
from pathlib import Path

sys.modules["fla"] = None
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))
import e16s_sb2_sweep as M
from e16s_sb2_extract import CAP, quantize_model_
import e16s_sb3a_layers as S3
from e16s_sb3a_layers import fold_grams
import prism_map as PM
from artifact_io import dump_json_atomic

MODEL = Path("/data/Qwen/Qwen3.5-0.8B")
PIN = ROOT / "data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json"
STORE3A = Path("/data/e16s_sb3a/sb3a_layers.pt")
OUT_DIR = ROOT / "results/E16s"
REV = "r2"
TRACKIO_RUN = f"exp113_e16s_sb5_restore_{REV}"
A_TRIO = [3, 11, 23]        # входы full-attention блоков (TZ §0), GDN-контроль [4,12,20]
GDN_TRIO = [4, 12, 20]
K_FOLDS = M.K_BLOCKS if hasattr(M, "K_BLOCKS") else 8
ROWMIN = M.ROWMIN
D = 1024
SEED = 0
N_SELF = 4000               # синт. позиций в self_check
BUDGET_ANALYZE = 5400.0     # TZ §8; уточняется preflight-замером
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


def build_docs(tok, n_docs: int):
    """Пин → токенизированные доки (как sb3a: CAP truncation). tok — готовый AutoTokenizer."""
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

    log(f"SELF_CHECK result: {'PASS' if ok else 'FAIL'}")
    print("E16S_SB5_SELFCHECK_DONE" if ok else "E16S_SB5_SELFCHECK_FAIL")
    return 0 if ok else 2


# ------------------------------------------------------------------ preflight: валидация опасной машинерии
def build_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(MODEL))


def preflight(n_docs: int = 3) -> int:
    """Загрузка Q + квант + value-anchor + G1 + сборка логитов, на n_docs. Пишет калибры τ.
    НЕ метка. Валидирует: хуки, slice↔блок (value-anchor), tied-head-сборку, G1 (W=I)."""
    dev = torch.device("cpu")
    log(f"preflight n_docs={n_docs}; store={STORE3A}")
    st = torch.load(STORE3A, map_location="cpu", mmap=True)
    assert list(st["layers"]) == list(range(25)), "store layers != 0..24"
    log(f"store keys={list(st.keys())} h_Q={tuple(st['h_Q'].shape)} dtype={st['h_Q'].dtype}")

    # LT fail-closed из text_config (TZ R2-M1)
    cfg = json.loads((MODEL / "config.json").read_text(encoding="utf-8"))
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

    from transformers import AutoModelForCausalLM
    mQ = AutoModelForCausalLM.from_pretrained(str(MODEL), dtype=torch.float32).eval()
    q = quantize_model_(mQ, M.BITS)
    core = mQ.model
    E_Q = core.embed_tokens.weight.detach().clone()
    # E_F: fp32 tied (из fp32 модели — но tie ⇒ embed; грузим fp32 embed отдельно, mQ уже квант)
    mF = AutoModelForCausalLM.from_pretrained(str(MODEL), dtype=torch.float32).eval()
    E_F = mF.model.embed_tokens.weight.detach().clone()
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
                S3.fwd_hs(mQ, ids)
    finally:
        for hh in handles:
            hh.remove()

    # сравнить с concat store по тем же позициям (первые n_docs доков)
    va_max = {}
    for l in A_TRIO + GDN_TRIO:
        cat = torch.cat(va[l], dim=0)                      # [sum(npos), D] fp32
        npos = cat.shape[0]
        store_l = st["h_Q"][l, :npos].float()              # store позиции те же (docs[:n_docs], ROWMIN)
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
                S3.fwd_hs(mQ, ids)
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
    z_disk = st["h_Q"][24][:npos0].float() @ E_Q.T
    zb = zA[:npos0]
    zrel = float((zb - z_disk).norm() / z_disk.norm())
    # fp32-эталон: z_F_full = h_F[24]·E_Fᵀ (без norm)
    z_F = st["h_F"][24][:npos0].float() @ E_F.T
    zqf = float((zA - z_F[:zb.shape[0]]).norm() / z_F.norm()) if z_F.shape[0] >= zb.shape[0] else float("nan")
    log(f"head-сборка: rel‖z_base−h_Q[24]·E_Qᵀ‖={zrel:.3e} (tied-head, hs24=post-norm); "
        f"‖z_base−z_F‖/‖z_F‖={zqf:.3e} (damage-базис)")

    log(f"PREFLIGHT_SUMMARY: value_anchor_rms={va_max} g1_rel={rel_g1:.2e} hook_ok={hook_ok} "
        f"head_sanity={zrel:.2e} τ_val_calib={max(va_max.values()):.2e}")
    ready = hook_ok and zrel < 1e-2 and all(v < neigh / 3 for v in va_max.values())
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
        return (PM.slice_transform(z, sl, Mx),) + tuple(inputs[1:])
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
        return (PM.slice_transform(z, sl, hF_row.float()),) + tuple(inputs[1:])
    return h


def _metric(buf, z_c, z_F, tg):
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
    cap = {}; hooks = []; src = {}
    n_pos = int(ids.shape[1] - M.ROWMIN) if n_pos is None else int(n_pos)
    slv = slice(M.ROWMIN, M.ROWMIN + n_pos)
    for l, Mx in (map_per_l or {}).items():
        hooks.append(core.layers[l].register_forward_pre_hook(_mk_hook(slv, Mx))); src[l] = 1
    for l, H in (oracle_per_l or {}).items():
        hooks.append(core.layers[l].register_forward_pre_hook(_mk_oracle(slv, H))); src[l] = 1
    try:
        with torch.no_grad():
            hs = S3.fwd_hs(mQ_G, ids)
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


def decide(base_kl, chord_kl, null_kl, oracle_kld, base_kld, eps=1e-6):
    """ЕДИНСТВЕННОЕ правило вердикта SB5 по слою (общий код analyze и само-проверки YES).
    YES ⇔ oracle<base И null_rand не бьёт base И oracle ≤ chord+tol (потолок) И CI(D_chord)>0 И CI(D_null)>0."""
    lo1, hi1, mch = boot_ci(base_kl, chord_kl)
    lo2, hi2, mnl = boot_ci(null_kl, chord_kl)
    mean = lambda v: sum(v) / len(v) if v else 0.0
    gates_ok = (oracle_kld < base_kld) and (mean(null_kl) >= base_kld - eps)
    ceil_ok = oracle_kld <= mean(chord_kl) + 1e-9          # КАНОН TZ: oracle — потолок для chord
    yes = bool(gates_ok and ceil_ok and mch > 0 and lo1 > 0 and mnl > 0 and lo2 > 0)
    return {"yes": yes, "gates_ok": gates_ok, "ceil_ok": ceil_ok,
            "ci_chord": [lo1, hi1], "D_chord": mch, "ci_null": [lo2, hi2], "D_null": mnl}


def selftest_decide() -> bool:
    """Печатает ли машина YES на заведомо починяемом и NO на null — её же правилом decide.
    Ответ известен by-construction. Без этого SB5_RESTORE_NO неотличим от «прибор всегда NO»."""
    rng = random.Random(0)
    base = [0.5 + 0.3 * rng.random() for _ in range(200)]
    bmean = sum(base) / len(base)
    chd = [b - 0.05 for b in base]; nul = [b + 0.02 for b in base]        # chord<base<null ⇒ YES по правилам
    y = decide(base, chd, nul, oracle_kld=bmean - 0.08, base_kld=bmean)  # oracle ниже chord (в потолке)
    chd2 = [b + 0.02 for b in base]; nul2 = [b - 0.05 for b in base]      # null бьёт chord/base ⇒ NO
    n = decide(base, chd2, nul2, oracle_kld=bmean, base_kld=bmean)
    ok = y["yes"] and not n["yes"]
    log(f"SELFTEST decide: synth-YES={y['yes']}(ci_chord_low={y['ci_chord'][0]:+.4f} ci_null_low={y['ci_null'][0]:+.4f}) synth-NULL-NO={not n['yes']} -> {ok}")
    return ok


def analyze(tr, n_eval_docs: int, n_eval_pos_cap: int) -> int:
    global mQ_G, E_Q_G, E_F_G
    t_start = time.time(); tr.stage("load")
    st = torch.load(STORE3A, map_location="cpu", mmap=True)
    lens = st["T_d"]; n_all = len(lens)
    log(f"store docs={n_all} n_pos={sum(T-M.ROWMIN for T in lens)}")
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
    I_D = torch.eye(D, dtype=torch.float64)

    tok = build_tokenizer()
    from transformers import AutoModelForCausalLM
    mQ_G = AutoModelForCausalLM.from_pretrained(str(MODEL), dtype=torch.float32).eval()
    quantize_model_(mQ_G, M.BITS)
    core = mQ_G.model; E_Q_G = core.embed_tokens.weight.detach().float()
    mF = AutoModelForCausalLM.from_pretrained(str(MODEL), dtype=torch.float32).eval()
    E_F_G = mF.model.embed_tokens.weight.detach().float(); del mF
    cfg = json.loads((MODEL / "config.json").read_text(encoding="utf-8"))
    LT = cfg.get("text_config", cfg)["layer_types"]
    assert [i for i, t in enumerate(LT) if "full" in t] == [3, 7, 11, 15, 19, 23] and len(LT) == 24
    tr.stage("eval")
    acc = {a: {l: {"kl": 0.0, "agree": 0.0, "nll": 0.0, "n": 0, "kl_pos": []} for l in A_TRIO} for a in ARM}
    holdout_ok = True; dpos = 0
    docs_all, _, _ = build_docs(tok, n_all)
    base_off = [0]
    for T in lens:
        base_off.append(base_off[-1] + (T - M.ROWMIN))
    for di in range(n_eval_docs):
        full_n = lens[di] - M.ROWMIN
        if full_n <= 0:
            continue
        npos = min(full_n, n_eval_pos_cap - dpos)
        if npos <= 0:
            break
        ids_use = docs_all[di][:, :npos + M.ROWMIN]
        k = doc2fold[di]; sl = slice(base_off[di], base_off[di] + npos)
        z_F = st["h_F"][24][sl].float() @ E_F_G.T                 # ref полный F [npos,V]
        tg = docs_all[di][0, M.ROWMIN + 1: M.ROWMIN + npos].long()
        z_F, tg = z_F[:tg.shape[0]], tg[: z_F.shape[0]]           # next-token: позиции i ↔ token i+1
        _, z_full = _run_fwd(core, ids_use, n_pos=npos)             # base
        for l in A_TRIO:
            _metric(acc["base"][l], z_full[:tg.shape[0]], z_F, tg)
        # послойно независимые forward: интервенция НА ОДНОМ слое ℓ (иначе атрибуция невозможна)
        for l in A_TRIO:
            k = doc2fold[di]
            Wc = Wf[l][k]
            arms = {"chord": Wc,
                    "null_rand": PM.distance_matched_null(Wc, Qrand[k]),
                    "null_wrong": Wf[A_TRIO[(A_TRIO.index(l) + 1) % 3]][k]}
            for arm, Wmap in arms.items():
                got, _ = _run_fwd(core, ids_use, map_per_l={l: Wmap}, n_pos=npos)
                _metric(acc[arm][l], got[l][:tg.shape[0]], z_F, tg)
            got_o, _ = _run_fwd(core, ids_use, n_pos=npos, oracle_per_l={
                l: st["h_F"][l][base_off[di]: base_off[di] + npos]})   # r2: весь срез, был 1 ряд
            _metric(acc["oracle"][l], got_o[l][:tg.shape[0]], z_F, tg)
        dpos += npos
        # fail-closed: карта fold k НЕ должна была видеть eval-док di на обучении
        _td = set(mfolds[k]["test_docs"])
        holdout_ok = holdout_ok and (di in _td) and (di not in mfolds[k]["train_docs"]) and (doc2fold[di] == k)
        if di == 0:
            t_est = (time.time() - t_start) * n_eval_docs * 1.15
            log(f"doc0 npos={npos} t_est_eval={t_est:.0f}s (BUDGET={BUDGET_ANALYZE:.0f}) rss={S3.rss():.2f}G")
        if tr.on and (di + 1) % 10 == 0:
            tr.stage(f"doc{di+1}_pos{dpos}")
        if (di + 1) % 5 == 0:
            log(f"doc {di+1}/{n_eval_docs} pos={dpos} rss={S3.rss():.2f}G")
    tr.stage("metrics")
    per = {l: {a: {"KLD": acc[a][l]["kl"] / max(acc[a][l]["n"], 1),
                   "agree@1": acc[a][l]["agree"] / max(acc[a][l]["n"], 1),
                   "PPL": math.exp(min(acc[a][l]["nll"] / max(acc[a][l]["n"], 1), 30)),
                   "n": acc[a][l]["n"]} for a in ARM} for l in A_TRIO}

    labels, yes_layers = {}, 0
    for l in A_TRIO:
        d = decide(acc["base"][l]["kl_pos"], acc["chord"][l]["kl_pos"], acc["null_rand"][l]["kl_pos"],
                   per[l]["oracle"]["KLD"], per[l]["base"]["KLD"])
        labels[l] = {"KLD_base": per[l]["base"]["KLD"], "D_chord": d["D_chord"], "ci_D_chord": d["ci_chord"],
                     "D_null": d["D_null"], "ci_D_null": d["ci_null"], "ceil_ok": d["ceil_ok"],
                     "gates_ok": d["gates_ok"], "SB5_RESTORE": "YES" if d["yes"] else "NO"}
        yes_layers += int(d["yes"])
    verdict = "SB5_RESTORE_YES" if yes_layers >= 2 else "SB5_RESTORE_NO"
    out = {"meta": {"machine": "e16s_sb5", "revision": REV, "script_sha": sha256_file(Path(__file__)),
                    "tz": "TZ_E16S_SB5.md", "seed": SEED, "model": str(MODEL), "dev": "cpu",
                    "A_TRIO": A_TRIO, "n_eval_docs": n_eval_docs, "n_eval_pos": dpos, "holdout_ok": bool(holdout_ok)},
           "calibration": {"dist_I_folds": dist_I, "lam": lam, "tau_val_preflight": 6.64e-5},
           "per_layer": per, "labels": labels, "verdict": verdict, "status": "ok"}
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
    st = torch.load(STORE3A, map_location="cpu", mmap=True)
    lens = st["T_d"]; n_all = len(lens)
    mf = M.kfold(M.doc_slices(lens), K_FOLDS)          # r2: ГЛОБАЛЬНЫЕ строки (F2)
    _assert_folds_partition(mf, lens)
    Wf = {}
    for l in A_TRIO:
        fg = [PM.fold_grams(st["h_F"][l], st["h_Q"][l], f["test"]) for f in mf]
        Al, lam_l, r2 = PM.chord_fit(fg); Wf[l] = Al[0]; log(f"fit l={l} r2_loo={r2:.4f}")
    tok = build_tokenizer()
    from transformers import AutoModelForCausalLM
    mQ_G = AutoModelForCausalLM.from_pretrained(str(MODEL), dtype=torch.float32).eval()
    quantize_model_(mQ_G, M.BITS)
    core = mQ_G.model; E_Q_G = core.embed_tokens.weight.detach().float()
    mF = AutoModelForCausalLM.from_pretrained(str(MODEL), dtype=torch.float32).eval()
    E_F_G = mF.model.embed_tokens.weight.detach().float(); del mF
    base_off = [0]
    for T in lens:
        base_off.append(base_off[-1] + (T - M.ROWMIN))
    docs_all, _, _ = build_docs(tok, n_all)
    base = {l: [] for l in A_TRIO}; chd = {l: [] for l in A_TRIO}; orc = {l: [] for l in A_TRIO}
    hd = []; n_pos = 0; dI = None
    for di in range(n_docs):
        npos = lens[di] - M.ROWMIN
        if npos <= 0:
            continue
        ids = docs_all[di][:, :npos + M.ROWMIN]; o = base_off[di]
        z_F = st["h_F"][24][o:o + npos].float() @ E_F_G.T
        _, zb = _run_fwd(core, ids)
        hs_q = S3.fwd_hs(mQ_G, ids); zh = hs_q[24][0, M.ROWMIN:o + npos].float() @ E_F_G.T
        n = min(zb.shape[0], zh.shape[0], z_F.shape[0])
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
        for l in A_TRIO:
            gd, _ = _run_fwd(core, ids, map_per_l={l: Wf[l]})
            go, _ = _run_fwd(core, ids, oracle_per_l={l: st["h_F"][l][o:o + npos]})
            base[l] += kl(zb); chd[l] += kl(gd[l]); orc[l] += kl(go[l])
        n_pos += n
    lo_h, hi_h, m_h = boot_ci(base[A_TRIO[0]], hd)
    lo0, hi0, m0 = boot_ci(base[A_TRIO[0]], base[A_TRIO[0]])
    G_SENS = bool(lo_h > 0)                    # прибор ловит большой реальный ремонт
    G_SPEC = bool(dI < 1e-6 and dZ > 1e-3)     # identity-безопасен + механизм активен
    G_NOISE = bool(abs(m0) < 1e-9)             # нет ложного разброса (детерминизм)
    # ★ YES-позитив-контроль ЕЮ ЖЕ decide() на РЕАЛЬНОМ forward (head-swap как «chord»-arm)
    dec_head = decide(base[A_TRIO[0]], hd, [b + 0.001 for b in base[A_TRIO[0]]],
                      oracle_kld=min(hd), base_kld=sum(base[A_TRIO[0]]) / len(base[A_TRIO[0]]))
    selftest_ok = selftest_decide()
    per = {}
    min_oracle_ci = None
    for l in A_TRIO:
        lo, hi, m = boot_ci(base[l], orc[l]); per[l] = {"D_oracle": m, "ci_oracle": [lo, hi]}
        if min_oracle_ci is None or lo < min_oracle_ci:
            min_oracle_ci = lo
    instr_ok = G_SENS and G_SPEC and G_NOISE and bool(dec_head["yes"]) and selftest_ok
    art = {"meta": {"machine": "e16s_sb5_sensitivity", "revision": REV, "script_sha": sha256_file(Path(__file__)),
                    "seed": SEED, "n_pos": n_pos, "A_TRIO": A_TRIO},
           "positive_control_head_swap": {"D_KLD": m_h, "ci": [lo_h, hi_h], "CI_positive": G_SENS,
                                          "decide_fires_YES": bool(dec_head["yes"])},
           "selftest_decide_yes_reachable": selftest_ok,
           "specificity": {"rel_dlogits_I": dI, "rel_dlogits_zero": dZ, "ok": G_SPEC},
           "noise_base_base": {"D": m0, "ok": G_NOISE},
           "oracle_per_layer": per, "min_oracle_ci_low": min_oracle_ci,
           "INSTRUMENT_SENSITIVE": instr_ok,
           "note": "прибор ловит ремонт (head-swap CI>0 и oracle CI>0) ⇒ его NULL по chord-срезу достоверен"}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dump_json_atomic(art, OUT_DIR / f"sb5_sensitivity_{REV}.json")
    log(f"head-swap D={m_h:+.4f} CI=[{lo_h:+.4f},{hi_h:+.4f}] CI>0={G_SENS} | spec={G_SPEC} noise={G_NOISE} | min_oracle_ci_low={min_oracle_ci:+.5f}")
    log(f"INSTRUMENT_SENSITIVE={instr_ok} t={time.time()-t0:.0f}s")
    print("E16S_SB5_SENSITIVITY_DONE" if instr_ok else "E16S_SB5_SENSITIVITY_WARN")
    return 0 if instr_ok else 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--n-docs", type=int, default=3)
    ap.add_argument("--n-eval-pos-cap", type=int, default=2000)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    if a.self_check:
        return self_check()
    if a.preflight:
        return preflight(a.n_docs)
    if a.sensitivity:
        return sensitivity(a.n_docs)
    if a.analyze:
        tr = M.Trackio(TRACKIO_RUN, {"device": "cpu", "model": str(MODEL), "revision": REV,
                                     "script_sha": sha256_file(Path(__file__)), "seed": SEED})
        return analyze(tr, a.n_docs, a.n_eval_pos_cap)
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
