#!/usr/bin/env python3
"""CAND-3 (E16s SB8, metric-candidates2 trial): «зрячие» траекторные метрики.

docs/E16_metric_candidates2.md объясняет наш CAND-2-результат («геометрия слепа
к 4-bit урону») тем, что 95% энергии h_l — балласт (outlier-каналы, смещения),
а сигнал в 1–5% направлений, и предсказывает: центрирование/отбеливание
увеличит видимое FP↔Q расхождение с <5% до «40–60%».

ПРОВЕРКА НА НАШИХ ДАННЫХ (disk-only, стор sb3a + E_F из sb2):

M7_WHIKEN (приём 1, диагональная версия — полный Σ^{-1/2} в 1024D с 2048
строк ill-conditioned, декларируется):
  * per-layer FP-статистика: μ_l[d], σ_l[d] (среднее/стд по строкам);
  * h̃ = (h − μ_l)/σ_l;
  * rel_raw[l] = median_row ‖h_F − h_Q‖/‖h_F‖  (CAND-2 уже показал: <5%);
  * rel_whitened[l] = median_row ‖h̃_F − h̃_Q‖/‖h̃_F‖;
  * gain[l] = rel_whitened/rel_raw  ← количественное предсказание доку.
  * КЛЮЧЕВАЯ ПРОВЕРКА МЕХАНИЗМА (почему gain может быть ≈1): RTN-ошибка
    пропорциональна амплитуде группы ⇒ Δh_d ≈ c·σ_d ⇒ отбеливание НЕ меняет
    ОТИСОШНОВЕННЫЙ урон. Механика доку работает только если урон
    сконцентрирован в ТИХИХ каналах. Мера: ρ_d = rowmean(‖Δh_d‖)/σ_l[d]
    (per-channel относительный урон); Spearman(ρ_d, σ_l[d]) по каналам:
      ≈0  -> относительный урон равномерен (амплитудно-пропорциональный),
      <0  -> тихие каналы повреждены сильнее (механизм доку подтверждён).
  * outlier-аналитика (claim доку «2–4 канала 50–100× выше»): доля энергии
    top-1/2/4/10 каналов, отношение σ_max/σ_median.
  * урон в топ-K каналах vs остальной (доля энергии Δh).

M8_LOGITLENS (приём 2): траектория в пространстве логитов
  z_l = (RMS(h_l) · norm_w) @ E_F^T,  l = 1..23 (pre-norm слои);
  z_24 = h_24 @ E_F^T (postnorm, уже нормирован — ровно readout sb2/JUDGE-1).
  RMS(x) = x/sqrt(mean(x²)+1e-6); norm_w = weight final RMSNorm модели
  (читается из safetensors без загрузки модели).
  Метрики per-layer: KLD(Q||F), JSD(F,Q) по строкам (log-domain,
  vocab-чанки 16384), rank FP top-1 в распределении Q (top-200, иначе 201).

Ответы на вопрос доку «метрика зрячая?»:
  * gain = rel_whitened/rel_raw по слоям (предсказание «5% -> 40–60%»);
  * распределение ρ_d по каналам (механизм: тихие vs громкие);
  * слой-профиль logit-lens JSD/KLD: где во глубине урон виден в логитах,
    хотя векторная геометрия не изменилась (claim «правильный токен тонет
    в рейтинге на l=14»).

ГЕЙТЫ (known-answers, rule 11d):
  G1 whitening identity: μ=0, σ=1 => h̃ == h (max|Δ|=0).
  G2 whitening known: h = μ + σ·z => h̃ == z (max|Δ|<1e-12).
  G3 JSD known: p=[0.5,0.5], q=[1,0] => JSD = 0.5*(KL(p||m)+KL(q||m)),
     m=[0.75,0.25]: KL(p||m)=0.5*ln(2/3)+0.5*ln(2)=0.14384; KL(q||m)=ln(4/3)=0.28768;
     JSD = 0.21576. p=q => 0.
  G4 RMS known: RMS([3,4]) = [3,4]/sqrt(12.5) = [0.848528, 1.131371]
     (деление на среднеквадратичное, НЕ на L2-норму).
  G5 подписи осей (rule 16): layers == 0..24, n_pos == sum(T_d - 2).
  G6 вырожденный вход: нулевой слой -> σ=0 => clamp, h̃=0, без NaN.
  G7 E_F sanity: форма (248320,1024), norm конечен, не NaN.

Смета (rule 19): sb3a 3.15G (fp16) + E_F 1.0G + рабочие ~1G => PEAK_GB=7,
гейт avail >= 10G ДО загрузки.

Артефакт: results/E16s/sb8_cand3_r1.json. Маркер CAND3_DONE.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy import stats as sstats

sys.path.insert(0, "/home/survivor/work/prism")

STORE3A = "/data/e16s_sb3a/sb3a_layers.pt"
STORE2 = "/data/e16s_sb2/sb2_store_b4.pt"
MODEL_PATH = "/data/Qwen/Qwen3.5-0.8B"
OUT_FULL = Path("/home/survivor/work/prism/results/E16s/sb8_cand3_r1.json")
OUT_SMOKE = Path("/tmp/cand3_SMOKE.json")

N_SUB = 2048        # стратифицированная подвыборка (до 4 строк на документ)
PEAK_GB = 7.0
MIN_AVAIL_GB = 10.0

_t0 = time.time()


def _log(s: str):
    print(f"[{time.time() - _t0:7.1f}s] {s}", flush=True)


def avail_gb() -> float:
    return int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1e6


def rss_gb() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) / 1e6
    return -1.0


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------- trackio (отказ не убивает прогон) ----------------
TIO = None


def trackio_init(name: str, config: dict):
    global TIO
    try:
        import trackio
        os.environ.setdefault("TRACKIO_DIR", "/home/survivor/work/prism/.trackio")
        TIO = trackio.init(project="prism", name=name, group="E16s", config=config)
        _log(f"trackio: run {name}")
    except Exception as E:
        _log(f"trackio: недоступен ({E}) — прогон без тайм-меток")
        TIO = None


def tio_stage(name: str):
    if TIO is not None:
        try:
            t = round(time.time() - _t0, 1)
            TIO.log({"stage": name, "stage_s": t}, step=t)
        except Exception as E:
            _log(f"trackio.log: {E}")


# ---------------- функции метрик (чистые, тестируемые) ----------------
def diag_whiten(h: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """h̃ = (h - μ)/σ (по каналам). σ clamp_min(1e-8) — вырожденный канал => ~0."""
    return (h - mu) / sigma.clamp_min(1e-8)


def rms_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMS(x) = x / sqrt(mean(x²) + eps) (по строкам)."""
    return x / torch.sqrt((x * x).mean(dim=-1, keepdim=True) + eps)


def jsd_from_logprobs(lp1: torch.Tensor, lp2: torch.Tensor) -> torch.Tensor:
    """JSD(p,q) из log-вероятностей (n, V) => (n,). Log-domain, без переполнений."""
    lm = torch.logaddexp(lp1, lp2) - math.log(2.0)
    kl1 = (torch.exp(lp1) * (lp1 - lm)).sum(dim=1)
    kl2 = (torch.exp(lp2) * (lp2 - lm)).sum(dim=1)
    return 0.5 * (kl1 + kl2)


def log_softmax_chunked(L: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(L, dim=-1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", type=int, default=N_SUB)
    A = ap.parse_args()

    av = avail_gb()
    _log(f"MEM avail={av:.1f}G gate={MIN_AVAIL_GB:.1f}G peak_est={PEAK_GB}G")
    assert av >= MIN_AVAIL_GB, f"FATAL: avail {av:.1f}G < {MIN_AVAIL_GB}G"
    trackio_init("sb8_cand3_smoke" if A.sub < N_SUB else "sb8_cand3_r1", {
        "device": "cpu", "revision": "r1", "seed": 0, "n_sub": A.sub,
        "started_at": datetime.now(timezone.utc).isoformat()})
    tio_stage("start")

    # ---------------- G1/G2/G3/G4 known-answers (до данных) ----------------
    torch.manual_seed(0)
    hsyn = torch.randn(8, 16, dtype=torch.float64)
    g1 = float((diag_whiten(hsyn, torch.zeros(16), torch.ones(16)) - hsyn).abs().max())
    assert g1 == 0.0, f"G1 whitening identity: max|Δ|={g1}"
    musyn = torch.randn(16, dtype=torch.float64)
    sigsyn = torch.rand(16, dtype=torch.float64) + 0.5
    zsyn = torch.randn(8, 16, dtype=torch.float64)
    hsyn2 = musyn + sigsyn * zsyn
    g2 = float((diag_whiten(hsyn2, musyn, sigsyn) - zsyn).abs().max())
    assert g2 < 1e-12, f"G2 whitening known: max|Δ|={g2}"
    p = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
    q = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    # float64: 1e-300 представимо (float32 подтекает в 0 => log(0) = -inf => NaN)
    lp1, lp2 = torch.log(p + 1e-300), torch.log(q + 1e-300)
    g3_val = float(jsd_from_logprobs(lp1, lp2)[0])
    g3_expected = 0.5 * (0.5 * math.log(2 / 3) + 0.5 * math.log(2) + math.log(4 / 3))
    assert abs(g3_val - g3_expected) < 1e-6, f"G3 JSD known: {g3_val} != {g3_expected}"
    g3_ident = float(jsd_from_logprobs(torch.log(p + 1e-300), torch.log(p + 1e-300))[0])
    assert g3_ident < 1e-30, f"G3 JSD(p,p)={g3_ident}"
    x = torch.tensor([[3.0, 4.0]], dtype=torch.float64)
    # RMS([3,4]) = [3,4]/sqrt(mean(9,16)) = [3,4]/sqrt(12.5) = [0.848528, 1.131371]
    # (НЕ [0.6, 0.8] — это деление на L2-норму, не на RMS; проверено 15.12, 11b)
    g4_expected = torch.tensor([[3.0 / math.sqrt(12.5), 4.0 / math.sqrt(12.5)]], dtype=torch.float64)
    g4 = float((rms_normalize(x) - g4_expected).abs().max())
    assert g4 < 1e-6, f"G4 RMS known: max|Δ|={g4}"
    _log(f"G1 identity ok ({g1}), G2 known ok ({g2:.2e}), G3 JSD ok ({g3_val:.6f} vs {g3_expected:.6f}), G4 RMS ok ({g4:.2e})")

    # ---------------- G6 вырожденный вход ----------------
    hz = torch.zeros(4, 8)
    mu_z = hz.mean(0)
    sig_z = hz.std(0)
    wz = diag_whiten(hz, mu_z, sig_z)
    g6_ok = bool(torch.isfinite(wz).all()) and float(wz.abs().max()) == 0.0
    assert g6_ok, "G6: нулевой слой -> NaN или не 0"
    _log("G6 вырожденный вход: zero layer -> 0 без NaN OK")

    # ---------------- загрузка сторов ----------------
    torch.manual_seed(0)
    torch.set_num_threads(8)
    st3 = torch.load(STORE3A, map_location="cpu", weights_only=False)
    hF = st3["h_F"]                    # (25, n_pos, D) fp16
    hQ = st3["h_Q"]
    Td = [int(t) for t in st3["T_d"]]
    layers = [int(x) for x in st3["layers"]]
    n_pos, D = hF.shape[1], hF.shape[2]
    del st3

    # G5 подписи осей (rule 16)
    assert layers == list(range(25)), f"G5: labels {layers[:5]}... != 0..24"
    assert n_pos == sum(max(0, t - 2) for t in Td), "G5: n_pos != sum(T_d - 2)"
    _log(f"G5 подписи осей: layers==0..24 OK, n_pos={n_pos} = sum(T_d-2) OK")

    # E_F из sb2 стора (readout-матрица)
    st2 = torch.load(STORE2, map_location="cpu", weights_only=False)
    EF = st2["E_F"].float()            # (248320, 1024)
    del st2
    assert EF.shape == (248320, D), f"G7: E_F shape {tuple(EF.shape)}"
    assert bool(torch.isfinite(EF.double().norm())), "G7: E_F norm не конечен"
    _log(f"G7 E_F sanity: shape={tuple(EF.shape)} norm={float(EF.double().norm()):.2f} OK")

    # norm.weight final RMSNorm из safetensors (без загрузки модели)
    norm_w = None
    try:
        from safetensors import safe_open
        import glob
        for sf in sorted(glob.glob(os.path.join(MODEL_PATH, "*.safetensors"))):
            with safe_open(sf, framework="pt") as f:
                if "model.norm.weight" in f.keys():
                    norm_w = f.get_tensor("model.norm.weight").float()
                    break
    except Exception as E:
        _log(f"norm.weight: не найден ({E}) — используем ones (объявлено)")
    if norm_w is None:
        norm_w = torch.ones(D)
        _log("norm.weight = ones (модель не несёт отдельный weight или файл не найден)")
    else:
        assert norm_w.shape == (D,), f"norm.weight shape {tuple(norm_w.shape)}"
        _log(f"norm.weight loaded: mean={float(norm_w.mean()):.4f} max={float(norm_w.max()):.4f}")

    # ---------------- стратифицированная подвыборка (до 4 строк на документ) ----------------
    bounds, o = [], 0
    for t in Td:
        Ld = max(0, t - 2)
        bounds.append((o, o + Ld))
        o += Ld
    sub_idx = []
    for a, b in bounds:
        sub_idx.extend(range(a, min(b, a + 4)))
    sub_idx = torch.tensor(sub_idx[:A.sub], dtype=torch.long)
    _log(f"подвыборка: {len(sub_idx)} строк из {len(bounds)} документов")

    def sub3(H: torch.Tensor) -> torch.Tensor:
        """(25, n_pos, D) fp16 -> (25, n_sub, D) float32 (срез ПО строкам до cast, rule 13)."""
        return H[:, sub_idx].float()

    F = sub3(hF)                       # (25, n_sub, D) fp32
    Q = sub3(hQ)
    del hF, hQ
    n = F.shape[1]
    _log(f"F/Q подвыборка готова ({25} x {n} x {D}) rss={rss_gb():.2f}G")
    tio_stage("store_loaded")

    res = {"run": OUT_FULL.stem, "started_at": datetime.now(timezone.utc).isoformat(),
           "machine": "sb8_cand3", "revision": "r1",
           "question": ("docs/E16_metric_candidates2.md: отбеливание и logit-lens делают "
                        "траекторные метрики зрячими к Q4-урону? (ответ на слепоту CAND-2)"),
           "store": STORE3A, "n_pos": n_pos, "n_docs": len(Td), "D": D,
           "n_sub": n, "max_rows_per_doc": 4,
           "whitening": "диагональная (μ_l, σ_l по каналам на FP-строках); полный Σ^{-1/2} не используется (ill-conditioned)",
           "logit_lens": "z_l = RMS(h_l)·norm_w @ E_F^T (l=1..23); z_24 = h_24 @ E_F^T (postnorm)",
           "script": __file__, "script_sha": sha256_file(__file__),
           "gates": {"G1_whiten_identity": 0.0, "G2_whiten_known": g2,
                     "G3_jsd_known": round(g3_val, 6), "G3_jsd_expected": round(g3_expected, 6),
                     "G4_rms_known": g4, "G5_axes": {"layers_ok": True, "n_pos_ok": True},
                     "G6_degenerate": g6_ok, "G7_EF": {"shape": list(EF.shape)}}}

    # ---------------- M7: whitening + outlier-аналитика ----------------
    m7 = {}
    for l in range(25):
        Fl, Ql = F[l], Q[l]                        # (n, D) fp32
        dH = Fl - Ql                               # урон
        mu_l = Fl.mean(0).double()
        sig_l = Fl.std(0).double()                 # unbiased (ddof=1)
        rel_raw_rows = (dH.double().norm(dim=1) / Fl.double().norm(dim=1).clamp_min(1e-12))
        Fw = diag_whiten(Fl.double(), mu_l, sig_l)
        Qw = diag_whiten(Ql.double(), mu_l, sig_l)
        rel_whit_rows = ((Fw - Qw).norm(dim=1) / Fw.norm(dim=1).clamp_min(1e-12))
        rel_raw = float(np.median(rel_raw_rows.numpy()))
        rel_whit = float(np.median(rel_whit_rows.numpy()))
        gain = rel_whit / rel_raw if rel_raw > 0 else None

        # per-channel энергия FP: e_d = mean_row(F_d²)
        e_d = (Fl.double() * Fl.double()).mean(0)
        e_sorted, _ = e_d.sort(descending=True)
        e_tot = float(e_d.sum())
        topk_shares = {k: round(float(e_sorted[:k].sum() / e_tot), 6) for k in (1, 2, 4, 10)}
        sig_sorted = sig_l.sort(descending=True).values
        amp_ratio_max_median = round(float(sig_sorted[0] / sig_sorted[len(sig_sorted) // 2]), 2)

        # урон по каналам: share_topK
        dmg_d = (dH.double() * dH.double()).mean(0)   # (D,)
        dmg_sorted, _ = dmg_d.sort(descending=True)
        dmg_tot = float(dmg_d.sum())
        dmg_topk = {k: round(float(dmg_sorted[:k].sum() / dmg_tot), 6) for k in (1, 2, 4, 10)}

        # per-channel относительный урон ρ_d = rowmean(‖Δh_d‖)/σ_d
        rho_d = (dH.double().abs().mean(0) / sig_l.clamp_min(1e-8))
        # Spearman(ρ_d, σ_l) по каналам (механизм: тихие vs громкие)
        rho_rank, sig_rank = sstats.spearmanr(rho_d.numpy(), sig_l.numpy())

        m7[str(l)] = {
            "rel_raw_median": round(rel_raw, 6),
            "rel_whitened_median": round(rel_whit, 6),
            "whitening_gain": round(gain, 4) if gain is not None else None,
            "fp_energy_topk_share": topk_shares,
            "fp_sigma_max_over_median": amp_ratio_max_median,
            "damage_topk_share": dmg_topk,
            "spearman_rel_damage_vs_channel_amp": round(float(rho_rank), 4),
            "spearman_p": float(sig_rank),
        }
        if l % 6 == 0 or l == 24:
            _log(f"M7 слой {l}: rel_raw={rel_raw:.6f} rel_whit={rel_whit:.6f} gain={m7[str(l)]['whitening_gain']} "
                 f"top4_energy={topk_shares[4]} top4_damage={dmg_topk[4]} "
                 f"spearman(ρ_d,σ_d)={m7[str(l)]['spearman_rel_damage_vs_channel_amp']}")
        del Fw, Qw
    res["M7_whitened"] = m7
    tio_stage("m7_done")

    # ---------------- M8: logit-lens по слоям ----------------
    # z_l = RMS(h_l)·norm_w @ E_F^T (l=1..23), z_24 = h_24 @ E_F^T
    m8 = {}

    def layer_jsd_kld(Frows: torch.Tensor, Qrows: torch.Tensor, use_rms_norm: bool):
        """Frows/Qrows (n, D) => mean KLD(Q||F), mean JSD, rank FP-top1 в Q (top-200),
        top-1 agreement. ПОЛНЫЙ vocab за блок строк (log_softmax по всему словарю —
        чанкование vocab ломало бы нормировку, проверено само-аудитом 15.12)."""
        if use_rms_norm:
            Frows = (rms_normalize(Frows.double(), eps=1e-6) * norm_w.double()).float()
            Qrows = (rms_normalize(Qrows.double(), eps=1e-6) * norm_w.double()).float()
        n_r = Frows.shape[0]
        kld_acc = torch.zeros(n_r)
        jsd_acc = torch.zeros(n_r)
        fp_top1 = torch.zeros(n_r, dtype=torch.long)
        q_top1 = torch.zeros(n_r, dtype=torch.long)
        rank_fp_in_q = torch.full((n_r,), 201, dtype=torch.long)
        BL = 256
        for i in range(0, n_r, BL):
            Fb = Frows[i:i + BL]
            Qb = Qrows[i:i + BL]
            zF = Fb @ EF.T                       # (BL, V) fp32 = 256MB транзиент
            zQ = Qb @ EF.T
            lpF = torch.log_softmax(zF, dim=-1)
            lpQ = torch.log_softmax(zQ, dim=-1)
            pF = torch.exp(lpF)
            pQ = torch.exp(lpQ)
            lm = torch.logaddexp(lpF, lpQ) - math.log(2.0)
            kld_acc[i:i + BL] = (pQ * (lpQ - lpF)).sum(1)
            jsd_acc[i:i + BL] = 0.5 * (pF * (lpF - lm) + pQ * (lpQ - lm)).sum(1)
            tpF = torch.topk(lpF, k=200, dim=1)
            tpQ = torch.topk(lpQ, k=200, dim=1)
            fp_top1[i:i + BL] = tpF.indices[:, 0]
            q_top1[i:i + BL] = tpQ.indices[:, 0]
            eq = tpQ.indices == fp_top1[i:i + BL].unsqueeze(1)
            found = eq.any(1)
            b = fp_top1[i:i + BL].shape[0]
            rank_fp_in_q[i:i + BL] = torch.where(
                found, eq.float().argmax(1) + 1, torch.full((b,), 201.0)).long()
            del zF, zQ, lpF, lpQ, pF, pQ, lm, tpF, tpQ, eq, found
        agree1 = float((fp_top1 == q_top1).double().mean())
        return {
            "kld_q_on_f_mean_nat": round(float(kld_acc.mean()), 6),
            "jsd_mean_nat": round(float(jsd_acc.mean()), 6),
            "rank_fp_top1_in_q_top200_median": int(np.median(rank_fp_in_q.numpy())),
            "share_fp_top1_not_in_q_top200": round(float((rank_fp_in_q > 200).double().mean()), 6),
            "top1_agreement": round(agree1, 4),
        }

    for l in list(range(1, 24)) + [24]:
        use_rms = (l < 24)
        _log(f"M8 слой {l} ({'RMS-lens' if use_rms else 'postnorm readout'})...")
        m8[str(l)] = layer_jsd_kld(F[l], Q[l], use_rms_norm=use_rms)
        _log(f"M8 слой {l}: KLD(Q||F)={m8[str(l)]['kld_q_on_f_mean_nat']} nat "
             f"JSD={m8[str(l)]['jsd_mean_nat']} nat rank_fp_in_q_med="
             f"{m8[str(l)]['rank_fp_top1_in_q_top200_median']} agree1={m8[str(l)]['top1_agreement']}")
    res["M8_logit_lens"] = m8
    tio_stage("m8_done")

    # ---------------- ИТОГ: «зряча ли метрика» ----------------
    gains = [m7[str(l)]["whitening_gain"] for l in range(25) if m7[str(l)]["whitening_gain"] is not None]
    verdict = {
        "doc_prediction": "raw <5% -> whitened 40–60% (gain ~8–12×)",
        "max_whitening_gain": round(max(gains), 4),
        "median_whitening_gain": round(float(np.median(gains)), 4),
        "raw_damage_range": [round(min(m7[str(l)]["rel_raw_median"] for l in range(25)), 6),
                             round(max(m7[str(l)]["rel_raw_median"] for l in range(25)), 6)],
        "whitened_damage_range": [round(min(m7[str(l)]["rel_whitened_median"] for l in range(25)), 6),
                                  round(max(m7[str(l)]["rel_whitened_median"] for l in range(25)), 6)],
        "mechanism_note": ("spearman_rel_damage_vs_channel_amp ≈ 0 => урон амплитудно-"
                           "пропорциональный (Δh_d ≈ c·σ_d) => отбеливание не меняет "
                           "относительный урон (gain≈1); механизм доку (урон в тихих "
                           "каналах) подтверждается только при strongly negative ρ"),
        "logit_lens_deepest_jsd_layer": max(m8, key=lambda k: m8[k]["jsd_mean_nat"]),
        "logit_lens_deepest_kld_layer": max(m8, key=lambda k: m8[k]["kld_q_on_f_mean_nat"]),
    }
    res["verdict"] = verdict
    _log(f"VERDICT: max gain={verdict['max_whitening_gain']} median={verdict['median_whitening_gain']} "
         f"(доку: 8–12×); raw range={verdict['raw_damage_range']}")

    res["finished_at"] = datetime.now(timezone.utc).isoformat()
    res["duration_s"] = round(time.time() - _t0, 1)
    res["status"] = "ok"
    res["peak_rss_gb"] = round(rss_gb(), 2)
    res["device"] = "cpu"
    # G7-полнота: git_commit + pin_sha256 (прецедент universal patch 15.12)
    import subprocess
    res["git_commit"] = subprocess.run(
        ["git", "-C", "/home/survivor/work/prism", "rev-parse", "HEAD"],
        capture_output=True, text=True).stdout.strip()
    res["pin_sha256"] = sha256_file(
        "/home/survivor/work/prism/data/calib_pins/wiki__Qwen_Qwen3.5_0.8B__n512__min1__max256__plain.json")

    out_path = OUT_SMOKE if A.sub < N_SUB else OUT_FULL
    out_path.parent.mkdir(parents=True, exist_ok=True)
    from tools.artifact_io import dump_json_atomic
    dump_json_atomic(res, str(out_path), indent=1)
    _log(f"артефакт {out_path}")
    if TIO is not None:
        try:
            TIO.log({"max_whitening_gain": verdict["max_whitening_gain"], "status": "ok"},
                    step=int(time.time() - _t0))
            TIO.finish()
        except Exception as E:
            _log(f"trackio finish: {E}")
    _log("CAND3_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
