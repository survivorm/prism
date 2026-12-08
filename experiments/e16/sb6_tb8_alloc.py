#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""exp128 — TB8: аллокация бит по каналам embedding-матрицы (readout-канал, disk-only стор).

Спека: docs/TZ_E16S_SB6_TB8.md (r11, ТЗ-луп закрыт кругом 9 PASS). Исполняемые правила
(правило 10 — самообъясняющий claim дублируется в артефакте):
  Q-A  Spearman(score_b, damage_b) по 64 блокам; решающий CI Fisher-z Бонферрони (k=6 пар,
       z=2.865): ИНВЕРСИЯ ρ_UCB<−0.5; YES ρ_LCB>0.5; NO ρ_UCB<0.5; иначе UNANSWERABLE.
  Q-B  точный perm на q=1/4: метки {C5map} ∪ {20 свежих перемаранок C5}, ранг r по D
       (1=лучший; tie-break лексикографический по имени метки). r=1 YES, r=21 NEGATIVE,
       r=2 WEAK-YES, r=20 WEAK-NEG, r∈[3,19] UNANSWERABLE; p=1/21, α_семьи=4/21.
  Gate C0/C0′ (на каждый канал РАЗДЕЛЬНО): Δ_X = adv_C5−adv_X ≥ 1.82 (безразмерно) И
       нижняя граница двустороннего paired-bootstrap 95% CI (по докам, 10^4, seed 20261208,
       med/sd пересчитываются ВНУТРИ ресемпла) Δ_X > 0. Fail ⇒ Q-B и Q-C-решение = DESCRIPTIVE.
  Q-C  Парето (cost_стены_канала_целиком, D); дешёвый класс < 446 с (пре-рег константа);
       ΔD = D(самого дешёвого Парето-пункта) − D(лучшего по D) ≥ 0; достаточен ⇔
       ΔD ≤ 1.645·SE_paired (ТЕ ЖЕ индексы ресемпла, что и в гейте C0).
Единица: 64 блока E по 3880 строк (assert 64×3880=248320); q=1/4 → 16 блоков @4bit,
остальные @2bit (2.5 бита). Main-страта 1/4 позиций (t%4==0) × 512 доков; C4-ранг —
1/8-страта (t%8==0): база «всё 2-bit» + 64 восстановления блока b в 4-bit = 65 проходов
(«61+база=62» в §3 — механический остаток снятой r2-сетки 61×4096; решающее правило
Q-A «по 64 блокам» не менялось — журнал TZ r12).
Гейты до чисел ответа: G-a KL(fp,fp)<1e-20; G-blocks (побитовое равенство сборки и
поколочного fake_quant + row-independence); G-shuffle (21 различных sha топ-16-множеств,
мультимножество скора = C5); G-C5-identity |C5_0−Σ_t‖ΔE_0 h_t‖²/T|/direct<1e-9 (f64);
G-nan/G-hist. Операционные (правило 11d): O1 Σ симметрична ровно ПОСЛЕ явной
симметризации (до — 7.1e-15, замер smoke r1: matmul симметричен лишь с точностью
порядка суммирования); O2 Σ^½·Σ^½=Σ;
O3 тождество adv_C5−adv_X=(D_X−D_C5)/sd (ловит переворот знака); O4 инвариантность
мультимножества C5 к перестановке; O5 min eig(Σ) ≥ −1e-6 (PSD).
Σ = (1/T)Σ_t h_t h_tᵀ по ВСЕМ позициям стора (§3 «stored h_F»), f64-аккумуляция/eigh.
Механика: CPU 8 потоков, стор read-only; KL определения линии (fp64-softmax, полный V);
D = среднее по документам от per-doc средних nat/поз. --smoke: 32 доки/5 shuffle/boot 200,
артефакт в /tmp (механика, НЕ результат).
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from e16s_sb1 import readout_logits                        # noqa: E402  определения линии
from e16s_sb2_extract import fake_quant                    # noqa: E402  тот квантайзер
from sb6_track import Trackio, provenance, write_artifact  # noqa: E402

STORE = "/data/e16s_sb2/sb2_store_b4.pt"
RUN = "exp128_tb8_alloc_r2"
ART = os.path.join(REPO, "results", "E16s", "exp128_sb6_tb8_alloc_r2.json")
LOG_BASE = os.path.join(REPO, "logs", "E16s", "sb6_tb8_alloc_r2")
LOG = LOG_BASE + ".log"

N_BLK, BLK, HID, V = 64, 3880, 1024, 248320
TOPN = 16
SEED = 20261208
NBOOT = 10_000
CH = 64
GATE_PT = 1.82
Z_DEC, Z_DESC = 2.865, 1.959964
Q_C_MULT = 1.645
CHEAP_S = 446.0
P_EXACT = 1.0 / 21.0
ALPHA_FAM = 4.0 / 21.0
LR_TABLE = {"1.86": 0.5, "2.81": 0.8, "3.74": 0.95}
LR_PRE_REG = 3.05


def logline(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def kl_shared(z_c: torch.Tensor, logpf: torch.Tensor) -> np.ndarray:
    p = torch.softmax(z_c.double(), dim=-1)
    m = p > 0
    kl = (p * (p.log().masked_fill(~m, 0.0) - logpf)).sum(1)
    return kl.cpu().numpy()


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def fisher_ci_z(r: float, k: int, zq: float) -> tuple[float, float]:
    if not np.isfinite(r) or abs(r) >= 1.0 or k <= 3:
        return (float("nan"), float("nan"))
    se = 1.0 / math.sqrt(k - 3)
    zz = math.atanh(r)
    return (math.tanh(zz - zq * se), math.tanh(zz + zq * se))


def p_rank_exact(delta: float, rk: int, n_null: int = 20) -> float:
    """Точная квадратура согласованной модели: alt~N(δ,1), n_null шахт ~N(0,1),
    ранг = 1 + #(шахт выше alt). Пре-рег LR/мощность получены этой квадратурой."""
    from scipy.integrate import quad
    from scipy.stats import norm

    def f(x):
        cdf = float(norm.cdf(x))
        return float(norm.pdf(x - delta)) * math.comb(n_null, rk - 1) \
            * cdf ** (n_null - rk + 1) * (1.0 - cdf) ** (rk - 1)

    return float(quad(f, -12.0, 12.0, epsabs=1e-10)[0])


def p_rank_mc(delta: float, rk: int, n_null: int, nsim: int = 200_000,
              seed: int = 771) -> float:
    """P(rank=rk | alt) в согласованной модели: alt~N(δ,1), n_null шахт ~N(0,1)."""
    rr = np.random.default_rng(seed)
    alt = rr.normal(delta, 1.0, size=(nsim, 1))
    nul = rr.normal(0.0, 1.0, size=(nsim, n_null))
    rk_obs = (nul > alt).sum(1) + 1
    return float((rk_obs == rk).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    smoke = args.smoke
    global LOG
    LOG = LOG_BASE + ("_smoke.log" if smoke else ".log")
    art_path = "/tmp/exp128_sb6_tb8_alloc_smoke.json" if smoke else ART
    n_shuf = 5 if smoke else 20
    n_boot = 200 if smoke else NBOOT

    t0 = time.time()
    prov = provenance(os.path.abspath(__file__))
    tk = Trackio(RUN if not smoke else RUN + "_smoke",
                 {"device": "cpu", "model": "disk-only (store)", "revision": "r1",
                  "store": STORE, "script_sha": prov["script_sha"],
                  "git_commit": prov["git_commit"], "seed": SEED, "smoke": smoke,
                  "n_boot": n_boot, "threads": 8})
    finished = False

    def finish(status: str, extra: dict | None = None) -> None:
        nonlocal finished
        if not finished:
            finished = True
            try:
                tk.finish(extra or {}, status=status)
            except Exception as exc:                        # noqa: BLE001
                logline(f"trackio finish fail: {exc}")

    status = "crash"
    gate_fail: list[str] = []
    try:
        torch.set_num_threads(8)
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        logline(f"start smoke={smoke} sha={prov['script_sha'][:10]} "
                f"commit={prov['git_commit'][:8]}")

        # ---------------- load ----------------
        tk.stage("load")
        st = torch.load(STORE, map_location="cpu", mmap=True, weights_only=False)
        E = st["E_F"].float()
        hF = st["h_F"]
        T_d = np.asarray(st["T_d"], dtype=np.int64)
        assert tuple(E.shape) == (V, HID), f"E {tuple(E.shape)} != ({V},{HID})"
        assert N_BLK * BLK == V
        rows = T_d - 2
        n_docs = int(T_d.size)
        if smoke:
            n_docs = 32
            rows = rows[:n_docs]
            hF = hF[: int(rows.sum())]
        pos_total = int(rows.sum())
        starts = np.concatenate([[0], np.cumsum(rows[:-1])])
        doc_of = np.repeat(np.arange(n_docs), rows)
        in_doc = np.arange(pos_total) - starts[doc_of]
        idx_main = np.nonzero(in_doc % 4 == 0)[0]
        idx_c4 = np.nonzero(in_doc % 8 == 0)[0]
        logline(f"store OK docs={n_docs} rows={pos_total} main={idx_main.size} "
                f"c4={idx_c4.size}")

        # ---------------- Σ по ВСЕМ позициям (f64) + O1/O2/O5 ----------------
        tk.stage("sigma")
        tb = time.time()
        h64 = hF.double()
        SIG = (h64.T @ h64) / float(h64.shape[0])
        del h64
        # matmul симметричен лишь с точностью порядка суммирования (замер smoke r1:
        # max|Σ−Σᵀ|=7.1e-15 при единицах ~1e1); явная симметризация — единственная
        # реализация, для которой O1 «ровно 0» — корректный пре-рег ответ
        o1_pre = float((SIG - SIG.T).abs().max().item())
        SIG = (SIG + SIG.T) * 0.5
        o1 = float((SIG - SIG.T).abs().max().item())
        ev, U = torch.linalg.eigh(SIG)
        min_ev = float(ev.min().item())
        ev = ev.clamp_min(0.0)
        S_half = (U * ev.sqrt()) @ U.T
        o2 = float((S_half @ S_half - SIG).abs().max().item()) / float(SIG.abs().max().item())
        t_sigma = round(time.time() - tb, 1)
        if o1 != 0.0:
            gate_fail.append(f"O1: Σ несимметрична после симметризации max|Δ|={o1:.3e}")
        if o2 > 1e-8:
            gate_fail.append(f"O2: Σ^½·Σ^½ != Σ rel={o2:.3e} > 1e-8")
        if min_ev < -1e-6:
            gate_fail.append(f"O5: min eig(Σ)={min_ev:.3e} < −1e-6 (не PSD)")
        logline(f"Σ wall={t_sigma}s O1={o1:.1e}(pre {o1_pre:.1e}) O2={o2:.1e} "
                f"min_eig={min_ev:.3e}")

        # ---------------- каналы: каждый — своей стеной (цена = свой замер) ----------
        tk.stage("channels")

        def ch_c0():
            tb_ = time.time()
            v = np.array([float(E[b * BLK:(b + 1) * BLK].double().pow(2).sum().sqrt())
                          for b in range(N_BLK)])
            return v, round(time.time() - tb_, 1)

        def ch_de():
            tb_ = time.time()
            de = fake_quant(E, 4, 128) - E
            return de, round(time.time() - tb_, 1)

        def ch_norms(de):
            tb_ = time.time()
            n2 = np.array([float(de[b * BLK:(b + 1) * BLK].double().pow(2).sum().sqrt())
                           for b in range(N_BLK)])
            return n2, round(time.time() - tb_, 1)

        def ch_kappa(de):
            tb_ = time.time()
            v = np.empty(N_BLK)
            for b in range(N_BLK):
                Db = de[b * BLK:(b + 1) * BLK].double()
                w = torch.linalg.eigvalsh(Db.T @ Db).flip(0).clamp_min(0.0)
                tot = float(w.sum())
                v[b] = float(w[:32].sum()) / tot if tot > 0 else 0.0
            return v, round(time.time() - tb_, 1)

        def ch_c5(de):
            tb_ = time.time()
            v = np.empty(N_BLK)
            for b in range(N_BLK):
                M = de[b * BLK:(b + 1) * BLK].double() @ S_half
                v[b] = float((M * M).sum())
            return v, round(time.time() - tb_, 1)

        c0, wall_c0 = ch_c0()
        dE, wall_de = ch_de()
        c2, wall_c2 = ch_norms(dE)                       # C2 = ‖ΔE_b‖_F (стена: квант+нормы)
        c0p = c2 / c0                                    # C0′ — та же dE, доля (своя цена ≤ c2)
        c3, wall_c3 = ch_kappa(dE)
        c5, wall_c5core = ch_c5(dE)
        wall_c5 = round(wall_c5core + t_sigma + wall_de, 1)   # канал C5 целиком: Σ+eigh+ΔE+след
        # G-C5-identity: direct для блока 0 (f64)
        tb = time.time()
        Db0 = dE[:BLK].double()
        direct = 0.0
        h64b = hF.double()
        for i0 in range(0, h64b.shape[0], 1024):
            direct += float(((h64b[i0:i0 + 1024] @ Db0.T) ** 2).sum())
        direct /= float(h64b.shape[0])
        del h64b
        g_ident = abs(c5[0] - direct) / direct
        if g_ident >= 1e-9:
            gate_fail.append(f"G-C5-identity: rel={g_ident:.3e} ≥ 1e-9")
        logline(f"G-C5-identity rel={g_ident:.3e}; стены: c0={wall_c0}s de={wall_de}s "
                f"c2={wall_c2}s c3={wall_c3}s c5={wall_c5}s")

        # C1 = usage(argmax z_fp на main-страте) × ‖E_b‖; fp-проход даёт и G-a
        tk.stage("c1_usage")
        tb = time.time()
        usage = np.zeros(N_BLK)
        g_a = 0.0
        done = 0
        while done < idx_main.size:
            hi = min(idx_main.size, done + CH)
            hC = hF[idx_main[done:hi]].float().contiguous()
            zF = readout_logits(hC, E)
            logpf = torch.softmax(zF.double(), dim=-1).clamp_min(1e-30).log()
            if done == 0:
                g_a = float(np.max(np.abs(kl_shared(zF[:64], logpf[:64]))))
                if g_a != 0.0:
                    gate_fail.append(f"G-a: KL(fp,fp)={g_a:.3e} ≠ 0")
            for a_ in zF.argmax(1).numpy():
                blk = int(a_) // BLK
                assert blk < N_BLK
                usage[blk] += 1
            del zF, logpf
            done = hi
        wall_c1 = round(time.time() - tb, 1)
        c1 = usage * c0
        logline(f"G-a={g_a:.3e} usageΣ={usage.sum():.0f} C1 wall={wall_c1}s")

        # O4: мультимножество C5 инвариантно перестановке
        pt = np.random.default_rng(SEED).permutation(N_BLK)
        o4 = float(np.abs(np.sort(c5) - np.sort(c5[pt])).max())
        if o4 != 0.0:
            gate_fail.append(f"O4: sort(C5) не инвариантна Δ={o4:.1e}")

        # ---------------- метки/аллокации ----------------
        def top16(score: np.ndarray, tie: np.ndarray | None = None) -> frozenset:
            order = sorted(range(N_BLK),
                           key=lambda b: (-float(score[b]),
                                          -float(tie[b]) if tie is not None else 0.0, b))
            return frozenset(order[:TOPN])

        labels: dict[str, frozenset] = {}
        rng = np.random.default_rng(SEED)
        shuf_names = []
        for i in range(n_shuf):
            s = c5[rng.permutation(N_BLK)]
            assert sorted(s.tolist()) == sorted(c5.tolist()), "мультимножество shuffle != C5"
            nm = f"shuf{i:02d}"
            labels[nm] = top16(s)
            shuf_names.append(nm)
        labels["C5map"] = top16(c5)
        labels["C0map"] = top16(c0)
        labels["C0pmap"] = top16(c0p)
        labels["C1map"] = top16(c1)
        labels["C2map"] = top16(c2)
        r5v = np.argsort(np.argsort(-c5)).astype(float) / (N_BLK - 1)
        r1v = np.argsort(np.argsort(-c1)).astype(float) / (N_BLK - 1)
        labels["MERGE"] = top16(r5v + r1v, tie=c5)
        for j in range(3):
            rr_ = np.random.default_rng(SEED + 500 + j)
            labels[f"S0b{j}"] = frozenset(int(x) for x in rr_.choice(N_BLK, TOPN, replace=False))
        rr_ = np.random.default_rng(SEED + 900)
        mass = (c0 ** 2) / float((c0 ** 2).sum())        # S0d: p ∝ mass (α=1)
        labels["S0d"] = frozenset(int(x) for x in rr_.choice(N_BLK, TOPN, replace=False, p=mass))
        perm_keys = ["C5map"] + shuf_names
        shas = [hashlib.sha256(",".join(str(x) for x in sorted(labels[k])).encode())
                .hexdigest() for k in perm_keys]
        if len(set(shas)) != len(perm_keys):
            gate_fail.append(f"G-shuffle: топ-16 множеств {len(set(shas))}/{len(perm_keys)}")
        logline(f"меток {len(labels)}; perm-множеств {len(set(shas))}/{len(perm_keys)} различны")

        # ---------------- D-проходы ----------------
        def pass_D(Ep: torch.Tensor, idx: np.ndarray) -> np.ndarray:
            per_pos = np.zeros(idx.size, dtype=np.float64)
            done = 0
            while done < idx.size:
                hi = min(idx.size, done + CH)
                hC = hF[idx[done:hi]].float().contiguous()
                zF = readout_logits(hC, E)
                logpf = torch.softmax(zF.double(), dim=-1).clamp_min(1e-30).log()
                z = readout_logits(hC, Ep)
                per_pos[done:hi] = kl_shared(z, logpf)
                del zF, logpf, z
                done = hi
            d_ = doc_of[idx]
            cnt = np.bincount(d_, minlength=n_docs)
            pres = np.nonzero(cnt)[0]
            sums = np.bincount(d_, weights=per_pos, minlength=n_docs)
            return (sums[pres] / cnt[pres]).astype(np.float64)

        def quant_alloc(sel: frozenset) -> torch.Tensor:
            parts = [fake_quant(E[b * BLK:(b + 1) * BLK], 4 if b in sel else 2, 128)
                     for b in range(N_BLK)]
            Ep = torch.cat(parts, dim=0)
            del parts
            assert Ep.shape == E.shape
            return Ep

        # G-blocks: сборка == поколочный квант; row-independence квантайзера
        sel_t = labels["C5map"]
        Ep_t = quant_alloc(sel_t)
        ok_bits = all(torch.equal(Ep_t[b * BLK:(b + 1) * BLK],
                                  fake_quant(E[b * BLK:(b + 1) * BLK],
                                             4 if b in sel_t else 2, 128))
                      for b in range(N_BLK))
        row_ind = torch.equal(fake_quant(E, 4, 128)[2 * BLK:3 * BLK],
                              fake_quant(E[2 * BLK:3 * BLK], 4, 128))
        if not ok_bits or not row_ind:
            gate_fail.append(f"G-blocks: bits={ok_bits} row_indep={row_ind}")
        del Ep_t

        D: dict[str, np.ndarray] = {}
        wallp: dict[str, float] = {}

        def run_pass(nm: str, Ep: torch.Tensor) -> None:
            tb_ = time.time()
            D[nm] = pass_D(Ep, idx_main)
            wallp[nm] = round(time.time() - tb_, 1)
            if not np.all(np.isfinite(D[nm])):
                gate_fail.append(f"G-nan: {nm}")
            tk.point({"stage": f"pass_{nm}", "stage_s": round(tk.t(), 1),
                      "D": float(D[nm].mean())})
            logline(f"pass {nm}: D={float(D[nm].mean()):.6f} wall={wallp[nm]:.0f}s")

        tk.stage("pilot")
        run_pass("S0a", fake_quant(E, 3, 128))
        run_pass("S0b0", quant_alloc(labels["S0b0"]))
        run_pass("C5map", quant_alloc(labels["C5map"]))
        run_pass("S0b1", quant_alloc(labels["S0b1"]))
        pilot_s = round(time.time() - t0, 1)
        logline(f"PILOT {pilot_s}s; цены pass'ов {list(wallp.values())}")

        tk.stage("main_passes")
        for nm in shuf_names:
            run_pass(nm, quant_alloc(labels[nm]))
        for nm in ("S0b2", "S0d", "C0map", "C0pmap", "C1map", "C2map", "MERGE"):
            run_pass(nm, quant_alloc(labels[nm]))

        # ---------------- C4-ранг (1/8-страта, 65 проходов) ----------------
        tk.stage("c4_rank")
        tb = time.time()
        d_base = pass_D(quant_alloc(frozenset()), idx_c4)
        dmg = np.zeros(N_BLK)
        for b in range(N_BLK):
            dd = pass_D(quant_alloc(frozenset({b})), idx_c4)
            dmg[b] = float((d_base - dd).mean())
        wall_c4 = round(time.time() - tb, 1)
        logline(f"C4: base={float(d_base.mean()):.6f} wall={wall_c4}s "
                f"pos_damage={float(dmg[dmg > 0].sum()):.5f}")
        labels["C4greedy"] = top16(dmg)
        run_pass("C4greedy", quant_alloc(labels["C4greedy"]))

        # ---------------- Q-A ----------------
        tk.stage("analysis")
        channels = {"C0": c0, "C0p": c0p, "C1": c1, "C2": c2, "C3": c3, "C5": c5}
        qa: dict[str, dict] = {}
        for nm, sc in channels.items():
            r = spearman(sc, dmg)
            lcb, ucb = fisher_ci_z(r, N_BLK, Z_DEC)
            if ucb < -0.5:
                verdict = "INVERSION"
            elif lcb > 0.5:
                verdict = "YES"
            elif ucb < 0.5:
                verdict = "NO"
            else:
                verdict = "UNANSWERABLE"
            qa[nm] = {"rho": r, "ci_decisive": [lcb, ucb],
                      "ci_desc95": list(fisher_ci_z(r, N_BLK, Z_DESC)),
                      "verdict": verdict}
            logline(f"Q-A {nm}: ρ={r:.4f} решающий[{lcb:.3f},{ucb:.3f}] => {verdict}")

        # ---------------- Q-B ----------------
        perm_labels = perm_keys
        dvals = np.array([float(D[nm].mean()) for nm in perm_labels])
        order_lb = sorted(range(len(perm_labels)), key=lambda i: (dvals[i], perm_labels[i]))
        rank_map = 1 + order_lb.index(0)
        med_shuf = float(np.median(dvals[1:]))
        sd_shuf = float(np.std(dvals[1:], ddof=1))
        d_obs = (med_shuf - dvals[0]) / sd_shuf
        n_lbl = len(perm_labels)
        qb_branch = ("ANSWER_YES" if rank_map == 1 else
                     "ANSWER_NEGATIVE" if rank_map == n_lbl else
                     "WEAK-YES" if rank_map == 2 else
                     "WEAK-NEG" if rank_map == n_lbl - 1 else
                     "UNANSWERABLE")
        lr_pub = None
        if qb_branch == "WEAK-YES":
            p_ex = p_rank_exact(d_obs, 2, n_lbl - 1)
            p_mc = p_rank_mc(d_obs, 2, n_lbl - 1)
            lr_pub = {"target_rank": 2, "delta_obs": d_obs, "p_alt_exact": p_ex,
                      "p_alt_mc": p_mc, "p_null": P_EXACT, "LR": p_ex / P_EXACT,
                      "LR_mc_check": p_mc / P_EXACT, "pre_reg_LR_2p29sigma": LR_PRE_REG}
        elif qb_branch == "WEAK-NEG":
            # зеркало (r7-знак): LR(r=20|−Δ)=LR(r=2|+Δ), точность — та же квадратура
            p_ex = p_rank_exact(-d_obs, 2, n_lbl - 1)
            p_mc = p_rank_mc(-d_obs, 2, n_lbl - 1, seed=772)
            lr_pub = {"target_rank": n_lbl - 1, "delta_obs": d_obs, "p_alt_exact_mirror": p_ex,
                      "p_alt_mc_mirror": p_mc, "p_null": P_EXACT, "LR": p_ex / P_EXACT,
                      "LR_mc_check": p_mc / P_EXACT,
                      "mirror_note": "LR(r=20|−Δ)=LR(r=2|+Δ)"}
        logline(f"Q-B r(map)={rank_map}/{n_lbl} D_map={dvals[0]:.6f} med={med_shuf:.6f} "
                f"sd={sd_shuf:.6f} Δ_obs={d_obs:.2f}σ => {qb_branch}")

        # ---------------- paired-bootstrap: ОДИН пул индексов на гейты и Q-C ----------
        tk.stage("bootstrap")
        A_shuf = np.stack([np.asarray(D[nm]) for nm in shuf_names])
        A_c5 = np.asarray(D["C5map"])
        A_c0 = np.asarray(D["C0map"])
        A_c0p = np.asarray(D["C0pmap"])
        rb = np.random.default_rng(SEED)
        IDX = rb.integers(0, n_docs, size=(n_boot, n_docs), dtype=np.int32)
        dc0, dc0p = [], []
        for row in IDX:
            S = A_shuf[:, row].mean(1)
            sd_b = float(np.std(S, ddof=1))
            if sd_b <= 0:
                continue
            med_b = float(np.median(S))
            dc0.append((med_b - A_c5[row].mean()) / sd_b - (med_b - A_c0[row].mean()) / sd_b)
            dc0p.append((med_b - A_c5[row].mean()) / sd_b - (med_b - A_c0p[row].mean()) / sd_b)
        dc0 = np.array(dc0)
        dc0p = np.array(dc0p)
        adv5 = (med_shuf - dvals[0]) / sd_shuf
        adv_c0 = (med_shuf - float(D["C0map"].mean())) / sd_shuf
        adv_c0p = (med_shuf - float(D["C0pmap"].mean())) / sd_shuf
        d_c0 = adv5 - adv_c0
        d_c0p = adv5 - adv_c0p
        o3a = abs(d_c0 - (float(D["C0map"].mean()) - dvals[0]) / sd_shuf)
        if o3a > 1e-12:
            gate_fail.append(f"O3: тождество adv нарушено {o3a:.1e}")
        q_lo = float(np.quantile(dc0, 0.025)) if dc0.size else float("nan")
        qp_lo = float(np.quantile(dc0p, 0.025)) if dc0p.size else float("nan")
        g_c0 = bool(d_c0 >= GATE_PT and q_lo > 0.0)
        g_c0p = bool(d_c0p >= GATE_PT and qp_lo > 0.0)
        gates_pass = g_c0 and g_c0p
        logline(f"Gate C0 Δ={d_c0:.3f} lo={q_lo:.3f} => {g_c0} | "
                f"C0′ Δ={d_c0p:.3f} lo={qp_lo:.3f} => {g_c0p}")

        # ---------------- Q-C ----------------
        cost = {"C0map": wall_c0, "C0pmap": round(wall_de + wall_c2, 1), "C1map": wall_c1,
                "C2map": round(wall_de + wall_c2, 1), "C5map": wall_c5,
                "C4greedy": wall_c4, "MERGE": round(wall_c5 + wall_c1, 1),
                "S0a": 0.0, "S0d": 0.0, **{f"S0b{j}": 0.0 for j in range(3)},
                **{nm: wall_c5 for nm in shuf_names}}
        pts = sorted(({"label": nm, "cost_s": float(cost.get(nm, wall_c5)),
                       "D": float(D[nm].mean())} for nm in D),
                     key=lambda p: (p["cost_s"], p["D"]))
        front, dmin = [], float("inf")
        for p in pts:
            if p["D"] < dmin - 1e-15:
                front.append(p)
                dmin = p["D"]
        lab_b = min(pts, key=lambda p: p["D"])["label"]
        cheap_front = [p for p in front if p["cost_s"] < CHEAP_S]
        q_c: dict = {"pareto_front": front, "best_D_label": lab_b,
                     "best_D": float(D[lab_b].mean()), "cheap_bound_s": CHEAP_S,
                     "cheapest_pareto": None}
        if cheap_front:
            lab_c = min(cheap_front, key=lambda p: p["cost_s"])["label"]
            dd_vec = np.asarray(D[lab_c]) - np.asarray(D[lab_b])
            means = np.array([dd_vec[row].mean() for row in IDX])
            se_p = float(means.std(ddof=1))
            dD = float(D[lab_c].mean() - D[lab_b].mean())
            assert dD >= -1e-15, f"Q-C: ΔD<0 против построения ({dD:.3e})"
            q_c.update({"cheapest_pareto": lab_c, "delta_D": dD, "SE_paired": se_p,
                        "sufficient": bool(dD <= Q_C_MULT * se_p)})
        logline(f"Q-C front={len(front)} best={lab_b} cheap={q_c.get('cheapest_pareto')} "
                f"ΔD={q_c.get('delta_D')} SE={q_c.get('SE_paired')} "
                f"suff={q_c.get('sufficient')}")

        # ---------------- геометрия 7×7 ----------------
        keys = ["C0", "C0p", "C1", "C2", "C3", "C5", "dmg"]
        M = {**channels, "dmg": dmg}
        rk_mat = np.stack([np.argsort(np.argsort(M[k])).astype(float) for k in keys])
        rho = np.corrcoef(rk_mat)
        evg = np.linalg.eigvalsh(rho)[::-1]
        pc1 = float(evg[0] / evg.sum())
        ci_pairs = {}
        for i in range(7):
            for j in range(i + 1, 7):
                dec = (keys[j] == "dmg" and keys[i] != "dmg")
                ci_pairs[f"{keys[i]}|{keys[j]}"] = {
                    "rho": float(rho[i, j]),
                    "ci": list(fisher_ci_z(float(rho[i, j]), N_BLK, Z_DEC if dec else Z_DESC)),
                    "decisive": bool(dec)}
        jac = []
        jm = ("C0map", "C1map", "C2map", "C5map", "C4greedy")
        for i, a_nm in enumerate(jm):
            for b_nm in jm[i + 1:]:
                jac.append({"pair": f"{a_nm}|{b_nm}",
                            "jaccard": float(len(labels[a_nm] & labels[b_nm])
                                             / len(labels[a_nm] | labels[b_nm]))})

        verified = not gate_fail
        qb_status = qb_branch if verified else "NOT_VERIFIED"
        if not verified:
            qc_status = "NOT_VERIFIED"
        elif not gates_pass:
            qc_status = "DESCRIPTIVE"
        elif q_c.get("sufficient") is None:
            qc_status = "NO_CHEAP_FRONT"
        else:
            qc_status = "SUFFICIENT" if q_c.get("sufficient") else "NOT_SUFFICIENT"
        qc_decision_note = ("gate C0/C0′ fail ⇒ DESCRIPTIVE" if verified and not gates_pass
                            else "решение по правилу §1")

        tk.stage("artifact")
        obj = {
            "meta": {"exp": "exp128", "tz": "docs/TZ_E16S_SB6_TB8.md r11",
                     "script": os.path.relpath(os.path.abspath(__file__), REPO),
                     "script_sha": prov["script_sha"], "git_commit": prov["git_commit"],
                     "seed": SEED, "smoke": smoke, "n_docs": n_docs, "store": STORE,
                     "strata": {"main": "t%4==0", "c4": "t%8==0"},
                     "main_pos": int(idx_main.size), "c4_pos": int(idx_c4.size),
                     "n_shuf": n_shuf, "n_boot": int(dc0.size),
                     "wall_total_s": round(time.time() - t0, 1)},
            "gates": {"gate_fail": gate_fail, "G_a": g_a, "G_C5_identity_rel": g_ident,
                      "O1": o1, "O1_pre_sym": o1_pre, "O2": o2, "O3": o3a, "O4": o4, "min_eig_sigma": min_ev,
                      "G_shuffle_unique": [len(set(shas)), len(perm_keys)],
                      "G_blocks": [ok_bits, row_ind], "verified": verified},
            "claim": {
                "machine": "TB8 r1. D=mean_doc mean_pos KL(fp||E') на 1/4-страте. "
                           "Q-B: метки {C5map}+20 shuf(C5), ранг по D (1=лучший, tie-break "
                           "лекс. по имени), r=1 YES/21 NEG/2 WEAK-YES/20 WEAK-NEG/[3,19] "
                           "UNANSWERABLE, p=1/21, α_семьи=4/21. Гейт C0/C0′ РАЗДЕЛЬНО: "
                           "точка Δ≥1.82 (безразм.) И CI_lo(двусторонний 95%, paired по "
                           "докам, med/sd внутри ресемпла, 10^4, seed 20261208)>0; fail => "
                           "Q-B,Q-C DESCRIPTIVE. Q-A: Spearman по 64 блокам, решающий "
                           "Fisher z=2.865: INVERSION UCB<-0.5, YES LCB>0.5, NO UCB<0.5, "
                           "иначе UNANSWERABLE. Q-C: Парето (cost_стена_этого_прогона, D), "
                           "дешёвый класс <446с (пре-рег), ΔD=D(самого дешёвого Парето-"
                           "пункта)-D(лучшего по D)≥0, достаточен ⇔ ΔD≤1.645·SE_paired (тот "
                           "же пул индексов). C4: база всё-2bit + 64 восстановления блока "
                           "в 4bit на 1/8-страте (65 проходов; «62» §3 — остаток сетки "
                           "61×4096, правило Q-A не менялось). Σ по всем позициям стора, "
                           "f64. Числа — D-проходы и стены этого прогона.",
                "qa_verdicts": {k: v["verdict"] for k, v in qa.items()},
                "qb": qb_status, "qc": qc_status,
                "gates_c0": {"C0": g_c0, "C0p": g_c0p},
                "qc_note": qc_decision_note,
            },
            "qa": qa,
            "qb": {"labels": perm_labels, "D": [float(x) for x in dvals],
                   "rank_map": rank_map, "p_exact": P_EXACT, "alpha_family": ALPHA_FAM,
                   "med_shuf": med_shuf, "sd_shuf": sd_shuf, "delta_obs_sigma": d_obs,
                   "power_prereg": LR_TABLE, "lr_publish": lr_pub, "branch": qb_branch},
            "gate_c0": {"adv": {"C5": adv5, "C0": adv_c0, "C0p": adv_c0p},
                        "delta": {"C0": d_c0, "C0p": d_c0p},
                        "ci_lo_95": {"C0": q_lo, "C0p": qp_lo},
                        "n_boot": int(dc0.size), "pass": {"C0": g_c0, "C0p": g_c0p}},
            "qc": q_c,
            "geometry": {"channels": keys, "rho": [[float(x) for x in row] for row in rho],
                         "ci": ci_pairs, "pc1_share": pc1, "jaccard_top16": jac},
            "scores": {k: [float(x) for x in v] for k, v in channels.items()},
            "c1_usage": [float(x) for x in usage],
            "c4": {"dmg": [float(x) for x in dmg], "base_D": float(d_base.mean()),
                   "wall_s": wall_c4, "n_pass": 65},
            "alloc": {k: sorted(int(x) for x in v) for k, v in labels.items()},
            "D": {k: [float(x) for x in v] for k, v in D.items()},
            "D_mean": {k: float(v.mean()) for k, v in D.items()},
            "walls": {"pass_s": wallp, "fp_c1_s": wall_c1, "c0_s": wall_c0,
                      "de_s": wall_de, "c2_s": wall_c2, "c3_s": wall_c3, "c5_s": wall_c5,
                      "sigma_s": t_sigma, "c4_s": wall_c4, "pilot_s": pilot_s},
            "sigma_seed_3draw": float(np.std([float(D[f"S0b{j}"].mean())
                                              for j in range(3)], ddof=1)),
        }
        write_artifact(obj, art_path)
        logline(f"ARTEFACT {art_path} verified={verified} QB={qb_status} QC={qc_status} "
                f"wall={obj['meta']['wall_total_s']:.0f}s")
        status = "ok" if verified else "gates_failed"
        finish(status, {"QB": qb_status, "QC": qc_status})
        return 0 if verified else 2
    except Exception as exc:                                # noqa: BLE001
        import traceback
        logline(f"CRASH {type(exc).__name__}: {exc}")
        traceback.print_exc()
        finish("crash", {"error": str(exc)[:200]})
        status = "crash_done"
        raise
    finally:
        if status == "crash":
            finish("crash")


if __name__ == "__main__":
    sys.exit(main())
