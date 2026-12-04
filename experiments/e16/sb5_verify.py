#!/usr/bin/env python3
"""SB5 ORTHOGONAL VERIFICATION — независимые каналы проверки ПРИБORA (не гипотезы).

Каналы подобраны так, чтобы НЕ переиспользовать код машины: если мы оба неправы, расхождение
видно. Ответ каждого канала известен by-construction или по независимому источнику.

  A1 KLD через torch.nn.functional.kl_div        (публичные API, не лямбда машины)
  A2 KLD через чистый numpy fp64 со своим logsumexp (третья реализация той же формулы)
  A3 MC: E_{y~P_cand}[-log P_ref] на СЛУЧАЙНЫХ токенах == аналитическая CE?
         (ловит смещение словаря/позиций там, где аналитические каналы молчат)
  A4 инвариантность KLD к перестановке словаря + anti-контроль (переставлена только одна сторона)
  A4b anti-контроль сдвига позиции (тот самый off-by-one, который уже ловили)
  A5 disk-only база KLD с store, без единого форварда — пол для любых чисел машины
  B  within-doc ICC base-KLD + cluster-bootstrap-by-doc против position-bootstrap машины

Маркер: SB5_VERIFY_DONE / SB5_VERIFY_WARN.
Запуск: ./run_one.sh sb5_verif "python3 experiments/e16/sb5_verify.py --stage light --n-docs 8"
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))

import e16s_sb5 as SB5                   # noqa: E402
import prism_map as PM                   # noqa: E402

OUT = ROOT / "results" / "E16s"
LOG_LINES: list[str] = []
EPS_LOG = 1e-9


def log(s: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {s}"
    print(line, flush=True)
    LOG_LINES.append(line)


# ------------------------------------------------------------- независимые реализации KLD
def kld_torch(z_cand: torch.Tensor, z_ref: torch.Tensor) -> np.ndarray:
    """A1: KL(P_cand || P_ref) только через публичные API torch."""
    lc = torch.log_softmax(z_cand.double(), -1)
    lr = torch.log_softmax(z_ref.double(), -1)
    return F.kl_div(lr, lc.exp(), reduction="none", log_target=False).sum(-1).cpu().numpy()


def kld_numpy(z_cand: torch.Tensor, z_ref: torch.Tensor) -> np.ndarray:
    """A2: тот же функционал, третья реализация (numpy fp64, свой logsumexp)."""
    def lse(z: np.ndarray) -> np.ndarray:
        m = z.max(-1, keepdims=True)
        return (m[:, 0] + np.log(np.exp(z - m).sum(-1)))
    C = z_cand.double().numpy().astype(np.float64)
    R = z_ref.double().numpy().astype(np.float64)
    lc = C - lse(C)[:, None]
    lr = R - lse(R)[:, None]
    return (np.exp(lc) * (lc - lr)).sum(-1)


def kl_machine(z_cand: torch.Tensor, z_ref: torch.Tensor) -> np.ndarray:
    """Реализация машины (копия строки из sensitivity/analyze) — чтобы сверять, что
    расхождение каналов не появилось из-за того, что я «починил» формулу в свою пользу."""
    lf = torch.log_softmax(z_ref.double(), -1)
    lo = torch.log_softmax(z_cand.double(), -1)
    return (lo.exp() * (lo - lf)).sum(1).detach().cpu().numpy()


def mc_cross_entropy(z_cand: torch.Tensor, z_ref: torch.Tensor, per_row: int = 5000,
                     seed: int = 1234) -> tuple[float, float, float]:
    """A3: эмпирическая CE на токенах, СЭМПЛИРОВАННЫХ ИЗ P_cand, vs аналитической CE.

    По-строчный multinomial: y ~ P_cand(·|позиция j). Тогда
      E[-log P_ref(y)] = sum_v P_cand(v)*(-log P_ref(v)) = CE(P_cand, P_ref) = H(P_ref)+KLD.
    Если кандидат и референс не выровнены (сдвиг позиции или словаря), эмпирика расходится
    с аналитикой на величину порядка log V, а не на доли процента.

    ЛОВУШКА (поймана на деле, стоила прогона): multinomial по СПЛЮЩЕННОЙ [npos*V] матрице
    с remainder(V) даёт выборку из маргинального распределения по словарю, а не условного
    распределения позиции; её мат. ожидание = среднему -log P_ref по словарю (~11.2 nat),
    а не CE (~4.02) => тест кричит "827 sigma" при полностью верном выравнивании.

    Возвращает (ce_emp, ce_analytic, se_emp)."""
    g = torch.Generator().manual_seed(seed)
    pc = torch.softmax(z_cand.double(), -1)
    lr = torch.log_softmax(z_ref.double(), -1)
    ce_ana = float((pc * -lr).sum(-1).mean())
    idx = torch.multinomial(pc, per_row, replacement=True, generator=g)   # [npos, per_row]
    draws = -lr.gather(1, idx)
    ce_emp = float(draws.mean())
    se = float(draws.std() / math.sqrt(draws.numel()))
    return ce_emp, ce_ana, se


# ------------------------------------------------------------- лёгкая стадия (disk-only)
def stage_light(n_docs: int) -> int:
    fails: list[str] = []
    t0 = time.time()
    log(f"VERIFY light старт n_docs={n_docs} store={SB5.STORE3A}")
    st = SB5._load_store()
    lens = st["T_d"]
    ROWMIN = SB5.M.ROWMIN

    from transformers import AutoModelForCausalLM
    mF = AutoModelForCausalLM.from_pretrained(str(SB5.MODEL), dtype=torch.float32).eval()
    emb_F = mF.model.embed_tokens.weight.detach().float()
    del mF
    mQ = AutoModelForCausalLM.from_pretrained(str(SB5.MODEL), dtype=torch.float32).eval()
    SB5.quantize_model_(mQ, SB5.M.BITS)
    emb_Q = mQ.model.embed_tokens.weight.detach().float()
    del mQ
    rel_head = float((emb_Q - emb_F).norm() / emb_F.norm())
    log(f"head: rel||E_Q-E_F||_F/||E_F|| = {rel_head:.6f} (плотность повреждений head)")

    off = [0]
    for T in lens:
        off.append(off[-1] + (T - ROWMIN))

    per_doc: list[np.ndarray] = []
    doc_ids: list[int] = []
    for di in range(n_docs):
        npos = lens[di] - ROWMIN
        if npos <= 0:
            continue
        o = off[di]
        zQ = st["h_Q"][24][o:o + npos].float() @ emb_Q.T
        zF = st["h_F"][24][o:o + npos].float() @ emb_F.T
        a_m = kl_machine(zQ, zF)
        a1 = kld_torch(zQ, zF)
        a2 = kld_numpy(zQ, zF)
        d_m1 = float(np.abs(a_m - a1).max())
        d_12 = float(np.abs(a1 - a2).max())
        log(f"doc{di} n={npos} KLD_mean={a1.mean():.6f} |machine-A1|={d_m1:.2e} |A1-A2|={d_12:.2e}")
        if d_m1 > EPS_LOG:
            fails.append(f"A1 vs машина doc{di}: max|Δ|={d_m1:.2e}")
        if d_12 > 1e-9:
            fails.append(f"A1 vs A2 doc{di}: max|Δ|={d_12:.2e}")
        per_doc.append(a_m)
        doc_ids += [di] * len(a_m)

        if di == 0:
            ce_emp, ce_ana, se = mc_cross_entropy(zQ, zF)
            z = abs(ce_emp - ce_ana) / max(se, EPS_LOG)
            log(f"A3 doc0 MC CE={ce_emp:.5f}+-{se:.5f} vs analytic={ce_ana:.5f} -> {z:.2f} sigma")
            if z > 4.0:
                fails.append(f"A3 MC vs analytic разошлись на {z:.1f} sigma (выравнивание токенов?)")

            g = torch.Generator().manual_seed(7)
            perm = torch.randperm(zQ.shape[-1], generator=g)
            k_same = float(kld_torch(zQ[:, perm], zF[:, perm]).mean())
            k_break = float(kld_torch(zQ[:, perm], zF).mean())
            log(f"A4 perm(обе стороны)={k_same:.6f} (== {a1.mean():.6f}?) | perm(только cand)={k_break:.4f}")
            if abs(k_same - float(a1.mean())) > 1e-9:
                fails.append("A4 KLD не инвариантен к перестановке словаря")
            if k_break < 2.0:
                fails.append(f"A4 anti-контроль не сработал: {k_break:.3} (ожидался порядок log V)")

            if npos > 4:
                k_sh = float(kld_torch(zQ[1:], zF[:-1]).mean())
                log(f"A4b сдвиг на 1 позицию: KLD={k_sh:.4f} vs база {a1.mean():.4f}")
                if k_sh < 2.0 * float(a1.mean()):
                    fails.append(f"A4b off-by-one не детектируется ({k_sh:.3} < 2x базы)")

    base = np.concatenate(per_doc)
    log(f"A5 disk-only база: mean={base.mean():.4f} median={np.median(base):.4f} max={base.max():.4f} "
        f"n={base.size} (эталон 11:41: mean 0.4686 median 0.2250 max 6.3004, doc0)")
    if not (0.2 < base.mean() < 1.2):
        fails.append(f"A5 база вне разумного поля {base.mean():.4f}")

    # B: внутри-доковая корреляция и cluster-bootstrap.
    # r3 (STAT_REVIEW FATAL-2): ЭТА стадия мерит разрешение СРЕДНЕЙ base-KLD, а НЕ Δ_chord —
    # у плеча chord здесь нет данных (они в stage C, где теперь считается cluster-CI по D_oracle).
    # Cluster-ресемпл = выбор k доков С ВОЗВРАЩЕНИЕМ (между-доковая дисперсия участвует).
    icc = None
    ratio = None
    deff = None
    if len(per_doc) >= 4:
        means = np.array([g.mean() for g in per_doc])
        ns = np.array([len(g) for g in per_doc])
        k = len(per_doc)
        grand = base.mean()
        msb = float((ns * (means - grand) ** 2).sum() / (k - 1))
        msw = float(sum(((g - g.mean()) ** 2).sum() for g in per_doc) / (base.size - k))
        nbar = float(ns.mean())
        icc = (msb - msw) / (msb + (nbar - 1) * msw)
        rng = np.random.default_rng(0)
        pb = np.array([base[rng.integers(0, base.size, base.size)].mean() for _ in range(400)])
        # r3: РЕСЕМПЛ ДОКОВ С ВОЗВРАЩЕНИЕМ (k кластеров, не «все доки всегда»). Предыдущая
        # реализация брала ВСЕ ud каждый раз — фиксированный кластерный набор, дававший ложное
        # «кластерная проверка пройдена x0.94». Тот же код, что и в машине (SB5.boot_ci_cluster),
        # чтобы определения CI не разъезжались.
        lo_c, hi_c, est_c, nd = SB5.boot_ci_cluster([float(x) for x in base],
                                                    [0.0] * int(base.size), [int(x) for x in ns],
                                                    nboot=2000)
        cb_w = hi_c - lo_c
        w_p = float(np.percentile(pb, 97.5) - np.percentile(pb, 2.5))
        w_c = float(cb_w)
        ratio = w_c / max(w_p, EPS_LOG)
        deff = float(1 + (nbar - 1) * max(icc, 0.0))       # implied design effect: n_eff = n/DE
        log(f"B ICC(base-KLD)={icc:+.4f} | ширина 95% CI СРЕДНЕЙ base: position={w_p:.6f} "
            f"cluster-by-doc={w_c:.6f} -> x{ratio:.2f} | DE=1+(nbar-1)ICC={deff:.2f} "
            f"(n_eff≈{base.size / max(deff, 1.0):.0f} из {base.size}) | k_docs={nd} | "
            f"МЕРИТ ТОЛЬКО base-mean")
        if ratio < 1.0:
            fails.append(f"B cluster-CI уже позиционного (x{ratio:.2f}) — ресемплинг не захватывает "
                         "между-доковую дисперсию, 'кластерная проверка' ничего не проверяет")
        # сверка с формулой DE: у корректного cluster-CI ширина ≈ позиционная × √DE (±грубость формулы)
        if deff > 1.2 and ratio < 1.1 and w_c < 0.8 * w_p * math.sqrt(deff):
            fails.append(f"B cluster-CI ({w_c:.4f}) заметно уже формулы DE (≈{w_p * math.sqrt(deff):.4f}) "
                         f"— кластерный ресемпл всё ещё слаб (ICC={icc:+.3f})")

    art = {"stage": "light", "script_sha": SB5.script_sha(), "n_docs": n_docs, "n_pos": int(base.size),
           "rel_head_embed": rel_head,
           "A5_disk_only": {"mean": float(base.mean()), "median": float(np.median(base)),
                            "max": float(base.max())},
           "B_icc": icc, "B_cluster_over_position_ci_width": ratio, "B_design_effect": deff,
           "B_ci_width_positional": w_p, "B_ci_width_cluster": w_c,
           "B_cluster_impl": "SB5.boot_ci_cluster, nboot=2000, k=8 (ресемпл доков с возвращением)",
           "B_per_doc_mean_base": [float(g.mean()) for g in per_doc],
           "B_ci_scope": "base-mean (не Дельта_chord: плеча chord в этой стадии нет; cluster-CI по D — stage C)",
           "fails": fails,
           "verdict": "VERIFY_LIGHT_OK" if not fails else "VERIFY_LIGHT_FAIL",
           "t_s": round(time.time() - t0, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "sb5_verify_light.json", "w") as f:
        json.dump(art, f, indent=1, ensure_ascii=False)
    for x in fails:
        log(f"  FAIL: {x}")
    log(f"verdict={art['verdict']} fails={len(fails)} t={art['t_s']}s")
    print("SB5_VERIFY_DONE" if not fails else "SB5_VERIFY_WARN")
    return 0 if not fails else 2


# ------------------------------------------------------------- стадия C: YES через РЕАЛЬНЫЙ хук
def stage_hookyes(n_docs: int) -> int:
    """Решающий контроль YES-достижимости: вмешательство, КОТОРОЕ ДЕЙСТВУЕТ ТЕМ ЖЕ механизмом,
    что и основной эксперимент (pre-hook на core.layers[l] -> hs[24] -> E -> KLD), прогоняется
    сквозь ЕЁ ЖЕ правило вердикта decide().

    Ответ известен by-construction: oracle = подставить точный fp32 h_F[l] в срез — это заведомо
    улучшающее вмешательство (иначе метрика бессмысленна). Значит decide обязан сказать YES.
    Если он говорит NO наarm'е, который через реальный хук улучшил KLD, — машина НЕ способен
    напечатать YES никогда, и SB5_RESTORE_NO по chord ничего не значит.

    null-плечо здесь — НАСТОЯЩИЙ distance-matched null (I+(W-I)Q), прогнанный через тот же хук
    и тот же форвард (не константа base+eps, как в sensitivity.dec_head).

    Ортогональность к sensitivity(): тот же forward-механизм, но ДРУГОЕ плечо (oracle вместо
    head-swap) и ДРУГОЕ null (реальная карта вместо константы). Расхождение с sensitivity видно.
    """
    fails: list[str] = []
    t0 = time.time()
    log(f"VERIFY hookyes старт n_docs={n_docs}")
    from transformers import AutoModelForCausalLM
    st = SB5._load_store()
    lens = st["T_d"]
    ROWMIN = SB5.M.ROWMIN
    D = 1024
    mf = SB5.M.kfold(SB5.M.doc_slices(lens), SB5.K_FOLDS)   # r2: глобальные строки стора (F2)
    SB5._assert_folds_partition(mf, lens)
    Wf = {}
    for l in SB5.A_TRIO:
        fg = [PM.fold_grams(st["h_F"][l], st["h_Q"][l], f["test"]) for f in mf]
        _A, _lam, r2 = PM.chord_fit(fg)
        Wf[l] = _A[0]
        log(f"chord fit l={l} r2_loo={r2:.4f}")

    SB5.mQ_G = AutoModelForCausalLM.from_pretrained(str(SB5.MODEL), dtype=torch.float32).eval()
    SB5.quantize_model_(SB5.mQ_G, SB5.M.BITS)
    core = SB5.mQ_G.model
    SB5.E_Q_G = core.embed_tokens.weight.detach().float()
    mF = AutoModelForCausalLM.from_pretrained(str(SB5.MODEL), dtype=torch.float32).eval()
    SB5.E_F_G = mF.model.embed_tokens.weight.detach().float()
    del mF

    off = [0]
    for T in lens:
        off.append(off[-1] + (T - ROWMIN))
    tok = SB5.build_tokenizer()
    docs_all, _, _ = SB5.build_docs(tok, len(lens))

    base = {l: [] for l in SB5.A_TRIO}
    orc = {l: [] for l in SB5.A_TRIO}
    nul = {l: [] for l in SB5.A_TRIO}
    dp = {l: [] for l in SB5.A_TRIO}      # числа позиций по доку (кластеры bootstrap, r3)
    n_pos = 0
    for di in range(n_docs):
        npos = lens[di] - ROWMIN
        if npos <= 0:
            continue
        o = off[di]
        ids = docs_all[di][:, :npos + ROWMIN]
        z_F = st["h_F"][24][o:o + npos].float() @ SB5.E_F_G.T
        _, zb = SB5._run_fwd(core, ids)
        lf = torch.log_softmax(z_F.double(), -1)

        def kl(z: torch.Tensor) -> list[float]:
            lo = torch.log_softmax(z.double(), -1)
            return (lo.exp() * (lo - lf)).sum(1).tolist()

        rq = torch.linalg.qr(torch.randn(D, D, dtype=torch.float64,
                                         generator=torch.Generator().manual_seed(1000 + di)))[0]
        for l in SB5.A_TRIO:
            go, _ = SB5._run_fwd(core, ids, oracle_per_l={l: st["h_F"][l][o:o + npos]})
            gn, _ = SB5._run_fwd(core, ids, map_per_l={l: PM.distance_matched_null(Wf[l], rq)})
            base[l] += kl(zb[:npos])
            orc[l] += kl(go[l][:npos])
            nul[l] += kl(gn[l][:npos])
        n_pos += min(npos, zb.shape[0])
        vp = int(min(npos, zb.shape[0]))
        for l in SB5.A_TRIO:
            dp[l].append(vp)               # кластерная единица для cluster-bootstrap по докам

    per = {}
    ci_ratio_max = 0.0
    for l in SB5.A_TRIO:
        bm = sum(base[l]) / len(base[l])
        om = sum(orc[l]) / len(orc[l])
        nm = sum(nul[l]) / len(nul[l])
        d_or = SB5.boot_ci(base[l], orc[l])
        d_nu = SB5.boot_ci(nul[l], orc[l])
        # r3 (STAT_REVIEW FATAL-2): тот же D_oracle, но с ресемплом ДОКОВ — позиционный CI при
        # ICC>0 не обобщает на популяцию доков; machine теперь требует оба CI>0
        c_or = SB5.boot_ci_cluster(base[l], orc[l], dp[l])
        dec = SB5.decide(base[l], orc[l], nul[l], oracle_kld=om, base_kld=bm, doc_pos=dp[l])
        w_p = d_or[1] - d_or[0]; w_c = c_or[1] - c_or[0]
        ratio = w_c / max(w_p, 1e-12)
        ci_ratio_max = max(ci_ratio_max, ratio)
        ceil_real = bool(om <= bm)
        per[l] = {"KLD_base": bm, "KLD_oracle": om, "KLD_null": nm,
                  "D_oracle": d_or[2], "ci_oracle": [d_or[0], d_or[1]],
                  "D_oracle_cluster": c_or[2], "ci_oracle_cluster": [c_or[0], c_or[1]],
                  "ci_width_ratio_cluster_over_positional": ratio, "n_docs_cluster": c_or[3],
                  "D_null_vs_oracle": d_nu[2], "ci_null": [d_nu[0], d_nu[1]],
                  "ceiling_real_oracle_le_base": ceil_real,
                  "decide_yes": dec["yes"], "decide_gates": {k: v for k, v in dec.items()
                                                             if k != "yes"}}
        log(f"l={l:2d} KLD base={bm:.5f} oracle={om:.5f} null={nm:.5f} | "
            f"D_oracle={d_or[2]:+.5f} CI[{d_or[0]:+.5f},{d_or[1]:+.5f}] "
            f"cluster={c_or[2]:+.5f} CI[{c_or[0]:+.5f},{c_or[1]:+.5f}] x{ratio:.2f} | "
            f"D_null={d_nu[2]:+.5f} CI[{d_nu[0]:+.5f},{d_nu[1]:+.5f}] | decide YES={dec['yes']}")
        if c_or[0] <= 0:
            fails.append(f"C l={l}: кластерный CI(D_oracle) не положителен при n_docs={c_or[3]} — "
                         "позиционный CI завышает разрешение прибора")
        if not dec["yes"]:
            fails.append(f"C l={l}: decide НЕ дал YES на oracle-arm (реальное вмешательство через хук)")
        if d_or[0] <= 0:
            fails.append(f"C l={l}: CI(D_oracle) не положителен — реальное улучшение не разрешается")
        if nm <= bm - 1e-3:
            fails.append(f"C l={l}: distance-matched null ЛУЧШЕ base ({nm:.5f} < {bm:.5f}) — null не нуль")

    any_yes = any(p["decide_yes"] for p in per.values())
    art = {"stage": "hookyes", "script_sha": SB5.script_sha(), "n_docs": n_docs, "n_pos": int(n_pos),
           "per_layer": per, "ci_width_ratio_max": ci_ratio_max,
           "ANY_LAYER_YES": any_yes, "fails": fails,
           "verdict": "HOOKYES_MACHINE_CAN_SAY_YES" if any_yes and not fails
           else "HOOKYES_MACHINE_CANNOT_SAY_YES", "t_s": round(time.time() - t0, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "sb5_verify_hookyes.json", "w") as f:
        json.dump(art, f, indent=1, ensure_ascii=False)
    for x in fails:
        log(f"  FAIL: {x}")
    log(f"verdict={art['verdict']} ANY_LAYER_YES={any_yes} fails={len(fails)} t={art['t_s']}s")
    print("SB5_VERIFY_DONE" if any_yes and not fails else "SB5_VERIFY_WARN")
    return 0 if any_yes and not fails else 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="light")
    ap.add_argument("--n-docs", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    if a.stage == "light":
        return stage_light(a.n_docs)
    if a.stage == "hookyes":
        return stage_hookyes(a.n_docs)
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
