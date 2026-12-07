#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""exp123 — офлайн-стенд readout-метрик: расщепление урона кванта 2×2 (h,E) и признаки без эталона.

Спека: docs/TZ_E16S_SB6.md §12 (зафиксирована до чисел). Кратко:
  C(h,E) = h @ Eᵀ;  метрика KL(C‖F) определениями ЛИНИИ (e16s_sb1.readout_logits/field_metrics,
  fp64-softmax по полному V); эталон F = C(h_F,E_F).
  ячейки: (h_Q,E_F) = урон пути скрыток при идеальной голове; (h_F,E_Q) = урон головы при идеальном
  пути; (h_Q,E_Q) = полный урон (= r6-base). Потолки и взаимодействие — по §12.

Гейты до данных: G-a KL(F‖F) ≡ 0 ровно; G-b сверка с r6 на общих 2000 позициях (corr ≥ 0.999,
минимальный per-doc corr ≥ 0.99 и |mean ratio − 1| ≤ 1e-3, пороги из замера пола чисел, не из
удобства); G-экв — мой ускоренный KL (общий softmax эталона на чанк) обязан совпасть с
field_metrics до 1e-12, иначе это уже другая метрика и артефакт не пишется.

Ревизия машины r2 (2026-12-07, до новых чисел). r1 (RUN exp123_..._r1) дала G-b FAIL:
corr=+0.29976, mean ratio=1.001360 — артефакт не записан (лог logs/E16s/sb6_damage_split_r1.log).
Причина установлена замером, а не мнением: r1 строил индексы общих позиций накоплением СОБСТВЕННЫХ
 длин r6 (`cumsum(doc_pos)`), тогда как строки стора идут по `T_d − 2` (манифест rowmin=2), т.е.
на каждой доке набегал сдвиг +1; у проверенного внешнего валидатора (sb6_store_offline_validate.py,
[A]/[C]) те же данные дают corr=+1.00000, max|Δ|=9.377e-04 — значит стор ни при чём, а дефект в
выравнивании. r2: индексы берутся из `starts` стора; выравнивание удостоверяется фактами источника
(assert'ы манифеста/чекпойнта) и усиленным гейтом (пофракционный corr по каждой из 35 док). Пороги
r2 НЕ ослаблены относительно r1: добавлен per-doc-минимум, остальные совпадают.

Единицы: nat/позиция; документы усредняются равноправно; CI — cluster-бустрап по документам (свой цикл,
независимый RNG-поток). Стор read-only, модель не грузится.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from e16s_sb1 import field_metrics, readout_logits      # noqa: E402  определения линии
from e16s_sb2_extract import fake_quant                 # noqa: E402  тот же квантайзер
from sb6_track import Trackio, provenance, sha256_file, write_artifact   # noqa: E402
from sb6_tb6_channel_geometry import fisher_ci, json_safe, pearson  # noqa: E402

STORE = "/data/e16s_sb2/sb2_store_b4.pt"
CKPT = os.path.join(REPO, "results/E16s/sb5_ckpt_r6_1c90466e6b821aab.json")
# E123_NPOS>0 — режим дешёвой проверки гейтов на префиксе стора. Отдельное имя trackio-run:
# trackio 0.45.1 при повторном init с тем же именем создаёт дубль.
N_CAP = int(os.environ.get("E123_NPOS", "0"))
RUN = "exp123_sb6_damage_split_r2" + ("gbcheck" if N_CAP > 0 else "")
OUT = "results/E16s/exp123_sb6_damage_split_r2.json"
CH = 192
NBOOT = 6000
SEED = 20261208
G_B_CORR = 0.999
G_B_DOC_CORR = 0.99
G_B_RATIO = 1e-3
R_FEATURE_MIN = 0.70
MACHINE_SUBREV = "r2"


def kl_shared(z_c: torch.Tensor, logpf: torch.Tensor) -> np.ndarray:
    """KL(C‖F) с ОДНИМ подготовленным log p_F на чанк (экономия); формула — слово в слово из
    field_metrics: (pe * (pe.log().masked_fill(~m,0) - logpf)).sum(1), pe = softmax(z_c.double())."""
    pe = torch.softmax(z_c.double(), dim=-1)
    m = pe > 0
    kl = (pe * (pe.log().masked_fill(~m, 0.0) - logpf)).sum(1)
    return kl.detach().cpu().numpy().astype(float)


def boot_mean_ci(x: np.ndarray, nboot: int, rng) -> list:
    """Cluster-бустрап по документам (равноправные веса), percentile CI среднего."""
    k = x.size
    idx = rng.integers(0, k, size=(nboot, k))
    means = x[idx].mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main() -> int:
    t0 = time.time()
    prov = provenance(os.path.abspath(__file__))
    tk = Trackio(RUN, {"device": "cpu", "model": "disk-only (store)", "revision": MACHINE_SUBREV,
                       "store": STORE, "ckpt": CKPT, "chunk": CH, "nboot": NBOOT,
                       "script_sha": prov["script_sha"], "git_commit": prov["git_commit"],
                       "seed": SEED})
    status = "crash"
    try:
        torch.set_num_threads(8)
        tk.stage("load")
        st = torch.load(STORE, map_location="cpu", mmap=True, weights_only=False)
        hQ, hF, E = st["h_Q"], st["h_F"], st["E_F"].float()
        T_d = np.asarray(st["T_d"], int)
        rows = T_d - 2
        n_pos = int(rows.sum())
        starts = np.concatenate([[0], np.cumsum(rows[:-1])])
        E_Q = fake_quant(E)
        n_docs = int(T_d.size)
        print(f"[store] документов={n_docs} строк={n_pos} E {tuple(E.shape)} "
              f"E_Q rel_err={float((E_Q-E).abs().mean()/E.abs().mean()):.4f}", flush=True)
        assert n_pos == 30748, f"строк {n_pos} != 30748 из манифеста"
        # E123_NPOS — дешёвый режим проверки гейтов на префиксе (первые строки стора).
        # Полные массивы остаются размера n_pos; считаем только префикс, и после G-b выходим.
        n_run = min(n_pos, N_CAP) if N_CAP > 0 else n_pos

        tk.stage("gates_prep")
        # G-экв: ускоренный KL обязан совпасть с field_metrics (иначе это другая метрика)
        z_f0 = readout_logits(hF[:CH].float(), E)
        z_c0 = readout_logits(hQ[:CH].float(), E)
        pf = torch.softmax(z_f0.double(), dim=-1)
        logpf = pf.clamp_min(1e-30).log()
        d_eq = float(np.max(np.abs(kl_shared(z_c0, logpf) -
                                  np.asarray(field_metrics(z_c0, z_f0, keep_pos=True)["kl_pos"]))))
        print(f"[G-экв] max|KL_mine − KL_line| = {d_eq:.3e} (порог 1e-12)", flush=True)
        assert d_eq <= 1e-12, f"G-экв: ускоренный KL != определение линии ({d_eq:.3e})"
        del z_f0, z_c0, pf, logpf

        tk.stage("cells")
        kl_qh = np.zeros(n_pos); kl_qe = np.zeros(n_pos); kl_qq = np.zeros(n_pos)
        ent = np.zeros(n_pos); conf = np.zeros(n_pos)
        ident_max = 0.0
        done = 0
        while done < n_run:
            lo = done
            hi = min(n_run, lo + CH)
            sl = slice(lo, hi)
            z_f = readout_logits(hF[lo:hi].float(), E)
            pf = torch.softmax(z_f.double(), dim=-1)
            logpf = pf.clamp_min(1e-30).log()
            ident_max = max(ident_max, float(np.max(np.abs(kl_shared(z_f, logpf)))))
            hq = hQ[lo:hi].float(); hf = hF[lo:hi].float()
            kl_qh[sl] = kl_shared(readout_logits(hq, E), logpf)
            kl_qe[sl] = kl_shared(readout_logits(hf, E_Q), logpf)
            kl_qq[sl] = kl_shared(readout_logits(hq, E_Q), logpf)
            del pf, logpf, z_f
            q = torch.softmax(readout_logits(hQ[lo:hi].float(), E_Q), dim=-1)
            ent[sl] = -(q * q.clamp_min(1e-30).log()).sum(1).cpu().numpy().astype(float)
            conf[sl] = q.max(1).values.cpu().numpy().astype(float)
            del q
            done = hi
            if (done // CH) % 20 == 0 or done >= n_run:
                print(f"[cells] {done}/{n_pos} поз  ({time.time()-t0:.0f} с)", flush=True)
        # G-a: KL(F‖F). В определении линии стоит clamp_min(1e-30) на p_F, поэтому тождество
        # даёт не абсолютный ноль, а остаток от-clampa (порядка 1e-26). Порог 1e-20 объявлен
        # ДО запуска и обоснован структурой определения, а не полученным числом.
        print(f"[G-a] max KL(F‖F) = {ident_max:.3e} (порог 1e-20; остаток из-за clamp_min в "
              f"определении линии)", flush=True)

        tk.stage("per_doc")
        def per_doc(x):
            out = np.empty(n_docs)
            for d in range(n_docs):
                s, t = int(starts[d]), int(starts[d] + rows[d])
                out[d] = x[s:t].mean()
            return out
        D = {"hidden": per_doc(kl_qh), "head": per_doc(kl_qe), "total": per_doc(kl_qq),
             "entropy": per_doc(ent), "conf": per_doc(conf)}
        npos_d = rows.astype(float)

        tk.stage("g_g_b_vs_r6")
        ck = json.load(open(CKPT))
        kl6 = np.asarray(ck["acc"]["base"]["23"]["kl_pos"], float)
        dpos = np.asarray(ck["acc"]["base"]["23"]["doc_pos"], int)
        nd6 = int(dpos.size)
        # Выравнивание — фактами источника, не догадкой. r1 ошибалась здесь: индексы
        # считались накоплением dpos (длин r6), а строки стора идут по T_d - 2.
        gb_facts = {}
        gb_reasons = []
        man = json.load(open(os.path.join(os.path.dirname(STORE),
                                          os.path.basename(STORE)[:-3] + "_manifest.json")))
        sha_store = sha256_file(STORE)
        gb_facts["store_sha_file"] = sha_store[:16]
        gb_facts["store_sha_manifest"] = str(man.get("store_sha256"))[:16]
        if sha_store != man.get("store_sha256"):
            gb_reasons.append("G-b: sha стора != манифесту")
        if int(man.get("n_pos", -1)) != int(rows.sum()) or int(man.get("n_docs", -1)) != n_docs:
            gb_reasons.append("G-b: манифест n_pos/n_docs != стор")
        if int(man.get("rowmin", -1)) != int(ck["scope"].get("rowmin", -2)) \
                or int(man.get("cap", -1)) != int(ck["scope"].get("cap", -2)):
            gb_reasons.append("G-b: cap/rowmin стора != чекпойнту r6")
        if list(ck.get("done", [])) != list(range(nd6)):
            gb_reasons.append("G-b: ck.done != 0..k-1 (доки не первые/не по порядку)")
        if int(dpos.sum()) != kl6.size or kl6.size != int(ck["scope"].get("n_pos_cap", -1)):
            gb_reasons.append("G-b: Σ doc_pos != len(kl_pos) != n_pos_cap")
        # длина r6 на не-последней доке обязана быть на 1 меньше строк стора (замер r4: T_d-3)
        dlast = int(dpos[-1])
        bad_len = [int(d) for d in range(nd6 - 1) if int(dpos[d]) != int(rows[d]) - 1]
        if bad_len or dlast > int(rows[nd6 - 1]):
            gb_reasons.append(f"G-b: длины r6 не укладываются в строки стора (bad={bad_len[:5]})")
        idx6 = np.concatenate([np.arange(int(starts[d]), int(starts[d]) + int(dpos[d]))
                               for d in range(nd6)])
        mine6 = kl_qq[idx6]
        r_b = pearson(mine6, kl6)
        ratio = float(mine6.mean() / kl6.mean())
        doc_r = []
        c0 = 0
        for d in range(nd6):
            n_d = int(dpos[d])
            s0 = int(starts[d])
            doc_r.append(pearson(kl_qq[s0:s0 + n_d], kl6[c0:c0 + n_d]))
            c0 += n_d
        assert c0 == kl6.size
        doc_r_min = float(np.min(doc_r))
        gb_facts.update({"n_common": int(idx6.size), "corr": r_b, "doc_corr_min": doc_r_min,
                         "doc_corr_p05": float(np.quantile(doc_r, 0.05)), "mean_ratio": ratio})
        if r_b < G_B_CORR:
            gb_reasons.append(f"G-b: corr {r_b:.5f} < {G_B_CORR}")
        if doc_r_min < G_B_DOC_CORR:
            gb_reasons.append(f"G-b: per-doc corr {doc_r_min:.5f} < {G_B_DOC_CORR} "
                              f"(док {int(np.argmin(doc_r))})")
        if abs(ratio - 1.0) > G_B_RATIO:
            gb_reasons.append(f"G-b: |mean ratio-1| {abs(ratio-1):.6f} > {G_B_RATIO}")
        gb_ok = bool(not gb_reasons)
        print(f"[G-b] факты {json.dumps(gb_facts, ensure_ascii=False)}", flush=True)
        print(f"[G-b] на {idx6.size} общих позициях: corr={r_b:+.5f} (порог {G_B_CORR}), "
              f"per-doc min={doc_r_min:+.5f} (порог {G_B_DOC_CORR}), "
              f"mean ratio={ratio:.6f} (допуск {G_B_RATIO}) ⇒ {'PASS' if gb_ok else 'FAIL'}",
              flush=True)
        for why in gb_reasons:
            print(f"[G-b] ✗ {why}", flush=True)
        # Диагностика (НЕ гейт): какая хвостовая гипотеза согласуется с r6 — первые dpos строк
        # доки (head) или последние (tail). Гейт объявлен для head; число нужно, чтобы при
        # провале не гадать, а видеть альтернативу сразу.
        idx_t = np.concatenate([np.arange(int(starts[d]) + int(rows[d]) - int(dpos[d]),
                                         int(starts[d]) + int(rows[d])) for d in range(nd6)])
        print(f"[G-b·диаг] head corr={r_b:+.5f} ratio={ratio:.6f} | "
              f"tail corr={pearson(kl_qq[idx_t], kl6):+.5f} "
              f"ratio={float(kl_qq[idx_t].mean()/kl6.mean()):.6f}", flush=True)
        if N_CAP > 0:
            print(f"[gb-only] посчитан префикс {n_run} строк "
                  f"(доков затронуто {int(np.searchsorted(starts, n_run, side='right'))}); "
                  f"статистика и артефакт намеренно пропущены; G-b "
                  f"{'PASS' if gb_ok else 'FAIL'}", flush=True)
            status = "ok"
            return 0 if gb_ok else 2

        tk.stage("stats")
        rng = np.random.default_rng(SEED)
        res = {}
        tot = D["total"]
        for key in ("hidden", "head", "total"):
            lo, hi = boot_mean_ci(D[key], NBOOT, rng)
            res[key] = {"mean_nat_per_pos": float(D[key].mean()), "ci": [lo, hi]}
        ceil_head = tot - D["hidden"]
        ceil_hid = tot - D["head"]
        inter = tot - D["hidden"] - D["head"]
        for nm, v in (("ceiling_head", ceil_head), ("ceiling_hidden", ceil_hid),
                      ("interaction", inter)):
            lo, hi = boot_mean_ci(v, NBOOT, rng)
            res[nm] = {"mean": float(v.mean()), "ci": [lo, hi],
                       "share_of_total": float(v.mean() / tot.mean())}
        res["fractions"] = {"hidden_share": float(D["hidden"].mean() / tot.mean()),
                           "head_share": float(D["head"].mean() / tot.mean())}

        tk.stage("reference_free_features")
        feats = {}
        for nm in ("entropy", "conf"):
            r = pearson(D[nm], tot)
            lo, hi = fisher_ci(r, n_docs)
            feats[nm] = {"r_to_difficulty": r, "ci": [lo, hi],
                         "realizable": bool(abs(r) >= R_FEATURE_MIN and not (lo <= 0 <= hi))}
            print(f"[feats] r({nm}, difficulty) = {r:+.4f} CI[{lo:+.3f},{hi:+.3f}] "
                  f"реализуем при пороге {R_FEATURE_MIN}: {feats[nm]['realizable']}", flush=True)
        rl = pearson(np.log(npos_d), tot)
        feats["log_len"] = {"r_to_difficulty": rl, "ci": list(fisher_ci(rl, n_docs))}

        gate_fail = ([] if ident_max <= 1e-20 else ["G-a"]) + ([] if gb_ok else ["G-b"])
        out = {"result": {
            "machine": "exp123_sb6_damage_split", "machine_subrevision": MACHINE_SUBREV,
            "supersedes": "exp123_sb6_damage_split_r1 (G-b FAIL: corr=+0.29976,alignment bug)",
            "inputs": {"store": STORE, "n_docs": n_docs, "n_pos": n_pos, "chunk": CH,
                       "nboot": NBOOT, "seed": SEED, "E_dtype": str(E.dtype)},
            "gates": {"G_equiv_max_abs": d_eq, "G_a_identity_max": ident_max,
                      "G_b": {"corr": r_b, "mean_ratio": ratio, "thr_corr": G_B_CORR,
                              "thr_doc_corr": G_B_DOC_CORR, "thr_ratio": G_B_RATIO,
                              "doc_corr_min": doc_r_min,
                              "doc_corr_p05": float(np.quantile(doc_r, 0.05)),
                              "facts": gb_facts, "reasons": gb_reasons,
                              "ok": gb_ok, "n_common": int(idx6.size)},
                      "thresholds_set_before_data": True},
            "cells_nat_per_pos": {k: res[k] for k in ("hidden", "head", "total")},
            "ceilings": {k: res[k] for k in ("ceiling_head", "ceiling_hidden", "interaction")},
            "fractions": res["fractions"],
            "reference_free_features": feats,
            "per_doc_means": {k: [round(float(z), 6) for z in v] for k, v in D.items()},
            "per_doc_n_pos": [int(z) for z in npos_d],
            "gate_fail": gate_fail,
            "verdict": ("STAND_OK" if not gate_fail else "STAND_NOT_VERIFIED"),
            "duration_s": round(time.time() - t0, 1)}}
        if gate_fail:
            print(f"[verdict] STAND_NOT_VERIFIED gate_fail={gate_fail} — артефакт НЕ пишется", flush=True)
            status = "gate_fail"
            return 2
        tk.stage("write")
        write_artifact(json_safe(out), OUT, meta=prov)
        print(f"[out] {OUT}  cells={ {k: round(res[k]['mean_nat_per_pos'],5) for k in ('hidden','head','total')} } "
              f"ceil_head={res['ceiling_head']['mean']:.5f} ({res['ceiling_head']['share_of_total']*100:.1f}% "
              f"урона) ceil_hid={res['ceiling_hidden']['mean']:.5f} I={res['interaction']['mean']:.5f}",
              flush=True)
        status = "ok"
        return 0
    finally:
        tk.finish({"duration_s": round(time.time() - t0, 3)}, status=status)


if __name__ == "__main__":
    raise SystemExit(main())
