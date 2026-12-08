#!/usr/bin/env python3
"""E16s SB6 TB7d exp127: OOD-зонд лестницы — KL, top-k agreement (1/5/20), NLL на чужих доменах.

ТЗ: docs/TZ_E16S_SB6_TB7D.md (r2, sha-фиксация в артефакте; внешнее ревью TZ закрыто PASS).
Узлы — ИМПОРТ builders из sb6_tb7b_ladder (тот же SEED, тот же код, TZ §3); метрика KL —
kl_shared оттуда же. Правила ответа (§1) и гейты (§5) фиксированы ДО данных.
Домены: OOD-A «код» (.py из tools/→experiments/), OOD-B «научный стиль» (*.md из docs/,
кроме docs/dynamic/); wiki-стор — только калибровка GPTQ, в eval не входит.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "experiments", "e31_40"))

from transformers import AutoTokenizer, AutoModelForCausalLM  # noqa: E402

from e16s_sb1 import readout_logits                            # noqa: E402
from e16s_sb2_extract import (CAP, MODEL, ROWMIN, fake_quant,  # noqa: E402
                              fwd_hidden)
from exp39b_ptq_perturbation import _quantize_gptq             # noqa: E402
from sb6_track import Trackio, provenance, sha256_file, write_artifact  # noqa: E402
from sb6_tb6_channel_geometry import json_safe                 # noqa: E402
from sb6_tb7b_ladder import (NODES, SEED, STORE, build_permd,  # noqa: E402
                             build_terth2, kl_shared, node_stats,
                             per_doc_means)

RUN = "exp127_tb7d_ood_topk_r1"
OUT = "results/E16s/exp127_sb6_tb7d_ood_topk_r1.json"
INDOM_JSON = os.path.join(REPO, "results/E16s/exp125_sb6_tb7b_ladder_r3.json")
NBOOT = 2000                       # TЗ §4 (docs: 200 + pooled 400, не 30-doc лестничный 6000)
BOOT_SEED = 20261210
B_MACH = 1.504e-05                 # nat (E2 r2, wiki-h); полоса эффекта — TЗ §5
K_LIST = (1, 5, 20)
TOPK = 21                          # +1 для ties-детекции на k=20 (TЗ §8)
N_TGT = 100                        # на домен (G-manifest)
N_TOOLS = 40                       # cap корня tools/ (TЗ §2)
MIN_TOK = 8                        # фильтр «≥8 токенов после CAP» (r2, ревью T2)
HEAD_CHARS = 4096                  # детерминированный префикс файла для токенизации
CH = 192                           # чанк позиций, как лестница
WIKI_H_ROWS = 8192                 # подсемпл wiki-h для ‖h‖_rms (первые строки стора)
WORST2_PRED = {"rtn2", "randd2"}   # пред-рег in-domain worst-2 (TЗ §1)
Q4_TRIPLE = ("rtn4", "randd4", "permd")

METRICS = ("kl", "top1", "top5", "top20", "argmax", "nll")


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def tok_ids(tok, text: str) -> torch.Tensor:
    """Тот же вызов, что породил стор (e16s_sb2_extract.py:244)."""
    return tok(text, return_tensors="pt", truncation=True,
               max_length=CAP).input_ids[0]


def collect_docs(tok, root: str, patterns_first: list[tuple[str, int]],
                 expected: int, smoke: bool):
    """Детерминированный отбор (TЗ §2): по каждому корню отдельно, sorted(rglob),
    фильтр >= MIN_TOK токенов, cap на корень; возвращает (ids, метаданные, манифест,
    n_skipped). patterns_first: [(подпуть, cap)]; для docs/ подпуть '' и динамик-исключение.
    """
    ids_out, meta_out, manifest, skipped = [], [], [], []
    for sub, cap_root in patterns_first:
        root_dir = os.path.join(root, sub) if sub else root
        files: list[str] = []
        for dirpath, dirnames, fnames in os.walk(root_dir):
            dirnames.sort()
            if os.path.abspath(dirpath).startswith(os.path.join(root, "dynamic")):
                dirnames.clear()
                continue
            for fn in sorted(fnames):
                if sub == "" and not fn.endswith(".md"):
                    continue
                if sub != "" and not fn.endswith(".py"):
                    continue
                files.append(os.path.join(dirpath, fn))
        files.sort()  # rglob-порядок относительно корня; сортируем явно (детерминизм)
        taken = 0
        for p in files:
            if taken >= cap_root or len(ids_out) >= expected:
                break
            try:
                with open(p, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read(HEAD_CHARS)
            except OSError as e:                       # нечитаемый файл — пропуск в журнал
                skipped.append({"path": os.path.relpath(p, REPO), "why": f"read:{e}"[:80]})
                continue
            ids = tok_ids(tok, text)
            L = int(ids.numel())
            if L < MIN_TOK:
                skipped.append({"path": os.path.relpath(p, REPO), "why": f"len={L}<{MIN_TOK}"})
                continue
            ids_out.append(ids)
            meta_out.append({"path": os.path.relpath(p, REPO), "L": L})
            manifest.append({"path": os.path.relpath(p, REPO),
                             "sha_file": sha256_file(p),
                             "sha_ids": _sha_bytes(ids.numpy().tobytes()),
                             "len": L})
            taken += 1
    return ids_out, meta_out, manifest, len(skipped), skipped


def stack_domain(tok, model, ids_list: list[torch.Tensor]):
    """h-извлечение машиной стора (fwd_hidden) + цели NLL: строка h[t] предсказывает
    токен t+1; последняя позиция дока — NaN по дизайну (TЗ §4)."""
    docs = [i.unsqueeze(0) for i in ids_list]
    h = fwd_hidden(model, docs, expect=None)            # cat [sum(L_i-ROWMIN), 1024]
    lens = np.array([int(i.numel()) for i in ids_list], dtype=np.int64)
    rows = lens - ROWMIN
    assert int(rows.sum()) == h.shape[0], "rows != позиций h"
    starts = np.concatenate([[0], np.cumsum(rows[:-1])])
    tgt = np.full(h.shape[0], -1, dtype=np.int64)
    pos = 0
    for i, ids in enumerate(ids_list):
        arr = ids.numpy()[ROWMIN:]                      # h-позиции: токены ROWMIN..L-1
        n = int(rows[i])
        tgt[pos:pos + n - 1] = arr[1:n]                 # t -> t+1; последняя строка -1
        pos += n
    return h, starts, rows, tgt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="по 6 доков, узлы rtn4/rtn2")
    args = ap.parse_args()
    smoke = bool(args.smoke)
    n_tgt = 6 if smoke else N_TGT
    nodes_use = ["rtn4", "rtn2"] if smoke else list(NODES)

    prov = provenance(os.path.abspath(__file__))
    tk = Trackio(RUN + ("-smoke" if smoke else ""),
                 {"device": "cpu", "model": str(MODEL), "revision": "r1",
                  "script_sha": prov["script_sha"], "git_commit": prov["git_commit"],
                  "seed": SEED, "boot_seed": BOOT_SEED, "nboot": NBOOT,
                  "tz": "docs/TZ_E16S_SB6_TB7D.md (r2)",
                  "nodes": nodes_use, "threads": 8,
                  "smoke": smoke, "log": f"logs/E16s/{RUN}.log"})
    t_start = time.time()
    status = "crash"
    gate_fail: list[str] = []
    try:
        torch.set_num_threads(8)
        tk.stage("load")
        # ---- стор (калибровка GPTQ + wiki-h_rms + E), тот же файл, что exp125 ----
        st = torch.load(STORE, map_location="cpu", mmap=True, weights_only=False)
        hF = st["h_F"]
        E = st["E_F"].float()
        hrms_wiki = float((hF[:WIKI_H_ROWS].float() ** 2).mean().sqrt())
        print(f"[load] E {tuple(E.shape)} hrms_wiki={hrms_wiki:.6f}", flush=True)

        tok = AutoTokenizer.from_pretrained(str(MODEL))
        model = AutoModelForCausalLM.from_pretrained(str(MODEL),
                                                     dtype=torch.float32).eval()

        # ---- OOD-доки (G-manifest: ровно по n_tgt прошедших фильтр) ----
        tk.stage("manifest")
        a_ids, a_meta, a_man, a_skip_n, a_skips = collect_docs(
            tok, REPO, [("tools", N_TOOLS if not smoke else 6),
                        ("experiments", n_tgt)], n_tgt, smoke)
        b_ids, b_meta, b_man, b_skip_n, b_skips = collect_docs(
            tok, os.path.join(REPO, "docs"), [("", n_tgt)], n_tgt, smoke)
        for nm_got, n_got, sk_n, sks, n_exp in (
                ("OOD-A(code)", len(a_ids), a_skip_n, a_skips, n_tgt),
                ("OOD-B(docs)", len(b_ids), b_skip_n, b_skips, n_tgt)):
            print(f"[manifest] {nm_got}: n={n_got} принято, n_skipped={sk_n}", flush=True)
            if n_got != n_exp:
                gate_fail.append(f"G-manifest {nm_got}: принято {n_got} != {n_exp}; "
                                 f"первые пропуски {sks[:5]}")
        if not (len(a_ids) == n_tgt and len(b_ids) == n_tgt):
            obj = {"meta": {**prov, "run": RUN, "smoke": smoke, "seed": SEED,
                            "tz": "docs/TZ_E16S_SB6_TB7D.md (r2)"},
                   "gates": {"fail": gate_fail, "stage_reached": "manifest"},
                   "answer": "NOT_VERIFIED"}
            write_artifact(json_safe(obj), OUT,
                           meta={"run": RUN, "answer": "NOT_VERIFIED",
                                 "gate_fail": len(gate_fail),
                                 "script_sha": prov["script_sha"],
                                 "script": prov["script"],
                                 "git_commit": prov["git_commit"]})
            status = "NOT_VERIFIED"
            print("[abort] манифест не собран — артефакт с гейтами записан", flush=True)
            return 2

        # ---- h и цели NLL по доменам ----
        tk.stage("h_fwd")
        h_a, st_a, rw_a, tg_a = stack_domain(tok, model, a_ids)
        h_b, st_b, rw_b, tg_b = stack_domain(tok, model, b_ids)
        hrms_a = float((h_a ** 2).mean().sqrt())
        hrms_b = float((h_b ** 2).mean().sqrt())
        n_a, n_b = int(h_a.shape[0]), int(h_b.shape[0])
        print(f"[h] code {n_a} поз hrms={hrms_a:.6f} | docs {n_b} поз hrms={hrms_b:.6f}",
              flush=True)
        del model
        h_all = torch.cat([h_a, h_b], 0)
        tgt_all = np.concatenate([tg_a, tg_b])
        n_all = n_a + n_b

        # ---- fp-эталон: top-k индексы (один раз; метрики узлов — против него) ----
        tk.stage("fp_topk")
        fp_top = torch.empty(n_all, 20, dtype=torch.int64)
        for i0 in range(0, n_all, CH):
            sl = slice(i0, min(n_all, i0 + CH))
            zF = readout_logits(h_all[sl].contiguous(), E)
            fp_top[sl] = zF.topk(20, dim=1).indices.cpu()
            del zF
        print(f"[fp_topk] {tuple(fp_top.shape)} t={time.time()-t_start:.0f}s", flush=True)

        # ---- in-domain D читаем ДО узлов (ревью кода K4: краш после прохода узлов
        # не должен съедать и артефакт, и вердикт; импортированные определения) ----
        with open(INDOM_JSON, encoding="utf-8") as f:
            ind = json.load(f)["nodes"]
        D_ind = {nm: float(ind[nm]["kl_eq_doc"]) for nm in nodes_use}
        order_ind = sorted(nodes_use, key=lambda x: -D_ind[x])
        worst2_ind = set(order_ind[:2])
        print(f"[indom] D прочитан: worst2={sorted(worst2_ind)}", flush=True)

        # ---- G-det: gptq4 дважды в одном процессе (TЗ §5, ревью T4) ----
        tk.stage("g_det")
        t_g = time.time()
        E_q_a = _quantize_gptq(E, hF.float(), 4, 128, 0.01, "cpu")
        E_q_b = _quantize_gptq(E, hF.float(), 4, 128, 0.01, "cpu")
        g_det = bool(torch.equal(E_q_a, E_q_b))
        del E_q_b
        print(f"[G-det] gptq4 torch.equal={g_det} ({time.time()-t_g:.0f}s)", flush=True)
        if not g_det:
            gate_fail.append("G-det: gptq4 дважды в процессе НЕ equal")

        # ---- узлы: build -> pass -> del; метрики per position ----
        per_pos: dict[str, dict[str, np.ndarray]] = {}
        node_meta: dict[str, dict] = {}
        drift_rtn: dict[int, float] = {}
        randd_drift: dict[int, float] = {}
        g_a_val = float("nan")
        for nm in nodes_use:
            tk.point({"stage": f"build_{nm}", "stage_s": round(tk.t(), 1)})
            tb = time.time()
            if nm == "rtn4":
                E_p = fake_quant(E, 4, 128)
            elif nm == "rtn2":
                E_p = fake_quant(E, 2, 128)
            elif nm == "gptq4":
                E_p = E_q_a
            elif nm == "gptq2":
                E_p = _quantize_gptq(E, hF.float(), 2, 128, 0.01, "cpu")
            elif nm in ("randd4", "randd2"):
                b = int(nm[-1])
                rng = np.random.default_rng(SEED + 100 * b)
                delta = torch.from_numpy(
                    rng.standard_normal(E.shape).astype(np.float32))
                a = torch.tensor(drift_rtn[b] * E.norm().item()
                                 / delta.norm().item(), dtype=torch.float64)
                achieved = drift_rtn[b]
                for _ in range(3):
                    cand = E + delta * float(a)
                    achieved = ((cand - E).norm() / E.norm()).item()
                    if abs(achieved - drift_rtn[b]) <= 1e-6:
                        break
                    a = a * torch.tensor(drift_rtn[b] / achieved, dtype=torch.float64)
                E_p = cand
                randd_drift[b] = achieved
                del delta
            elif nm == "permd":
                E_p = build_permd(E, SEED)
            elif nm == "terth2":
                E_p = build_terth2(E)
            else:
                raise ValueError(nm)
            stats = node_stats(E_p, E)
            if nm == "rtn4":
                drift_rtn[4] = stats["drift"]
            if nm == "rtn2":
                drift_rtn[2] = stats["drift"]
            node_meta[nm] = {**stats, "build_s": round(time.time() - tb, 1)}
            if bool(torch.isnan(E_p).any()) or bool(torch.isinf(E_p).any()):
                gate_fail.append(f"G-nan: узел {nm} содержит NaN/Inf в E_p")

            kl = np.empty(n_all); tp1 = np.empty(n_all); tp5 = np.empty(n_all)
            tp20 = np.empty(n_all); ag = np.empty(n_all); nll = np.full(n_all, np.nan)
            tie1 = np.zeros(n_all, bool); tie5 = np.zeros(n_all, bool)
            tie20 = np.zeros(n_all, bool)
            for i0 in range(0, n_all, CH):
                sl = slice(i0, min(n_all, i0 + CH))
                hC = h_all[sl].contiguous()
                zF = readout_logits(hC, E)
                logpf = torch.softmax(zF.double(), dim=-1).clamp_min(1e-30).log()
                if nm == nodes_use[0] and i0 == 0:
                    g_a_val = float(np.max(np.abs(kl_shared(zF[:64], logpf[:64]))))
                z = readout_logits(hC, E_p)
                kl[sl] = kl_shared(z, logpf)
                topv, topi = z.topk(TOPK, dim=1)
                topi_c, topv_c = topi.cpu(), topv.cpu()
                ftp = fp_top[sl]
                for kk, arr in ((1, tp1), (5, tp5), (20, tp20)):
                    ov = (topi_c[:, :kk].unsqueeze(2)
                          == ftp[:, :kk].unsqueeze(1)).any(2).sum(1).float() / kk
                    arr[sl] = ov.numpy()
                ag[sl] = (topi_c[:, 0] == ftp[:, 0]).float().numpy()
                tie1[sl] = (topv_c[:, 0] == topv_c[:, 1]).numpy()
                tie5[sl] = (topv_c[:, 4] == topv_c[:, 5]).numpy()
                tie20[sl] = (topv_c[:, 19] == topv_c[:, 20]).numpy()
                good = tgt_all[sl] >= 0          #_smoke-баг-3: присваивать ТОЛЬКО
                if bool(good.any()):              # валидные строки, NaN последней — жить
                    ls = torch.log_softmax(z.double(), dim=-1)
                    tg = torch.from_numpy(tgt_all[sl][good])
                    vals = (-ls.gather(1, tg[:, None]).squeeze(1)
                            .cpu().numpy().astype(float))
                    hi = min(n_all, i0 + CH)
                    nll[np.arange(i0, hi)[np.nonzero(good)[0]]] = vals
                del zF, z, topv, topi, logpf, hC
            nan_mask = tgt_all < 0
            exp_nan = int(nan_mask.sum())
            act_nan = int(np.isnan(nll).sum())
            if act_nan != exp_nan or not np.isfinite(
                    np.where(nan_mask, 0.0, nll)).all():
                gate_fail.append(f"G-nan[{nm}]: NaN в NLL {act_nan} != последних "
                                 f"строк {exp_nan}, или неконечные вне маски")
            if not (np.isfinite(kl).all() and np.isfinite(tp20).all()
                    and np.isfinite(tp1).all() and np.isfinite(tp5).all()
                    and np.isfinite(ag).all()):
                gate_fail.append(f"G-nan[{nm}]: неконечные в KL/topk/argmax")
            per_pos[nm] = {"kl": kl, "top1": tp1, "top5": tp5, "top20": tp20,
                           "argmax": ag, "nll": nll,
                           "tie1": tie1.astype(float), "tie5": tie5.astype(float),
                           "tie20": tie20.astype(float)}
            print(f"[node] {nm}: build={node_meta[nm]['build_s']}s "
                  f"D_kl(code)={kl[:n_a].mean():.5f} pass={time.time()-tb:.0f}s",
                  flush=True)
            if nm != "gptq4":
                del E_p

        # ---- G-a, G-drift ----
        tk.stage("gates")
        if not g_a_val < 1e-20:
            gate_fail.append(f"G-a: max|KL(fp,fp)| = {g_a_val:.3e} >= 1e-20")
        for b in (4, 2):
            if b in randd_drift:
                dd = abs(randd_drift[b] - drift_rtn[b])
                node_meta[f"randd{b}"]["drift_abs_vs_rtn"] = dd
                if dd > 1e-6:
                    gate_fail.append(f"G-drift: |drift(randd{b})-drift(rtn{b})|="
                                     f"{dd:.2e} > 1e-6")
        print(f"[gates] G-a={g_a_val:.2e} G-det={g_det} "
              f"drift4={drift_rtn.get(4)} fail={len(gate_fail)}", flush=True)
        for g in gate_fail:
            print(f"[gate-fail] {g}", flush=True)

        # ---- агрегаты по доменам + bootstrap CI (общие индексы ресемпла) ----
        tk.stage("stats")
        dom = {"code": (slice(0, n_a), st_a, rw_a, len(a_ids)),
               "docs": (slice(n_a, n_all), st_b, rw_b, len(b_ids)),
               "pooled": (slice(0, n_all),
                          np.concatenate([st_a, st_b + n_a]),
                          np.concatenate([rw_a, rw_b]), len(a_ids) + len(b_ids))}
        rng = np.random.default_rng(BOOT_SEED)
        boot_idx = {d: rng.integers(0, dom[d][3], size=(NBOOT, dom[d][3]))
                    for d in dom}
        agg: dict = {}
        pd_kl: dict = {}
        pd_all: dict = {}
        for d, (slc, starts_d, rows_d, nd) in dom.items():
            agg[d], pd_kl[d] = {}, {}
            pd_all[d] = {}
            for nm in nodes_use:
                pdd = {}
                for met in METRICS:
                    x = per_pos[nm][met][slc]
                    m = np.isnan(x)
                    v = x.copy()
                    v[m] = 0.0
                    pdm = per_doc_means(v, starts_d, rows_d, nd)
                    if met == "nll":
                        cnt = per_doc_means((~m).astype(float), starts_d, rows_d, nd)
                        pdm = np.where(cnt > 0, pdm / np.maximum(cnt, 1e-9), np.nan)
                    pdd[met] = pdm
                pd_kl[d][nm] = pdd["kl"]
                pd_all[d][nm] = pdd          # K3.4: публикуемые per-doc = те же cnt-массивы
                ent = {m: float(np.nanmean(pdd[m])) for m in METRICS}
                bk = pdd["kl"][boot_idx[d]].mean(1)
                ent["kl_eq_doc"] = float(pdd["kl"].mean())
                ent["kl_eq_doc_ci"] = [float(np.percentile(bk, 2.5)),
                                       float(np.percentile(bk, 97.5))]
                for m in ("top1", "top5", "top20", "argmax", "nll"):
                    bb = pdd[m][boot_idx[d]].mean(1)
                    ent[f"{m}_ci"] = [float(np.nanpercentile(bb, 2.5)),
                                      float(np.nanpercentile(bb, 97.5))]
                for tmet in ("tie1", "tie5", "tie20"):
                    ent[f"{tmet}_rate"] = float(per_pos[nm][tmet][slc].mean())
                agg[d][nm] = ent

        # ---- правила ответа по пред-регилу (TЗ §1; D_ind уже прочитан до узлов) ----
        if set(nodes_use) == set(NODES) and worst2_ind != WORST2_PRED:
            gate_fail.append(f"in-domain worst-2 {sorted(worst2_ind)} != пред-регистрации "
                             f"{sorted(WORST2_PRED)} — правило §1 неприменимо без пометки")
        bands = {d: 2 * B_MACH * max(1.0, (hrms_a if d == "code"
                                           else hrms_b if d == "docs"
                                           else max(hrms_a, hrms_b)) / hrms_wiki)
                 for d in ("code", "docs", "pooled")}
        verdict_det: dict = {}
        for d in ("code", "docs"):
            D_ood = {nm: agg[d][nm]["kl_eq_doc"] for nm in nodes_use}
            rho = float(spearmanr([D_ood[n] for n in nodes_use],
                                  [D_ind[n] for n in nodes_use]).statistic)
            order_ood = sorted(nodes_use, key=lambda x: -D_ood[x])
            worst2_ood = set(order_ood[:2])
            inv_adj = [(order_ind[i], order_ind[i + 1])
                       for i in range(len(order_ind) - 1)
                       if D_ood[order_ind[i]] < D_ood[order_ind[i + 1]]
                       and D_ind[order_ind[i]] > D_ind[order_ind[i + 1]]]
            pair_rt = {"randd2", "terth2"}
            inv_a = (D_ood["randd2"] - D_ood["terth2"]) * \
                    (D_ind["randd2"] - D_ind["terth2"]) < 0 if "terth2" in D_ood else False
            inv_b = False
            if all(x in D_ood for x in Q4_TRIPLE):
                o4_i = [Q4_TRIPLE.index(x) for x in
                        sorted(Q4_TRIPLE, key=lambda x: -D_ind[x])]
                o4_o = [Q4_TRIPLE.index(x) for x in
                        sorted(Q4_TRIPLE, key=lambda x: -D_ood[x])]
                inv_b = o4_o == o4_i[::-1]
            all_in_band = all(abs(D_ood[x] - D_ood[y]) < bands[d]
                              for i, x in enumerate(nodes_use) for y in nodes_use[i + 1:])
            verdict_det[d] = {"spearman_D": rho, "worst2": sorted(worst2_ood),
                              "worst2_eq_indom": worst2_ood == worst2_ind if set(nodes_use) == set(NODES)
                              else None,
                              "inversions_adjacent": [list(p) for p in inv_adj],
                              "prereg_NO_a_randd2_terth2_cross": bool(inv_a),
                              "prereg_NO_b_q4_full_inversion": bool(inv_b),
                              "all_pairs_in_band": bool(all_in_band),
                              "D": D_ood}
        yes = (all(verdict_det[d]["spearman_D"] >= 0.90 for d in ("code", "docs"))
               and all(verdict_det[d]["worst2_eq_indom"] for d in ("code", "docs"))
               and not any(verdict_det[d]["prereg_NO_a_randd2_terth2_cross"]
                           or verdict_det[d]["prereg_NO_b_q4_full_inversion"]
                           for d in ("code", "docs")))
        unans = all(verdict_det[d]["all_pairs_in_band"] for d in ("code", "docs"))
        answer = "NOT_VERIFIED" if gate_fail else (
            "UNANSWERABLE" if unans else ("ANSWER_YES" if yes else "ANSWER_NO"))

        # ---- ρ_method + корреляции метрик ----
        rho_m, rho_m_ci = {}, {}
        for d in ("code", "docs", "pooled"):
            for tag, (a_, b_) in {"b4": ("gptq4", "rtn4"), "b2": ("gptq2", "rtn2")}.items():
                if a_ not in nodes_use:
                    continue
                def f_(bb):
                    return 1.0 - pd_kl[d][a_][bb].mean() / pd_kl[d][b_][bb].mean()
                pt = 1.0 - pd_kl[d][a_].mean() / pd_kl[d][b_].mean()
                bs = [f_(boot_idx[d][i]) for i in range(NBOOT)]
                rho_m[f"{d}/{tag}"] = float(pt)
                rho_m_ci[f"{d}/{tag}"] = [float(np.percentile(bs, 2.5)),
                                          float(np.percentile(bs, 97.5))]
        metric_rho = {d: {met: float(spearmanr(
            [agg[d][nm]["kl_eq_doc"] for nm in nodes_use],
            [agg[d][nm][met] for nm in nodes_use]).statistic)
            for met in ("top1", "top5", "top20", "argmax", "nll")}
            for d in ("code", "docs", "pooled")}

        # ---- артефакт ----
        tk.stage("artifact")
        obj = {
            "meta": {**prov, "run": RUN, "smoke": smoke, "seed": SEED,
                     "tz": "docs/TZ_E16S_SB6_TB7D.md (r2)",
                     "nodes": nodes_use, "nboot": NBOOT, "boot_seed": BOOT_SEED,
                     "wall_s": round(time.time() - t_start, 1)},
            "gates": {"fail": gate_fail, "G_a_max_kl": g_a_val,
                      "G_det_gptq4_equal": g_det,
                      "drift_rtn": drift_rtn, "randd_drift_abs": randd_drift,
                      "hrms": {"wiki": hrms_wiki, "code": hrms_a, "docs": hrms_b},
                      "bands": bands,
                      "manifest": {"n_code": len(a_ids), "n_skipped_code": a_skip_n,
                                   "n_docs": len(b_ids), "n_skipped_docs": b_skip_n,
                                   "skips_first20": (a_skips + b_skips)[:20]}},
            "manifest_docs": {"code": a_man, "docs": b_man},
            "nll_nan_rows": int((tgt_all < 0).sum()),
            "per_node": agg, "node_meta": node_meta,
            "indomain_D": D_ind, "worst2_indom": sorted(worst2_ind),
            "verdict_per_domain": verdict_det,
            "rho_method": rho_m, "rho_method_ci": rho_m_ci,
            "metric_spearman_vs_D": metric_rho,
            "answer": answer,
            "per_doc": {d: {nm: {m: [None if np.isnan(x) else float(x)
                                     for x in pd_all[d][nm][m]]
                                 for m in ("kl", "top20", "nll")}
                            for nm in nodes_use} for d in ("code", "docs")},
        }
        write_artifact(json_safe(obj), OUT, meta={
            "run": RUN, "answer": answer, "gate_fail": len(gate_fail),
            "script_sha": prov["script_sha"], "script": prov["script"],
            "git_commit": prov["git_commit"]})
        status = "ok" if not gate_fail else "NOT_VERIFIED"
        print(f"[done] answer={answer} gate_fail={len(gate_fail)} "
              f"wall={time.time()-t_start:.0f}s -> {OUT}", flush=True)
        tk.point({"answer_is_yes": answer == "ANSWER_YES",
                  "gate_fail_n": len(gate_fail), "status_field": 1.0,
                  "duration_s": round(time.time() - t_start, 1)})
        return 0
    finally:
        tk.point({"status": status == "ok", "duration_s": round(time.time() - t_start, 1),
                  "finished": 1})
        try:
            tk.finish(status=status)
        except Exception as e:                       # trackio не должен менять код возврата
            print(f"[trackio] finish: {e}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
