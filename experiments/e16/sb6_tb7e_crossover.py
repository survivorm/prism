#!/usr/bin/env python3
"""E16s SB6 TB7E (exp129): кроссовер «метод × биты» на ПОЛНОМ пути + C/E-каналы.

ТЗ: docs/TZ_E16S_SB6_TB7E.md (r3; внешнее ревью ТЗ круг 1 NO-GO → правки, круг 2 — файл
docs/dynamic/SB6_TB7E_TZ2_REVIEW.md). Каркас, квантайзеры, метрики, метки выравнивания —
ИМПОРТИРУЮТСЯ из r1-машины (experiments/e16/sb6_tb7c_fwd_ladder.py), чтобы не заводить
второе определение KL/agree (прецедент TB6: смена определения молча меняет вердикт).

Узлы (ТЗ §2, расширен кругом 2 внешнего ревью): fp, rtn8, rtn3, gptq3, rtn4, gptq4, rtn2, gptq2 —
все полным путём (512 доков, 30 748 позиций). Правила (ТЗ §1, зафиксированы ДО данных):
  Q1  Δ = [lnD_rtn(3)−lnD_gptq(3)] − [lnD_rtn(4)−lnD_gptq(4)], ВСЕ четыре узла из этого прогона
      (иначе CI — лишь сдвинутая ширина CI(ln G_3): замечание круга 2 №2); paired-бутстрап по 512
      документам; YES ⇔ CI95(Δ) верх < 0; NO ⇔ низ > 0; UNANSWERABLE ⇔ накрывает 0.
  Q2  разбиение A/B/C/UNANSWERABLE по a3 = agree_full(gptq3) (взвешенное по позициям,
      Σcounts/Σrows): A ⇔ a3<0.5 И a3>agree(rtn3) И agree(gptq4)>0.5; B ⇔ a3<0.5 И a3≤agree(rtn3)
      (публикуемая находка); UNANSWERABLE ⇔ a3<0.5 и CI(a3) накрывает 0.5; C ⇔ a3≥0.5.
  E-(i)   ЗДОРОВЬЕ МАШИНЫ (гейтит вердикты): floor_r2 = KL(fp-машина vs стор) в полосе ×10 от
          floor_r1 = 3.0980153711717652e-12 (exp126:gates.g_b_store.mean_kl).
  E-(ii)  ЯКОРЬ/ТЕОРИЯ (НЕ гейтит): шаг rtn-halving ⇒ D(rtn2)/D(rtn8) ≈ 4^6 = 4096; на
          опубликованных head-числах 2.311961/5.6627e-4 = 4082.8 (0.3% от предсказания).
          Прежний гейт «D(rtn8) ≤ 10×floor» ОТЗВАН: он был красным заранее (rtn8 ≈ 1.8e7 × floor)
          и обезвреживал бы собственные вердикты (замечание круга 2 №1).
  E-(iii) воспроизводимость против r1 (агрегаты с CI r1; per-doc в r1 нет — публикуемый долг).
  B-подканал: Δ в per-pos и eq-doc нормировках;  C-канал: чёт/нечёт документы, spread = max−мин;
  D-ось (другая машина) в этом прогоне НЕ покрывается — при <3 осей вердикт = SINGLE_METHOD.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import sb6_tb7c_fwd_ladder as L                                   # noqa: E402  каркас r1
from sb6_track import Trackio, provenance, sha256_file, write_artifact  # noqa: E402
from sb6_tb6_channel_geometry import json_safe                     # noqa: E402

MACHINE = "exp129_sb6_tb7e_crossover"
REVISION = "r2"
RUN = f"{MACHINE}-{REVISION}"
OUT = os.path.join(REPO, "results/E16s", f"{MACHINE}_{REVISION}.json")
NPZ = os.path.join(REPO, "results/E16s", f"{MACHINE}_{REVISION}_perdoc.npz")
ACT_DIR = "/data/e16s_tb7c/acts_r2"
NODES = ["fp", "rtn8", "rtn3", "gptq3", "rtn4", "gptq4", "rtn2", "gptq2"]
N_BOOT = 6000
BOOT_SEED = 20261211
BOOT_SEED_POS = 20261212          # независимый rng для per-pos-подканала
BOOT_SEED_AGR = 20261213          # независимый rng для agree@1
R1_ARTIFACT = os.path.join(REPO, "results/E16s/exp126_tb7c_fwd_ladder_r1.json")
FLOOR_R1 = 3.0980153711717652e-12   # exp126:gates.g_b_store.mean_kl (извлечено, не припомнено)
FLOOR_RATIO_MAX = 10.0              # ТЗ §1 E-(i): пол обязана держаться в ×10
EQ_CAND = "rtn8"                    # G-экв на минимальном уроне (r1 использовал rtn4)
AGREE_THRESHOLD = 0.5               # ТЗ §1 Q2
AGREE_DEAD = 0.05                   # дескриптив «перестала быть собой» (в вердикт не входит)
R1_FLOOR_SRC = "exp126_tb7c_fwd_ladder_r1.json:gates.g_b_store.mean_kl"
# E-(ii) теория (НЕ гейт): шаг rtn-halving'а ⇒ ослабление урона ×4 на бит ⇒ 4^6 = 4096.
THEORY_RATIO_2_8 = 4 ** 6
R1_RTN2 = 2.311961                  # exp125:nodes.rtn2.kl_eq_doc (head, 512 доков)
PILOT_RTN8 = 5.6627e-4              # exp126_tb7c_pilot_r1 (64 дока) — факт, не пол


# ---------------------------------------------------------------- helpers
def per_doc_arr(x: np.ndarray, starts: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Среднее по позициям каждого дока (NaN выключены — последний ряд дока без цели)."""
    n = int(starts.size)
    out = np.empty(n, dtype=np.float64)
    for d in range(n):
        s, t = int(starts[d]), int(starts[d] + rows[d])
        out[d] = float(np.nanmean(x[s:t]))
    return out


def doc_boot(arrs: dict[str, np.ndarray], n_boot: int, seed: int) -> np.ndarray:
    """ОБЩИЕ индексы документов для всех узлов (paired-бутстрап), [n_boot, n_docs]."""
    n = int(next(iter(arrs.values())).size)
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n))


def ci_of(v: np.ndarray) -> list[float]:
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def paired_delta(log_a: np.ndarray, log_b: np.ndarray, idx: np.ndarray,
                 name: str) -> dict:
    """Δ = mean(ln a) − mean(ln b) с paired-бутстрапом; вердикт по ТЗ §1 Q1."""
    point = float(log_a.mean() - log_b.mean())
    boot = (log_a[idx].mean(1) - log_b[idx].mean(1)).astype(np.float64)
    lo, hi = ci_of(boot)
    verdict = ("YES" if hi < 0 else "NO" if lo > 0 else "UNANSWERABLE")
    return {"name": name, "point": point, "ci": [lo, hi], "verdict_branch": verdict,
            "exp_point": float(np.exp(point)),
            "nboot": int(idx.shape[0]), "n_units": int(log_a.size)}


def per_pos_delta(kl_a: np.ndarray, kl_b: np.ndarray, seed: int,
                  name: str) -> dict:
    """Тот же Δ в per-pos нормировке (B-подканал; вердикт НЕ принимает).
    Точный ноль KL встречается на fp-узле; ln(0) дал бы −Inf в среднем, поэтому
    лог берётся с явным нижним полом F64_TINY и его доля публикуется (иначе
    «подканал» молча меняет объект измерения)."""
    tiny = np.finfo(np.float64).tiny
    a = np.maximum(kl_a.astype(np.float64), tiny)
    b = np.maximum(kl_b.astype(np.float64), tiny)
    la, lb = np.log(a), np.log(b)
    n_zero = int((kl_a <= 0).sum() + (kl_b <= 0).sum())
    point = float(la.mean() - lb.mean())
    rng = np.random.default_rng(seed)
    n = la.size
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot = la[idx].mean(1) - lb[idx].mean(1)
    lo, hi = ci_of(boot)
    return {"name": name, "point": point, "ci": [lo, hi],
            "verdict_branch": "descriptive (B-подканал, вердикт по eq-doc)",
            "exp_point": float(np.exp(point)), "n_units": n,
            "log_floor": float(tiny), "n_clipped_to_floor": n_zero}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="32 дока, узлы fp+rtn8, без G-align-assert'а на 30748 (прогон конвейера)")
    a = ap.parse_args()
    torch.set_num_threads(8)

    n_docs = 32 if a.smoke else 512
    nodes = ["fp", "rtn8"] if a.smoke else NODES
    out_path = OUT if not a.smoke else OUT.replace(".json", "_smoke.json")
    prov = provenance(os.path.abspath(__file__))
    tk = Trackio(RUN if not a.smoke else f"{RUN}-smoke",
                 {"device": "cpu", "model": str(L.MODEL), "revision": REVISION,
                  "scope": "smoke" if a.smoke else "full", "store": L.STORE,
                  "n_docs": n_docs, "nboot": N_BOOT, "threads": 8,
                  "nodes": ",".join(nodes), "script_sha": prov["script_sha"],
                  "git_commit": prov["git_commit"], "seed": L.SEED})
    status = "crash"
    gate_fail: list[str] = []
    t0 = time.time()
    rss_peak = 0.0

    def tick():
        nonlocal rss_peak
        try:
            import psutil
            rss_peak = max(rss_peak, psutil.Process().memory_info().rss / 1e9)
        except Exception:
            pass

    try:
        # ---- доки + стор + выравнивание (гейты ДО чисел) ----
        tk.stage("docs")
        docs, lens = L.load_docs(n_docs)
        st = torch.load(L.STORE, map_location="cpu", mmap=True, weights_only=False)
        T_d = np.asarray(st["T_d"], int)
        zF_rows_full = st["z_F_rows"].float()
        E_F = st["E_F"].float()
        E_rows = E_F[st["rows"].long()]
        rows = (T_d[:n_docs] - L.ROWMIN).astype(int)
        n_pos = int(rows.sum())
        starts = np.concatenate([[0], np.cumsum(rows[:-1])])
        zF_rows = zF_rows_full[:n_pos]
        del zF_rows_full
        # ГЕЙТ M9 (ТЗ §3г): проверяем фактический ROWMIN из кода, а не число из meta.
        assert int((T_d[:n_docs] - L.ROWMIN).sum()) == n_pos, "rows != T_d - ROWMIN"
        assert n_pos == zF_rows.shape[0], f"rows {n_pos} != zF_rows {zF_rows.shape[0]}"
        if not a.smoke:
            assert n_pos == L.N_FULL, f"стор {n_pos} != {L.N_FULL}"
        print(f"[docs] доков {n_docs} позиций {n_pos} ROWMIN={L.ROWMIN} "
              f"(rows/док = T_d-{L.ROWMIN})", flush=True)
        if list(lens) != list(T_d[:n_docs]):
            gate_fail.append("G-align: T_d != стору (выравнивание позиций нарушено)")
        import hashlib
        texts = json.loads(L.PIN.read_text(encoding="utf-8"))["texts"][:n_docs]
        sha = [hashlib.sha256(t.encode()).hexdigest()[:16] for t in texts]
        if sha != list(st["doc_sha"])[:n_docs]:
            gate_fail.append("G-align: doc_sha != стору")
        print(f"[G-align] {'OK' if not gate_fail else 'FAIL: ' + str(gate_fail)}", flush=True)
        tick()

        # ---- fp-референс ----
        tk.stage("model")
        m_fp = L.load_model()
        fp_targets = L.path_targets(m_fp)
        fp_refs = {n: p for n, p in fp_targets}
        assert m_fp.model.embed_tokens.weight.data_ptr() == m_fp.lm_head.weight.data_ptr()
        tick()

        # ---- узлы: fp (референс agree + пол) → rtn8 → rtn3 → gptq3 → rtn2 → gptq2 ----
        tk.stage("nodes")
        os.makedirs(ACT_DIR, exist_ok=True)
        res: dict = {}
        for nm in nodes:
            tn = time.time()
            model = m_fp if nm == "fp" else L.load_model()
            assert model.model.embed_tokens.weight.data_ptr() == \
                model.lm_head.weight.data_ptr(), f"{nm}: tied нарушен ДО кванта"
            emb_before = model.model.embed_tokens.weight.detach().clone()
            handles = L.attach_act_hooks(model, fp_targets, ACT_DIR) if nm == "fp" else None
            r = L.run_node(nm, model, docs, zF_rows, E_rows, E_F, fp_refs, ACT_DIR,
                           n_pos, starts, rows, equiv_check=(nm == EQ_CAND))
            if handles is not None:
                L.detach_act_hooks(handles, ACT_DIR)
            # tied проверяем на ДРУГИХ объектах (не data_ptr самого на себя — само-
            # аудит r2: первая версия сравнивала тензор с собой и была тождественно true)
            ok_ptr = model.model.embed_tokens.weight.data_ptr() == \
                model.lm_head.weight.data_ptr()
            d_emb = float((model.model.embed_tokens.weight - emb_before).abs().max())
            if nm != "fp" and not (ok_ptr and d_emb == 0.0):
                gate_fail.append(f"G-tied[{nm}]: ptr_ok={ok_ptr} max|Δembed|={d_emb:.2e}")
            del model, emb_before
            gc.collect()
            res[nm] = r
            print(f"[{nm}] build {r['t_build']:.0f}с fit {r['t_fit']:.0f}с "
                  f"fwd {r['t_fwd']:.0f}с metrics {r['t_metrics']:.0f}с "
                  f"KL_pos={r['m']['kl_pos'].mean():.6f} (всего {time.time()-t0:.0f}с)",
                  flush=True)
            tk.point({"stage": f"node_{nm}", "stage_s": round(tk.t(), 1),
                      "node_s": round(time.time() - tn, 1)})
            tick()

        # ---- гейты ----
        tk.stage("gates")
        z_fp = res["fp"]["m"]["z"]
        logpf_id = torch.softmax(z_fp[:64].double(), dim=-1).clamp_min(1e-30).log()
        d_id = float(np.max(np.abs(L.kl_shared(z_fp[:64], logpf_id))))
        del logpf_id
        if d_id > 1e-20:
            gate_fail.append(f"G-a: {d_id:.3e} > 1e-20")
        corr = float(np.corrcoef(z_fp.flatten().numpy(), zF_rows.flatten().numpy())[0, 1])
        floor_r2 = float(L.kl_shared(z_fp, torch.softmax(zF_rows.double(), dim=-1)
                                     .clamp_min(1e-30).log()).mean())
        gb_ok = bool(corr >= 0.999 and floor_r2 <= 1e-4)
        if not gb_ok:
            gate_fail.append(f"G-b: corr={corr:.6f}, mean_kl={floor_r2:.3e}")
        d_eq = res[EQ_CAND]["m"].get("d_eq", float("nan"))
        if not (d_eq <= 1e-12):
            gate_fail.append(f"G-экв: {d_eq:.3e} > 1e-12 — другая метрика")
        nll_nan_design = np.zeros(n_pos, dtype=bool)
        for d in range(n_docs):
            if rows[d] >= 1:
                nll_nan_design[starts[d] + rows[d] - 1] = True
        nan_bits = [nm for nm in res if res[nm]["nan_target"]]
        for nm in res:
            m = res[nm]["m"]
            if not np.isfinite(m["kl_pos"]).all():
                nan_bits.append(f"{nm}.kl_pos")
            nllv = m["nll"]
            if ((~np.isfinite(nllv)) != nll_nan_design).any():
                nan_bits.append(f"{nm}.nll")
        if nan_bits:
            gate_fail.append("G-NaN: " + ",".join(nan_bits))
        print(f"[gates] G-a={d_id:.3e} G-b corr={corr:.6f} floor_r2={floor_r2:.3e} "
              f"G-экв({EQ_CAND})={d_eq:.3e} G-NaN={nan_bits} → gate_fail={gate_fail}",
              flush=True)
        del res["fp"]["m"]["z"], z_fp
        tick()

        # ---- per-doc статистика + persist (C-канал и paired-бутстрап) ----
        tk.stage("stats")
        pd_kl = {nm: per_doc_arr(res[nm]["m"]["kl_pos"], starts, rows) for nm in res}
        pd_nll = {nm: per_doc_arr(res[nm]["m"]["nll"], starts, rows) for nm in res}
        arg_fp = res["fp"]["m"]["arg1"]
        # agree хранится СЧЁТЧИКОМ совпадений на документ (не долей): главный агрегат —
        # Σcounts/Σrows (взвешенный по позициям), доля-на-доке публикуется как подканал
        # (замечание круга 2 №4: среднее невзвешенных долей по T_d=18…61 — другая нормировка).
        cnt = {nm: (res[nm]["m"]["arg1"] == arg_fp).astype(np.float64)
               for nm in res if nm != "fp"}
        pd_agr_frac = {nm: per_doc_arr(cnt[nm], starts, rows) for nm in cnt}
        pd_agr_cnt = {nm: np.array([cnt[nm][int(starts[d]):int(starts[d] + rows[d])].sum()
                                    for d in range(n_docs)]) for nm in cnt}
        assert all(v.shape == (n_docs,) for v in pd_kl.values()), "per-doc форма"
        idx_doc = doc_boot(pd_kl, N_BOOT, BOOT_SEED)
        idx_agr = doc_boot(pd_agr_cnt, N_BOOT, BOOT_SEED_AGR) if pd_agr_cnt else None
        rows_f = rows.astype(np.float64)
        agree_w = {nm: float(pd_agr_cnt[nm].sum() / rows_f.sum()) for nm in pd_agr_cnt}
        agree_u = {nm: float(pd_agr_frac[nm].mean()) for nm in pd_agr_frac}

        # C-канал: чёт/нечёт документы (и eq-doc, и взвешенная agree — одинаковой нормировки)
        even = np.arange(0, n_docs, 2)
        odd = np.arange(1, n_docs, 2)
        c_chan = {}
        for nm in res:
            c_chan[nm] = {"eq_doc": float(pd_kl[nm].mean()),
                          "even_docs": float(pd_kl[nm][even].mean()),
                          "odd_docs": float(pd_kl[nm][odd].mean())}
            c_chan[nm]["spread_even_odd"] = abs(c_chan[nm]["even_docs"] - c_chan[nm]["odd_docs"])
        for nm in pd_agr_cnt:
            ae = pd_agr_cnt[nm][even].sum() / rows_f[even].sum()
            ao = pd_agr_cnt[nm][odd].sum() / rows_f[odd].sum()
            c_chan[nm]["agree_even"] = float(ae)
            c_chan[nm]["agree_odd"] = float(ao)
            c_chan[nm]["spread_agree_even_odd"] = float(abs(ae - ao))
        spread_c = max(v["spread_even_odd"] for v in c_chan.values())

        nodes_stat = {}
        for nm in res:
            b = pd_kl[nm][idx_doc].mean(1)
            e = {"kl_pos_mean": float(res[nm]["m"]["kl_pos"].mean()),
                 "kl_eq_doc": float(pd_kl[nm].mean()),
                 "kl_eq_doc_ci": ci_of(b),
                 "t_build": res[nm]["t_build"], "t_fit": res[nm]["t_fit"],
                 "t_fwd": res[nm]["t_fwd"], "t_metrics": res[nm]["t_metrics"]}
            if nm != "fp":
                ba = pd_agr_cnt[nm][idx_agr].sum(1) / rows_f[idx_agr].sum(1)
                e["agree1"] = agree_w[nm]                # главный: взвешенный по позициям
                e["agree1_ci"] = ci_of(ba)
                e["agree1_unweighted_doc"] = agree_u[nm]  # подканал: среднее невзвешенных долей
                e["agree1_norms_spread"] = abs(agree_w[nm] - agree_u[nm])
            nodes_stat[nm] = e
        tick()

        # ---- SMOKE: гейты + узлы, ответы не считаются (нет узлов b3/b2 и r1-сверки) ----
        if a.smoke:
            out = {"meta": {"machine": MACHINE, "machine_subrevision": REVISION,
                            "scope": "smoke", "nodes": nodes, "n_docs": n_docs,
                            "n_pos": n_pos, "rowmin": L.ROWMIN,
                            "script_sha": prov["script_sha"],
                            "git_commit": prov["git_commit"],
                            "store_sha256": sha256_file(L.STORE),
                            "wall_s": round(time.time() - t0, 1),
                            "note": "SMOKE: конвейер (стейджи/гейты/per-doc/per-npz/trackio), "
                                    "вердикты не публикуются"},
                   "gates": {"gate_fail": gate_fail, "floor_r2": floor_r2,
                             "g_a_identity": d_id, "g_equiv": d_eq},
                   "nodes": {nm: {"kl_eq_doc": float(pd_kl[nm].mean()),
                                  "agree1": (None if nm == "fp" else agree_w[nm]),
                                  "t_fwd": res[nm]["t_fwd"]} for nm in res}}
            if gate_fail:
                print(f"[smoke] TB7E_SMOKE_GATE_FAIL {gate_fail}", flush=True)
                status = "gate_fail"
                tk.finish(status="gate_fail", extra={"gate_fail": gate_fail})
                return 2
            write_artifact(json_safe(out), out_path, meta=prov)
            print(f"[smoke] {out_path} wall={time.time()-t0:.0f}с", flush=True)
            print("TB7E_SMOKE_DONE", flush=True)
            status = "ok"
            L._cleanup_act(ACT_DIR, ok=True)
            tk.finish(status="ok", extra={"smoke": True})
            return 0

        # ---- E-канал ----
        tk.stage("answers")
        r1 = json.load(open(R1_ARTIFACT, encoding="utf-8"))
        e1 = {"kind": "ЗДОРОВЬЕ МАШИНЫ (гейтит вердикты)",
              "floor_r1": FLOOR_R1, "floor_r2": floor_r2, "ratio": floor_r2 / FLOOR_R1,
              "band": [FLOOR_R1 / FLOOR_RATIO_MAX, FLOOR_R1 * FLOOR_RATIO_MAX],
              "ratio_max": FLOOR_RATIO_MAX,
              "pass": bool(FLOOR_R1 / FLOOR_RATIO_MAX <= floor_r2 <= FLOOR_R1 * FLOOR_RATIO_MAX),
              "band_kind": "заказанный широкий допуск (×10), НЕ выведен — публикуется как заказанный",
              "source_r1": R1_FLOOR_SRC}
        # E-(ii) ЯКОРЬ/ТЕОРИЯ — НЕ гейтит вердикты (замечание круга 2 №1: прежний
        # «D(rtn8) ≤ 10×floor» был красным заранее: rtn8 = 5.6627e-4 ≈ 1.8e7 × floor.
        # Расхождение предсказания — НАХОДКА, а не основание обнулять ответы.
        d_r8 = float(pd_kl["rtn8"].mean())
        d_r2 = float(pd_kl["rtn2"].mean())
        theo = {"kind": "проверка предсказания (НЕ гейтит)",
                "theory": "шаг rtn halving ⇒ урон ×4 на бит ⇒ D(rtn2)/D(rtn8) ≈ 4^6",
                "theory_ratio": float(THEORY_RATIO_2_8),
                "observed_ratio_r2": d_r2 / d_r8,
                "observed_ratio_head_published": R1_RTN2 / PILOT_RTN8,
                "theory_head_published": R1_RTN2 / PILOT_RTN8 / THEORY_RATIO_2_8,
                "band": [THEORY_RATIO_2_8 / 10.0, THEORY_RATIO_2_8 * 10.0],
                "in_band": bool(THEORY_RATIO_2_8 / 10.0 <= d_r2 / d_r8 <= THEORY_RATIO_2_8 * 10.0),
                "sources": {"rtn2_head_512": "exp125_sb6_tb7b_ladder_r3.json:nodes.rtn2.kl_eq_doc",
                            "rtn8_pilot_64docs": R1_ARTIFACT.replace(
                                "exp126_tb7c_fwd_ladder_r1", "exp126_tb7c_pilot_r1")}}
        # E-(iii) воспроизводимость против r1 (per-doc в r1 нет — сравнение агрегатов с CI r1)
        e3 = {}
        for nm in ("rtn8", "rtn3", "gptq3", "rtn4", "gptq4", "rtn2", "gptq2"):
            if nm in r1["nodes"]:
                lo1, hi1 = r1["nodes"][nm]["kl_eq_doc_ci"]
                d1 = float(r1["nodes"][nm]["kl_eq_doc"])
                e3[nm] = {"r1": d1, "r2": float(pd_kl[nm].mean()),
                          "ln_diff": float(np.log(float(pd_kl[nm].mean()) / d1)),
                          "r1_ci_covers_r2": bool(lo1 <= float(pd_kl[nm].mean()) <= hi1)}
            else:
                e3[nm] = {"r1": None, "r2": float(pd_kl[nm].mean()),
                          "note": "узла нет в r1 (новый бит) — сверка невозможна"}

        # ---- Q1 (правило ТЗ §1): Δ истинно парной, все четыре узла из ЭТОГО прогона ----
        const4_r1 = float(np.log(float(r1["nodes"]["rtn4"]["kl_eq_doc"]))
                          - np.log(float(r1["nodes"]["gptq4"]["kl_eq_doc"])))
        ln = {nm: np.log(pd_kl[nm]) for nm in ("rtn3", "gptq3", "rtn4", "gptq4")}
        q1_delta = paired_delta(ln["rtn3"] - ln["gptq3"], ln["rtn4"] - ln["gptq4"], idx_doc,
                                "Δ = [lnD_rtn3−lnD_gptq3] − [lnD_rtn4−lnD_gptq4], paired по 512 докам")
        # дескриптив прежней (отозванной) редакции: b4 как константа из r1 — CI был сдвинутой
        # шириной CI(ln G_3); публикуется, чтобы история версии правила была читаемой
        gain3 = paired_delta(ln["rtn3"], ln["gptq3"], idx_doc, "ln G_3 (это же, что Δ при b4=0)")
        withdrawn = {"ci_shift_of_constant_variant": [gain3["ci"][0] - const4_r1,
                                                      gain3["ci"][1] - const4_r1],
                     "why_withdrawn": "замечание круга 2 №2: сдвиг константой не переносит ошибку "
                                      "G_4 (≈2.6%), поэтому CI завышал мощность"}
        g3 = float(pd_kl["rtn3"].mean() / pd_kl["gptq3"].mean())
        g4 = float(pd_kl["rtn4"].mean() / pd_kl["gptq4"].mean())
        g2 = float(pd_kl["rtn2"].mean() / pd_kl["gptq2"].mean())
        q1 = {
            "rule": "YES ⇔ CI95(Δ)<0; NO ⇔ CI95(Δ)>0; UNANSWERABLE ⇔ накрывает 0 "
                    "(ТЗ §1 Q1,paired по 512 документам, nboot 6000, все 4 узла из r2)",
            "D": "nodes.*.kl_eq_doc (eq-doc — главная нормировка)",
            "ln_gain_b3": float(np.log(g3)), "ln_gain_b4": float(np.log(g4)),
            "delta_b3_minus_b4": q1_delta,
            "withdrawn_constant_variant": withdrawn,
            "G3": g3, "G4": g4, "G2": g2,
            "G4_from_r1": float(np.exp(const4_r1)),
            "G3_inside_G2_G4": bool(min(g2, g4) <= g3 <= max(g2, g4)),
            "verdict": q1_delta["verdict_branch"],
        }
        if not e1["pass"]:
            q1["verdict"] = "UNANSWERABLE (пол машины вне допуска — E-(i))"
        q1_pos = per_pos_delta(res["rtn3"]["m"]["kl_pos"], res["gptq3"]["m"]["kl_pos"],
                               BOOT_SEED_POS, "per-pos подканал Δ(b3)")

        # ---- Q2 (правило ТЗ §1, исчерпывающее разбиение A/B/C/UNANSWERABLE) ----
        ag = {nm: nodes_stat[nm].get("agree1") for nm in nodes_stat}
        ag3 = float(ag["gptq3"])
        ag3_ci = nodes_stat["gptq3"]["agree1_ci"]
        ag4 = float(ag["gptq4"])
        agr3 = float(ag["rtn3"])
        if ag3 >= AGREE_THRESHOLD:
            q2_verdict = "C «порог не пройден» (a3 ≥ 0.5 — сход резче шага бита)"
        elif ag3_ci[0] < AGREE_THRESHOLD < ag3_ci[1]:
            q2_verdict = "UNANSWERABLE (a3<0.5 и CI a3 накрывает 0.5 — мощность)"
        elif ag3 <= agr3:
            q2_verdict = ("B «сход есть, преимущества метода нет» — ПУБЛИКУЕМАЯ НАХОДКА "
                          "(ветка добавлена кругом 2 ревью: раньше не покрывалась ничем)")
        elif ag4 > AGREE_THRESHOLD:
            q2_verdict = "A «сход подтверждён»"
        else:
            q2_verdict = ("C (прочее): a3<0.5, a3>rtn3, но gptq4 ≤ 0.5 — «до»-порога нет; "
                          "публикуется как есть")
        q2 = {"rule": "разбиение A/B/C/UNANSWERABLE (ТЗ §1 Q2; a3 = agree_full(gptq3), "
                      "взвешенное по позициям): A ⇔ a3<0.5 И a3>rtn3 И gptq4>0.5; "
                      "B ⇔ a3<0.5 И a3≤rtn3; UNANSWERABLE ⇔ a3<0.5 И CI накрывает 0.5; "
                      "C ⇔ a3≥0.5 (или прочее, не покрытое A/B/U)",
              "a3_agree_full_gptq3": ag3, "a3_ci": ag3_ci,
              "agree_full_gptq4": ag4, "agree_full_rtn3": agr3,
              "agree_full_rtn4": float(ag["rtn4"]),
              "agree_full_rtn2": float(ag["rtn2"]), "agree_full_gptq2": float(ag["gptq2"]),
              "agree_dead_line": AGREE_DEAD,
              "gptq3_below_dead_line": bool(ag3 < AGREE_DEAD),
              "verdict": q2_verdict}
        if not e1["pass"]:
            q2["verdict"] = "UNANSWERABLE (пол машины вне допуска — E-(i))"

        # ---- B-подканал: нормировки и ранговая статистика ----
        b_chan = {
            "per_pos_delta_b3": q1_pos,
            "eq_doc_vs_per_pos_ratio": {nm: {"eq_doc": nodes_stat[nm]["kl_eq_doc"],
                                             "per_pos": nodes_stat[nm]["kl_pos_mean"]}
                                        for nm in res},
            "note": "вердикты Q1/Q2 — по eq-doc; per-pos публикуется как вторая нормировка "
                    "прецедентом TB6 (смена нормировки меняет доли)",
        }

        out = {
            "meta": {
                "machine": MACHINE, "machine_subrevision": REVISION,
                "scope": "smoke" if a.smoke else "full",
                "nodes": nodes, "threads": 8, "n_docs": n_docs, "n_pos": n_pos,
                "rowmin": L.ROWMIN,
                "rows_def": f"рядов на док = T_d - ROWMIN = T_d - {L.ROWMIN} "
                            "(assert в коде, не в meta)",
                "last_row_no_target": "последний ряд дока без целевого токена → NaN в NLL",
                "spec": "docs/TZ_E16S_SB6_TB7E.md",
                "framework_import": "sb6_tb7c_fwd_ladder (r1) — те же определения KL/agree",
                "script_sha": prov["script_sha"], "git_commit": prov["git_commit"],
                "git_dirty_at_launch": prov.get("git_dirty_at_launch"),
                "store": L.STORE, "store_sha256": sha256_file(L.STORE),
                "pin": str(L.PIN), "activations": ACT_DIR,
                "perdoc_npz": NPZ, "seed": L.SEED, "nboot": N_BOOT,
                "boot_seeds": {"doc": BOOT_SEED, "pos": BOOT_SEED_POS, "agree": BOOT_SEED_AGR},
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "wall_s": round(time.time() - t0, 1), "rss_peak_gb": round(rss_peak, 2),
            },
            "gates": {
                "g_align": {"pass": not any(g.startswith("G-align") for g in gate_fail)},
                "g_a_identity": {"max_abs": d_id, "threshold": 1e-20, "pass": d_id <= 1e-20},
                "g_b_store": {"corr": corr, "mean_kl": floor_r2,
                              "thresholds": {"corr": 0.999, "mean_kl": 1e-4}, "pass": gb_ok},
                "g_equiv": {"node": EQ_CAND, "max_abs": d_eq, "threshold": 1e-12,
                            "pass": bool(d_eq <= 1e-12)},
                "g_tied": {"pass": not any(g.startswith("G-tied") for g in gate_fail)},
                "g_nan": {"nan_bits": nan_bits, "pass": not nan_bits},
                "gate_fail": gate_fail,
            },
            "nodes": nodes_stat,
            "channels": {"C_even_odd": {"per_node": c_chan, "spread_max": spread_c},
                         "B_norms_rank": b_chan,
                         "E_controls": {"floor_machine_gates_verdict": e1,
                                        "theory_anchor_not_gating": theo,
                                        "reproducibility_vs_r1": e3},
                         "D_axis": "в этом прогоне НЕ покрывается (долг: сверка readout-канала "
                                   "с Kaggle-T4-портом TB8); без третьей оси вердикт публикуется "
                                   "как SINGLE_METHOD (замечание круга 2 №5б)",
                         },
            "q_answers": {"q1": q1, "q2": q2},
        }
        if gate_fail:
            print(f"[verdict] TB7E_NOT_VERIFIED gate_fail={gate_fail} — артефакт НЕ пишется",
                  flush=True)
            status = "gate_fail"
            tk.finish(status="gate_fail", extra={"gate_fail": gate_fail})
            return 2

        write_artifact(json_safe(out), out_path, meta=prov)
        np.savez_compressed(
            NPZ, n_docs=n_docs, starts=starts, rows=rows,
            **{f"kl_{nm}": pd_kl[nm] for nm in res},
            **{f"nll_{nm}": pd_nll[nm] for nm in res},
            **{f"agree_counts_{nm}": pd_agr_cnt[nm] for nm in pd_agr_cnt},
            **{f"agree_frac_{nm}": pd_agr_frac[nm] for nm in pd_agr_frac})
        print(f"[out] {out_path}\n[out] {NPZ}", flush=True)
        print(f"[Q1] {q1['verdict']} Δ={q1_delta['point']:.4f} "
              f"CI[{q1_delta['ci'][0]:.4f};{q1_delta['ci'][1]:.4f}] G3={g3:.3f} "
              f"G4={g4:.3f} G2={g2:.3f}", flush=True)
        print(f"[Q2] {q2['verdict']} agree_full(gptq3)={ag3:.4f} "
              f"CI[{ag3_ci[0]:.4f};{ag3_ci[1]:.4f}] vs rtn3={ag['rtn3']:.4f}", flush=True)
        print(f"[E] floor_r2/floor_r1={e1['ratio']:.3f} (допуск ×{FLOOR_RATIO_MAX}) "
              f"pass={e1['pass']}; теория D(rtn2)/D(rtn8)={theo['observed_ratio_r2']:.1f} "
              f"против 4^6={THEORY_RATIO_2_8} in_band={theo['in_band']} "
              f"(head-факт {theo['observed_ratio_head_published']:.1f})", flush=True)
        print(f"[C] spread(чёт/нечёт) max={spread_c:.6f}", flush=True)
        print("TB7E_DONE", flush=True)
        status = "ok"
        L._cleanup_act(ACT_DIR, ok=True)
        tk.finish(status="ok", extra={"q1": q1["verdict"], "q2": q2["verdict"],
                                      "wall_s": round(time.time() - t0, 1)})
        return 0
    finally:
        if status != "ok":
            L._cleanup_act(ACT_DIR, ok=False)
            tk.finish(status=status, extra={"gate_fail": gate_fail})


if __name__ == "__main__":
    sys.exit(main())
