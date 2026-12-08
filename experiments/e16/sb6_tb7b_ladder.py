#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""exp125 — TB7b ЛЕСТНИЦА «метод × биты», REDUCE-скоуп (8 узлов), полный стор 30 748 позиций.

Спека: docs/dynamic/SB6_TB7B_OFFLINE_LADDER.md (r2.2). Скоуп REDUCE — по предзаписанному
STOP-правилу п.7, исполненному пилотом exp124 (results/E16s/exp124_sb6_tb7b_pilot_r1.json):
total_est = 18282 с > 14400 с ⇒ 8 узлов: оба метода b∈{4,2} + nulls + terth2.

Узлы (сп. §3; per-node: build → stats → pass → del, память: один E' в резиденте):
  rtn4, rtn2 — fake_quant(E_F, b, 128) (rtn2 = симметричный тернарник {−s,0,+s}, s=absmax)
  gptq4, gptq2 — _quantize_gptq (тот же код, что exp45; gptq2 = 4 АСИММЕТРИЧНЫХ уровня
  по коду, не тернарник — это «метод GPTQ при b=2», тернарная альтернатива — узел terth2)
  randd4, randd2 — случайное возмущение, нормированное на drift(rtn(b)) (гейт 5.3)
  permd — rtn4 с перемешанными весами МЕЖДУ группами: per-row перестановка всех 1024
  столбцов (новый случайный разрез на группы по 128) → квант → обратная перестановка.
  (Перестановка ЦЕЛЫХ 128-блоков per-group-кванту не меняет — инвариант; перемешиваем
  отдельные веса, самопроверка: max|permd − rtn4| > 0.)
  terth2 — симметричный тернарник с ОДНЫМ оптимизированным скаляром t на группу:
  уровни {−t,0,+t}, 0 при |x| < t/2; t ∈ [0, absmax]; ТОЧНЫЙ минимум ‖E−E'‖_F² по
  вершинам дуг (r2.3: loss кусочно-выпукл — золотое сечение сходится в локальный
  минимум, замерено на синтезе: 1.2× хуже оптимума).

Наблюдаемые (сп. §4, одна функция на все узлы, одинаковые чанки/позиции — правило 1):
  KL(p_fp‖p_E') nat/поз (kl_shared, fp64-softmax), JSD, logit_rms = mean_pos
  ‖z_E'−z_fp‖_2/√V (формула зафиксирована здесь и в артефакте), agree@1.
  ppl-канал НЕ заявлен (в сторе нет id токенов).
Статистика (сп. §6): cluster-bootstrap по документам (512 кластеров, NBOOT=6000,
RNG-поток 20261209); ρ_method/отношения — ВНУТРИ пересамплирования (общие индексы).

Гейты (сп. §5, все до чисел ответа):
  5.1 |KL(rtn4) − 0.04557| ≤ 3×floor_head (floor_head = 1.603e-06 из артефакта exp124,
  читается из файла; допуск 4.809e-06). Прогон на 8 потоках — как в exp123 (машина,
  давшая 0.04557), чтобы исключить поток-артефакт из сравнения.
  5.2 bits=1 ⇒ NaN: exec-проверка designed-сценария (без guard: qmax=0 ⇒ scale=inf ⇒
  0·inf = NaN) + assert bits≥2 в квантайзере ДО вызова.
  5.3 drift-match: |drift(randd(b)) − drift(rtn(b))| ≤ 1e-6 (измерено в том же прогоне).
  5.4 NaN/Inf по всем E' (на момент прохода узла) и метрикам.
  5.5 монотонность D(rtn2) vs D(rtn4) — НЕ гейт, а находка.
  5.6 одинаковая выборка — полный стор, одни чанки для всех узлов (структурно).

Машина: disk-only (стор /data/e16s_sb2/sb2_store_b4.pt), CPU, 8 потоков. Ревизия r3
(08.12: pre-launch-ревью r2 (SB6_TB7B_LADDER_CODE_REVIEW.md) — VERDICT: REVISE, 1 FATAL:
гейт 5.1 сравнивал PER-POS mean с eq-doc-целевым 0.04557 (exp123: D["head"] =
per_doc(kl_qe).mean(), sb6_damage_split.py:157/244; имя поля mean_nat_per_pos —
misnomer; проверено по артефакту: eq=0.0455714727 Δ=1.5e-06 vs per-pos=0.0453689645
Δ=2.01e-04 = 42× допуск 4.809e-06 — правильный прогон гарантированно gate_fail).
r3-фиксы (до данных, ни r1 ни r2 не дали артефакта): (1) гейт 5.1 — eq-doc mean;
(2) гейт 5.4 — NaN/Inf и по E_p (сп. §5 п.4 «по всем E' и метрикам», реализация
проверяла только метрики); (3) q3: публикуются ОБА paired-CI (gptq2 и terth2),
выбор пары по point-estimate объявлен post-hoc-ограничением. r1-прогон (RUN_RC=1,
randd4, 4/8 узла потеряны) — в логе exp125_tb7b_ladder_r1_crash.log и trackio (crash);
r2 не запускался (ревью до лонча).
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
sys.path.insert(0, os.path.join(REPO, "experiments", "e31_40"))
from e16s_sb1 import field_metrics, readout_logits      # noqa: E402  определения линии
from e16s_sb2_extract import fake_quant                 # noqa: E402  тот же квантайзер (факт 10)
from exp39b_ptq_perturbation import _quantize_gptq      # noqa: E402  тот же код GPTQ, что exp45
from sb6_track import Trackio, provenance, sha256_file, write_artifact   # noqa: E402
from sb6_tb6_channel_geometry import json_safe          # noqa: E402

STORE = "/data/e16s_sb2/sb2_store_b4.pt"
PILOT_JSON = os.path.join(REPO, "results/E16s/exp124_sb6_tb7b_pilot_r1.json")
GATE51_TARGET = 0.04557        # факт 3b: exp123 head-only, CI [0.04476, 0.04642]
N_FULL = 30748
CH = 192
NBOOT = 6000
BOOT_SEED = 20261209
SEED = 20261208
PERMD_REF_ROWS = 4096          # самопроверка permd vs rtn4 (16 МБ, сохраняется на первом узле)
RUN = "exp125_tb7b_ladder_r3"
OUT = "results/E16s/exp125_sb6_tb7b_ladder_r3.json"
NODES = ["rtn4", "rtn2", "gptq4", "gptq2", "randd4", "randd2", "permd", "terth2"]
LOGIT_RMS_DEF = "logit_rms = mean_pos ||z_E' - z_fp||_2 / sqrt(V) — «цена логитов» (сп. §4, " \
                "формула зафиксирована в скрипте; наблюдаемое, не гейт)"


def kl_shared(z_c: torch.Tensor, logpf: torch.Tensor) -> np.ndarray:
    """KL(C‖F) — слово в слово из exp123/exp124 (то же определение, что field_metrics)."""
    pe = torch.softmax(z_c.double(), dim=-1)
    m = pe > 0
    kl = (pe * (pe.log().masked_fill(~m, 0.0) - logpf)).sum(1)
    return kl.detach().cpu().numpy().astype(float)


def jsd(z_c: torch.Tensor, z_f: torch.Tensor) -> np.ndarray:
    """JSD(p_C ‖ p_F), fp64-softmax с обеих сторон; маска на нули как в kl_shared."""
    p = torch.softmax(z_c.double(), dim=-1)
    q = torch.softmax(z_f.double(), dim=-1)
    m = 0.5 * (p + q)

    def _kl(a, b):
        aa = a > 0
        return (a * (a.log().masked_fill(~aa, 0.0)
                     - b.log().masked_fill(~aa, 0.0))).sum(1)
    return ((_kl(p, m) + _kl(q, m)) * 0.5).detach().cpu().numpy().astype(float)


def fake_quant_noguard(w: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    """Тело fake_quant БЕЗ assert (для exec-проверки гейта 5.2: bits=1 ⇒ NaN)."""
    x = w.detach().to(torch.float32)
    out_f, in_f = x.shape
    qmax = float(2 ** (bits - 1) - 1)
    if in_f % group == 0:
        g = in_f // group
        xr = x.reshape(out_f, g, group)
        scale = xr.abs().amax(dim=2, keepdim=True).clamp_min(1e-12) / qmax
        return ((xr / scale).round().clamp_(-qmax, qmax) * scale).reshape(out_f, in_f)
    scale = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
    return (x / scale).round().clamp_(-qmax, qmax) * scale


def build_terth2(E: torch.Tensor, row_block: int = 124160) -> torch.Tensor:
    """Оптимизированный симметричный тернарник (сп. §3, terth2): ОДИН скаляр t ≥ 0 на
    группу; уровни {−t,0,+t}, 0 при |x| < t/2. Точный минимум ‖E−E'‖_F²: loss кусочно-
    выпукл (дуги — квадратичные, в углах t=2|x_j| скат убывает), поэтому минимум — только
    в вершинах дуг t = mean(m крупнейших |x|) или на границах (угол никогда не минимум —
    скат скачет вниз; проверено аргументом + синтезом). Кандидаты: m = 1..128 + t=0.
    (r2-спека писала «золотое сечение 30 ит.» — оно сходится в ЛОКАЛЬНЫЙ минимум на
    немонотонном loss; заменено точным методом ДО данных, r2.3.)"""
    V, Dd = E.shape
    g = Dd // 128
    xr = E.reshape(V, g, 128)
    xabs = xr.abs()
    xsig = xr.sign()
    ar = torch.arange(1, 129, dtype=torch.float32, device=E.device).view(1, 1, 128)
    # по блокам строк: y [b,g,128], t_cand [b,g,128], best [b,g]
    best_t = torch.empty(V, g, dtype=torch.float32, device=E.device)
    for i0 in range(0, V, row_block):
        i1 = min(i0 + row_block, V)
        y = xabs[i0:i1].sort(dim=2, descending=True).values   # [b,g,128] по убыванию
        t_cand = y.cumsum(dim=2) / ar                        # вершины: mean(m крупнейших)
        y2 = y * y
        # инициализация: t = 0 (L = Σy² — максимум, но валидный кандидат)
        best_L = y2.sum(2).clone()                            # [b,g]
        best_t_b = torch.zeros(i1 - i0, g, dtype=torch.float32, device=E.device)
        for k in range(128):
            t = t_cand[:, :, k]                               # [b,g]
            mask = y >= 0.5 * t.unsqueeze(2)                  # [b,g,128]
            L = ((y - t.unsqueeze(2)) ** 2).where(mask, torch.zeros_like(y)).sum(2) \
                + (y2 * (~mask).float()).sum(2)               # [b,g]
            better = L < best_L
            best_L = torch.where(better, L, best_L)
            best_t_b = torch.where(better, t, best_t_b)
        best_t[i0:i1] = best_t_b
        del y, t_cand, y2
    th = (0.5 * best_t).unsqueeze(2)
    q = best_t.unsqueeze(2) * xsig.where(xabs >= th, torch.zeros_like(xabs))
    return q.reshape(V, Dd)


def build_permd(E: torch.Tensor, seed: int, block: int = 8192) -> torch.Tensor:
    """permd: rtn4 с перемешанными весами МЕЖДУ группами (per-row перестановка всех
    столбцов → квант на новом разрезе на группы по 128 → обратная перестановка).
    Батчами по `block` строк (память); обратная перестановка — scatter (биекция,
    без массива инверсии)."""
    V, Dd = E.shape
    rng = np.random.default_rng(seed)
    out = torch.empty_like(E)
    for i0 in range(0, V, block):
        i1 = min(i0 + block, V)
        perm = np.argsort(rng.integers(0, Dd, size=(i1 - i0, Dd), dtype=np.int32),
                          axis=1, kind="stable")
        pidx = torch.from_numpy(perm)
        rows = torch.arange(i0, i1, device=E.device).unsqueeze(1)
        E_perm = E[rows, pidx]                       # [b, Dd]: E_perm[i,j] = E[i0+i, pidx[i,j]]
        E_q_perm = fake_quant(E_perm, 4, 128)
        out[rows, pidx] = E_q_perm                  # scatter: out[r, pidx[r,j]] = E_q_perm[r,j]
    return out


def node_stats(E_p: torch.Tensor, E: torch.Tensor) -> dict:
    """Служебные величины узла (сп. §4): drift, rel_err (как факт 2), уровни, ненулевых."""
    diff = (E_p - E).abs()
    return {"drift": float((diff.norm() / E.norm()).item()),
            "rel_err": float((diff.mean() / E.abs().mean()).item()),
            "n_levels": int(torch.unique(E_p).numel()),
            "frac_nonzero": float((E_p != 0).float().mean().item())}


def per_doc_means(x: np.ndarray, starts: np.ndarray, rows: np.ndarray, n_docs: int) -> np.ndarray:
    """Среднее по документам (eq-doc) из per-pos массива — определение, давшее 0.04557
    в exp123 (D["head"] = per_doc(kl_qe); sb6_damage_split.py:151-158, 244)."""
    out = np.empty(n_docs)
    for d in range(n_docs):
        s, t = int(starts[d]), int(starts[d] + rows[d])
        out[d] = x[s:t].mean()
    return out


def main() -> int:
    t0 = time.time()
    prov = provenance(os.path.abspath(__file__))
    tk = Trackio(RUN, {"device": "cpu", "model": "disk-only (store)", "revision": "r3",
                       "store": STORE, "scope": "REDUCE (pilot exp124, STOP-правило r2.2)",
                       "nodes": NODES, "nboot": NBOOT, "threads": 8,
                       "script_sha": prov["script_sha"], "git_commit": prov["git_commit"],
                       "seed": SEED})
    status = "crash"
    gate_fail: list[str] = []
    try:
        torch.set_num_threads(8)   # как в exp123 (машина, давшая GATE51_TARGET 0.04557)
        tk.stage("load")
        st = torch.load(STORE, map_location="cpu", mmap=True, weights_only=False)
        hF = st["h_F"]
        E = st["E_F"].float()
        T_d = np.asarray(st["T_d"], int)
        rows = T_d - 2
        n_pos = int(rows.sum())
        assert n_pos == N_FULL, f"стор {n_pos} != {N_FULL}"
        n_docs = int(T_d.size)
        starts = np.concatenate([[0], np.cumsum(rows[:-1])])
        print(f"[load] store OK: n_pos={n_pos} docs={n_docs} E {tuple(E.shape)}", flush=True)

        with open(PILOT_JSON, encoding="utf-8") as f:
            pilot = json.load(f)
        floor_head = float(pilot["floor_head"]["value"])
        gate51_tol = 3.0 * floor_head
        print(f"[gate5.1] floor_head = {floor_head:.3e} из exp124 → допуск {gate51_tol:.3e}",
              flush=True)

        # ---- гейт 5.2: bits=1 ⇒ NaN (designed-сценарий guard'а, exec-проверка) ----
        tk.stage("gate_5_2")
        q1 = fake_quant_noguard(E[:8], 1, 128)
        g52_nan = bool(torch.isnan(q1).any().item())
        try:
            fake_quant(E[:8], 1, 128)
            g52_guard = False
        except AssertionError:
            g52_guard = True
        print(f"[5.2] без guard bits=1: NaN={g52_nan}; с guard: AssertionError={g52_guard}",
              flush=True)
        if not (g52_nan and g52_guard):
            gate_fail.append(f"5.2: NaN={g52_nan}, guard={g52_guard} — оба должны быть True")
        del q1

        # ---- per-node: build → stats → pass → del ----
        tk.stage("nodes_pass")
        kl = {nm: np.empty(n_pos) for nm in NODES}
        js = {nm: np.empty(n_pos) for nm in NODES}
        lr = {nm: np.empty(n_pos) for nm in NODES}
        ag = {nm: np.empty(n_pos) for nm in NODES}
        stats: dict = {}
        t_build: dict = {}
        ep_nan: dict = {}
        d_id, d_eq = 0.0, float("inf")
        permd_selfcheck = None
        d_perm = float("nan")

        def build_node(nm: str) -> torch.Tensor:
            tb = time.time()
            if nm == "rtn4":
                E_p = fake_quant(E, 4, 128)
            elif nm == "rtn2":
                E_p = fake_quant(E, 2, 128)
            elif nm == "gptq4":
                E_p = _quantize_gptq(E, hF.float(), 4, 128, 0.01, "cpu")
            elif nm == "gptq2":
                E_p = _quantize_gptq(E, hF.float(), 2, 128, 0.01, "cpu")
            elif nm in ("randd4", "randd2"):
                b = int(nm[-1])
                rng = np.random.default_rng(SEED + 100 * b)
                delta = torch.from_numpy(rng.standard_normal(E.shape).astype(np.float32))
                # a: точное нормирование в fp64, применение в fp32 (±1e-7 → 1 коррекция)
                a = torch.tensor(drift_rtn[b] * E.norm().item() / delta.norm().item(),
                                 dtype=torch.float64)
                achieved = drift_rtn[b]
                for _ in range(3):
                    cand = E + delta * float(a)
                    achieved = ((cand - E).norm() / E.norm()).item()
                    if abs(achieved - drift_rtn[b]) <= 1e-6:
                        break
                    a = a * torch.tensor(drift_rtn[b] / achieved, dtype=torch.float64)
                E_p = cand
                if abs(achieved - drift_rtn[b]) > 1e-6:
                    gate_fail.append(f"5.3: {nm} drift |Δ|={abs(achieved - drift_rtn[b]):.2e} > 1e-6")
                print(f"[build] {nm}: drift_target={drift_rtn[b]:.6e} achieved={achieved:.6e}",
                      flush=True)
                del delta
            elif nm == "permd":
                E_p = build_permd(E, SEED)
            elif nm == "terth2":
                E_p = build_terth2(E)
            else:
                raise ValueError(nm)
            t_build[nm] = round(time.time() - tb, 1)
            return E_p

        # drift(rtn) — нужен randd-узлам; считаем на первых двух узлах
        drift_rtn: dict = {}
        for ni, nm in enumerate(NODES):
            E_p = build_node(nm)
            stats[nm] = node_stats(E_p, E)
            ep_nan[nm] = bool(torch.isnan(E_p).any().item()) or bool(torch.isinf(E_p).any().item())
            if nm == "rtn4":
                drift_rtn[4] = stats["rtn4"]["drift"]
                permd_selfcheck = E_p[:PERMD_REF_ROWS].clone()   # 16 МБ
            if nm == "rtn2":
                drift_rtn[2] = stats["rtn2"]["drift"]
            if nm == "permd" and permd_selfcheck is not None:
                d_perm = float((E_p[:PERMD_REF_ROWS] - permd_selfcheck).abs().max().item())
                del permd_selfcheck
                print(f"[permd] self-check: max|permd − rtn4| = {d_perm:.4e} (обязан быть > 0)",
                      flush=True)
                if d_perm == 0.0:
                    gate_fail.append("permd: идентичен rtn4 — перестановка не изменила квант")
            tk.point({"stage": f"build_{nm}", "stage_s": round(tk.t(), 1),
                      "build_s": t_build[nm]})
            # ---- проход узла: одни чанки/позиции (правило 1, гейт 5.6) ----
            tnode = time.time()
            done = 0
            while done < n_pos:
                hi = min(n_pos, done + CH)
                sl = slice(done, hi)
                hC = hF[sl].float().contiguous()
                zF = readout_logits(hC, E)
                logpf = torch.softmax(zF.double(), dim=-1).clamp_min(1e-30).log()
                aF = zF.argmax(1).cpu().numpy()
                if ni == 0 and done == 0:
                    d_id = float(np.max(np.abs(kl_shared(zF[:64], logpf[:64]))))
                    z_q0 = readout_logits(hC[:64], E_p)
                    d_eq = float(np.max(np.abs(kl_shared(z_q0, logpf[:64]) -
                                             np.asarray(field_metrics(z_q0, zF[:64],
                                                                      keep_pos=True)["kl_pos"]))))
                    del z_q0
                z = readout_logits(hC, E_p)
                kl[nm][sl] = kl_shared(z, logpf)
                js[nm][sl] = jsd(z, zF)
                # logit_rms ПО ПОЗИЦИЯМ (заявленная формула: mean_pos ‖z−z_fp‖_2/√V —
                # r2: раньше было среднее по чанку на все позиции чанка — последняя
                # 28-позиционная ячейка перевешивалась в 192 раза)
                lr[nm][sl] = ((z - zF).pow(2).mean(1)).sqrt().cpu().numpy()
                ag[nm][sl] = (z.argmax(1).cpu().numpy() == aF).mean()
                del z, zF, logpf, aF
                done = hi
                if (done // CH) % 20 == 0 or done >= n_pos:
                    print(f"[{nm}] {done}/{n_pos} поз  (узел {time.time()-tnode:.0f} с, "
                          f"всего {time.time()-t0:.0f} с)", flush=True)
            tk.point({"stage": f"pass_{nm}", "stage_s": round(tk.t(), 1),
                      "node_s": round(time.time() - tnode, 1)})
            print(f"[{nm}] узел завершён: {time.time()-tnode:.0f} с", flush=True)
            del E_p

        print(f"[G-a] max KL(F‖F) = {d_id:.3e} (порог 1e-20)", flush=True)
        if d_id > 1e-20:
            gate_fail.append(f"G-a: {d_id:.3e} > 1e-20")
        print(f"[G-экв] max|KL_mine − KL_line| = {d_eq:.3e} (порог 1e-12)", flush=True)
        if d_eq > 1e-12:
            gate_fail.append(f"G-экв: {d_eq:.3e} > 1e-12 — это другая метрика")

        # ---- гейт 5.1: rtn4 vs exp123 head-only (EQ-DOC mean, r3-FIX) ----
        # r3: 0.04557 — EQ-DOC среднее exp123 (D["head"] = per_doc(kl_qe).mean(),
        # sb6_damage_split.py:157/244; имя поля mean_nat_per_pos — misnomer; проверено
        # по артефакту: eq=0.0455714727 Δ=1.5e-06 vs per-pos=0.0453689645 Δ=2.01e-04
        # = 42× допуск 4.809e-06 — пер-pos-сравнение гарантировало бы gate_fail).
        tk.stage("gate_5_1")
        pd_rtn4 = per_doc_means(kl["rtn4"], starts, rows, n_docs)
        d_51 = abs(float(pd_rtn4.mean()) - GATE51_TARGET)
        print(f"[5.1] eq-doc mean KL(rtn4) = {pd_rtn4.mean():.6e}; "
              f"|Δ vs {GATE51_TARGET}| = {d_51:.3e} (допуск {gate51_tol:.3e})", flush=True)
        if d_51 > gate51_tol:
            gate_fail.append(f"5.1: {d_51:.3e} > {gate51_tol:.3e} — лестница не считается")

        # ---- гейт 5.4: NaN/Inf в метриках и в E' (r3: сп. §5 п.4 «по всем E' и метрикам») ----
        nan_bits = []
        for nm in NODES:
            if ep_nan.get(nm, False):
                nan_bits.append(f"{nm}.E_p")
            for k, arr in (("kl", kl[nm]), ("jsd", js[nm]), ("logit_rms", lr[nm]),
                           ("agree", ag[nm])):
                if not np.isfinite(arr).all():
                    nan_bits.append(f"{nm}.{k}")
        msg54 = ("FAIL " + str(nan_bits)) if nan_bits else "OK (нет NaN/inf в E' и метриках)"
        print(f"[5.4] {msg54}", flush=True)
        if nan_bits:
            gate_fail.append("5.4: " + ",".join(nan_bits))

        # ---- статистика: per-doc + cluster-bootstrap (сп. §6) ----
        tk.stage("bootstrap")
        pd_kl = {nm: per_doc_means(kl[nm], starts, rows, n_docs) for nm in NODES}
        rng = np.random.default_rng(BOOT_SEED)
        idx = rng.integers(0, n_docs, size=(NBOOT, n_docs))
        boot = {nm: pd_kl[nm][idx].mean(1) for nm in NODES}   # [NBOOT], ОБЩИЕ индексы

        def ci(x):
            return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

        out_nodes = {}
        for nm in NODES:
            out_nodes[nm] = {
                **stats[nm],
                "kl_pos_mean": float(kl[nm].mean()),
                "kl_eq_doc": float(pd_kl[nm].mean()),
                "kl_eq_doc_ci": ci(boot[nm]),
                "jsd_mean": float(js[nm].mean()),
                "logit_rms": float(lr[nm].mean()),
                "agree1": float(ag[nm].mean()),
                "build_s": t_build.get(nm),
            }

        # ρ_method(b) = 1 − D_gptq(b)/D_rtn(b) — ВНУТРИ пересамплирования (paired)
        def ratio_stat(boot_a, boot_b, pd_a, pd_b):
            r_all = 1.0 - boot_a / boot_b
            return {"point": 1.0 - float(pd_a.mean()) / float(pd_b.mean()),
                    "ci": ci(r_all)}
        rho = {
            "b4": ratio_stat(boot["gptq4"], boot["rtn4"], pd_kl["gptq4"], pd_kl["rtn4"]),
            "b2": ratio_stat(boot["gptq2"], boot["rtn2"], pd_kl["gptq2"], pd_kl["rtn2"]),
        }

        # b_equiv — reference на 2 точках (REDUCE: вердикт по Δb = UNANSWERABLE, предзаписано)
        D4, D2 = float(pd_kl["rtn4"].mean()), float(pd_kl["rtn2"].mean())
        if D2 != D4:
            def b_equiv(x):
                # линейная интерполяция между (4, D4) и (2, D2)
                return float(4.0 + (x - D4) * (2.0 - 4.0) / (D2 - D4))
            db_ref = b_equiv(float(pd_kl["gptq2"].mean())) - b_equiv(D2)
        else:
            db_ref = float("nan")

        # Q4: унифицированное отношение на одной лестнице
        ratio_q4 = float(pd_kl["rtn4"].mean()) / float(pd_kl["gptq4"].mean())

        # Q3: лучший метод+порог при q2 vs RTN (gptq2 = 4 асимметричных уровня, terth2 =
        # оптимизированный симметричный тернарник)
        d_g2, d_t2 = float(pd_kl["gptq2"].mean()), float(pd_kl["terth2"].mean())
        d_best2 = min(d_g2, d_t2)
        q3_delta = D2 - d_best2

        # 5.5: монотонность — находка, не гейт
        mono = D4 < D2
        print(f"[5.5] D(rtn4)={D4:.5f} vs D(rtn2)={D2:.5f}: "
              f"{'монотонно' if mono else 'НЕМОНОТОННО (находка)'}", flush=True)

        if gate_fail:
            print(f"[verdict] LADDER_NOT_VERIFIED gate_fail={gate_fail} — артефакт НЕ пишется",
                  flush=True)
            status = "gate_fail"
            tk.finish(status="gate_fail", extra={"gate_fail": gate_fail})
            return 2

        tk.stage("write")
        out = {
            "meta": {
                "machine": "exp125_tb7b_ladder", "machine_subrevision": "r3",
                "scope": "REDUCE: 8 узлов (STOP-флаг пилота exp124 по правилу r2.2)",
                "scope_provenance": {"pilot": "results/E16s/exp124_sb6_tb7b_pilot_r1.json",
                                     "total_est_s": 18282.0, "threshold_s": 14400.0,
                                     "rule": "total_est > 14400 с ⇒ 8 узлов (оба метода b∈{4,2} + "
                                             "nulls + terth2)"},
                "threads": 8,
                "threads_note": "8 (как в exp123 — машина, давшая 0.04557); floor_head из "
                                "пилота (6/1 потоков) — межпрогоный шум того же порядка",
                "logit_rms_definition": LOGIT_RMS_DEF,
                "gptq2_note": "gptq2 = _quantize_gptq(bits=2): 4 АСИММЕТРИЧНЫХ уровня (код "
                              "exp45), не тернарник; тернарная альтернатива — узел terth2",
                "terth2_note": "одна t на группу, уровни {−t,0,+t}, 0 при |x|<t/2; ТОЧНЫЙ "
                               "минимум ‖E−E'‖²: кандидаты = вершины дуг (mean m крупнейших |x|) "
                               "+ t=0 (loss кусочно-выпукл, угол не может быть минимумом) — "
                               "р2.3; rtn2 = частный случай t=absmax",
                "script_sha": prov["script_sha"], "git_commit": prov["git_commit"],
                "git_dirty_at_launch": prov.get("git_dirty_at_launch"),
                "store": STORE, "store_sha256": sha256_file(STORE),
                "n_pos": n_pos, "n_docs": n_docs, "seed": SEED, "nboot": NBOOT,
                "boot_seed": BOOT_SEED,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "wall_s": round(time.time() - t0, 1),
            },
            "gates": {
                "g_a_identity": {"max_abs": d_id, "threshold": 1e-20, "pass": d_id <= 1e-20},
                "g_equiv": {"max_abs": d_eq, "threshold": 1e-12, "pass": d_eq <= 1e-12},
                "gate_5_1": {"d": d_51, "tolerance": gate51_tol,
                             "kl_rtn4_mean_eq_doc": float(pd_rtn4.mean()),
                             "kl_rtn4_mean_per_pos": float(kl["rtn4"].mean()),
                             "target_definition": "eq-doc (exp123 D['head'].mean() = "
                                                  "per_doc(kl_qe).mean(); r3-FIX: пер-pos Δ=42×допуск)",
                             "floor_head_source": "results/E16s/exp124_sb6_tb7b_pilot_r1.json",
                             "pass": d_51 <= gate51_tol},
                "gate_5_2": {"nan_without_guard": g52_nan, "guard_raises": g52_guard,
                             "pass": bool(g52_nan and g52_guard)},
                "gate_5_3_drift_match": {nm: abs(stats[nm]["drift"] - drift_rtn[int(nm[-1])])
                                        for nm in ("randd4", "randd2")},
                "gate_5_3_pass": bool(all(abs(stats[nm]["drift"] - drift_rtn[int(nm[-1])]) <= 1e-6
                                          for nm in ("randd4", "randd2"))),
                "gate_5_4_nan": {"nan_bits": nan_bits, "e_p": ep_nan,
                                 "pass": not nan_bits,
                                 "note": "r3: E' проверяется вместе с метриками (сп. §5 п.4); "
                                         "NaN в E' → gate_fail (консервативно: билдеры NaN-free, "
                                         "цензурная ветка сп. недостижима)"},
                "gate_5_5_monotonicity": {"D_rtn4": D4, "D_rtn2": D2, "monotonic": bool(mono),
                                          "note": "находка, не гейт (сп. §5 п.5)"},
                "gate_5_6_same_sampling": "структурно: одни и те же чанки/позиции (полный стор, "
                                          "30 748) для всех узлов; per-node проходы",
                "permd_selfcheck": {"max_abs_diff_vs_rtn4": d_perm, "pass": d_perm > 0.0},
            },
            "drift_rtn": {f"rtn{b}": drift_rtn[b] for b in (4, 2)},
            "nodes": out_nodes,
            "q1": {
                "rho_method_b4": rho["b4"],
                "rho_method_b2": rho["b2"],
                "db_reference_2pt": db_ref,
                "verdict_delta_b": "UNANSWERABLE (REDUCE: b_equiv на 2 точках — предзаписанная "
                                   "ветка p.7 r2.2; Δb reference публикуется, не вердикт)",
                "rule": "ANSWER_YES если CI_low(ρ_method(2)) > 0.3 И Δb > 0.3 бита; Δb на 2 "
                        "точках не даёт вердикта (REDUCE)",
            },
            "q2": {
                "D_rtn2_eq_doc": D2,
                "ci": out_nodes["rtn2"]["kl_eq_doc_ci"],
                "scope": "контрфактный потолок правки головы (Приложение А): НЕ «сколько можно "
                         "сохранить в q2» (практическая конфигурация — эмбы/lm_head fp16)",
            },
            "q3": {
                "D_rtn2": D2,
                "D_gptq2": d_g2, "D_terth2": d_t2,
                "D_best2": d_best2,
                "best2_is": "gptq2" if d_g2 <= d_t2 else "terth2",
                "delta_D": q3_delta,
                "delta_D_ci_gptq2": list(ci(boot["rtn2"] - boot["gptq2"])),
                "delta_D_ci_terth2": list(ci(boot["rtn2"] - boot["terth2"])),
                "delta_D_ci_selection": "р3: пара выбирается по point-estimate (post-hoc); "
                                        "публикуются ОБА paired-CI, вердикт — по меньшему из "
                                        "D_gptq2/D_terth2",
                "bit_equiv": "UNANSWERABLE (2 точки, как Q1); ΔD публикуется с CI",
            },
            "q4": {
                "unified_ratio_rtn4_gptq4": ratio_q4,
                "base_cross_pipeline": 9.1,
                "rule": "ANSWER («определения») если отношение ≤ 2.5; ∈ (2.5, 9.1] — находка "
                        "(метод не сходит); ≥ 9.1 — публикация + подозрение на ошибку "
                        "кросс-пайплайнового сравнения (объект exp45: fp-путь, подмножество A, "
                        "stride 2, другой корпус)",
            },
            "nll_channel": "не заявлен: в сторе нет id токенов (сп. §4)",
        }
        write_artifact(json_safe(out), OUT, meta=prov)
        print(f"[out] {OUT}  D(rtn4)={D4:.5f} D(rtn2)={D2:.5f} "
              f"ρ(b4)={rho['b4']['point']:.4f} ρ(b2)={rho['b2']['point']:.4f} "
              f"Q4-ratio={ratio_q4:.2f}  wall={time.time()-t0:.0f} с", flush=True)
        print("TB7B_LADDER_DONE", flush=True)
        status = "ok"
        tk.finish(status="ok", extra={"D_rtn4": D4, "D_rtn2": D2,
                                      "rho_b2": rho["b2"]["point"], "q4_ratio": ratio_q4})
        return 0
    finally:
        if status != "ok":
            tk.finish(status=status, extra={"gate_fail": gate_fail})


if __name__ == "__main__":
    sys.exit(main())
