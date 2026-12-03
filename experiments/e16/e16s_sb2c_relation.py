#!/usr/bin/env python
"""E16S SB2b r3 — машина «отношения» A↔I: 5 оценщиков × сетка N, гейты и метки ТЗ.

Полная спецификация — docs/TZ_E16S_SB2B.md (r3, sha256
9c0ab2c07c031bc4bbcc6a99f113dff82be9fa29f8f7af4372391216a34c1ae1). Соответствие секций ТЗ и
функций — в docs/dynamic/SB2B_EXEC_NOTES.md (карта «функция → §ТЗ»).

r3 (AGENTS п.10 — правила меняются ДО данных; r2 не исполнялся): A1 G-null разведён на гейт
(`rescue(null) < −1`, единственный STOP-член) и диагностику (`g_null_informative`, только в
`deviations[]`); A2 смета §6 дополнена кривой rescue(λ) и упряжью H4 (324.6 TFLOP ≈ 56 мин); A3 assert
`512 ∈ points` заменён меткой SB2B_RELATION_INSUFFICIENT + `grid_truncated`; A10 предложенная
ревью R2 замена STOP-2 отклонена как мёртвый гейт (см. ТЗ §4).

Что считается (диск-only по стору SB2, форвардов не делаем):
  оценщики (ТЗ §2, 2×2+1):  zero_dense (референс SB2, прайор ‖A‖²),
                            id_dense   (‖A−I‖², «отношение»),
                            id_diag    (I + diag d, 1 024),
                            zero_diag  (diag d, 1 024, контроль «структура без отношения»),
                            id_block   (I + B, B[out,c] = b[out, c//128], 8 192 — форма ошибки
                                        RTN: строка × блок входной размерности, ТЗ §2 M3/R2 Б-2)
  калибровки без фита:      Q, EF (=A=I), ro_only, P (перестановка), uni (из plf, без матрицы)
  фитируемые контроли:      null (плотная карта на разорванных парах), null_id (identity-прайор
                            на разорванных парах); λ унаследован от zero_dense (§2)
  λ_rel ∈ {1e-4 … 1e3} (8), λ = λ_rel·mean diag G, выбор по LOO-R² на 8 grouped-фолдах;
  1e1…1e3 — дескриптивная ветка: публикуется кривая r2_loo(λ) и rescue(λ), флаг lam_at_boundary.

Метки (§3): ANCHOR, STRUCTURE, RELATION, HARNESS — публикуются независимо; при STOP (§7)
labels = null, status = "stopped". Гейты (§4) читаются ДО меток (AGENTS п.6).

МАРКЕР: SB2C_RELATION_C1_DONE (в конце stdout и последней строкой артефакта в поле marker).
При падении — SB2B_RELATION_CRASH и rc=1 (артефакт с status="crash" всё равно дописывается).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))
import e16s_sb2_sweep as M  # noqa: E402  импорт БЕЗ исполнения (sweep.py:672 if __name__=="__main__")
from artifact_io import dump_json_atomic  # noqa: E402  (ТЗ §5: allow_nan=False, атомарно)

OUT = ROOT / "results/E16s"
MACHINE = "e16s_sb2c"
REV = "c1"                                     # machine_subrevision (ТЗ §5, M5; AGENTS п.10)
OUT_NAME = "sb2c_relation_c1.json"
LOG_REL = "logs/E16s/e16s_sb2c_relation_c1.log"
MARKER = "SB2C_RELATION_C1_DONE"
# m-7: редакция ТЗ, которой внешнее ревью R3 дало PASS (docs/dynamic/TZ_E16S_SB2C_REVIEW_R3.md:1).
# Хэш приводится префиксом ровно как в ревью: файл с тех пор дописывался, полный пересчёт невозможен.
PREREG_TZ_PASS_SHA = "c8145d67c11ac9ff"
# m-3: полный прогон r3 по ТЗ §1 — эталон длительности (docs/TZ_E16S_SB2C.md:54).
R3_T_S = 11598.5

# --- ТЗ §2: сетки и состав ячеек -------------------------------------------------------------
# λ_rel расширена до 1e3 (M2). ОТДЕЛЬНАЯ константа, а не M.LAM_GRID_HID (sweep.py:44, 5 знач.):
# SB2 r1 со своей сеткой не перепускается и не переопределяется (AGENTS п.10).
LAM_GRID_REL = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3)
LAM_DESCR_FROM = 1e1                           # 1e1…1e3 — дескриптивная ветка (ТЗ §2, R2 Б-1b)
N_GRID = (16, 32, 64, 128, 256, 512)           # вложенные префиксы пина n512; 16 — якорная точка
PREREG_N = N_GRID                              # ФИКСИРОВАННАЯ сетка: `N_GRID` мутирует `--grid` (части),
                                               # а правило «5 из 6» (ТЗ §3) считается от пререгистрации
N_H2 = (16, 32, 64)                            # квантор H2 (m3)
N_H4 = (16, 32)                                # упряжь только там, где ℓ не вырождена (§3 H4)
HARNESS_ENABLED = False                        # c1: упряжь не пересчитывается (ТЗ §5, deviations)
REQUIRE_PROBE = False                          # c1: зонда отдельной стадией нет (ТЗ §6) — см. G_anchor_regen
N_H3 = 512                                     # конечная точка H3 (метка INSUFFICIENT, m7/A3)
EST_KINDS = ("zero_dense", "id_dense", "id_diag", "zero_diag", "id_block")
K_GRID = (1, 2, 4, 8, 16, 32, 64)      # ранги усечения Δ̂ (ТЗ §2.1); k=D в кривую не входит
LR_KINDS = ("id_lowrank", "id_lr_diag")  # λ унаследован от id_dense / собственный λ_d (§2.1–§2.2)
LR_NAMES = tuple(f"id_lowrank_{k}" for k in K_GRID)   # §2.1: 7 рангов, λ = λ(id_dense)
COMP_NAME = "id_lr_diag"                              # §2.2: I + trunc_8(Δ̂) + diag(d⁽²⁾)
COMP_RANK = 8
NEW_NAMES = LR_NAMES + (COMP_NAME,)          # 8 новых потоков KL (ТЗ §6)
CAL_NAMES = ("Q", "EF", "ro_only", "P", "null", "null_id")
FIT_NAMES = EST_KINDS + LR_NAMES + (COMP_NAME,) + CAL_NAMES  # 5 + 7 + 1 + 6
ALL_NAMES = FIT_NAMES                          # + uni — производная величина из накопителя Q
L0_GRID = (0.5, 1.0, 2.0, 4.0, 8.0)            # §3 H4: ℓ₀ (из того же G_train и того же λ)
LAM_CURVE_MAX_POS = 256                        # подвыборка под кривую rescue(λ) — дескриптивный член;
                                               # 1024 требовало 3.6 ч из сметы 8.5 ч (замер смоука
                                               # 0.109 с/поз-проход), 512 — 1.8 ч; при 4 потоках
                                               # Kaggle ядро не влезало в лимит 12 ч. Метки/пороги
                                               # от этого числа не зависят (см. budget.n_pos_lam_curve)
CHUNK_POS = 128                                # позиций в батче: 128×V fp64 ≈ 254 МБ и
                                               # 65 GFLOP/вызов — компромисс память/GEMM

# --- ТЗ §3/§4: пороги (печатаются в meta.thresholds; правка любого = новая подревизия) --------
TH = {"rel_tol": 1e-4,               # G-ref / G-anchor-regen / G-EF-floor (m5)
      "h2_margin": 0.1,              # H2: rescue(id_block) ≥ rescue(id_dense) + 0.1 (56 % потолка)
      "h3_yes": 0.5, "h3_partial": 0.1,
      "effect_se_mult": 2.0,         # effect > 2·SE (парные доковые разности по 8 фолдам)
      "g_null_rescue_max": -1.0, "g_p_max": -0.5,
      # --- c1 (ТЗ §3/§4): гейт воспроизведения, шкалы меток ёмкости/композита ---------------
      "g_rep_rescue": 1e-5, "g_rep_klq": 1e-6, "g_rep_deff": 1e-6,
      "g_rep_rescue_soft": 1e-3, "g_rep_klq_soft": 1e-5, "g_rep_deff_soft": 1e-6,
      "h1c_margin": 0.02, "h2c_margin": 0.01, "dr2_min": 0.005, "power_two_se": 0.02}

# --- смета §6 ---------------------------------------------------------------------------------
GFLOP_PER_POS = 1024 * 248320 * 2 / 1e9        # 0.50856 GFLOP/позиция (измерено в SB2)
# GFLOPS_MEASURED = 96.6 («6 потоков») не воспроизводится: фактический смоук c1 N=16 = 939 поз. × 12
# проходов за 1225 с ⇒ 0.109 с/поз-проход = 4.7 GFLOP/s эффективных. Причина расхождения не
# установлена (в проходе не только GEMM h@W); смета §6 поэтому занижена ~20×. Число оставлено как
# было (правило решения не меняется), фактическая длительность публикуется в meta.t_s.
GFLOPS_MEASURED = 96.6                         # 6 потоков (см. замечание выше)
N_PASSES_FULL = len(FIT_NAMES) + 1                    # 19 + z_F (c1: +8 потоков к 12 r3)
MODEL_DIR = Path(os.environ.get("PRISM_E16S_MODEL_DIR", "/data/Qwen/Qwen3.5-0.8B"))  # V, ln V (§1.4)
# ^ env-override нужен для ядра Kaggle (там модель не смонтирована, а config.json доезжает датасетом)


def sq(x: torch.Tensor) -> float:
    return float((x ** 2).sum())


def read_vocab() -> int:
    """V = text_config.vocab_size (ТЗ §1.4: V = 248 320, ln V = 12.4225)."""
    cfg = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    return int(cfg["text_config"]["vocab_size"])


class AccU(M.Acc):
    """M.Acc (sweep.py:222-271) + KL(uni‖F) — ТЗ §1.4/§4 (M1).

    kl_uni = mean_p[−⟨ln F⟩_V] − ln V, из уже посчитанного plf; деление на V обязательно.
    accum cross_uni живёт в том же объекте, что и все KL ⇒ «тем же накопителем, на тех же
    позициях» (AGENTS п.1), стоимость 0 матричных проходов (§6).
    """

    def __init__(self, keep_pos: bool = False):
        super().__init__(keep_pos)
        self.cross_uni = 0.0                      # Σ_p Σ_v (−plf[p,v])

    @torch.no_grad()
    def add(self, zc: torch.Tensor, zf: torch.Tensor, plf: torch.Tensor) -> None:
        super().add(zc, zf, plf)
        self.cross_uni += float(-plf.sum(1).sum())

    def kl_uni(self, V: int) -> float:
        return self.cross_uni / (max(self.n, 1) * V) - math.log(V)

    def merge(self, o: "AccU") -> "AccU":        # защитное переопределение: родительский
                                                 # merge терял cross_uni (в текущих ветках не
                                                 # вызывается — оставлено, чтобы merge не врал)
        m = super().merge(o)
        m.cross_uni = self.cross_uni + o.cross_uni    # type: ignore[attr-defined]
        return m


def solve_ridge_lam(XtX: torch.Tensor, XtY: torch.Tensor, lam: float) -> torch.Tensor:
    """Дословная копия M.solve_ridge (sweep.py:200-203), но с ЯВНЫМ абсолютным λ.

    Нужно для id_block: нормировка λ обязана идти от полной Граммицы h_Q (ТЗ §2:
    λ = λ_rel·mean diag G у всех оценщиков одна), а M.solve_ridge берёт mean diag от своего
    первого аргумента (для блочного дизайна SᵀS это был бы другой масштаб).
    """
    A = XtX.clone()
    A.diagonal().add_(lam)
    return torch.linalg.solve(A, XtY)


def block_sums(h: torch.Tensor, nb: int, group: int) -> torch.Tensor:
    """S[i, blk] = Σ_{c∈blk} h[i, c] — дизайн блочно-постоянной карты (ТЗ §2, ячейка 5).

    Конвенция карты — правое умножение, как в SB2 (sweep.py:440 `t_loo = hq @ A`):
    h'[i,out] = Σ_c h[i,c]·A[c,out], A[c,out] = b[out, c//group] ⇒ поправка = S[i]·bᵀ.
    """
    assert h.shape[1] == nb * group, f"D={h.shape[1]} не кратно group={group}"
    return h.reshape(h.shape[0], nb, group).sum(2)


def d_eff_ridge(G: torch.Tensor, lam: float) -> float:
    """Σ_k γ_k/(γ_k+λ) при выбранном λ (ТЗ §8, m6) — Ось мощности именно этого регрессора.

    deff(h_F) (sweep.py:216) публикуется отдельно и только как дескрипция: нецентрированная
    Граммица от другого объекта, непригодность как оси мощности доказана SB2 R2 M1.
    """
    ev = torch.linalg.eigvalsh(G).clamp_min(0.0)
    return float((ev / (ev + lam)).sum())


def diag_backfit(G: torch.Tensor, B: torch.Tensor, A: torch.Tensor, lam_d: float,
                 passes: int = 2) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Два прохода бэкфита диагонали к карте A (ТЗ §2.2), ТОЛЬКО в грамм-форме.

    Тождество: `(H_QᵀR)_jj = (B − G·A)_jj` и `(G·diag(d))_jj = G_jj·d_j`, поэтому
    `d_j⁽¹⁾ = (B − G·A)_jj/(G_jj + λ_d)`, а на втором проходе `A` уже содержит `diag(d⁽¹⁾)` — та же
    формула автоматически даёт `d_j⁽²⁾ = ((B − G·A)_jj − G_jj·d_j⁽¹⁾)/(G_jj + λ_d)`.
    Единственная реализация на обе стороны: ею пользуются и ячейка `id_lr_diag`, и диагностика
    `diag_residual` — иначе сравнение шло бы разной арифметикой (AGENTS п.1).
    """
    dg = G.diagonal()
    hist: list[torch.Tensor] = []
    for _ in range(int(passes)):
        d = (B - G @ A).diagonal() / (dg + lam_d)
        A = A + torch.diag(d)
        hist.append(d)
    return A, hist


class Estimator:
    """Оценщик карты в конвенции SB2: H_F ≈ H_Q A (правое умножение, sweep.py:440).

    Ячейки ТЗ §2 (столбец «параметров» — это n_params(), проверяется само-аудитом):
      zero_dense  A = (G+λI)⁻¹B                            1 048 576   прайор ‖A‖²  (SB2 r1)
      id_dense    A = (G+λI)⁻¹(B−G) + I                    1 048 576   прайор ‖A−I‖²
      id_diag     A = I + diag d, d_j=(B−G)_jj/(G_jj+λ)         1 024   структура+отношение
      zero_diag   A = diag d, d_j=B_jj/(G_jj+λ)                 1 024   структура без отношения
      id_block    A = I + B, B[c,out] = b[out, c//group]         8 192   форма ошибки RTN (M3)
    Ячейки LR_KINDS (ТЗ §2.1, параметр — ранг усечения Δ̂ при λ, унаследованном от id_dense):
      id_lowrank  A = I + truncate_k((G+λI)⁻¹(B−G))              2·k·D   (k=D ⇒ D², это id_dense)
    Для id_block задача расщепляется по out: min_S ‖S bᵀ − R‖² + λ‖b‖², R = H_F − H_Q,
    S — блочные суммы H_Q; λ берётся от ПОЛНОЙ G (тот же абсолютный λ, что у всех ячеек).
    """

    def __init__(self, kind: str, D: int, group: int = M.GROUP, rank: int | None = None):
        assert kind in EST_KINDS + LR_KINDS, kind
        assert D % group == 0, f"D={D} не кратно group={group}"
        self.kind, self.D, self.group = kind, D, group
        self.rank = None
        if kind == "id_lowrank":                  # ТЗ §2.1: единственный параметр — ранг
            assert rank is not None and 1 <= int(rank) <= D, \
                f"id_lowrank требует rank ∈ 1..D={D}, дано rank={rank}"  # k=0 не оценщик, k>D вне
            self.rank = int(rank)
        elif kind == "id_lr_diag":
            self.rank = int(COMP_RANK)        # база усечения Δ̂; сам λ_d — в des['lam_rel_d']
        self.nb = D // group                      # блоков по входной размерности: 1024/128 = 8

    def n_params(self) -> int:
        if self.kind == "id_lowrank":
            # Форма параметризации (U_k и V_k) = 2kD; при k=D это уже id_dense ⇒ D² (ТЗ §2.1,
            # m-R3-2 R3: без этой ветки ниже вернулось бы self.D = 1024 молча).
            return self.D * self.D if self.rank == self.D else 2 * self.rank * self.D
        if self.kind == "id_lr_diag":
            return 2 * self.rank * self.D + self.D        # U_k, V_k и диагональ d
        if self.kind in ("zero_dense", "id_dense"):
            return self.D * self.D
        if self.kind == "id_block":
            return self.D * self.nb
        return self.D

    def design(self, h: torch.Tensor, dtype=torch.float64) -> torch.Tensor:
        """Дизайн S (только id_block): [n, nb] сумм h по блокам входной размерности."""
        return block_sums(h.to(dtype), self.nb, self.group)

    def fit(self, G: torch.Tensor, B: torch.Tensor, lam_rel: float, des: dict | None = None) -> dict:
        """G,B — тренировочные (G=H_QᵀH_Q, B=H_QᵀH_F) fp64; des — {"ZtZ","ZtR"} для id_block."""
        lam = M.lam_abs(G, lam_rel)               # ТЗ §2: λ = λ_rel·mean diag G — одна шкала на всех
        Im = torch.eye(self.D, dtype=torch.float64)
        if self.kind == "id_lowrank":
            Dm = M.solve_ridge(G, B - G, lam_rel)                     # fp64
            U, S, Vh = torch.linalg.svd(Dm, full_matrices=False)
            k = int(self.rank)
            Dk = (U[:, :k] * S[:k]) @ Vh[:k]
            A = Im + Dk
            return {"W": A.float(), "lam": lam, "rank": k,
                    "sv": S[:min(k, 64)].clone(), "tail2": float((S[k:] ** 2).sum()),
                    "head2": float((S[:k] ** 2).sum())}
        if self.kind == "id_lr_diag":
            # §2.2: A = I + trunc_k(Δ̂) + diag(d), ровно 2 прохода бэкфита. λ_d — des['lam_rel_d']
            # (глобальный LOO-R² композита, ТЗ §2.2/M5); шкала λ_d — та же mean diag G.
            assert des is not None and "lam_rel_d" in des, \
                "id_lr_diag требует des={'lam_rel_d': …}"
            lam_d = M.lam_abs(G, des["lam_rel_d"])
            k = int(self.rank)
            U, S, Vh = torch.linalg.svd(M.solve_ridge(G, B - G, lam_rel), full_matrices=False)
            A = Im + (U[:, :k] * S[:k]) @ Vh[:k]
            A, d_hist = diag_backfit(G, B, A, lam_d, passes=2)
            return {"W": A.float(), "lam": lam_d, "lam_d": lam_d, "lam_lam_rel": lam,
                    "rank": k, "n_passes": 2,
                    "d_first": d_hist[0].float(), "d_second": d_hist[1].float(),
                    "sv": S[:min(k, 64)].clone(),
                    "head2": float((S[:k] ** 2).sum()),
                    "tail2": float((S[k:] ** 2).sum())}
        if self.kind == "zero_dense":
            return {"W": M.solve_ridge(G, B, lam_rel).float(), "lam": lam}
        if self.kind == "id_dense":
            return {"W": (M.solve_ridge(G, B - G, lam_rel) + Im).float(), "lam": lam}
        dgG, dgB = G.diagonal(), B.diagonal()
        if self.kind == "id_diag":
            return {"d": ((dgB - dgG) / (dgG + lam)).float(), "lam": lam}
        if self.kind == "zero_diag":
            return {"d": (dgB / (dgG + lam)).float(), "lam": lam}
        assert des is not None, "id_block требует блочный дизайн des={'ZtZ','ZtR'}"
        b = solve_ridge_lam(des["ZtZ"], des["ZtR"], lam)      # [nb, D] → транспонируется ниже
        return {"b": b.T.contiguous().float(), "lam": lam}    # [D, nb]: b[out, blk]

    def apply(self, h: torch.Tensor, st: dict) -> torch.Tensor:
        """Предсказание в fp32 — ровно как в SB2 (sweep.py:440 `hq @ A`, A в fp32)."""
        assert (h.dim(), h.shape[1]) == (2, self.D), f"ожидалось [n,{self.D}], дано {tuple(h.shape)}"
        if "W" in st:
            return h @ st["W"]
        if "d" in st:
            s = (1.0 + st["d"]) if self.kind == "id_diag" else st["d"]
            return h * s
        return h + self.design(h, torch.float32) @ st["b"].T

    def predict64(self, h: torch.Tensor, st: dict) -> torch.Tensor:
        """То же предсказание в fp64 — для LOO-R² (sweep.py:313 считает SSE в fp64)."""
        if "W" in st:
            return h.double() @ st["W"].double()
        if "d" in st:
            s = (1.0 + st["d"]).double() if self.kind == "id_diag" else st["d"].double()
            return h.double() * s
        return h.double() + self.design(h, torch.float64) @ st["b"].double().T

    def dist_from_I(self, st: dict) -> float:
        """‖A−I‖_F/√D (поле fit.dist_from_I, ТЗ §5). Для id_block все group столбцов блока
        равны ⇒ ‖B‖_F² = group·‖b‖_F² (проверено dense_matrix() в --self-check)."""
        Im = torch.eye(self.D, dtype=torch.float64)
        if self.kind == "id_lowrank":
            # A−I = Δ̂_k, SVD ⇒ ‖Δ̂_k‖_F² = Σ_{i≤k}σ_i² = head2. НЕ √(head2+tail2): tail2 — ОТБРОШЕННЫЙ
            # хвост, √(head2+tail2)/√D = ‖Δ̂_full‖_F/√D не зависит от k: на синтетике само-аудита
            # lowrank.dist_full_hat = 1.1503 при всех k против ‖A−I‖_F/√D = lowrank.dist_from_I_by_k
            # = 0.2348 (k=1) … 1.1503 (k=D), т.е. формула с tail2 не совпала бы с ‖A−I‖_F/√D (допуск
            # 1e-9) и не росла бы по k (ТЗ §4 G-mon). Замер — поля lowrank (г) в --self-check.
            return float(math.sqrt(max(st["head2"], 0.0)) / self.D ** 0.5)
        if "W" in st:
            return float((st["W"].double() - Im).norm() / self.D ** 0.5)
        if "d" in st:
            d = st["d"].double()
            return float((d.norm() if self.kind == "id_diag" else (d - 1.0).norm()) / self.D ** 0.5)
        return float((self.group ** 0.5) * st["b"].double().norm() / self.D ** 0.5)

    def dense_matrix(self, st: dict) -> torch.Tensor:
        """A целиком [D,D] в fp64 (конвенция h' = h·A). Только для само-аудита: проверяет,
        что состояние восстанавливается без потерь и совпадает с apply()/predict64()."""
        Im = torch.eye(self.D, dtype=torch.float64)
        if "W" in st:
            return st["W"].double()
        if "d" in st:
            d = st["d"].double()
            return torch.diag(d + 1.0 if self.kind == "id_diag" else d)
        Bm = st["b"].double().repeat_interleave(self.group, dim=1)   # [D_out, D_in]
        return Im + Bm.T                                             # A[c,out] = b[out, c//group]


# --------------------------------------------------------------------------- Граммицы точки (ТЗ §2)
def grams_of(h_Q: torch.Tensor, h_F: torch.Tensor, idx: torch.Tensor,
             nb: int, group: int) -> dict:
    """G,B — грамицы оценщика; Z,ZR — дизайн блочно-постоянной ячейки (id_block).

    Все — на fp64 (sweep.py:190-193: вычитание грамиц фолда в fp32 даёт дрейф на 1e5).
    """
    hq, hf = h_Q[idx].double(), h_F[idx].double()
    S = block_sums(hq, nb, group)
    return {"G": hq.T @ hq, "B": hq.T @ hf, "Z": S.T @ S, "ZR": S.T @ (hf - hq)}


def g_diff(a: dict, b: dict) -> dict:
    return {k: a[k] - b[k] for k in ("G", "B", "Z", "ZR")}


def lam_at_boundary(lam_rel: float) -> bool:
    """ТЗ §4 G-lam: оптимум LOO на краю расширенной сетки ⇒ выбор вырожден (кривая монотонна)."""
    return lam_rel in (LAM_GRID_REL[0], LAM_GRID_REL[-1])


def loo_curve(est: Estimator, g_all: dict, folds: list[dict], fold_g: list[dict],
              h_Q: torch.Tensor, h_F: torch.Tensor,
              lam_grid: tuple[float, ...] = LAM_GRID_REL) -> dict:
    """λ по честному LOO-R² на grouped-фолдах; sst = ‖h_F[test]‖² — то же определение R², что SB2
    (hid_params, sweep.py:303-323). Возвращает кривую r2_loo(λ_rel) и LOO-состояния при КАЖДОМ λ
    (нужны для дескриптивной кривой rescue(λ), ТЗ §2/§4)."""
    curves, states = {}, {}
    for lam_rel in lam_grid:
        sse = sst = 0.0
        fs = []
        for f, fg in zip(folds, fold_g):
            gtr = g_diff(g_all, fg)
            st = est.fit(gtr["G"], gtr["B"], lam_rel, {"ZtZ": gtr["Z"], "ZtR": gtr["ZR"]})
            te = f["test"]
            pred = est.predict64(h_Q[te], st)
            sse += sq(pred - h_F[te].double())
            sst += sq(h_F[te].double())
            fs.append(st)
            del pred
        key = f"{lam_rel:g}"
        curves[key] = 1.0 - sse / sst if sst > 0 else float("nan")
        states[key] = fs
    best = max(curves, key=lambda k: curves[k] if math.isfinite(curves[k]) else -1e9)
    in_state = est.fit(g_all["G"], g_all["B"], float(best), {"ZtZ": g_all["Z"], "ZtR": g_all["ZR"]})
    return {"curves": curves, "states_by_lam": states, "lam_rel": float(best), "in": in_state}


def fit_pub(est: Estimator, g_all: dict, lam_rel: float, r2_loo: float,
            curves: dict, in_state: dict, lam_rel_src: str | None = None) -> dict:
    """Публичная часть фита, ключи — ТЗ §5 fit{lam, lam_rel, lam_at_boundary, r2_loo,
    r2_loo_grid, dist_from_I}; `lam` — абсолютный λ от полной (in-sample) Граммицы точки."""
    pub = {"lam": M.lam_abs(g_all["G"], lam_rel), "lam_rel": lam_rel,
           "lam_at_boundary": lam_at_boundary(lam_rel), "r2_loo": r2_loo,
           "r2_loo_grid": curves, "dist_from_I": est.dist_from_I(in_state),
           "n_params": est.n_params(), "descriptive_branch_lam": lam_rel >= LAM_DESCR_FROM}
    if lam_rel_src:
        pub["lam_rel_source"] = lam_rel_src     # для null/null_id: «унаследован от zero_dense» (§2)
    return pub


def fit_fixed_lam(est: Estimator, g_all: dict, folds: list[dict], fold_g: list[dict],
                  lam_rel: float) -> dict:
    """Фит при ЗАДАННОМ λ_rel (без LOO-выбора): null и null_id наследуют λ_rel от zero_dense
    в той же точке N (ТЗ §2; ревью Б-1 — иначе STOP-2 становится монеткой по знаку шума).
    r2_loo для разорванных пар не публикуется (NaN → None в артефакте)."""
    fs = []
    for fg in fold_g:
        gtr = g_diff(g_all, fg)
        fs.append(est.fit(gtr["G"], gtr["B"], lam_rel, {"ZtZ": gtr["Z"], "ZtR": gtr["ZR"]}))
    in_state = est.fit(g_all["G"], g_all["B"], lam_rel, {"ZtZ": g_all["Z"], "ZtR": g_all["ZR"]})
    pub = fit_pub(est, g_all, lam_rel, float("nan"), {}, in_state,
                  lam_rel_src="inherited_from_zero_dense")
    return {"pub": pub, "states": fs, "in": in_state}


def lowrank_state(est: Estimator, U: torch.Tensor, S: torch.Tensor, Vh: torch.Tensor,
                  lam: float, k: int) -> dict:
    """Состояние id_lowrank ранга k из УЖЕ посчитанного SVD — то же тело, что в ветке fit().

    Дубль тела сознательный: в fit_lr_sweep SVD обязан считаться ОДИН раз на (фолд, λ), а не на
    каждый k (ТЗ §2.1). Расхождение двух реализаций ловится побитовым сравнением состояний в
    --self-check (lowrank.g1_states_bitwise_equal_fit), а не словами.
    """
    Im = torch.eye(est.D, dtype=torch.float64)
    Dk = (U[:, :k] * S[:k]) @ Vh[:k]
    return {"W": (Im + Dk).float(), "lam": lam, "rank": int(k),
            "sv": S[:min(k, 64)].clone(), "tail2": float((S[k:] ** 2).sum()),
            "head2": float((S[:k] ** 2).sum())}


def fit_lr_sweep(g_all: dict, fold_g: list[dict], lam_rel: float, folds: list[dict],
                 h_Q: torch.Tensor, h_F: torch.Tensor,
                 ranks=K_GRID, group: int = M.GROUP) -> dict:
    """{k: {"states": [по фолдам], "in": state, "pub": fit_pub(...)}} при ОДНОМ λ (ТЗ §2.1).

    λ_rel наследуется от id_dense в той же точке N — своего LOO-выбора нет, потому что кривая
    rescue(k) обязана быть одной лестницей по ёмкости, а не по λ (гейт G-lam-inh: поле
    lam_rel_source="inherited_from_id_dense"; имя аргумента fit_pub — lam_rel_src).

    r2_loo_by_rank[k] — out-of-fold R² ИМЕННО этого k, тем же критерием, что loo_curve: sse/sst по
    8 доковым фолдам, sst = ‖h_F[test]‖² — от k не зависит, считается один раз.

    Вызов — с 8 доковыми фолдами точки (folds/fold_g те же объекты, что у loo_curve); количество
    не зашито, чтобы sweep было чем прогнать и на A-половине упряжи (§3 H4).

    Отличие от спеки Шага 2 (зафиксировано): подписаны folds/h_Q/h_F/group — без тестовых позиций
    R² этого k вычислить не из чего; порядок первых трёх аргументов и ranks= сохранены.
    Память: (len(ranks)·len(folds)+1) состояний по D² fp32 ≈ 0.22 ГБ при D=1024, 7 рангах, 8 фолдах
    (Шаг 3: либо держать состояния по одному рангу за раз, либо публиковать только pub).
    """
    D = int(g_all["G"].shape[0])
    ranks = tuple(int(k) for k in ranks)
    assert ranks and all(1 <= k <= D for k in ranks), f"ranks={ranks} вне 1..D={D}"
    assert folds and len(folds) == len(fold_g), (len(folds), len(fold_g))

    def svd_at(g: dict):
        """Один SVD на (граммица, λ). λ — от той Граммицы, что обучает (как в Estimator.fit)."""
        U, S, Vh = torch.linalg.svd(M.solve_ridge(g["G"], g["B"] - g["G"], lam_rel),
                                    full_matrices=False)
        return U, S, Vh, M.lam_abs(g["G"], lam_rel)

    sv_fold = [svd_at(g_diff(g_all, fg)) for fg in fold_g]   # по одному SVD на (фолд, λ)
    sv_in = svd_at(g_all)
    sst = sum(sq(h_F[f["test"]].double()) for f in folds)       # общий на все k
    out: dict = {}
    for k in ranks:
        est = Estimator("id_lowrank", D, group, rank=k)
        states, sse = [], 0.0
        for f, (U, S, Vh, lam_f) in zip(folds, sv_fold):
            st = lowrank_state(est, U, S, Vh, lam_f, k)
            te = f["test"]
            sse += sq(est.predict64(h_Q[te], st) - h_F[te].double())
            states.append(st)
        in_state = lowrank_state(est, sv_in[0], sv_in[1], sv_in[2], sv_in[3], k)
        pub = fit_pub(est, g_all, lam_rel, (1.0 - sse / sst if sst > 0 else float("nan")), {},
                      in_state, lam_rel_src="inherited_from_id_dense")
        out[k] = {"states": states, "in": in_state, "pub": pub}
    return out


def fit_composite_sweep(g_all: dict, fold_g: list[dict], folds: list[dict],
                        h_Q: torch.Tensor, h_F: torch.Tensor, lam_rel: float,
                        rank: int = COMP_RANK, lam_grid=LAM_GRID_REL,
                        group: int = M.GROUP) -> dict:
    """Композит `id_lr_diag` (ТЗ §2.2): I + trunc_8(Δ̂) + diag(d), 2 прохода бэкфита.

    λ плотной части НАСЛЕДУЕТСЯ от `id_dense` (lam_rel); λ_d выбирается ОДНИМ глобальным LOO-R²
    по сетке LAM_GRID_REL, критерий — R² КОМПОЗИТА против `h_F` (не против остатка), pooled по
    фолдам: sse/sst суммируются, `sst = ‖h_F[test]‖²`; `A₁` внутри LOO перефичивается на
    train-грамицах фолда (утечки test→λ_d нет). SVD на (фолд, λ) считается один раз.
    """
    D = int(g_all["G"].shape[0])
    k = int(rank)
    est = Estimator("id_lr_diag", D, group)
    assert est.rank == k
    gtr = [g_diff(g_all, fg) for fg in fold_g]
    sv_fold = [torch.linalg.svd(M.solve_ridge(g["G"], g["B"] - g["G"], lam_rel),
                                full_matrices=False) for g in gtr]
    sst = sum(sq(h_F[f["test"]].double()) for f in folds)

    def build(g: dict, sv: tuple, lam_rel_d: float):
        U, S, Vh = sv
        lam_d = M.lam_abs(g["G"], lam_rel_d)
        A = torch.eye(D, dtype=torch.float64) + (U[:, :k] * S[:k]) @ Vh[:k]
        A, hist = diag_backfit(g["G"], g["B"], A, lam_d, passes=2)
        return A, lam_d, hist

    grid: dict = {}
    for lr in lam_grid:
        sse = 0.0
        for f, g, sv in zip(folds, gtr, sv_fold):
            A, _, _ = build(g, sv, lr)
            te = f["test"]
            sse += sq(h_Q[te].double() @ A - h_F[te].double())
        grid[f"{lr:g}"] = 1.0 - sse / sst if sst > 0 else float("nan")
    best = max(grid, key=lambda x: grid[x] if math.isfinite(grid[x]) else -1e9)
    lam_rel_d = float(best)

    states = []
    for g, sv in zip(gtr, sv_fold):
        A, lam_d, _ = build(g, sv, lam_rel_d)
        states.append({"W": A.float(), "lam": lam_d, "lam_d": lam_d, "rank": k, "n_passes": 2})
    sv_in = torch.linalg.svd(M.solve_ridge(g_all["G"], g_all["B"] - g_all["G"], lam_rel),
                             full_matrices=False)
    A_in, lam_d_in, hist_in = build(g_all, sv_in, lam_rel_d)
    in_state = {"W": A_in.float(), "lam": lam_d_in, "lam_d": lam_d_in, "rank": k, "n_passes": 2}
    pub = fit_pub(est, g_all, lam_rel_d, grid[best], grid, in_state,
                  lam_rel_src="own_loo_against_h_F")
    pub.update({"lam_rel_d": lam_rel_d, "lam_rel_dense_inherited": lam_rel,
                "lam_d": lam_d_in, "n_passes": 2, "rank": k, "kind": COMP_NAME,
                # d⁽¹⁾/d⁽²⁾ публикуются ТОЛЬКО как описательные числа (состояние — одна W, §2.2)
                "d_first": [float(x) for x in hist_in[0]],
                "d_second": [float(x) for x in hist_in[1]],
                "d_second_norm": float(hist_in[1].norm()),
                "d_second_max_abs": float(hist_in[1].abs().max())})
    return {"states": states, "in": in_state, "pub": pub, "lam_rel_d": lam_rel_d}


def diag_residual_block(g_all: dict, fold_g: list[dict], folds: list[dict],
                        h_Q: torch.Tensor, h_F: torch.Tensor, base_states: list[dict],
                        lam_grid=LAM_GRID_REL, passes: int = 2) -> dict:
    """Диагностика §2.3: сколько дисперсии остатка базы объясняет диагональ, out-of-fold.

    `ΔR² = 1 − SSE(A_base + diag d)/SSE(A_base)`; `d` фитится на train-части фолда тем же
    `diag_backfit`, что и ячейка композита (одна арифметика на обе стороны). λ_d выбирается по
    тому же pooled-LOO, что у композита. Пропусков KL не добавляет (считается по h).
    """
    gtr = [g_diff(g_all, fg) for fg in fold_g]
    sse0 = 0.0
    for f, st in zip(folds, base_states):
        te = f["test"]
        sse0 += sq(h_Q[te].double() @ st["W"].double() - h_F[te].double())
    grid: dict = {}
    for lr in lam_grid:
        sse = 0.0
        for f, g, st in zip(folds, gtr, base_states):
            lam_d = M.lam_abs(g["G"], lr)
            A, _ = diag_backfit(g["G"], g["B"], st["W"].double(), lam_d, passes=passes)
            te = f["test"]
            sse += sq(h_Q[te].double() @ A - h_F[te].double())
        grid[f"{lr:g}"] = (1.0 - sse / sse0) if sse0 > 0 else float("nan")
    ok = [x for x in grid if math.isfinite(grid[x])]
    best = max(ok, key=lambda x: grid[x]) if ok else None
    n = int(sum(f["test"].numel() for f in folds))
    return {"dr2": grid[best] if best in grid else None, "lam_rel_d": float(best) if best else None,
            "grid": grid, "sse_before": sse0,
            "sse_after": (sse0 * (1.0 - grid[best])) if best in grid else None, "n": n,
            "note": "dr2 — доля SSE остатка базы, объяснённая диагональю (out-of-fold, pooled λ_d)"}


def rank_spectrum(g_all: dict, lam_rel: float) -> dict:
    """Спектр Δ̂ при унаследованном λ (ТЗ §4, вместо мёртвого G-degen): s_k/s_1, share_after, k₉₅."""
    Dm = M.solve_ridge(g_all["G"], g_all["B"] - g_all["G"], lam_rel)
    S = torch.linalg.svdvals(Dm).clamp_min(0.0)
    tot = float((S ** 2).sum())
    s1 = float(S[0]) if S.numel() else 0.0
    share = {int(k): (float((S[k:] ** 2).sum()) / tot if tot > 0 and k < S.numel() else 0.0)
             for k in K_GRID}
    cum = torch.cumsum(S ** 2, 0) / max(tot, 1e-30)
    hit = torch.nonzero(cum >= 0.95, as_tuple=False)
    rank_eff_95 = int(hit[0, 0]) + 1 if hit.numel() else int(S.numel())
    return {"s": [float(x) for x in (S[:64] / max(s1, 1e-30))],
            "share_after": {str(k): v for k, v in share.items()},
            "rank_eff_95": rank_eff_95, "s1": s1, "lam_rel": lam_rel,
            "note": "s — первые 64 сингулярных числа Δ̂/s_1; share_after(k)=Σ_{i>k}s_i²/Σs_i²; "
                    "rank_eff_95 — минимальный k с share_after(k) ≤ 0.05"}


# ----------------------------------------------------------------------- парные SE по 8 фолдам (§2)
def fold_rescue(acc_f: list[AccU], acc_q_f: list[AccU]) -> list[float]:
    """rescue по фолдам: 1 − kl_f(C)/kl_f(Q). Один и тот же набор позиций в f у обеих сторон."""
    out = []
    for ac, aq in zip(acc_f, acc_q_f):
        kq = aq.kl / max(aq.n, 1)
        out.append(1.0 - (ac.kl / max(ac.n, 1)) / kq if kq > 0 else float("nan"))
    return out


def paired_se(diffs: list[float]) -> float:
    """SE парной разности по 8 доковым фолдам: sd/√n (ТЗ §2 M3, требование (а)).

    Пустой фолд (если во всех 0 позиций) даёт rescue_f = NaN; такие фолды выбрасываются, а не
    отравляют всю SE (AGENTS п.3: None/NaN не должен просачиваться в статистику молча).
    """
    diffs = [d for d in diffs if math.isfinite(d)]
    n = len(diffs)
    if n < 2:
        return float("nan")
    mu = sum(diffs) / n
    var = sum((d - mu) ** 2 for d in diffs) / (n - 1)
    return math.sqrt(var) / math.sqrt(n)


def leverages_batched(H: torch.Tensor, lam: float, w: torch.Tensor, Vk: torch.Tensor,
                      idx: torch.Tensor) -> torch.Tensor:
    """ℓ(h)=Σ_k (h·v_k)²/(γ_k+λ) по собственному базису НЕцентрированной G (sweep.py:190/303),
    батчами (проекция [n,D] в fp64 целиком на 30k позиций — 250 МБ)."""
    keep = w > max(float(w.max()), 1e-30) * 1e-10
    wk, Vk = w[keep], Vk[:, keep]
    out = torch.empty(idx.numel(), dtype=torch.float32)
    for j in range(0, idx.numel(), CHUNK_POS * 32):
        sl = idx[j:j + CHUNK_POS * 32]
        proj = H[sl].double() @ Vk
        out[j:j + sl.numel()] = ((proj ** 2) / (wk + lam)).sum(1).float()
    return out
def harness_block(kind: str, est: Estimator, h_Q: torch.Tensor, h_F: torch.Tensor,
                  E_F: torch.Tensor, E_Q: torch.Tensor, eval_pos: torch.Tensor,
                  in_A: torch.Tensor, ev_mask: torch.Tensor, pos_fold: torch.Tensor,
                  folds: list[dict], fold_g: list[dict]) -> dict:
    """ТЗ §3 H4 (m2/m3/m4): A = чётные фолды, B = нечётные.

    λ и карта — ТОЛЬКО по A: λ_A по LOO внутри A-фолдов, карта для B выучена по всем
    A-позициям (B в обучение не входит вовсе). ℓ₀ ∈ {0.5,1,2,4,8} выбирается по rescue на A
    (для A — LOO-внутри-A карта своего фолда, чтобы выбор ℓ₀ не был ин-семплом), вердикт —
    rescue_B(w*) против rescue_B(EF). Для EF и Q заведены отдельные накопители (m2: в SB2
    A/B-накопители были только у hid_loo, sweep.py:417).
    """
    A_pos = eval_pos[in_A[eval_pos]]
    B_pos = eval_pos[~in_A[eval_pos]]
    A_idx = torch.arange(h_Q.shape[0])[in_A]                   # обучение — ВСЕ позиции A-фолдов
    gA = grams_of(h_Q, h_F, A_idx, est.nb, est.group)
    A_folds = [(i, f) for i, f in enumerate(folds) if i % 2 == 0]   # A = ЧЁТНЫЕ индексы фолдов
    folds_A = [f for _, f in A_folds]
    fold_gA = [fold_g[i] for i, _ in A_folds]
    curve = loo_curve(est, gA, folds_A, fold_gA, h_Q, h_F)     # λ только по A-фолдам (m4)
    lam_rel_A = curve["lam_rel"]
    key_A = f"{lam_rel_A:g}"
    lam_A = M.lam_abs(gA["G"], lam_rel_A)
    st_A = est.fit(gA["G"], gA["B"], lam_rel_A, {"ZtZ": gA["Z"], "ZtR": gA["ZR"]})
    states_A = curve["states_by_lam"][key_A]

    w_A, Vw = torch.linalg.eigh(gA["G"])                        # НЕцентрированный G_train (m3)
    idx_all = torch.arange(h_Q.shape[0])
    l_full = leverages_batched(h_Q, lam_A, w_A, Vw, idx_all)
    med = float(l_full[A_idx].median())                         # нормировка на медиану по train
    names = ["EF", "Q", "best"] + [f"w_{s:g}" for s in L0_GRID]
    accA = {nm: AccU() for nm in names}
    accB = {nm: AccU(keep_pos=(nm in ("Q", "best"))) for nm in names}   # keep — для corr(ℓ,dKL)

    jobs = [("A", f["test"][in_A[f["test"]] & ev_mask[f["test"]]], states_A[j])
            for j, (_, f) in enumerate(A_folds)]
    jobs += [("B", p, st_A) for p in (B_pos,) if p.numel()]
    with torch.no_grad():
        for half, pos_all, st in jobs:
            acc = accA if half == "A" else accB
            for j in range(0, pos_all.numel(), CHUNK_POS):
                pos = pos_all[j:j + CHUNK_POS]
                hq, hf = h_Q[pos], h_F[pos]
                zf = hf @ E_F.T
                plf = torch.log_softmax(zf.double(), dim=-1)
                acc["EF"].add(hq @ E_F.T, zf, plf)
                acc["Q"].add(hq @ E_Q.T, zf, plf)
                t = est.apply(hq, st)
                acc["best"].add(t @ E_F.T, zf, plf)             # w≡1 = сам оценщик
                tc = t.double()
                for s in L0_GRID:
                    ws = 1.0 / (1.0 + (l_full[pos].double() / med) / s)
                    hw = (hq.double() + ws.unsqueeze(1) * (tc - hq.double())).float()
                    acc[f"w_{s:g}"].add(hw @ E_F.T, zf, plf)
                del zf, plf, tc

    def resc(acc: dict, nm: str) -> float:
        kq = acc["Q"].kl / max(acc["Q"].n, 1)
        return 1.0 - (acc[nm].kl / max(acc[nm].n, 1)) / kq if kq > 0 else float("nan")

    resA = {nm: resc(accA, nm) for nm in names}
    resB = {nm: resc(accB, nm) for nm in names}
    cand = [s for s in L0_GRID if math.isfinite(resA[f"w_{s:g}"])]
    assert cand, f"rescue_A по ℓ₀ не вычислен ни для одного: {resA}"
    l0 = max(cand, key=lambda s: resA[f"w_{s:g}"])
    wv = 1.0 / (1.0 + (l_full[eval_pos].double() / med) / l0)
    wf = [float((1.0 / (1.0 + (l_full[pos_fold == k].double() / med) / l0)).median())
          for k in range(len(folds))]                # «различные w по фолдам» (m2)
    dkl = [q - b for q, b in zip(accB["Q"].kl_pos, accB["best"].kl_pos)]
    return {"best_estimator": kind, "lam_rel_A": lam_rel_A, "lam_A": lam_A,
            "lam_A_at_boundary": lam_at_boundary(lam_rel_A), "r2_loo_A_grid": curve["curves"],
            "l0_grid": list(L0_GRID), "rescue_A": resA, "rescue_B": resB, "l0_chosen": l0,
            "l_median_train": med, "n_pos_A_eval": int(A_pos.numel()),
            "n_pos_B_eval": int(B_pos.numel()),
            "w_chosen_mean": float(wv.mean()), "w_chosen_median": float(wv.median()),
            "w_chosen_frac_ge_0.99": float((wv >= 0.99).double().mean()),
            "w_chosen_frac_le_0.01": float((wv <= 0.01).double().mean()),
            "w_fold_median": wf, "n_distinct_w_by_fold": len({round(x, 6) for x in wf}),
            "corr_l_dKL_B": M.corr([float(x) for x in l_full[B_pos]], dkl),
            "win_on_B": bool(resB[f"w_{l0:g}"] > resB["EF"])}


def _h1c_point(rescue: dict, se_effect: dict, lr_name: str) -> dict:
    """Числа H1c в точке (§3): delta_N, нижний 95 % предел не-хужести и признак мощности.

    `ni_lower = delta − 2·se` (НИЖНИЙ предел: проверяется не-хужесть, а не превосходство —
    R2/M7). Точка информативна для не-хужести iff `2·se ≤ 0.02` (граница не-хужести).
    """
    p = se_effect.get("lowrank8_vs_dense") or {}
    se = p.get("se_fold_paired")
    delta = (rescue[lr_name] - rescue["id_dense"]) if lr_name in rescue else None
    two_se = (2.0 * se) if (se is not None and math.isfinite(se)) else None
    return {"lr_cell": lr_name, "delta_N": delta, "se_pair": se, "two_se": two_se,
            "ni_lower": (delta - two_se) if (delta is not None and two_se is not None) else None,
            "margin": TH["h1c_margin"],
            "power_ok_N": bool(two_se is not None and two_se <= TH["power_two_se"]),
            "uninformative": bool(two_se is None or two_se > TH["power_two_se"]),
            "uninformative_N": bool(two_se is None or two_se > TH["power_two_se"]),  # имя из ТЗ §5
            "rescue": {"lr8": rescue.get(lr_name), "dense": rescue.get("id_dense"),
                       "lr64": rescue.get(f"id_lowrank_{max(K_GRID)}"), "EF": rescue.get("EF")}}


# ---------------------------------------------------------------------------------- точка сетки
LAM_KEYS = [f"{x:g}" for x in LAM_GRID_REL]


def run_point(N_docs: int, store: dict, E_F: torch.Tensor, E_Q: torch.Tensor,
              V_vocab: int, tr=None, group: int = M.GROUP) -> dict:
    """Точка сетки: 5 оценщика + 6 контролей на ОДНИХ позициях, одним классом накопителя.

    Одинаковая статистика по сторонам сравнения (AGENTS п.1): MAX_EVAL_POS и stride не зависят
    от кандидата, rescue(λ) считается на той же подвыборке для всех λ и всех ячеек, KL — всегда
    KL(C‖F) (не H(F)), uni — из накопителя Q (тех же позиций).
    """
    t0 = time.time()
    V, D = E_F.shape
    nb = D // group                      # боевой прогон: group=128 (§1.2), self-check: 8
    lens = store["T_d"][:N_docs]
    docs = M.doc_slices(lens)
    n_pos = sum(T - M.ROWMIN for T in lens)
    h_F, h_Q = store["h_F"][:n_pos], store["h_Q"][:n_pos]
    stride = max(1, math.ceil(n_pos / M.MAX_EVAL_POS))
    eval_pos = torch.arange(0, n_pos, stride)
    ev_mask = torch.zeros(n_pos, dtype=torch.bool)
    ev_mask[eval_pos] = True
    n_sub = min(LAM_CURVE_MAX_POS, eval_pos.numel())
    sub_step = max(1, math.ceil(eval_pos.numel() / n_sub))
    sub_pos = eval_pos[::sub_step]
    sub_mask = torch.zeros(n_pos, dtype=torch.bool)
    sub_mask[sub_pos] = True

    folds = M.kfold(docs, M.K_BLOCKS)
    fold_of = M.doc_to_fold(folds, len(docs))
    assert len(set(fold_of)) == len(folds)
    assert sum(f["test"].numel() for f in folds) == n_pos, "фолды не покрывают позиции ровно 1 раз"
    pos_fold = torch.zeros(n_pos, dtype=torch.int8)
    in_A = torch.zeros(n_pos, dtype=torch.bool)
    for i_doc, dpos in enumerate(docs):
        pos_fold[dpos] = fold_of[i_doc]
        in_A[dpos] = (fold_of[i_doc] % 2 == 0)
    M.log(f"N_docs={N_docs} позиций={n_pos} оцениваем={int(ev_mask.sum())} (stride={stride}) "
          f"кривая λ на {int(sub_mask.sum())} позициях rss={M.rss():.2f}G")

    if tr:
        tr.stage(f"N{N_docs}_grams")
    idx_all = torch.arange(n_pos)
    g_all = grams_of(h_Q, h_F, idx_all, nb, group)
    fold_g = [grams_of(h_Q, h_F, f["test"], nb, group) for f in folds]

    ests: dict[str, Estimator] = {k: Estimator(k, D, group) for k in EST_KINDS}
    fits, states = {}, {}
    for kind in EST_KINDS:
        c = loo_curve(ests[kind], g_all, folds, fold_g, h_Q, h_F)
        key = f"{c['lam_rel']:g}"
        fits[kind] = fit_pub(ests[kind], g_all, c["lam_rel"], c["curves"][key], c["curves"], c["in"])
        states[kind] = c["states_by_lam"]
        M.log(f"  {kind:11s} lam_rel={c['lam_rel']:g} lam={fits[kind]['lam']:.6g} "
              f"r2_loo={fits[kind]['r2_loo']:.4f} dist_I={fits[kind]['dist_from_I']:.4f} "
              f"params={fits[kind]['n_params']} edge={fits[kind]['lam_at_boundary']}")

    # контрольные карты на разорванных парах: λ наследуется от zero_dense (ТЗ §2, ревью Б-1)
    lam0 = fits["zero_dense"]["lam_rel"]
    perm_pos = torch.randperm(n_pos, generator=torch.Generator().manual_seed(M.SEED))
    g_null = grams_of(h_Q, h_F[perm_pos], idx_all, nb, group)
    fold_g_null = [grams_of(h_Q, h_F[perm_pos], f["test"], nb, group) for f in folds]
    nulls = {}
    for nm, kind in (("null", "zero_dense"), ("null_id", "id_dense")):
        est = Estimator(kind, D, group)
        ests[nm] = est
        nulls[nm] = fit_fixed_lam(est, g_null, folds, fold_g_null, lam0)
        fits[nm] = nulls[nm]["pub"]
    M.log(f"  null/null_id: lam_rel унаследован от zero_dense={lam0:g}, "
          f"lam={fits['null']['lam']:.6g}, params={fits['null']['n_params']}")

    # ---- c1 §2.1: лестница ёмкости id_lowrank_k при λ, УНАСЛЕДОВАННОМ от id_dense (G-lam-inh)
    lam_inh = float(fits["id_dense"]["lam_rel"])
    lrs = fit_lr_sweep(g_all, fold_g, lam_inh, folds, h_Q, h_F, group=group)
    for k in K_GRID:
        name = f"id_lowrank_{k}"
        fits[name] = lrs[k]["pub"]
        states[name] = {f"{lam_inh:g}": lrs[k]["states"]}
        M.log(f"  {name:13s} lam_rel={lam_inh:g}(inh) r2_loo={fits[name]['r2_loo']:.4f} "
              f"dist_I={fits[name]['dist_from_I']:.4f} params={fits[name]['n_params']}")
    # ---- c1 §2.2: композит (I + trunc_8(Δ̂) + diag), свой λ_d по pooled-LOO против h_F
    comp = fit_composite_sweep(g_all, fold_g, folds, h_Q, h_F, lam_inh, group=group)
    fits[COMP_NAME] = comp["pub"]
    states[COMP_NAME] = {f"{comp['lam_rel_d']:g}": comp["states"]}
    M.log(f"  {COMP_NAME:13s} lam_rel_d={comp['lam_rel_d']:g} lam_d={comp['pub']['lam_d']:.6g} "
          f"r2_loo={comp['pub']['r2_loo']:.4f} params={fits[COMP_NAME]['n_params']} "
          f"edge_d={comp['pub']['lam_at_boundary']} r2_d_grid=" +
          json.dumps({k: round(v, 4) for k, v in comp["pub"]["r2_loo_grid"].items()}))
    # ---- c1 §2.3/§4: диагностика диагонали на остатке + спектр Δ̂ (пропусков KL не добавляют)
    diag_res = {
        "id_dense": diag_residual_block(g_all, fold_g, folds, h_Q, h_F,
                                       states["id_dense"][f"{fits['id_dense']['lam_rel']:g}"]),
        "id_lowrank_8": diag_residual_block(g_all, fold_g, folds, h_Q, h_F,
                                           lrs[8]["states"]),
        "lam_rel_d_comp": comp["lam_rel_d"]}
    spec = rank_spectrum(g_all, lam_inh)
    M.log(f"  diag_residual: dense dr2={diag_res['id_dense']['dr2']:+.5f} "
          f"lr8 dr2={diag_res['id_lowrank_8']['dr2']:+.5f} "
          f"(λ_d={diag_res['id_lowrank_8']['lam_rel_d']:g}) | rank_eff_95={spec['rank_eff_95']}")
    if tr:
        tr.stage(f"N{N_docs}_loop")

    acc = {nm: AccU() for nm in FIT_NAMES}
    acc_f = {nm: [AccU() for _ in folds] for nm in FIT_NAMES}          # SE по 8 фолдам (§2 M3)
    acc_lam = {(k, key): AccU() for k in EST_KINDS for key in LAM_KEYS}
    acc_lam_q = AccU()
    perm = torch.randperm(V, generator=torch.Generator().manual_seed(M.SEED))

    def z_permrows(hq):                                                # кандидат P (перестановка)
        out = torch.empty(hq.shape[0], V)
        for j in range(0, V, 8192):
            out[:, j:j + 8192] = hq @ E_F[perm[j:j + 8192]].T
        return out

    def add(nm: str, zc: torch.Tensor, zf: torch.Tensor, plf: torch.Tensor, k: int) -> None:
        acc[nm].add(zc, zf, plf)
        acc_f[nm][k].add(zc, zf, plf)

    with torch.no_grad():
        for k, f in enumerate(folds):
            pa = f["test"]
            if not ev_mask[pa].any():
                continue
            for j in range(0, pa.numel(), CHUNK_POS):
                pos = pa[j:j + CHUNK_POS]
                pos = pos[ev_mask[pos]]
                if pos.numel() == 0:
                    continue
                hq, hf = h_Q[pos], h_F[pos]
                zf = hf @ E_F.T
                plf = torch.log_softmax(zf.double(), dim=-1)
                add("Q", hq @ E_Q.T, zf, plf, k)
                add("EF", hq @ E_F.T, zf, plf, k)
                add("ro_only", hf @ E_Q.T, zf, plf, k)
                for kind in EST_KINDS:
                    st = states[kind][f"{fits[kind]['lam_rel']:g}"][k]
                    add(kind, ests[kind].apply(hq, st) @ E_F.T, zf, plf, k)
                for nm in NEW_NAMES:
                    st = states[nm][f"{fits[nm]['lam_rel']:g}"][k]
                    add(nm, hq @ st["W"] @ E_F.T, zf, plf, k)     # всё через одну W (fp32)
                for nm in ("null", "null_id"):
                    add(nm, ests[nm].apply(hq, nulls[nm]["states"][k]) @ E_F.T, zf, plf, k)
                add("P", z_permrows(hq), zf, plf, k)
                del zf, plf
        # дескриптивная кривая rescue(λ_rel) (ТЗ §2/§4 G-lam): те же LOO-карты, та же
        # подвыборка позиций для всех λ и всех ячеек (AGENTS п.1)
        for k, f in enumerate(folds):
            pa = f["test"][sub_mask[f["test"]]]
            for j in range(0, pa.numel(), CHUNK_POS):
                pos = pa[j:j + CHUNK_POS]
                if pos.numel() == 0:
                    continue
                hq, hf = h_Q[pos], h_F[pos]
                zf = hf @ E_F.T
                plf = torch.log_softmax(zf.double(), dim=-1)
                acc_lam_q.add(hq @ E_F.T, zf, plf)             # знаменатель на ЭТОЙ подвыборке
                for kind in EST_KINDS:
                    for key in LAM_KEYS:
                        st = states[kind][key][k]
                        acc_lam[(kind, key)].add(ests[kind].apply(hq, st) @ E_F.T, zf, plf)
                del zf, plf

    out = {nm: acc[nm].out() for nm in FIT_NAMES}
    kl_q = out["Q"]["kl_mean"]
    assert kl_q > 0, "STOP-3: KL(Q) ≤ 0"
    out["uni"] = {"kl_mean": acc["Q"].kl_uni(V_vocab), "n_pos": out["Q"]["n_pos"],
                  "ln_V": math.log(V_vocab)}                  # тот же накопитель, те же позиции
    rescue = {nm: 1.0 - out[nm]["kl_mean"] / kl_q for nm in out if nm != "Q"}
    assert all(math.isfinite(v) for v in rescue.values()), "STOP-3: NaN в rescue"
    kl = {nm: out[nm]["kl_mean"] for nm in out}
    kl_q_sub = acc_lam_q.kl / max(acc_lam_q.n, 1)
    lam_curve = {kind: {key: (1.0 - acc_lam[(kind, key)].kl / kl_q_sub if kl_q_sub > 0 else float("nan"))
                        for key in LAM_KEYS} for kind in EST_KINDS}

    fr = {nm: fold_rescue(acc_f[nm], acc_f["Q"]) for nm in FIT_NAMES}
    contrasts = {"anchor_effect": ("id_dense", "zero_dense"),
                 "structure_effect": ("id_block", "id_dense"),
                 "structure_diag_effect": ("id_diag", "id_dense"),
                 "lowrank8_vs_dense": (f"id_lowrank_{COMP_RANK}", "id_dense"),
                 "composite_vs_lowrank8": (COMP_NAME, f"id_lowrank_{COMP_RANK}")}
    se_effect = {}
    for nm, (a, b) in contrasts.items():
        diffs = [x - y for x, y in zip(fr[a], fr[b])]
        eff = rescue[a] - rescue[b]                            # точечная оценка (публикуемый rescue)
        se = paired_se(diffs)
        se_effect[nm] = {"effect": eff, "se_fold_paired": se, "two_se": TH["effect_se_mult"] * se,
                         "significant_gt_2se": bool(eff > TH["effect_se_mult"] * se),
                         "abs_significant": bool(abs(eff) > TH["effect_se_mult"] * se),
                         "effect_fold_mean": (sum(d for d in diffs if math.isfinite(d))
                                              / max(len([d for d in diffs if math.isfinite(d)]), 1)),
                         "n_finite_folds": len([d for d in diffs if math.isfinite(d)]),
                         "diffs_by_fold": diffs,
                         "kind": f"{a} − {b} (ёмкость {fits[a]['n_params']} vs {fits[b]['n_params']})"}
    se_effect["_note"] = ("effect — разность публикуемых rescue (весь eval-набор), se — sd/√8 "
                          "парных доковых разностей; H2 требует effect > 2·se (ТЗ §2 M3)")

    ev_G = torch.linalg.eigvalsh(g_all["G"]).clamp_min(0.0)
    d_eff_r = {kind: float((ev_G / (ev_G + fits[kind]["lam"])).sum()) for kind in EST_KINDS}
    xi = torch.zeros(n_pos)
    for f in folds:
        xi[f["test"]] = M.out_of_span(h_Q[f["train"]], h_Q[f["test"]])

    best_kind = max(EST_KINDS + NEW_NAMES, key=lambda k: rescue[k])
    harness = None
    if HARNESS_ENABLED and N_docs in N_H4:
        if tr:
            tr.stage(f"N{N_docs}_harness")
        harness = harness_block(best_kind, ests[best_kind], h_Q, h_F, E_F, E_Q, eval_pos, in_A,
                                ev_mask, pos_fold, folds, fold_g)
        w_star = f"w_{harness['l0_chosen']:g}"
        M.log(f"  harness[{best_kind}] N={N_docs}: lam_rel_A={harness['lam_rel_A']:g} "
              f"l0*={harness['l0_chosen']:g} rescue_B(w*)={harness['rescue_B'][w_star]:+.4f} "
              f"rescue_B(EF)={harness['rescue_B']['EF']:+.4f} win_B={harness['win_on_B']} "
              f"n_distinct_w={harness['n_distinct_w_by_fold']}")

    n_eval = int(ev_mask.sum())
    rec = {"n_docs": N_docs, "n_pos": n_pos, "n_eval": n_eval, "stride": stride,
           "t_s": round(time.time() - t0, 1),
           "budget": {"n_passes_full": N_PASSES_FULL, "n_pos_eval": n_eval,
                      "n_passes_lam_curve": len(EST_KINDS) * len(LAM_GRID_REL),
                      "n_pos_lam_curve": int(sub_mask.sum()),
                      "n_passes_harness": (9 if harness else 0), "n_pos_harness": n_eval if harness else 0,
                      "tflop_est": round((n_eval * N_PASSES_FULL
                                          + int(sub_mask.sum()) * len(EST_KINDS) * len(LAM_GRID_REL)
                                          + (n_eval * 9 if harness else 0)) * GFLOP_PER_POS / 1e3, 2)},
           "d_eff": M.deff(h_F), "d_eff_note": "дескриптивно: deff(h_F) — нецентрированная "
                                               "Граммица, другой регрессор — НЕ ось мощности (§8 m6)",
           "d_eff_ridge": d_eff_r, "xi": {"mean": float(xi.mean()), "max": float(xi.max()),
                                          "mean_eval": float(xi[eval_pos].mean())},
           "candidates": out, "kl": kl, "rescue": rescue, "rescue_by_fold": fr,
           "k_at_95": _k_at_95_rescue(rescue),      # ТЗ §5: поле обязано быть в каждой точке
           "rescue_lam_curve": lam_curve, "se_effect": se_effect,
           "fit": {k: fits[k] for k in fits},       # fit-free калибровки (Q/EF/ro_only/P) тут
                                                    # отсутствуют, карта у них тождественная
           "best_estimator": best_kind,
           "rank_curve": {str(k): rescue[f"id_lowrank_{k}"] for k in K_GRID},
           "rank_spectrum": spec, "diag_residual": diag_res,
           "h1c": _h1c_point(rescue, se_effect, f"id_lowrank_{COMP_RANK}"),
           "harness": harness,
           "decomp": {"total": kl_q, "hidden_only": out["EF"]["kl_mean"],
                      "readout_only": out["ro_only"]["kl_mean"],
                      "hidden_share": out["EF"]["kl_mean"] / kl_q,
                      "readout_share": out["ro_only"]["kl_mean"] / kl_q}}
    return rec


# ---------------------------------------------------------------------------- гейты (ТЗ §4)
def derive_gates(points: dict, smoke: dict, probe: dict | None, V_vocab: int,
                 N_gate: int) -> dict:
    """Гейты считаются ДО меток (AGENTS п.6) и только по числам артефактов (AGENTS п.11):
    якорь — `label.r_max_hid_loo` смоука (ключ `label`, не `labels`), EF — `points.16.rescue.EF`,
    regen — rescue(zero_dense) из артефакта зонда (G-anchor-regen, M5)."""
    tol = TH["rel_tol"]
    g: dict = {}
    p16 = points.get("16")
    if p16:
        ref = smoke["label"]["r_max_hid_loo"]
        rel = abs(p16["rescue"]["zero_dense"] - ref) / abs(ref)
        g["G_ref"] = {"N": 16, "applicable": True, "measured": p16["rescue"]["zero_dense"],
                      "ref": ref, "ref_field": "label.r_max_hid_loo", "tol_rel": tol, "rel": rel,
                      "ok": rel <= tol}
        ref_ef = smoke["points"]["16"]["rescue"]["EF"]
        rel_ef = abs(p16["rescue"]["EF"] - ref_ef) / abs(ref_ef)
        g["G_EF_floor"] = {"N": 16, "applicable": True, "measured": p16["rescue"]["EF"],
                           "ref": ref_ef, "tol_rel": tol, "rel": rel_ef, "ok": rel_ef <= tol,
                           "note": "предел identity-прайора: поплыл — значит сломана нормировка (§4)"}
    else:
        # Часть сетки без якорной точки (ТЗ §9.2: сетка гоняется кусками при лимите ядра 12 ч).
        # Гейты якоря считаются там, где N=16 ЕСТЬ (часть с 16 / склейка --merge); здесь они
        # НЕПРИМЕНИМЫ и не являются STOP (иначе каждая часть без 16 объявлялась бы проваленной).
        na = ("N=16 нет в этой части сетки: гейт якоря проверяется на части со точкой 16 или на "
              "склейке --merge (ТЗ §4); в этой части неприменим ⇒ не STOP")
        g["G_ref"] = {"applicable": False, "ok": None, "note": na}
        g["G_EF_floor"] = {"applicable": False, "ok": None, "note": na}
    if probe:
        pr = probe["points"]["16"]["rescue"]["zero_dense"]
        ref = smoke["label"]["r_max_hid_loo"]
        rel = abs(pr - ref) / abs(ref)
        g["G_anchor_regen"] = {"N": 16, "measured_by_probe": pr, "ref": ref, "tol_rel": tol,
                               "rel": rel, "ok": rel <= tol,
                               "probe_gates": (probe.get("gates") or {}),
                               "note": "M5: якорь смоука перегенерирован текущим кодом зонда — "
                                       "это проверка эквивалентности кода, а не пересказ прогона"}
    else:
        g["G_anchor_regen"] = {"ok": None, "note": "нет артефакта зонда — STOP-5 (полная сетка "
                                                   "не запускается без прогнанного зонда)"}
    pg = points.get(str(N_gate))
    assert pg, f"нет точки N={N_gate}: гейты G-P/G-null/G-null-id не вычислены"
    r, kl = pg["rescue"], pg["kl"]
    # ТЗ §4 (r3, A1): ГЕЙТ — только поведенческий член `rescue(null) < −1` (== GATE_NULL_MAX SB2,
    # sweep.py:52). KL-сравнение — диагностика с флагом; в r2 они были склеены в одно неравенство и
    # были взаимоисключающими (`ok` ≡ «неинформативен»), поэтому флаг и гейт больше не пересекаются.
    informative = kl["null"] > kl["uni"]           # «null по KL дальше от F, чем невежество»
    cat = r["null"] < TH["g_null_rescue_max"]       # катастрофичность пустой карты = STOP-член
    g["G_null"] = {"N": N_gate, "rescue_null": r["null"], "rescue_max": TH["g_null_rescue_max"],
                   "kl_null": kl["null"], "kl_uni": kl["uni"], "V": V_vocab,
                   "ln_V": math.log(V_vocab), "ratio_null_over_uni": kl["null"] / kl["uni"],
                   "g_null_informative": bool(informative),
                   "ok": bool(cat),                   # STOP-член (ТЗ §7.5)
                   "note": "r3/A1: ok — только поведение (rescue(null) < −1); KL-сравнение — "
                           "диагностика g_null_informative = (KL(null) > KL(uni)); при false — "
                           "deviations[g_null_uninformative] и запрет «null хуже равномерного»"}
    g["G_null_id"] = {"N": N_gate, "rescue_null_id": r["null_id"], "rescue_EF": r["EF"],
                      "rescue_null": r["null"], "stop2": bool(r["null_id"] > r["EF"]),
                      "descriptive_diff_vs_null": r["null_id"] - r["null"],
                      "descriptive_abs": abs(r["null_id"]),
                      "lam_rel_inherited": pg["fit"]["null"]["lam_rel"],
                      "note": "STOP только при rescue(null_id)>rescue(EF) (M4); «>null» и ±5 сняты: "
                              "A_id−A_zero=λ(G+λI)⁻¹, при λ_rel≤1 различие прайоров ≤0.8 %"}
    g["G_P"] = {"N": N_gate, "rescue": r["P"], "max": TH["g_p_max"], "ok": bool(r["P"] < TH["g_p_max"])}
    edge = {}
    for N, p in sorted(points.items(), key=lambda kv: int(kv[0])):
        for kind in EST_KINDS:
            if p["fit"][kind]["lam_at_boundary"]:
                edge[f"{N}/{kind}"] = p["fit"][kind]["lam_rel"]
    g["G_lam"] = {"lam_at_boundary": edge, "ok": not edge, "lam_grid_rel": list(LAM_GRID_REL),
                  "descriptive_branch": [f"{x:g}" for x in LAM_GRID_REL if x >= LAM_DESCR_FROM],
                  "curves_r2_loo": {str(N): {k: p["fit"][k]["r2_loo_grid"] for k in EST_KINDS}
                                    for N, p in sorted(points.items(), key=lambda kv: int(kv[0]))},
                  "curves_rescue": {str(N): p["rescue_lam_curve"] for N, p in
                                    sorted(points.items(), key=lambda kv: int(kv[0]))},
                  "note": "оптимум на краю 1e-4/1e3 ⇒ выбор вырожден; статус не меняется, "
                          "λ_rel=1e3 фактически равен EF (интерпретация пишется прямо, §4)"}
    return g


def gate_deviations(gates: dict) -> list[dict]:
    """deviations[] (§5): всё, где правило дало вырожденный/неинформативный исход."""
    dev = []
    for k, lam in (gates.get("G_lam", {}).get("lam_at_boundary") or {}).items():
        dev.append({"kind": "lam_at_boundary", "where": k, "lam_rel": lam,
                    "msg": "LOO-оптимум на краю расширенной сетки — прайор не определяет решение"})
    gn = gates.get("G_null", {})
    if gn and not gn.get("g_null_informative", True):
        dev.append({"kind": "g_null_uninformative",
                    "kl_null": gn.get("kl_null"), "kl_uni": gn.get("kl_uni"),
                    "msg": "KL(null‖F) ≤ KL(uni‖F): нулевая карта по KL не дальше невежества; "
                           "запрет формулировки «null хуже равномерного» (r3/A1, без STOP)"})
    return dev


def stop_reasons(gates: dict, points: dict) -> list[str]:
    """ТЗ §7 (стопы 1,2,5 по числам артефакта; 3 и 4 — assert'ы в run_point/load store)."""
    s = []
    for key in ("G_ref", "G_EF_floor", "G_anchor_regen"):
        if key == "G_anchor_regen" and not REQUIRE_PROBE:
            continue                     # c1: зонда нет ⇒ проверка эквивалентности кода не
                                           # выполняется; это deviation, не STOP (ТЗ §6)
        g = gates.get(key, {})
        if g.get("applicable") is False:
            continue                     # гейт якоря N=16 неприменим в части без точки 16
        if g.get("ok") is not True:
            s.append(f"STOP-1/5: {key} ok={g.get('ok')} ({g.get('note', '')})")
    if gates.get("G_null_id", {}).get("stop2"):
        s.append(f"STOP-2: rescue(null_id)={gates['G_null_id']['rescue_null_id']:+.4f} >"
                 f" rescue(EF)={gates['G_null_id']['rescue_EF']:+.4f}")
    if not gates.get("G_P", {}).get("ok", True):
        s.append(f"STOP-5: G-P rescue={gates['G_P']['rescue']:+.4f} ≥ {TH['g_p_max']}")
    gn = gates.get("G_null", {})
    if gn and not gn.get("ok"):
        s.append(f"STOP-5: G_null: rescue(null)={gn.get('rescue_null'):+.4f} ≥ "
                 f"{TH['g_null_rescue_max']} (нулевой контроль не катастрофичен)")
        # KL-часть здесь НЕ STOP (r3/A1): она публикуется флагом и идёт в deviations[].
    for N, p in points.items():
        bad = [nm for nm, v in p["rescue"].items() if not math.isfinite(v)]
        if bad:
            s.append(f"STOP-3: N={N} не-финитные rescue: {bad}")
    return s


# ---------------------------------------------------------------- гейты и метки c1 (ТЗ §3/§4)
def derive_gates_c1(points: dict, ref: dict, ref_meta: dict, store_sha: str,
                    mani: dict, soft: bool = False) -> dict:
    """Гейты c1 ДО меток (AGENTS п.6): G-rep, G-store, G-lam-inh, G-power.

    G-rep — по 11 ключам `rescue` артефакта r3 (`Q` в `rescue` не публикуется: rescue(Q) ≡ 0,
    поэтому базовая линия сверяется отдельно через `kl.Q`), допуск 1e-5: KL считается в fp64, но
    `zc = h @ E_F.T` — fp32-матмул, побитового совпадения между сборками нет.
    """
    n_cells = sorted(ref["points"]["16"]["rescue"])
    per: dict = {}
    for N, p in sorted(points.items(), key=lambda kv: int(kv[0])):
        r3 = ref["points"][N]
        cells = {}
        for k in n_cells:
            c1v, r3v = float(p["rescue"][k]), float(r3["rescue"][k])
            cells[k] = {"c1": c1v, "r3": r3v, "diff": c1v - r3v}
        argmax = max(cells, key=lambda kk: abs(cells[kk]["diff"]))
        per[N] = {"cells": cells, "max_abs_diff": abs(cells[argmax]["diff"]), "argmax_cell": argmax,
                  "kl_q_c1": p["kl"]["Q"], "kl_q_r3": r3["kl"]["Q"],
                  "kl_q_diff": p["kl"]["Q"] - r3["kl"]["Q"],
                  "decomp_vs_klq": abs(p["kl"]["Q"] - p["decomp"]["total"]),
                  "d_eff_c1": p["d_eff"], "d_eff_r3": r3["d_eff"],
                  "d_eff_abs_diff": abs(p["d_eff"] - r3["d_eff"]),
                  "n_eval_same": int(p["n_eval"]) == int(r3["n_eval"]),
                  "stride_same": int(p["stride"]) == int(r3["stride"])}
    maxd = max(v["max_abs_diff"] for v in per.values())
    maxkl = max(abs(v["kl_q_diff"]) for v in per.values())
    maxdec = max(v["decomp_vs_klq"] for v in per.values())
    maxdeff = max(v["d_eff_abs_diff"] for v in per.values())
    tol_r = TH["g_rep_rescue_soft"] if soft else TH["g_rep_rescue"]
    tol_q = TH["g_rep_klq_soft"] if soft else TH["g_rep_klq"]
    tol_e = TH["g_rep_deff_soft"] if soft else TH["g_rep_deff"]
    failed: list[str] = []
    if maxd > tol_r:
        failed.append(f"rescue {maxd:.3e}>{tol_r:g}")
    if maxkl > tol_q:
        failed.append(f"kl.Q {maxkl:.3e}>{tol_q:g}")
    if maxdec > (1e-10 if soft else 1e-12):
        failed.append(f"kl.Q≠decomp.total {maxdec:.3e}")
    if maxdeff > tol_e:
        failed.append(f"d_eff {maxdeff:.3e}>{tol_e:g}")
    bad_cover = [n for n, v in per.items() if not (v["n_eval_same"] and v["stride_same"])]
    if bad_cover:
        failed.append(f"n_eval/stride в N={bad_cover}")
    argN = max(per, key=lambda n: per[n]["max_abs_diff"])
    g: dict = {"G_rep": {"per_N": per, "max_abs_diff": maxd, "argmax_N": argN,
        "argmax_cell": per[argN]["argmax_cell"], "failed_checks": failed,
        "max_kl_q_diff": maxkl,
        "max_decomp_dev": maxdec, "max_d_eff_abs_diff": maxdeff, "n_cells": len(n_cells),
        "cells": n_cells, "tol_rescue": tol_r, "tol_klq": tol_q, "tol_deff": tol_e,
        "soft": bool(soft), "ok": not failed, "ref": ref_meta,
        "note": "Q исключён из rescue (≡0 по определению); базовая линия сверена через kl.Q и "
                "kl.Q == decomp.total"}}
    g["G_store"] = {"store_sha256": store_sha, "manifest_store_sha256": mani.get("store_sha256"),
                    "match": store_sha == mani.get("store_sha256"), "ok": store_sha == mani.get("store_sha256")}
    inh: dict = {}
    for N, p in sorted(points.items(), key=lambda kv: int(kv[0])):
        name = f"id_lowrank_{COMP_RANK}"
        f_lr, f_d = p["fit"].get(name), p["fit"]["id_dense"]
        same = (f_lr["lam_rel"] == f_d["lam_rel"]) and (f_lr.get("lam_rel_source") ==
                                                       "inherited_from_id_dense")
        inh[N] = {"lam_rel_dense": f_d["lam_rel"], "lam_rel_lr": f_lr["lam_rel"],
                  "source": f_lr.get("lam_rel_source"), "ok": bool(same)}
    g["G_lam_inh"] = {"per_N": inh, "ok": all(v["ok"] for v in inh.values()),
                      "note": "λ низкоранговых ячеек обязан быть унаследован от id_dense (ТЗ §2.1)"}
    n_ev = {N: int(p["n_eval"]) for N, p in sorted(points.items(), key=lambda kv: int(kv[0]))}
    g["G_power"] = {"n_eval_by_N": n_ev, "threshold": 500,
                    "ok": all(v >= 500 for v in n_ev.values())}
    return g


def stop_reasons_c1(gates: dict, points: dict) -> list[str]:
    """STOP c1 (ТЗ §4): G-rep / G-store / G-power. G-lam-inh — STOP, а не диагностика."""
    s: list[str] = []
    gr = gates.get("G_rep", {})
    if gr.get("ok") is not True:
        s.append(f"STOP-c1: G-rep не воспроизведён ({'; '.join(gr.get('failed_checks') or [])}); "
                 f"макс. |Δrescue|={gr.get('max_abs_diff'):.3e} (ячейка {gr.get('argmax_cell')} "
                 f"при N={gr.get('argmax_N')})")
    if gates.get("G_store", {}).get("ok") is not True:
        s.append("STOP-c2: G-store — sha256 стора не совпал с манифестом")
    if gates.get("G_lam_inh", {}).get("ok") is not True:
        bad = [N for N, v in (gates.get("G_lam_inh", {}).get("per_N") or {}).items() if not v["ok"]]
        s.append(f"STOP-c3: G-lam-inh нарушен в N={bad}")
    if gates.get("G_power", {}).get("ok") is not True:
        s.append(f"STOP-c4: G-power n_eval<500 в {gates.get('G_power', {}).get('n_eval_by_N')}")
    return s


def derive_labels_c1(points: dict) -> dict:
    """Метки c1 (ТЗ §3): H1c (ёмкость) и H2c (композит). Пороги и порядок — из ТЗ, не из данных."""
    have = sorted(int(N) for N in points)
    st = {N: points[str(N)]["h1c"] for N in have}
    lr8 = f"id_lowrank_{COMP_RANK}"
    lr64 = f"id_lowrank_{max(K_GRID)}"
    inf = [N for N in have if st[N]["power_ok_N"]]
    evidence = {str(N): {k: st[N][k] for k in ("delta_N", "se_pair", "two_se", "ni_lower",
                                               "power_ok_N", "uninformative")} for N in have}
    better = [N for N in inf if st[N]["delta_N"] is not None and st[N]["two_se"] is not None
              and st[N]["delta_N"] > TH["h1c_margin"] and st[N]["delta_N"] > st[N]["two_se"]]
    sat = [N for N in inf if points[str(N)]["rescue"][lr8]
           >= points[str(N)]["rescue"][lr64] - TH["h1c_margin"]]
    grow = [N for N in inf if points[str(N)]["rescue"][lr8]
            >= points[str(N)]["rescue"]["EF"] + TH["h1c_margin"]]
    ni_ok = [N for N in inf if st[N]["ni_lower"] is not None
             and st[N]["ni_lower"] >= -TH["h1c_margin"]]
    lab: dict = {}
    if len(better) >= len(PREREG_N) - 1:                 # «5 из 6» — от ПРЕРЕГИСТРИРОВАННОЙ сетки
        lab["LOWRANK"] = _closed("ANSWER_YES", "SB2C_LOWRANK_BETTER", hypothesis="H1c",
                                 note="усечение Δ̂ работает как регуляризация: k=8 значимо лучше "
                                      "плотной карты более чем на 0.02 почти на всей сетке",
                                 better_points=better, informative=inf, evidence=evidence)
    elif (N_H3 in inf) and len(sat) == len(inf) and len(grow) == len(inf)             and len(ni_ok) == len(inf):
        lab["LOWRANK"] = _closed("ANSWER_YES", "SB2C_LOWRANK_YES", hypothesis="H1c",
                                 note=f"ёмкость ~8 направлений достаточна: k=8 не хуже плотной на "
                                      f"границе {TH['h1c_margin']} (нижний 95 % предел) на всех "
                                      f"информативных N, кривая насыщена и растёт от identity",
                                 informative=inf, saturated=sat, growing=grow, evidence=evidence,
                                 k_at_95={str(N): _k_at_95(points, N) for N in have})
    elif N_H3 not in inf:
        lab["LOWRANK"] = _closed("UNANSWERABLE", "SB2C_LOWRANK_UNKNOWN_POWER", hypothesis="H1c",
                                 next_step="точка N=512 неинформативна для не-хужести "
                                           "(2·SE > 0.02): увеличить число фолдов/доков, чтобы "
                                           "уменьшить парную SE, либо сменить наблюдаемую "
                                           "(rescue_B вместо rescue)",
                                 budget="перепуск с K_BLOCKS>8 на той же сетке: +8 потоков на "
                                        "точку, стор не меняется",
                                 note="поддержка, а не опровержение: при такой мощности вопрос о "
                                      "ёмкости не решается",
                                 informative=inf, evidence=evidence)
    else:
        lab["LOWRANK"] = _closed("ANSWER_NO", "SB2C_LOWRANK_NO", hypothesis="H1c",
                                 note="ранг 8 не догоняет плотную карту в пределах границы "
                                      "не-хужести: сигнал не в ~8 направлениях",
                                 informative=inf, ni_ok=ni_ok, saturated=sat, growing=grow,
                                 evidence=evidence,
                                 k_at_95={str(N): _k_at_95(points, N) for N in have})

    p512 = points.get(str(N_H3))
    ce = (p512 or {}).get("se_effect", {}).get("composite_vs_lowrank8") or {}
    delta = ce.get("effect")
    two_se = ce.get("two_se")
    dr2 = ((p512 or {}).get("diag_residual", {}).get("id_lowrank_8") or {}).get("dr2")
    ev2 = {"delta": delta, "two_se": two_se, "se_pair": ce.get("se_fold_paired"),
           "dr2_lowrank8": dr2, "rescue": {"composite": (p512 or {}).get("rescue", {}).get(COMP_NAME),
                                           "lr8": (p512 or {}).get("rescue", {}).get(lr8)},
           "lam_rel_d": ((p512 or {}).get("fit", {}).get(COMP_NAME) or {}).get("lam_rel_d")}
    if p512 is None or delta is None:
        lab["COMPOSITE"] = _closed("UNANSWERABLE", "SB2C_COMPOSITE_NO_POINT", hypothesis="H2c",
                                   next_step=f"досчитать точку N={N_H3} (метка решается только там)",
                                   budget=f"N={N_H3}: {N_PASSES_FULL} проходов на 8192 позициях",
                                   reason="нет конечной точки", **ev2)
    elif delta > TH["h2c_margin"] and two_se is not None and delta > two_se             and (dr2 is not None and dr2 > TH["dr2_min"]):
        lab["COMPOSITE"] = _closed("ANSWER_YES", "SB2C_COMPOSITE_YES", hypothesis="H2c", **ev2)
    elif delta > TH["h2c_margin"] and two_se is not None and delta > two_se:
        lab["COMPOSITE"] = _closed("ANSWER_NO", "SB2C_COMPOSITE_PRED_FAIL", hypothesis="H2c",
                                   note="KL улучшился значимо, но предсказанная структура остатка "
                                        "(ΔR²>0.005) не подтвердилась — расхождение наблюдаемых",
                                   **ev2)
    elif delta <= TH["h2c_margin"]:
        lab["COMPOSITE"] = _closed("ANSWER_NO", "SB2C_COMPOSITE_NO", hypothesis="H2c", **ev2)
    else:
        lab["COMPOSITE"] = _closed("UNANSWERABLE", "SB2C_COMPOSITE_AMBIG", hypothesis="H2c",
                                   next_step="эффект выше материального порога 0.01, но не выше "
                                             "2·SE: уменьшить SE (больше фолдов) или сменить "
                                             "наблюдаемую",
                                   budget="перепуск с K_BLOCKS>8, стор тот же",
                                   note="не отличимо от нуля при данной мощности", **ev2)
    return lab


def _k_at_95_rescue(rescue: dict) -> int | None:
    """Минимальный k из K_GRID с rescue(k) ≥ 0.95·rescue(id_dense) — по одному словарю rescue.

    ТЗ §5 требует поле `points[N].k_at_95` в КАЖДОЙ точке; для уже посчитанных частей оно
    досчитывается в `reanalyze_artifact` из `rescue` (диск-онли, форвардов нет).
    """
    tgt = 0.95 * rescue["id_dense"]
    for k in K_GRID:
        if rescue.get(f"id_lowrank_{k}", float("-inf")) >= tgt:
            return int(k)
    return None


def _k_at_95(points: dict, N: int) -> int | None:
    """Минимальный k из K_GRID с rescue(k) ≥ 0.95·rescue(id_dense) в точке N (описательно)."""
    return _k_at_95_rescue(points[str(N)]["rescue"])


# ---------------------------------------------------------------------- метки и closure (ТЗ §3)
def _slope(x: list[float], y: list[float]) -> float:
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    den = sum((a - mx) ** 2 for a in x)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / den if den > 0 else float("nan")


def slope_logN(points: dict, contrast: str) -> dict:
    """Описательный блок (m8): наклон разрыва по log N. В метку НЕ входит.
    CI — по фолдам: наклон считается на разностях каждого фолда, CI = ±2·sd/√8."""
    Ns = sorted(int(N) for N in points if contrast in points[str(N)]["se_effect"])
    if len(Ns) < 2:
        return {"slope_per_logN": None, "n_points": len(Ns), "note": "меньше двух точек сетки"}
    x = [math.log(N) for N in Ns]
    sl = _slope(x, [points[str(N)]["se_effect"][contrast]["effect"] for N in Ns])
    k8 = len(points[str(Ns[0])]["se_effect"][contrast]["diffs_by_fold"])
    per = [_slope(x, [points[str(N)]["se_effect"][contrast]["diffs_by_fold"][k] for N in Ns])
           for k in range(k8)]
    se = paired_se([v for v in per if math.isfinite(v)])
    return {"slope_per_logN": sl, "n_points": len(Ns), "N_used": Ns,
            "fold_slopes": per, "se_fold": se, "ci95": [sl - 2 * se, sl + 2 * se],
            "note": "наклон точечной оценки разрыва; CI по 8 фолдам (m8: в правило H1 не входит)"}


def _closed(status: str, label, next_step: str | None = None, budget: str | None = None,
            **ev) -> dict:
    """Карточка гипотезы с Q-CLOSURE статусом (AGENTS: ANSWER_YES/ANSWER_NO/UNANSWERABLE;
    UNANSWERABLE обязан нести next_step и budget)."""
    assert (status != "UNANSWERABLE") or (next_step and budget), "UNANSWERABLE без next_step/budget"
    d = {"label": label, "status": status, "next_step": next_step, "budget": budget}
    d.update(ev)
    return d


def derive_labels(points: dict) -> dict:
    """Четыре метки (§3), независимо; при STOP (§7) вызывающий код пишет labels = null.

    Пороги — из TH (печатаются в meta.thresholds); эффект-гейт `effect > 2·SE` (§2 M3) обязателен
    для любой метки, опирающейся на разность оценщиков: при |effect| ≤ 2·SE эффект «не отличим от
    нуля» и метка НЕ выдаётся (это не NO).
    """
    have = sorted(int(N) for N in points)
    lab: dict = {}

    # --- H1 ANCHOR: rescue(id_dense) ≥ rescue(zero_dense) при каждом N сетки ------------------
    aN = [N for N in have if "anchor_effect" in points[str(N)]["se_effect"]]
    eff = {N: points[str(N)]["se_effect"]["anchor_effect"] for N in aN}
    missing = [N for N in N_GRID if N not in aN]
    insig = [N for N in aN if not eff[N]["abs_significant"]]
    if missing:
        lab["ANCHOR"] = _closed("UNANSWERABLE", None,
                                next_step=f"досчитать точки сетки N={missing} (та же машина, disk-only)",
                                budget=f"{len(missing)} точек × 12 проходов, смета в meta.budget",
                                hypothesis="H1", reason="не все точки сетки в артефакте")
    elif insig:
        lab["ANCHOR"] = _closed(
            "UNANSWERABLE", None,
            next_step="эффект якоря при |effect| ≤ 2·SE ⇒ метка не выдаётся (§2, M3): "
                      "эскалация по порядку — больше фолдов/доков (уменьшение SE), затем иная "
                      "наблюдаемая (rescue_B вместо rescue)",
            budget="перепуск с K_BLOCKS>8 или досчёт N>512 (стор n512 — потолок, значит смена "
                   "аппарата: новый пин >512 доков)",
            hypothesis="H1", reason="effect ≤ 2·SE на точках", points=insig,
            evidence={str(N): {k: eff[N][k] for k in ("effect", "se_fold_paired", "two_se")}
                      for N in aN})
    elif all(eff[N]["effect"] >= 0 for N in aN):
        lab["ANCHOR"] = _closed("ANSWER_YES", "SB2B_ANCHOR_YES", hypothesis="H1",
                                evidence={str(N): {k: eff[N][k] for k in
                                                   ("effect", "se_fold_paired", "two_se")} for N in aN},
                                slope=slope_logN(points, "anchor_effect"))
    else:
        lab["ANCHOR"] = _closed("ANSWER_NO", "SB2B_ANCHOR_NO", hypothesis="H1",
                                inverted=[N for N in aN if eff[N]["effect"] < 0],
                                evidence={str(N): {k: eff[N][k] for k in
                                                   ("effect", "se_fold_paired", "two_se")} for N in aN},
                                slope=slope_logN(points, "anchor_effect"))

    # --- H2 STRUCTURE: rescue(id_block) ≥ rescue(id_dense)+0.1 и > 2·SE, для всех N≤64 ---------
    need = [N for N in N_H2 if N in have]
    sE = {N: points[str(N)]["se_effect"].get("structure_effect") for N in need}
    if len(need) != len(N_H2):
        lab["STRUCTURE"] = _closed("UNANSWERABLE", None,
                                   next_step=f"досчитать N={[N for N in N_H2 if N not in need]}",
                                   budget="те же 12 проходов на недостающих точках",
                                   hypothesis="H2", reason="нет обязательных точек квантора")
    else:
        ok = [N for N in need if sE[N]["effect"] >= TH["h2_margin"] and sE[N]["significant_gt_2se"]]
        lab["STRUCTURE"] = _closed("ANSWER_YES" if len(ok) == len(need) else "ANSWER_NO",
                                   "SB2B_STRUCTURE_YES" if len(ok) == len(need) else "SB2B_STRUCTURE_NO",
                                   hypothesis="H2",
                                   note="порог 0.1 = 56 % измеренного потолка rescue(EF)=0.17734 "
                                        "(доля потолка, не «шум»); при N ≥ 256 выравнивание — не провал",
                                   evidence={str(N): {k: sE[N][k] for k in
                                                      ("effect", "se_fold_paired", "two_se",
                                                       "significant_gt_2se")} for N in need},
                                   passed=[N for N in need if N in ok])

    # --- H3 RELATION: конечная точка N=512 (метка INSUFFICIENT + grid_truncated, m7/A3) ---------------------------------------
    p512 = points.get(str(N_H3))
    if p512 is None:
        lab["RELATION"] = _closed("UNANSWERABLE", "SB2B_RELATION_INSUFFICIENT",
                                  next_step=f"точка N={N_H3} отсутствует (стор содержит "
                                            f"{max(have) if have else 0} доков) → досчитать/сменить пин",
                                  budget=f"N={N_H3}: 8192 позиций × 12 проходов ≈ "
                                         f"{8192 * N_PASSES_FULL * GFLOP_PER_POS / 1e3:.1f} TFLOP",
                                  hypothesis="H3", reason="нет конечной точки — не «молча NO» (m7)")
    else:
        mx = max(p512["rescue"][k] for k in ("id_dense", "id_block", "id_diag"))
        mx_kind = max(("id_dense", "id_block", "id_diag"), key=lambda k: p512["rescue"][k])
        ev = {"max_rescue": mx, "argmax": mx_kind,
              "rescue": {k: p512["rescue"][k] for k in ("id_dense", "id_block", "id_diag", "EF")},
              "anchor_label": (lab["ANCHOR"].get("label"))}
        if mx >= TH["h3_yes"] and lab["ANCHOR"].get("label") == "SB2B_ANCHOR_YES":
            lab["RELATION"] = _closed("ANSWER_YES", "SB2B_RELATION_YES", hypothesis="H3", **ev)
        elif mx >= TH["h3_partial"]:
            lab["RELATION"] = _closed("ANSWER_NO", "SB2B_RELATION_PARTIAL", hypothesis="H3",
                                      note=f"0.1 ≤ max(rescue)={mx:.4f} < 0.5 — потолок измерен, "
                                           f"но не дотягивает до YES", **ev)
        else:
            lab["RELATION"] = _closed("ANSWER_NO", "SB2B_RELATION_NO", hypothesis="H3",
                                      note=f"max(rescue)={mx:.4f} < 0.1: прайор/структура не спасают, "
                                           f"дрейф требует иного объекта переноса (§3)", **ev)

    # --- H4 HARNESS: rescue_B(w*) > rescue_B(EF) на ОБОИХ N ∈ {16,32} (m2) --------------------
    hN = [N for N in N_H4 if points.get(str(N), {}).get("harness")]
    if len(hN) != len(N_H4):
        lab["HARNESS"] = _closed("UNANSWERABLE", None,
                                 next_step=f"нет упряжи на N={[N for N in N_H4 if N not in hN]}"
                                           " (нет точки или harness=null)",
                                 budget=f"{len(N_H4) - len(hN)} точек × 9 проходов на eval-позициях",
                                 hypothesis="H4", reason="неполная пара точек H4")
    else:
        wins = {N: bool(points[str(N)]["harness"]["win_on_B"]) for N in hN}
        ev = {str(N): {"l0_chosen": points[str(N)]["harness"]["l0_chosen"],
                       "rescue_B": points[str(N)]["harness"]["rescue_B"],
                       "n_distinct_w_by_fold": points[str(N)]["harness"]["n_distinct_w_by_fold"],
                       "lam_rel_A": points[str(N)]["harness"]["lam_rel_A"],
                       "win": wins[N]} for N in hN}
        lab["HARNESS"] = _closed("ANSWER_YES" if all(wins.values()) else "ANSWER_NO",
                                 "SB2B_HARNESS_YES" if all(wins.values()) else "SB2B_HARNESS_NO",
                                 hypothesis="H4", note="победа требует обоих N; при расхождении "
                                                       "публикуются обе точки (m2)", **ev)
    return lab


# ------------------------------------------------------------------- смета, провенанс, реанализ (§6)
def budget_estimate(lens: list[int], grid: list[int]) -> dict:
    """Смета ПЕРЕД прогоном (ТЗ §6, m1; AGENTS п.5). Считает проходы по eval-позициям.

    c1: 20 полных проходов (5 оценщиков + 7 рангов + композит + 6 калибровок + z_F) — это §6 c1
    (базовые 12 унаследованы от r3, +8 новых ячеек); дескриптивная кривая λ остаётся на 5
    базовых ячейках; сверх сметы идут
    (а) дескриптивная кривая rescue(λ) на подвыборке LAM_CURVE_MAX_POS и (б) 9 проходов упряжи
    H4 на N ∈ {16,32}. Отклонение от §6 публикуется в deviations[], а не «съедается» молча.
    """
    n_eval = [min(sum(T - M.ROWMIN for T in lens[:N]), M.MAX_EVAL_POS) for N in grid]
    n_sub = [min(LAM_CURVE_MAX_POS, e) for e in n_eval]
    n_h4 = [e for N, e in zip(grid, n_eval) if N in N_H4]
    pp_full = sum(n_eval) * N_PASSES_FULL
    pp_curve = sum(n_sub) * len(EST_KINDS) * len(LAM_GRID_REL)
    pp_h4 = sum(n_h4) * 9
    def tf(pp):
        return pp * GFLOP_PER_POS / 1000.0
    return {"grid": grid, "n_pos_sum": sum(n_eval), "n_pos_by_point": n_eval,
            "n_passes_full": N_PASSES_FULL, "tflop_full": round(tf(pp_full), 1),
            "n_pos_lam_curve": sum(n_sub), "n_passes_lam_curve": len(EST_KINDS) * len(LAM_GRID_REL),
            "tflop_lam_curve": round(tf(pp_curve), 1),
            "n_pos_harness": sum(n_h4), "n_passes_harness": 9, "tflop_harness": round(tf(pp_h4), 1),
            "tflop_total": round(tf(pp_full + pp_curve + pp_h4), 1),
            "gflop_per_pos": GFLOP_PER_POS, "gflops_measured": GFLOPS_MEASURED,
            "min_est": round(tf(pp_full + pp_curve + pp_h4) * 1e3 / GFLOPS_MEASURED / 60, 1),
            "tz_section6": {"n_pos_sum": 30836, "passes": N_PASSES_FULL,
                            "tflop": round(30836 * N_PASSES_FULL * GFLOP_PER_POS / 1e3, 1),
                            "min": round(30836 * N_PASSES_FULL * GFLOP_PER_POS / 1e3 * 1e3
                                         / GFLOPS_MEASURED / 60, 1)}}


def history_with_parent(art: dict) -> list[dict]:
    """ТЗ §5: родительские вердикты КОПИРУЮТСЯ в историю, а не пересчитываются.

    m-N3 (ревью R2): логика живёт здесь, а не в `merge_parts`, чтобы её получал и прямой прогон
    (`main` без `--merge`), где `parent_labels` пуст ⇒ пустая история — тоже корректный ответ.
    """
    parents = art.get("parent_labels") or {}
    return ([{"origin": "parent", "labels": parents,
              "artifact": art.get("parent_artifact"),
              "sha256": art.get("parent_sha256"),
              "machine_subrevision": "r3"}] if parents else [])


def budget_deviations(bud: dict, harness_not_rerun: bool = False) -> list[dict]:
    """Отклонения фактической сметы от §6 — числом, с арифметикой (§5 deviations[]).

    m-N3 (ревью R2): упряжь H4, объявленная не пересчитанной, из плана исключается ЗДЕСЬ, а не
    в вызывающем коде — иначе прямой прогон без `--merge` публиковал бы завышенный «+» к §6.
    """
    plan = {"planned": bud["tflop_total"]}
    if harness_not_rerun and bud.get("tflop_harness"):
        plan["planned"] = round(bud["tflop_total"] - bud["tflop_harness"], 1)
        plan["excluded_from_plan"] = {"harness_not_rerun": bud["tflop_harness"]}
    dev = [{"kind": "cost_above_tz_section6", "tflop_tz": bud["tz_section6"]["tflop"],
            "tflop_planned": plan["planned"],
            **({"excluded_from_plan": plan["excluded_from_plan"]}
               if "excluded_from_plan" in plan else {}),
            "extra_passes": {"lam_curve": f"{bud['n_passes_lam_curve']} проходов на подвыборке "
                                          f"≤{LAM_CURVE_MAX_POS} поз./точка",
                             "harness": f"{bud.get('n_passes_harness')} проходов на eval-позициях "
                                        f"при N ∈ {{16,32}}"},
            "msg": f"§6 считал {bud['tz_section6'].get('passes')} полных проходов; "
                   "кривая rescue(λ) (ТЗ §2/§4) и rescue_B (m2) "
                   "требуют дополнительных проходов. Полные rescue для меток считаются на ПОЛНОМ "
                   "eval-наборе; кривая rescue(λ) — на подвыборке, это публикуется отдельно."}]
    if bud["n_pos_sum"] != bud["tz_section6"]["n_pos_sum"]:
        dev.append({"kind": "n_pos_sum_differs_from_tz", "measured": bud["n_pos_sum"],
                    "tz": bud["tz_section6"]["n_pos_sum"],
                    "msg": "сумма eval-позиций по фактической сетке (учтён --max-n)"})
    return dev


def preflight_probe(probe: dict | None, smoke: dict, out_p: Path) -> tuple[dict, list[str]]:
    """STOP-5 до дорогой сетки: зонд обязан воспроизвести якорь (G-anchor-regen) и пройти
    G-P/G-null на N=16. Числа — из артефакта зонда (AGENTS п.11)."""
    if probe is None:
        note = ("зонд не используется (ТЗ §6: c1 идёт без отдельной стадии зонда; эквивалентность "
                "кода проверяет G-rep против r3 на первой точке)" if not REQUIRE_PROBE else
                f"нет артефакта зонда: сначала прогнать {out_p.name}-предшественник "
                "e16s_sb2_probe_relation.py (§5)")
        return ({"path": None, "sha256": None, "regen_dev_rel": None, "note": note},
                [] if not REQUIRE_PROBE else
                ["STOP-5: артефакт зонда отсутствует — полная сетка не запускается (§7.5)"])
    ref = smoke["label"]["r_max_hid_loo"]
    meas = probe["points"]["16"]["rescue"]["zero_dense"]
    rel = abs(meas - ref) / abs(ref)
    pg = probe.get("gates") or {}
    info = {"path": None, "sha256": None, "regen_dev_rel": rel, "tol_rel": TH["rel_tol"],
            "probe_machine": probe.get("machine"), "probe_subrevision": probe.get("machine_subrevision"),
            "probe_gates_ok": {k: (pg.get(k) or {}).get("ok") for k in
                               ("G_anchor_regen", "G_EF_floor", "G_P", "G_null", "G_lam")},
            "probe_status": probe.get("status"), "g_null_informative":
                (pg.get("G_null") or {}).get("g_null_informative"),
            "probe_g_null_ok_field": (pg.get("G_null") or {}).get("ok"),
            "probe_rescue_null": (((probe.get("points") or {}).get("16") or {})
                                  .get("rescue") or {}).get("null")}
    stop = []
    if rel > TH["rel_tol"]:
        stop.append(f"STOP-1/5: G-anchor-regen rel={rel:.3e} > {TH['rel_tol']}")
    if info["probe_status"] not in ("ok", None):
        stop.append(f"STOP-5: зонд status={info['probe_status']}")
    for k, ok in info["probe_gates_ok"].items():
        if ok is False and k in ("G_anchor_regen", "G_P"):
            stop.append(f"STOP-5: зонд не прошёл {k} (ok=false)")
    # r3/A1 (ревью R4 MAJOR-1): поведенческий член читается из ЧИСЛА зонда (rescue.null), а не из
    # поля `ok` — иначе r2-склейка `ok = cat ∧ KL(...)` в чужом/старом артефакте зонда глушила бы сетку.
    if info["probe_rescue_null"] is not None:
        if not (info["probe_rescue_null"] < TH["g_null_rescue_max"]):
            stop.append(f"STOP-5: G_null (зонд) — rescue(null)={info['probe_rescue_null']:+.4f} ≥ "
                        f"{TH['g_null_rescue_max']} (поведенческий член, r3/A1)")
    elif (pg.get("G_null") or {}).get("ok") is False:
        stop.append("STOP-5: зонд — G_null ok=false и rescue.null в артефакте отсутствует")
    return info, stop


def reanalyze_artifact(art: dict, smoke: dict, probe: dict | None, V_vocab: int,
                       ref: dict, ref_meta: dict, soft: bool = False) -> dict:
    """Диск-онли пересчёт ВЕРДИКТА из точек артефакта (стор не читается, форвардов нет).

    AGENTS п.10: стор — единственный источник данных и не перепускается ради смены вердикта;
    вердикт пересчитывается реанализом, прежний опубликованный вердикт остаётся в
    verdict_history (публикуются оба). Правило решения здесь НЕ меняется: смена порога =
    новая machine_subrevision, а не правка TH в этой же ревизии.
    """
    prev = art.get("labels")
    if prev is not None:
        art.setdefault("verdict_history", []).append(
            {"labels": prev, "status": art.get("status"), "stop_reasons": art.get("stop_reasons"),
             "machine_subrevision": art.get("machine_subrevision"), "as_of": art.get("finished_at"),
             # AGENTS п.10: в историю идут ОПУБЛИКОВАННЫЕ вердикты; метка части сетки — не он,
             # поэтому рядом фиксируется СЕТКА, на которой она посчитана (факт, не флаг).
             "scope": art.get("labels_scope"),
             "grid_points": sorted(int(N) for N in (art.get("points") or {}))})
    N_gate = max(int(N) for N in art["points"])
    gates = derive_gates(art["points"], smoke, probe, V_vocab, N_gate)
    gates.update(derive_gates_c1(art["points"], ref, ref_meta,
                                 (art.get("store") or {}).get("sha256", ""),
                                 art.get("store_manifest") or {}, soft=soft))
    stops = stop_reasons(gates, art["points"]) + stop_reasons_c1(gates, art["points"])
    dev = list(art.get("run_deviations") or []) + gate_deviations(gates)
    if not REQUIRE_PROBE:
        dev.append({"kind": "no_probe_stage",
                    "msg": "c1 исполняется без отдельного зонда (ТЗ §6): G_anchor_regen не "
                           "проверяется, эквивалентность кода подтверждается G-rep против r3"})
    art["gates"] = gates
    art["stop_reasons"] = stops
    art["deviations"] = dev
    # ТЗ §5: `reproduction` — троé {c1,r3,diff} по N и кандидату. Источник — G_rep (там же kl.Q,
    # d_eff и сверка покрытия); копия делается ради схемы, числа не пересчитываются.
    gr = gates["G_rep"]
    art["reproduction"] = {"per_N": {N: v["cells"] for N, v in gr["per_N"].items()},
                           "max_abs_diff": gr["max_abs_diff"], "argmax_N": gr["argmax_N"],
                           "argmax_cell": gr["argmax_cell"], "tol_rescue": gr["tol_rescue"],
                           "ok": gr["ok"], "ref": gr.get("ref"),
                           # m-12: наблюдаемый дрейф публикуется рядом с допуском: запас до гейта
                           # считается из чисел, а не из ожидания ТЗ §4.
                           "tol_margin_factor": (round(gr["tol_rescue"] / gr["max_abs_diff"], 2)
                                                 if gr.get("max_abs_diff") else None),
                           "drift_concentrated_in": (f"N={gr.get('argmax_N')}/"
                                                     f"{gr.get('argmax_cell')}"
                                                     if gr.get("max_abs_diff") else None),
                           "note": "ТЗ §5: {c1, r3, diff} по N и кандидату; источник — gates.G_rep "
                                   "(kl.Q/d_eff/n_eval-покрытие живут там же). seed=0 сверен диск-онли "
                                   "с experiments/e16/e16s_sb2_sweep.py:49 (SEED = 0); с r3 не сверялся "
                                   "— ТЗ §5 требует именно этого. Дрейф rescue сосредоточен в одной "
                                   "ячейке (см. drift_concentrated_in), причина не установлена"}
    # ТЗ §5: поля точки, которые части, посчитанные ДО правки схемы, не несут — досчитываются
    # из уже лежащих в точке чисел (диск-онли, форвардов нет).
    for N, pt in art["points"].items():
        if "k_at_95" not in pt:
            pt["k_at_95"] = _k_at_95_rescue(pt["rescue"])
        h = pt.get("h1c") or {}
        if h and "uninformative_N" not in h:
            h["uninformative_N"] = h.get("uninformative")
    # ТЗ §3 H3c: диагностический флаг (метки нет) — ΔR² диагонали на остатке базы id_dense в N=512.
    p512 = art["points"].get(str(N_H3)) or {}
    dr_diag = ((p512.get("diag_residual") or {}).get("id_dense") or {}).get("dr2")
    dr_lr8 = ((p512.get("diag_residual") or {}).get("id_lowrank_8") or {}).get("dr2")
    art["diagnostics"] = {
        "g_diag_redundant": (None if dr_diag is None else bool(dr_diag <= TH["dr2_min"])),
        "dr2_diag_on_id_dense": dr_diag, "dr2_diag_on_lowrank8": dr_lr8,
        "threshold": TH["dr2_min"], "N": N_H3, "source": f"points.{N_H3}.diag_residual",
        "note": "ТЗ §3 H3c: dr2(id_dense) ≤ 0.005 ⇒ флаг true и ЗАПРЕТ формулировки «диагональ "
                "добавляет к карте»; наблюдаемая — доля SSE остатка базы id_dense, объяснённая "
                "диагональным фитом out-of-fold"}
    # ТЗ §3: правило меток — по ПРЕРЕГИСТРИРОВАННОЙ сетке; часть сетки публикует метку с явным
    # флагом «предварительная» (иначе одна точка говорила бы за всей гипотезу).
    have = sorted(int(N) for N in art["points"])
    if have != list(PREREG_N):
        art["labels_scope"] = {"provisional": True, "grid": have, "preregistered": list(PREREG_N),
                               "note": "метка посчитана на ЧАСТИ сетки (ТЗ §3: «5 из 6» — по "
                                       "пререгистрированной); публикуется только склейка --merge"}
    else:
        art.pop("labels_scope", None)
    # смоук меток НЕ публикует (ТЗ §6: он проверяет код, а не гипотезы); метки считаются в
    # отдельном поле smoke_preview_labels, которого нет в боевом артефакте
    art["labels"] = (None if (stops or soft) else derive_labels_c1(art["points"]))
    if soft and not stops:
        art["smoke_preview_labels"] = {k: v["label"]
                                       for k, v in derive_labels_c1(art["points"]).items()}
    # ТЗ §5: команда диск-онли пересчёта обязана быть в артефакте (провенанс метки)
    art.setdefault("meta", {})["reanalyze_cmd"] = (
        f"python experiments/e16/e16s_sb2c_relation.py --reanalyze {OUT / OUT_NAME}")
    art["parent_labels_untouched"] = True
    art["parent_labels"] = {k: {"label": v.get("label"), "status": v.get("status")}
                            for k, v in (ref.get("labels") or {}).items()}
    art["status"] = "stopped" if stops else ("smoke" if soft else "ok")
    art["reanalyzed_at"] = datetime.now().isoformat()
    art["reanalyze_probe"] = (art.get("probe") or {})
    return art


RESUME_KEYS = ("machine", "machine_subrevision", "seed", "V_vocab", "bits", "group")


def resume_provenance(prev: dict, art: dict, grid: list[int], out_p: Path) -> dict:
    """Провенанс продолжения: подхватывать точки можно только у СОВМЕСТИМОГО артефакта.

    Проверяются поля, которые задают числа (машина/ревизия/сид/словарь/биты/группа) и sha256
    стора; точки вне новой сетки игнорируются, точки новой сетки берутся из файла. Несовместимость
    — assert, а не «переиспользуем что есть» (иначе смешались бы разные машины/сторы).
    """
    for k in RESUME_KEYS:
        assert str(prev.get(k)) == str(art.get(k)), (
            f"--resume: часть от другой машины/сида по полю {k}: {prev.get(k)} ≠ {art.get(k)}")
    psha = str((prev.get("store") or {}).get("sha256"))
    assert psha == str(art["store"]["sha256"]), f"--resume: другой стор {psha}"
    pts = prev.get("points") or {}
    keep = [N for N in grid if str(N) in pts]
    assert keep, f"--resume: в {out_p} нет ни одной точки из сетки {grid} — нечего продолжать"
    for N in keep:
        q = pts[str(N)]
        assert isinstance(q, dict) and q.get("rescue"), f"--resume: точка N={N} в файле битая"
        for k in ("EF", "zero_dense", "null", "uni"):
            assert isinstance(q["rescue"].get(k), (int, float)), f"--resume: N={N} rescue.{k}"
    return {"prev_sha256": M.sha256_file(out_p), "prev_script_sha": prev.get("script_sha"),
            "prev_threads": prev.get("threads"), "prev_t_s": prev.get("t_s"),
            "prev_grid_used": prev.get("grid_used"), "points_skipped": keep,
            "resumed_at": datetime.now().isoformat()}


def pin_tz(art: dict) -> dict:
    """Пин пререгистрации: `tz_sha256` (ТЗ §5). В ядре Kaggle `docs/` не смонтированы ⇒ части
    пишут `tz_sha256=None`; склейка/реанализ в репозитории пин СНИМАЮТ и фиксируют факт как
    deviation, а не как «всё в порядке». Идемпотентно: повторный вызов deviation не добавит.
    """
    p = Path("docs/TZ_E16S_SB2C.md")
    sha = M.sha256_file(p) if p.exists() else None
    prev = art.get("tz_sha256")
    if (art.get("tz") or {}).get("sha256_in_parts", "нет ключа") != "нет ключа" \
            and prev is not None and art["tz"]["sha256_in_parts"] is None:
        prev = None      # уже пинили: сохраняем зафиксированный факт «в частях пин отсутствовал»
    art["tz"] = {"path": str(p), "sha256": sha, "pinned_at": datetime.now().isoformat(),
                 "sha256_in_parts": prev,
                 # m-7: редакция, которой внешнее ревью R3 дало PASS, — ДРУГАЯ (ТЗ §9 дописывает
                 # таблицу после старта прогона), поэтому пин ниже не доказывает неизменность §3/§4.
                 "sha256_prereg_pass_prefix": PREREG_TZ_PASS_SHA,   # m-N4: префикс, так и назван
                 "note": "ТЗ §5 требует tz_sha256; пин снят там, где файл доступен (репозиторий)"}
    art["tz_sha256"] = sha
    dev = None
    if sha and prev is None:
        dev = {"kind": "tz_sha_missing_in_parts", "tz_sha256_pinned": sha,
               "msg": "части гонялись в ядре без docs/ ⇒ их tz_sha256 пуст; пин снят на диск-онли "
                      "склейке. Соответствие объявленных в ТЗ констант коду сверено числом, "
                      f"историческая неизменность файла без git-истории недоказуема. Хэш — пост-фактум: "
                      f"PASS-редакция ТЗ имела sha256 {PREREG_TZ_PASS_SHA}…, текущий файл её не "
                      f"воспроизводит (см. docs/dynamic/TZ_E16S_SB2C_REVIEW_R3.md); правило §3/§4 "
                      f"зафиксировано ВНЕШНЕ цитатой ревью и перепроверено диск-онли"}
    elif sha and prev and prev != sha:
        dev = {"kind": "tz_sha_differs_from_parts", "tz_sha256_parts": prev,
               "tz_sha256_pinned": sha,
               "msg": "ТЗ на диске ≠ ТЗ, которым гонялись части — числа и метки не считать "
                      "пререгистрированными без разбора расхождения"}
    if dev is not None:
        # только run_deviations: reanalyze сам разложит их в deviations в детерминированном порядке
        rd = art.setdefault("run_deviations", [])
        if not any(d.get("kind") == dev["kind"] for d in rd):
            rd.append(dev)
        dv = art.setdefault("deviations", [])
        if not any(d.get("kind") == dev["kind"] for d in dv):
            dv.append(dev)          # для пути, где reanalyze уже позади (main --reanalyze)
    return art


def merge_parts(paths: list[str], smoke: dict, probe: dict | None, V_vocab: int,
                ref: dict, ref_meta: dict, soft: bool = False) -> dict:
    """Склейка ЧАСТЕЙ сетки (disk-only): точки объединяются, вердикт пересчитывается.

    Зачем: ядро Kaggle живёт ≤12 ч, а полная сетка при 20 проходах — 18.6 ч (замер смоука
    0.109 с/поз-проход). Части — артефакты ОДНОЙ машины/скрипта/стора; отличаться могут только
    набором N, threads и t_s. Правило решения не меняется: gates/labels считает тот же
    reanalyze_artifact, поэтому склейка не может «дотянуть» пороги под результат.
    """
    parts: list[dict] = []
    metas: list[dict] = []
    for q in paths:
        qp = Path(q)
        assert qp.exists(), f"merge: нет части {qp}"
        pa = json.loads(qp.read_text(encoding="utf-8"))
        metas.append({"path": str(qp), "sha256": M.sha256_file(qp),
                      "grid_used": pa.get("grid_used"), "status": pa.get("status"),
                      # m-1: окно времени части — иначе публикуемое окно = окно части pA
                      "started_at": pa.get("started_at"), "finished_at": pa.get("finished_at"),
                      "script_sha": pa.get("script_sha"), "threads": pa.get("threads"),
                      "t_s": pa.get("t_s"),
                      "labels": ({k: v.get("label") for k, v in (pa.get("labels") or {}).items()}
                                 or None)})
        parts.append(pa)
    for k in ("machine", "machine_subrevision", "seed", "V_vocab", "bits", "group"):
        vals = {str(p.get(k)) for p in parts}
        assert len(vals) == 1, f"merge: части различаются полем {k}: {sorted(vals)}"
    # script_sha: одинаковый — норма; другой допустим ТОЛЬКО когда часть продолжена прогоном
    # `--resume` с базовой версии (тогда в ней лежит resume.prev_script_sha == базовый sha).
    script_shas = [str(p.get("script_sha")) for p in parts]
    uniq = sorted(set(script_shas))
    if len(uniq) == 1:
        canon = uniq[0]
    else:
        # канонический (базовый) sha объявлен в провенансе --resume самих продолженных частей
        bases = {str((pa.get("resume") or {}).get("prev_script_sha")) for pa in parts
                 if (pa.get("resume") or {}).get("prev_script_sha")}
        assert len(bases) <= 1, (
            f"merge: части от разных скриптов ({uniq}) и разные базовые версии в --resume: "
            f"{sorted(bases)}")
        # без объявленной базы канон — самый частый sha; продолженная часть обязана нести провенанс
        # (проверяется ниже по каждой части)
        canon = bases.pop() if bases else max(uniq, key=script_shas.count)
        assert canon in uniq, f"merge: базовый sha {canon[:12]}… не встречается среди частей {uniq}"
        for pa, sh in zip(parts, script_shas):
            if sh == canon:
                continue
            rv = pa.get("resume") or {}
            assert rv.get("prev_script_sha") == canon, (
                f"merge: часть {sh[:12]}… от другого скрипта, чем {canon[:12]}…, и без провенанса "
                f"--resume — смешивать нельзя")
    art_sha_by_part = {m["path"]: m["script_sha"] for m in metas}
    if len(set(script_shas)) > 1:
        metas_extra = {"script_shas_by_part": art_sha_by_part, "script_sha_canonical": canon,
                       "msg": "часть(и) продолжены через --resume с базовой версии скрипта; "
                              "провенанс resume.prev_script_sha == каноническому sha"}
    shas = {str((p.get("store") or {}).get("sha256")) for p in parts}
    assert len(shas) == 1, f"merge: части из разных сторов (sha256): {sorted(shas)}"
    art = copy.deepcopy(parts[0])
    pts: dict = {}
    dup: list[str] = []
    for pa in parts:
        for N, pt in (pa.get("points") or {}).items():
            if N in pts:
                dup.append(N)
            pts[N] = pt
    assert not dup, f"merge: точки в нескольких частях (перекрытие не усредняется): {sorted(dup)}"
    assert pts, "merge: ни в одной части нет точек"
    art["points"] = pts
    art["parts"] = metas
    if len(set(script_shas)) > 1:
        art["merge_script_shas"] = metas_extra
    art["merged_at"] = datetime.now().isoformat()
    # M-1 (внешнее ревью R1): `grid_requested/grid_used` приезжали из deepcopy(parts[0]) и говорили
    # «посчитано 3 точки» при шести в `points`. Склейка обязана публиковать свой скоуп.
    art["grid_requested"] = art["grid_used"] = sorted(int(N) for N in pts)
    # Прозрачность провенанса: точки посчитаны версией `script_sha` части, гейты/метки — версией
    # склейки (disk-only). Без этого поля артефакт утверждал бы, что склейку считал скрипт части.
    merge_sha = M.sha256_file(Path(__file__))
    art["merge_script_sha"] = merge_sha
    art["merge_scope"] = {"n_points": len(pts), "grid_used": sorted(int(N) for N in pts),
                          "missing_from_prereg": [N for N in PREREG_N if str(N) not in pts]}
    buds = [(p.get("meta") or {}).get("budget") or {} for p in parts]
    if buds:
        summed = {k: round(sum(float(b.get(k) or 0) for b in buds), 1)
                  for k in ("n_pos_sum", "tflop_full", "tflop_lam_curve",
                            "tflop_harness", "tflop_total")}
        summed["n_passes_full"] = buds[0].get("n_passes_full")
        summed["summed_over_parts"] = len(parts)
        art.setdefault("meta", {})["budget"] = summed
        art["meta"]["budget_parts"] = buds
    art["t_s"] = round(sum(float(p.get("t_s") or 0) for p in parts), 1)
    # m-1: окно публикуемого прогона = объединение окон частей (не окно pA)
    wins = [(p.get("started_at"), p.get("finished_at")) for p in parts]
    if all(w[0] and w[1] for w in wins):
        art["started_at"] = min(w[0] for w in wins)
        art["finished_at"] = max(w[1] for w in wins)
    # m-3: фактическая длительность против r3 из ТЗ §1 — публикуется, а не выводится читателем
    art["meta"]["duration"] = {"t_s": art["t_s"], "r3_t_s": R3_T_S,
                              "ratio": round(art["t_s"] / R3_T_S, 3),
                              "note": "r3_t_s — docs/TZ_E16S_SB2C.md:54 (полный прогон r3)"}
    # m-8: недоступность версии, писавшей точки, обязана быть фактом в САМОМ артефакте
    art["meta"]["code_provenance"] = {
        "parts_script_sha": uniq, "merge_script_sha": merge_sha,
        # m-N4: это НЕ проверка наличия на диске (её без копии файла не сделать), а неравенство
        # хэшей — поэтому и имя соответствующее.
        "sha_not_equal_to_merge": [x for x in uniq if x != merge_sha],
        "note": "версия, писавшая точки (parts_script_sha), на диске отсутствует: датасет ядра "
                "prism-e16s-sb2c-c1-code позже перезаписан (685ad39d…). Равенство вердикта "
                "проверено склейкой датасет-версией: 0 расхождений по gates и те же метки "
                "(docs/dynamic/SB2C_MERGE_AUDIT_R1.md, п.8). Diff dataset↔репозиторий — 23 хунка, "
                "семантических среди них не найдено (переименования/лямбды/кавычки)."}
    # m-9: ТЗ §5 — родительские вердикты КОПИРУЮТСЯ в историю (не пересчитываются). Метки частей
    # сетки в историю не идут (это не опубликованные вердикты).
    art["verdict_history"] = history_with_parent(art)
    # deviations ЧАСТИ — про ЕЁ скоуп: cost/n_pos считались по её точкам, grid_truncated — по её
    # max_n. В склейке они ПЕРЕСЧИТЫВАЮТСЯ от объединённой сетки: иначе артефакт утверждал бы,
    # что N=512 нет (а он есть) и публиковал бы смету 3 точек вместо 6.
    part_scoped = ("cost_above_tz_section6", "n_pos_sum_differs_from_tz", "grid_truncated")
    dev = [d for d in (parts[0].get("run_deviations") or []) if d.get("kind") not in part_scoped]
    b0 = buds[0] if buds else {}
    bud_merged = dict((art.get("meta") or {}).get("budget") or {})
    for k_ in ("n_passes_lam_curve", "n_passes_harness", "tz_section6"):
        if k_ in b0 and k_ not in bud_merged:
            bud_merged[k_] = b0[k_]
    if bud_merged.get("tz_section6"):
        art["meta"]["budget"] = bud_merged        # смета публикуется вместе с §6-эталоном
        # m-3: упряжь H4 в c1 объявленно не пересчитывается (`harness_not_rerun`), поэтому в
        # плане «сверх §6» её быть не должно — иначе отклонение завышено на её долю.
        dev.extend(budget_deviations(
            bud_merged, harness_not_rerun=any(d.get("kind") == "harness_not_rerun" for d in dev)))
    miss_prereg = [N for N in PREREG_N if str(N) not in pts]
    if miss_prereg:
        dev.append({"kind": "grid_truncated", "missing": miss_prereg,
                    "msg": f"в склейке нет точки N={miss_prereg} — гипотезы, решаемые только там, "
                           f"не решаются (§3 h3_N)"})
    dev.append({"kind": "merged_from_parts",
                "parts_sha256": [m["sha256"] for m in metas],
                "msg": "сетка прогнана частями (лимит ядра 12 ч); точки объединены, гейты и метки "
                       "пересчитаны disk-only тем же reanalyze_artifact — правила §3/§4 не менялись"})
    if len(set(script_shas)) == 1 and script_shas[0] != merge_sha:
        dev.append({"kind": "merge_script_sha_differs_from_parts",
                    "parts_script_sha": script_shas[0], "merge_script_sha": merge_sha,
                    "msg": "точки посчитаны одной версией скрипта, гейты и метки пересчитаны другой "
                           "(disk-only, форвардов нет); равенство вердикта обеих версий на этих же "
                           "частях — сверка в docs/dynamic/SB2C_MERGE_AUDIT_R1.md"})
    if art.get("merge_script_shas"):
        dev.append({"kind": "merged_script_sha_differs",
                    "canonical": canon, "by_part": art["merge_script_shas"]["script_shas_by_part"],
                    "msg": "части прогонялись разными версиями скрипта (--resume после обрыва); "
                           "машина/сид/словарь/биты/группа/стор совпадают — проверено"})
    art["run_deviations"] = dev
    # Метки ЧАСТИ — не опубликованный вердикт: они остаются в `parts[*].labels`, но в историю
    # вердиктов склейка их не тащит (иначе provisional-метка трёх точек выглядела бы как прошлый
    # опубликованный вердикт, а AGENTS п.10 говорит именно об опубликованных).
    art["labels"] = None
    art.setdefault("meta", {})["merge_cmd"] = (
        "python experiments/e16/e16s_sb2c_relation.py --merge "
        "results/E16s/sb2c_relation_c1_part_*.json")
    pin_tz(art)                       # ТЗ §5: tz_sha256 снимается ЗДЕСЬ (в ядре docs/ нет)
    return reanalyze_artifact(art, smoke, probe, V_vocab, ref, ref_meta, soft=soft)


# ------------------------------------------------------------------ само-аудит на синтетике (§2/§3)
def check_cells() -> dict:
    """Арифметика ячеек ТЗ §2: число параметров, блочная постоянность, восстановление b."""
    o: dict = {}
    D, grp = 64, 8
    ests = {k: Estimator(k, D, grp) for k in EST_KINDS}
    o["n_params_synth_D64_g8"] = {k: e.n_params() for k, e in ests.items()}
    o["n_params_real_D1024_g128"] = {k: Estimator(k, 1024, M.GROUP).n_params() for k in EST_KINDS}
    assert o["n_params_real_D1024_g128"] == {"zero_dense": 1048576, "id_dense": 1048576,
                                            "id_diag": 1024, "zero_diag": 1024, "id_block": 8192}, \
        o["n_params_real_D1024_g128"]
    # id_lowrank — вне EST_KINDS (своего LOO-выбора λ нет), считается отдельно: 2kD при k<D
    o["n_params_lowrank_real_D1024_g128"] = {k: Estimator("id_lowrank", 1024, M.GROUP,
                                                          rank=k).n_params() for k in K_GRID}
    assert {k: o["n_params_lowrank_real_D1024_g128"][k] for k in (1, 8, 64)} == \
        {1: 2048, 8: 16384, 64: 131072}, o["n_params_lowrank_real_D1024_g128"]
    torch.manual_seed(M.SEED)
    h, h_F = torch.randn(256, D), torch.randn(256, D)
    G = M.gram(h)
    B = h.double().T @ h_F.double()
    S = block_sums(h.double(), D // grp, grp)
    R = h_F.double() - h.double()
    des = {"ZtZ": S.T @ S, "ZtR": S.T @ R}          # ключи — как в Estimator.fit
    Im = torch.eye(D, dtype=torch.float64)
    for kind, e in ests.items():
        st = e.fit(G, B, 1e-2, des)
        A = e.dense_matrix(st)
        o[f"dist_from_I_{kind}"] = e.dist_from_I(st)
        o[f"dist_from_I_dense_{kind}"] = float((A - Im).norm() / D ** 0.5)
        assert abs(o[f"dist_from_I_{kind}"] - o[f"dist_from_I_dense_{kind}"]) < 1e-9, kind
        pred = e.predict64(h, st)
        rel = float((pred - (h.double() @ A)).norm() / (h.double() @ A).norm())
        o[f"apply_vs_dense_rel_{kind}"] = rel
        assert rel < 1e-6, (kind, rel)
    st = ests["id_block"].fit(G, B, 1e-2, des)
    A = ests["id_block"].dense_matrix(st)
    Bm = (A - Im).T                                             # [out, in] — как B[out, c] в ТЗ
    blk = Bm.reshape(D, D // grp, grp)
    o["id_block_cols_equal_within_block_max_dev"] = float((blk - blk[:, :, :1]).abs().max())
    assert o["id_block_cols_equal_within_block_max_dev"] == 0.0
    nz = int((blk.abs().amax(2) > 0).sum())          # заполненные пары (out, blk), всего D·nb
    o["id_block_nonzero_out_blk_entries"] = nz
    assert nz == D * (D // grp), nz                  # НЕ диагональ: все 8 блоков у каждой строки
    b_back = blk[:, :, 0]                                      # b восстанавливается из матрицы
    o["id_block_b_roundtrip_max_dev"] = float((b_back - st["b"].double()).abs().max())
    assert o["id_block_b_roundtrip_max_dev"] == 0.0
    o["id_block_n_params_vs_diag"] = (ests["id_block"].n_params(), ests["id_diag"].n_params())
    assert ests["id_block"].n_params() == D * (D // grp) and D * (D // grp) != D   # НЕ диагональ
    return o


def check_lowrank() -> dict:
    """Ячейка id_lowrank (ТЗ §2.1) + гейты G-nest/Г-mon (§4) — числами, не «глазами».

    D=64, group=8, тот же генератор, что у check_cells (M.SEED, randn(256,D), G=M.gram(h),
    B=hᵀh_F). Стор не читается.
    """
    o: dict = {}
    D, grp, lam_rel = 64, 8, 1e-2
    torch.manual_seed(M.SEED)
    h, h_F = torch.randn(256, D), torch.randn(256, D)
    G = M.gram(h)
    B = h.double().T @ h_F.double()
    Im = torch.eye(D, dtype=torch.float64)
    Dm = M.solve_ridge(G, B - G, lam_rel)                    # Δ̂ при том же λ, что у id_dense
    U, S, Vh = torch.linalg.svd(Dm, full_matrices=False)
    ests = {k: Estimator("id_lowrank", D, grp, rank=k) for k in K_GRID}
    sts = {k: e.fit(G, B, lam_rel) for k, e in ests.items()}
    o["k_grid"], o["lam_rel"], o["D"], o["group"] = list(K_GRID), lam_rel, D, grp

    # (а) усечение нулевого ранга даёт ровно I. rank=0 — предельный случай усечения, НЕ оценщик
    # (инициализатор его отвергает), поэтому ранг подставлен нулём в уже созданной ячейке.
    zr = Estimator("id_lowrank", D, grp, rank=1)
    zr.rank = 0
    st0 = zr.fit(G, B, lam_rel)
    o["a_k0_W_equals_I_exact"] = bool(torch.equal(st0["W"], torch.eye(D)))
    o["a_k0_dense_equals_I_exact"] = bool(torch.equal(zr.dense_matrix(st0), Im))
    o["a_k0_head2_tail2"] = [st0["head2"], st0["tail2"]]
    assert o["a_k0_W_equals_I_exact"] and o["a_k0_dense_equals_I_exact"]
    assert st0["head2"] == 0.0 and st0["tail2"] > 0.0
    rej = {}
    for bad in (None, 0, -1, D + 1):
        try:
            Estimator("id_lowrank", D, grp, rank=bad)
            rej[str(bad)] = "accepted"
        except AssertionError:
            rej[str(bad)] = "rejected"
    o["a_rank_bounds_rejected"] = rej                        # (а') rank ∈ 1..D — гейт конструктора
    assert all(v == "rejected" for v in rej.values()), rej

    # (б) k=D == id_dense: fp64-путь (Δ̂ до fp32-хранения) и состояние/apply (fp32, ТЗ §2.1 M4)
    e_id = Estimator("id_dense", D, grp)
    st_id = e_id.fit(G, B, lam_rel)
    e_D = Estimator("id_lowrank", D, grp, rank=D)
    st_D = e_D.fit(G, B, lam_rel)
    A_lr, A_id = e_D.dense_matrix(st_D), e_id.dense_matrix(st_id)   # обе через "W" (fp32, M4)
    o["b_kD_vs_id_dense_rel_state"] = float((A_lr - A_id).norm() / A_id.norm())
    o["b_kD_vs_id_dense_rel_fp64"] = float((((U @ torch.diag(S) @ Vh) + Im - (Dm + Im)).norm()
                                            / (Dm + Im).norm()))
    assert o["b_kD_vs_id_dense_rel_state"] <= 1e-12, o["b_kD_vs_id_dense_rel_state"]
    assert o["b_kD_vs_id_dense_rel_fp64"] <= 1e-12, o["b_kD_vs_id_dense_rel_fp64"]
    p_lr, p_id = e_D.apply(h, st_D), e_id.apply(h, st_id)     # fp32-apply, та же арифметика
    o["b_kD_vs_id_dense_rel_apply_fp32"] = float((p_lr.double() - p_id.double()).norm()
                                                 / p_id.double().norm())
    assert o["b_kD_vs_id_dense_rel_apply_fp32"] <= 1e-6, o["b_kD_vs_id_dense_rel_apply_fp32"]

    # (в) n_params по ФОРМЕ параметризации: 2kD при k<D, D² только при k=D (m-R3-2 R3)
    o["c_n_params_by_k"] = {k: e.n_params() for k, e in ests.items()}
    o["c_two_kD_by_k"] = {k: 2 * k * D for k in K_GRID}
    exp_c = {k: (D * D if k == D else 2 * k * D) for k in K_GRID}
    o["c_expected_by_k"] = exp_c                              # k=64=D ⇒ D²=4096, не 2kD=8192
    assert o["c_n_params_by_k"] == exp_c, (o["c_n_params_by_k"], exp_c)
    assert o["c_n_params_by_k"][1] == 128 and o["c_n_params_by_k"][32] == 4096

    # (г) dist_from_I == ‖A−I‖_F/√D и строго растёт по k (Г-mon)
    dist = {k: e.dist_from_I(sts[k]) for k, e in ests.items()}
    o["d_dist_from_I_by_k"] = dist
    dev64 = {k: abs(dist[k] - float((((U[:, :k] * S[:k]) @ Vh[:k]).norm()) / D ** 0.5))
             for k in K_GRID}                                  # fp64-эталон A−I = Δ̂_k
    dev32 = {k: abs(dist[k] - float((ests[k].dense_matrix(sts[k]) - Im).norm() / D ** 0.5))
             for k in K_GRID}                                  # то же через fp32-состояние (M4)
    o["d_dist_vs_fp64_A_max_dev"] = max(dev64.values())
    o["d_dist_vs_fp32_state_max_dev"] = max(dev32.values())
    assert max(dev64.values()) < 1e-9, dev64
    assert max(dev32.values()) <= 1e-6, dev32                   # зазор — цена fp32-хранения W
    ks = sorted(K_GRID)
    o["d_dist_growth_strict"] = all(dist[ks[i]] < dist[ks[i + 1]] for i in range(len(ks) - 1))
    o["d_dist_growth_min_ratio"] = min(dist[ks[i + 1]] / dist[ks[i]] for i in range(len(ks) - 1))
    assert o["d_dist_growth_strict"] and o["d_dist_growth_min_ratio"] > 1.0
    o["d_dist_full_hat"] = float(Dm.norm() / D ** 0.5)          # = √(head2+tail2)/√D, от k НЕ зависит
    o["d_dist_full_hat_minus_dist_k"] = {k: o["d_dist_full_hat"] - dist[k] for k in K_GRID}
    assert abs(math.sqrt(sts[max(ks)]["head2"] + sts[max(ks)]["tail2"]) / D ** 0.5
               - o["d_dist_full_hat"]) < 1e-12

    # (д) два пути предсказания совпадают: predict64 == h @ dense_matrix()
    rel_e, rel_ap = {}, {}
    for k in K_GRID:
        A = ests[k].dense_matrix(sts[k])
        tgt = h.double() @ A
        rel_e[k] = float((ests[k].predict64(h, sts[k]) - tgt).norm() / tgt.norm())
        rel_ap[k] = float((ests[k].apply(h, sts[k]).double() - tgt).norm() / tgt.norm())
    o["e_predict64_vs_dense_rel"], o["e_apply_vs_dense_rel"] = rel_e, rel_ap
    assert all(v < 1e-6 for v in rel_e.values()), rel_e
    assert all(v < 1e-6 for v in rel_ap.values()), rel_ap

    # (е) синтетика точного ранга 3: доля хвоста, rank_eff_95, точность усечения при k=3
    torch.manual_seed(M.SEED + 1)
    Uq = torch.linalg.qr(torch.randn(D, 3, dtype=torch.float64))[0]
    Vq = torch.linalg.qr(torch.randn(D, 3, dtype=torch.float64))[0]
    sv3 = torch.tensor([1.0, 0.5, 0.25], dtype=torch.float64)
    Dm3 = Uq @ torch.diag(sv3) @ Vq.T
    s3 = torch.linalg.svdvals(Dm3)
    tot = float((s3 ** 2).sum())
    share = {k: float((s3[k:] ** 2).sum() / tot) for k in (1, 2, 3, 4, 8)}
    o["f_singular_values_top5"] = [float(x) for x in s3[:5]]
    o["f_share_after"] = share
    assert abs(share[1] - 0.23809524) <= 1e-6, share
    assert abs(share[2] - 0.04761905) <= 1e-6, share
    assert abs(share[3]) <= 1e-15, share
    rank_eff = min(k for k in range(1, D + 1) if float((s3[k:] ** 2).sum() / tot) <= 0.05)
    o["f_rank_eff_95"], o["f_rank_eff_def"] = rank_eff, "min k: share_after(k) <= 0.05"
    assert rank_eff == 2, rank_eff
    U3, S3, V3h = torch.linalg.svd(Dm3, full_matrices=False)
    o["f_trunc_k3_rel_dev"] = float((((U3[:, :3] * S3[:3]) @ V3h[:3]) - Dm3).norm() / Dm3.norm())
    assert o["f_trunc_k3_rel_dev"] <= 1e-12, o["f_trunc_k3_rel_dev"]
    # тот же k=3 через машину: G=4I ⇒ λ=4·λ_rel, B := G + (G+λI)Δ̂₃ ⇒ solve_ridge(G, B−G)=Δ̂₃
    G3 = 4.0 * Im
    lam3 = M.lam_abs(G3, lam_rel)
    B3 = G3 + (G3 + lam3 * Im) @ Dm3
    e3 = Estimator("id_lowrank", D, grp, rank=3)
    st3 = e3.fit(G3, B3, lam_rel)
    o["f_k3_head2_dev"] = abs(st3["head2"] - float((sv3 ** 2).sum()))
    o["f_k3_tail2"] = st3["tail2"]
    o["f_k3_W_vs_I_plus_Dm3_rel"] = float((st3["W"].double() - (Im + Dm3)).norm() / Dm3.norm())
    o["f_k3_dist_from_I"], o["f_k3_expected_dist"] = (e3.dist_from_I(st3),
                                                      float(torch.sqrt((sv3 ** 2).sum()) / D ** 0.5))
    assert o["f_k3_head2_dev"] <= 1e-12 and abs(st3["tail2"]) <= 1e-20
    assert o["f_k3_W_vs_I_plus_Dm3_rel"] <= 1e-6               # fp32-хранение (M4)
    assert abs(o["f_k3_dist_from_I"] - o["f_k3_expected_dist"]) < 1e-9

    # (ж) fit_lr_sweep: один SVD на (фолд, λ); состояния == Estimator.fit побитово; R² этого k —
    #     тем же критерием, что loo_curve (сверка с id_dense при k=D, тот же λ).
    nb = D // grp
    idx = torch.arange(h.shape[0])
    g_all = grams_of(h, h_F, idx, nb, grp)
    folds, fold_g = [], []
    for j in range(M.K_BLOCKS):
        te = idx[j::M.K_BLOCKS]
        folds.append({"test": te})
        fold_g.append(grams_of(h, h_F, te, nb, grp))
    sweep = fit_lr_sweep(g_all, fold_g, lam_rel, folds, h, h_F, K_GRID, grp)
    bit, lam_ok, np_ok, src_ok, dist_ok = True, True, True, True, True
    for k in K_GRID:
        for j, fg in enumerate(fold_g):
            gtr = g_diff(g_all, fg)
            ref = Estimator("id_lowrank", D, grp, rank=k).fit(gtr["G"], gtr["B"], lam_rel)
            got = sweep[k]["states"][j]
            bit &= bool(torch.equal(got["W"], ref["W"])) and got["head2"] == ref["head2"] \
                and got["tail2"] == ref["tail2"] and bool(torch.equal(got["sv"], ref["sv"]))
            lam_ok &= got["lam"] == ref["lam"]
        pub = sweep[k]["pub"]
        np_ok &= pub["n_params"] == ests[k].n_params()
        src_ok &= pub["lam_rel_source"] == "inherited_from_id_dense" and pub["lam_rel"] == lam_rel
        dist_ok &= abs(pub["dist_from_I"] - dist[k]) < 1e-12
    o["g1_states_bitwise_equal_fit"] = bool(bit)
    o["g2_fold_lam_equals_fit_lam"] = bool(lam_ok)
    o["g3_pub_n_params_ok"], o["g3_pub_lam_source_ok"], o["g3_pub_dist_ok"] = np_ok, src_ok, dist_ok
    o["g_r2_loo_by_rank"] = {k: sweep[k]["pub"]["r2_loo"] for k in K_GRID}
    o["g_lam_abs_by_fold"] = [sweep[K_GRID[0]]["states"][j]["lam"] for j in range(M.K_BLOCKS)]
    o["g_lam_abs_in"] = sweep[K_GRID[0]]["pub"]["lam"]
    assert bit and lam_ok and np_ok and src_ok and dist_ok
    cur = loo_curve(Estimator("id_dense", D, grp), g_all, folds, fold_g, h, h_F, lam_grid=(lam_rel,))
    r2_id = cur["curves"][f"{lam_rel:g}"]
    r2_lrD = fit_lr_sweep(g_all, fold_g, lam_rel, folds, h, h_F,
                          ranks=(D,), group=grp)[D]["pub"]["r2_loo"]
    o["g4_r2_loo_id_dense_vs_lowrank_kD"] = [r2_id, r2_lrD, abs(r2_id - r2_lrD)]
    assert abs(r2_id - r2_lrD) <= 1e-10, o["g4_r2_loo_id_dense_vs_lowrank_kD"]
    return o


def check_uni_and_none() -> dict:
    """Формула KL(uni‖F) (§1.4/§4) и None-каскад (AGENTS п.3, п.4)."""
    o: dict = {}
    torch.manual_seed(M.SEED)
    Vv, n = 16, 512       # V ≥ 10 обязателен: наследуемый Acc.add считает recall@10/mass@10
                          # (sweep.py:245-250) и падает на topk(k=10) при V=7 — см. NOTES
    zf = torch.randn(n, Vv) * 3.0
    plf = torch.log_softmax(zf.double(), dim=-1)
    a = AccU()
    a.add(zf, zf, plf)
    kl_bf = float(((1.0 / Vv) * (math.log(1.0 / Vv) - plf)).sum(1).mean())
    o["kl_uni_formula"], o["kl_uni_bruteforce"] = a.kl_uni(Vv), kl_bf
    o["kl_uni_dev"] = abs(a.kl_uni(Vv) - kl_bf)
    assert o["kl_uni_dev"] < 1e-12 and abs(a.out()["kl_mean"]) < 1e-12
    o["kl_uni_positive"] = a.kl_uni(Vv) > 0                   # KL ≥ 0 (Джебс) — не «гейт», а свойство
    assert o["kl_uni_positive"]
    bad = {"nan": float("nan"), "inf": float("inf"), "none": None, "ok": 1.5,
           "np": torch.tensor(float("nan")), "list": [float("inf"), 2.0]}
    s = M.san(bad)
    o["san_none_cascade"] = s
    assert s["nan"] is None and s["inf"] is None and s["np"] is None and s["list"][0] is None
    assert math.isnan(paired_se([1.0])) and M.san({"x": paired_se([1.0])})["x"] is None
    assert math.isnan(M.corr([1.0], [1.0]))
    assert slope_logN({"16": {"se_effect": {}}}, "anchor_effect")["slope_per_logN"] is None
    p = Path("/tmp/sb2b_none_check.json")
    dump_json_atomic(M.san(bad), p)                           # allow_nan=False обязан пройти
    o["json_roundtrip_ok"] = json.loads(p.read_text())["nan"] is None
    try:
        dump_json_atomic({"x": float("nan")}, Path("/tmp/sb2b_nan_fail.json"))
        o["raw_nan_rejected"] = False
    except ValueError:
        o["raw_nan_rejected"] = True
    assert o["raw_nan_rejected"] and o["json_roundtrip_ok"]
    return o


def mk_point(N: int, rescue: dict, eff: dict, harness: dict | None) -> dict:
    """Точка сетки «как в артефакте» — только поля, которые читают гейты и метки.

    Ключи новых ячеек c1 достраиваются детерминированно, если их нет в `rescue`: ранг ≥ 8 не хуже
    плотной карты, меньшие ранги — хуже на 0.05; композит = рангу 8 (плюс `eff`, если задан).
    Так синтетика обязана пройти ЧЕРЕЗ новые правила, а не мимо них (AGENTS п.2).
    """
    res = dict(rescue)
    for k in K_GRID:
        res.setdefault(f"id_lowrank_{k}", res["id_dense"] - (0.0 if k >= COMP_RANK else 0.05))
    res.setdefault(COMP_NAME, res[f"id_lowrank_{COMP_RANK}"])
    p = {"n_docs": N, "rescue": res,
         "kl": {k: 0.37 * (1.0 - v) for k, v in res.items()},
         "n_eval": 8192, "stride": 1, "d_eff": 7.9,
         "fit": {nm: {"lam": 1.0, "lam_rel": 0.1, "lam_at_boundary": False, "r2_loo": 0.5,
                      "r2_loo_grid": {"0.1": 0.5}, "dist_from_I": 0.1, "n_params": 1024,
                      "lam_rel_source": ("inherited_from_id_dense" if nm.startswith("id_lowrank")
                                         else ("own_loo_against_h_F" if nm == COMP_NAME else None)),
                      "lam_rel_d": (0.1 if nm == COMP_NAME else None)}
                 for nm in FIT_NAMES},
         "rescue_lam_curve": {k: {"0.1": rescue[k]} for k in EST_KINDS},
         "d_eff_ridge": {k: 7.9 for k in EST_KINDS},
         "se_effect": {}, "harness": harness, "budget": {"tflop_est": 1.0}}
    for name, (effect, se) in eff.items():
        diffs = [effect + 0.01 * ((k % 3) - 1) for k in range(M.K_BLOCKS)]
        p["se_effect"][name] = {"effect": effect, "se_fold_paired": se,
                                "two_se": TH["effect_se_mult"] * se,
                                "significant_gt_2se": effect > TH["effect_se_mult"] * se,
                                "abs_significant": abs(effect) > TH["effect_se_mult"] * se,
                                "effect_fold_mean": sum(diffs) / len(diffs),
                                "diffs_by_fold": diffs, "kind": name}
    for nm in ("structure_diag_effect",):
        p["se_effect"].setdefault(nm, dict(p["se_effect"]["structure_effect"]))
    # --- поля c1: ранг-кривая, спектр, диагностика остатка, числа H1c
    lr8 = f"id_lowrank_{COMP_RANK}"
    p["rank_curve"] = {str(k): res[f"id_lowrank_{k}"] for k in K_GRID}
    p["rank_spectrum"] = {"s": [1.0, 0.2, 0.1], "share_after": {str(k): 0.01 for k in K_GRID},
                          "rank_eff_95": COMP_RANK, "s1": 1.0, "lam_rel": 0.1}
    p["diag_residual"] = {"id_dense": {"dr2": 0.01, "lam_rel_d": 0.1, "grid": {}, "sse_before": 1.0,
                                       "sse_after": 0.99, "n": 800},
                          "id_lowrank_8": {"dr2": 0.01, "lam_rel_d": 0.1, "grid": {},
                                           "sse_before": 1.0, "sse_after": 0.99, "n": 800},
                          "lam_rel_d_comp": 0.1}
    p["decomp"] = {"total": p["kl"]["Q"], "hidden_only": p["kl"]["EF"],
                   "readout_only": p["kl"]["ro_only"],
                   "hidden_share": 0.8, "readout_share": 0.14}
    p["se_effect"].setdefault("lowrank8_vs_dense",
                              {"effect": res[lr8] - res["id_dense"], "se_fold_paired": 0.002,
                               "two_se": 0.004, "significant_gt_2se": False, "abs_significant": False,
                               "effect_fold_mean": res[lr8] - res["id_dense"],
                               "diffs_by_fold": [0.0] * M.K_BLOCKS, "kind": f"{lr8} − id_dense"})
    p["se_effect"].setdefault("composite_vs_lowrank8",
                              {"effect": res[COMP_NAME] - res[lr8], "se_fold_paired": 0.002,
                               "two_se": 0.004, "significant_gt_2se": False, "abs_significant": False,
                               "effect_fold_mean": res[COMP_NAME] - res[lr8],
                               "diffs_by_fold": [0.0] * M.K_BLOCKS, "kind": f"{COMP_NAME} − {lr8}"})
    p["h1c"] = _h1c_point(res, p["se_effect"], lr8)
    return p


def _synth_ref(pts: dict) -> tuple[dict, dict]:
    """Эталон «как r3» для G-rep из тех же точек (гейт пройден тривиально) + мета для ревью."""
    ref = {"machine": "e16s_sb2b", "machine_subrevision": "r3",
           "points": {N: {"rescue": {k: v for k, v in p["rescue"].items()
                                     if k in ("zero_dense", "id_dense", "id_diag", "zero_diag",
                                              "id_block", "EF", "ro_only", "P", "null", "null_id",
                                              "uni")},
                         "kl": {"Q": p["kl"]["Q"]}, "d_eff": p["d_eff"],
                         "n_eval": p["n_eval"], "stride": p["stride"]}
                     for N, p in pts.items()},
           "labels": {"ANCHOR": {"label": "SB2B_ANCHOR_YES", "status": "ANSWER_YES"}}}
    return ref, {"path": "<synthetic>", "sha256": "0" * 64, "machine": "e16s_sb2b",
                 "machine_subrevision": "r3"}


def synth_scenarios() -> dict:
    """Четыре сценария: все ветки меток достижимы (AGENTS п.2 — ветки проверяются исполнением)."""
    base = {"EF": 0.17733875, "Q": 0.0, "ro_only": 0.886, "P": -45.8, "null": -12.14,
            "null_id": -12.10, "uni": -0.02, "zero_dense": -1.9019, "id_diag": 0.4,
            "zero_diag": 0.35, "id_dense": 0.30, "id_block": 0.65}
    def hw(win):
        return {'win_on_B': win, 'l0_chosen': 1.0, 'rescue_B': {'EF': 0.17, 'Q': 0.0, 'best': 0.2, 'w_0.5': 0.21, 'w_1': 0.22, 'w_2': 0.2, 'w_4': 0.19, 'w_8': 0.18}, 'n_distinct_w_by_fold': 8, 'lam_rel_A': 0.1}
    def good_eff():
        return {'anchor_effect': (0.2, 0.02), 'structure_effect': (0.35, 0.03), 'structure_diag_effect': (0.1, 0.02)}
    scen: dict = {}

    pts = {str(N): mk_point(N, base, good_eff(), hw(N in (16, 32)) if N in N_H4 else None)
           for N in N_GRID}
    scen["S1_all_yes"] = {"points": pts, "expect": {"ANCHOR": "SB2B_ANCHOR_YES",
                                                    "STRUCTURE": "SB2B_STRUCTURE_YES",
                                                    "RELATION": "SB2B_RELATION_YES",
                                                    "HARNESS": "SB2B_HARNESS_YES"}}
    pts = {str(N): mk_point(N, base, good_eff(), hw(N == 16) if N in N_H4 else None)
           for N in N_GRID}
    pts["128"]["se_effect"]["anchor_effect"].update({"effect": -0.2, "significant_gt_2se": True,
                                                     "abs_significant": True})
    pts["32"]["se_effect"]["structure_effect"].update({"effect": 0.05, "significant_gt_2se": False})
    for N in ("16", "32", "64", "128", "256", "512"):
        pts[N]["rescue"]["id_block"] = 0.2
        pts[N]["rescue"]["id_dense"] = 0.15
    scen["S2_mixed_no"] = {"points": pts, "expect": {"ANCHOR": "SB2B_ANCHOR_NO",
                                                     "STRUCTURE": "SB2B_STRUCTURE_NO",
                                                     "RELATION": "SB2B_RELATION_PARTIAL",
                                                     "HARNESS": "SB2B_HARNESS_NO"}}
    pts = {str(N): mk_point(N, base, {"anchor_effect": (0.02, 0.05),
                                      "structure_effect": (0.02, 0.05),
                                      "structure_diag_effect": (0.02, 0.05)},
                            hw(True) if N in N_H4 else None) for N in N_GRID}
    scen["S3_insignificant"] = {"points": pts,
                                "expect": {"ANCHOR": None, "STRUCTURE": "SB2B_STRUCTURE_NO",
                                           "RELATION": "SB2B_RELATION_PARTIAL",
                                           "HARNESS": "SB2B_HARNESS_YES"}}
    pts = {str(N): mk_point(N, base, good_eff(), hw(N in (16, 32)) if N in N_H4 else None)
           for N in N_GRID if N != N_H3}
    scen["S4_insufficient"] = {"points": pts,
                               "expect": {"ANCHOR": None, "STRUCTURE": "SB2B_STRUCTURE_YES",
                                          "RELATION": "SB2B_RELATION_INSUFFICIENT",
                                          "HARNESS": "SB2B_HARNESS_YES"}}
    out = {}
    for nm, sc in scen.items():
        lab = derive_labels(sc["points"])
        got = {k: v["label"] for k, v in lab.items()}
        out[nm] = {"labels": got, "statuses": {k: v["status"] for k, v in lab.items()},
                   "next_step": {k: v["next_step"] for k, v in lab.items() if v["next_step"]},
                   "expect": sc["expect"]}
        assert got == sc["expect"], f"{nm}: {got} != {sc['expect']}"
        for v in lab.values():                                  # Q-CLOSURE: статус из перечня
            assert v["status"] in ("ANSWER_YES", "ANSWER_NO", "UNANSWERABLE"), v
            if v["status"] == "UNANSWERABLE":
                assert v["next_step"] and v["budget"], v
    return out


def check_run_point_synth() -> dict:
    """Полный мини-run_point на синтетике 1024×64 (V=16, group=8): рождаются ВСЕ поля точки §5,
    карманы накопителей сходятся по числу позиций, упряжь H4 исполняется, rescue(λ) — 8 точек.

    Истина — блочно-постоянная карта (форма ошибки RTN, §1.2), поэтому ячейка id_block обязана
    объяснять данные лучше диагонали: это проверка не «красивости», что ячейка 5 — НЕ диагональ.
    """
    torch.manual_seed(M.SEED)
    D, Vv, ndoc, T, grp = 64, 16, 16, 66, 8
    n_pos = ndoc * (T - M.ROWMIN)
    assert n_pos == 1024, n_pos
    h_Q = torch.randn(n_pos, D)
    nb = D // grp
    b_true = 0.05 * torch.randn(D, nb)
    h_F = (h_Q + block_sums(h_Q, nb, grp) @ b_true.T + 0.02 * torch.randn(n_pos, D)).float()
    store = {"T_d": [T] * ndoc, "h_Q": h_Q, "h_F": h_F}
    E_F = (torch.randn(Vv, D) * 0.5).contiguous()
    E_Q = (E_F + 0.05 * torch.randn(Vv, D)).contiguous()
    # Упряжь H4 в боевом c1 выключена (HARNESS_ENABLED=False), но её ветки обязаны остаться
    # покрытыми исполнением (AGENTS п.2): на синтетике она включается явно и выключается обратно.
    global HARNESS_ENABLED
    prev_harness, HARNESS_ENABLED = HARNESS_ENABLED, True
    try:
        rec = run_point(ndoc, store, E_F, E_Q, Vv, tr=None, group=grp)
    finally:
        HARNESS_ENABLED = prev_harness
    o = {"n_eval": rec["n_eval"], "stride": rec["stride"], "t_s": rec["t_s"],
         "rescue": {k: round(v, 4) for k, v in rec["rescue"].items()},
         "r2_loo": {k: round(rec["fit"][k]["r2_loo"], 4) for k in EST_KINDS},
         "lam_rel": {k: rec["fit"][k]["lam_rel"] for k in EST_KINDS},
         "d_eff_ridge": {k: round(v, 3) for k, v in rec["d_eff_ridge"].items()},
         "n_params": {k: rec["fit"][k]["n_params"] for k in EST_KINDS},
         "best_estimator": rec["best_estimator"]}
    # rescue есть у всех, кроме Q (Q — знаменатель), плюс uni
    assert set(rec["rescue"]) == (set(FIT_NAMES) | {"uni"}) - {"Q"}, set(rec["rescue"])
    assert all(math.isfinite(v) for v in rec["rescue"].values())
    assert rec["kl"]["uni"] > 0 and rec["candidates"]["Q"]["kl_mean"] > 0
    assert all(len(v) == M.K_BLOCKS for v in rec["rescue_by_fold"].values())
    assert all(rec["candidates"][nm]["n_pos"] == rec["n_eval"] for nm in FIT_NAMES), \
        "кандидаты считает разное число позиций (AGENTS п.1)"
    for nm in ("anchor_effect", "structure_effect", "structure_diag_effect"):
        assert len(rec["se_effect"][nm]["diffs_by_fold"]) == M.K_BLOCKS
        assert math.isfinite(rec["se_effect"][nm]["se_fold_paired"])
    for k in EST_KINDS:
        assert len(rec["fit"][k]["r2_loo_grid"]) == len(LAM_GRID_REL), k
        assert len(rec["rescue_lam_curve"][k]) == len(LAM_GRID_REL), k
        assert 0.0 < rec["d_eff_ridge"][k] <= D, (k, rec["d_eff_ridge"][k])
        assert all(math.isfinite(v) for v in rec["rescue_lam_curve"][k].values()), k
    o["id_block_minus_id_diag_r2"] = rec["fit"]["id_block"]["r2_loo"] - rec["fit"]["id_diag"]["r2_loo"]
    assert o["id_block_minus_id_diag_r2"] > 0.02, o    # блочная ≠ диагональ, истина блочная
    h = rec["harness"]
    assert h is not None and rec["best_estimator"] == h["best_estimator"]
    assert len([x for x in h["rescue_B"] if x.startswith("w_")]) == len(L0_GRID)
    assert h["l0_chosen"] in L0_GRID and 1 <= h["n_distinct_w_by_fold"] <= M.K_BLOCKS
    assert h["n_pos_A_eval"] + h["n_pos_B_eval"] == rec["n_eval"]
    assert math.isfinite(h["corr_l_dKL_B"]) or h["corr_l_dKL_B"] is None
    o["harness"] = {"best": h["best_estimator"], "lam_rel_A": h["lam_rel_A"],
                    "l0_chosen": h["l0_chosen"], "rescue_B": {k: round(v, 4) for k, v in
                                                              h["rescue_B"].items()},
                    "n_distinct_w_by_fold": h["n_distinct_w_by_fold"],
                    "w_chosen_frac_ge_0.99": round(h["w_chosen_frac_ge_0.99"], 4),
                    "win_on_B": h["win_on_B"], "n_passes_harness": rec["budget"]["n_passes_harness"]}
    o["budget_point"] = rec["budget"]
    assert rec["budget"]["tflop_est"] > 0
    return o


def check_reanalyze() -> dict:
    """Реанализ вердикта диск-онли (§5, AGENTS п.10) + пути STOP (§7). Стор не читается."""
    base = {"EF": 0.17733875, "Q": 0.0, "ro_only": 0.886, "P": -45.8, "null": -12.14,
            "null_id": -12.10, "uni": -0.02, "zero_dense": -1.9019266360807228, "id_diag": 0.4,
            "zero_diag": 0.35, "id_dense": 0.30, "id_block": 0.65}
    hw = {"win_on_B": True, "l0_chosen": 1.0,
          "rescue_B": {"EF": 0.17, "Q": 0.0, "best": 0.20, "w_0.5": 0.21, "w_1": 0.22, "w_2": 0.20,
                       "w_4": 0.19, "w_8": 0.18}, "n_distinct_w_by_fold": 8, "lam_rel_A": 0.1}
    eff = {"anchor_effect": (0.20, 0.02), "structure_effect": (0.35, 0.03)}
    pts = {str(N): mk_point(N, base, eff, hw if N in N_H4 else None) for N in N_GRID}
    smoke = {"label": {"r_max_hid_loo": base["zero_dense"]},
             "points": {"16": {"rescue": {"EF": base["EF"]}}}, "script_sha": "0" * 64}
    probe = {"machine": "e16s_sb2_probe_relation", "machine_subrevision": "r2", "status": "ok",
             "points": {"16": {"rescue": {"zero_dense": base["zero_dense"]}}},
             "gates": {"G_anchor_regen": {"ok": True}, "G_P": {"ok": True},
                       "G_null": {"ok": True, "g_null_informative": True, "rescue_null": -12.1}}}
    art = {"machine": MACHINE, "machine_subrevision": REV, "points": pts, "labels": None,
           "run_deviations": [], "status": "ok", "probe": {"sha256": "x"}}
    ref_syn, ref_meta_syn = _synth_ref(pts)
    art["store"] = {"sha256": "store"}
    art["store_manifest"] = {"store_sha256": "store"}
    a1 = reanalyze_artifact(json.loads(json.dumps(art)), smoke, probe, read_vocab(),
                            ref_syn, ref_meta_syn)
    o = {"status_with_probe": a1["status"], "labels_with_probe":
         {k: v["label"] for k, v in a1["labels"].items()},
         "gates_keys": sorted(a1["gates"]), "stop_with_probe": a1["stop_reasons"],
         "g_rep_ok": a1["gates"]["G_rep"]["ok"],
         "g_lam_inh_ok": a1["gates"]["G_lam_inh"]["ok"],
         "parent_labels_untouched": a1.get("parent_labels_untouched")}
    assert a1["status"] == "ok", a1["stop_reasons"]
    assert a1["gates"]["G_rep"]["ok"] and a1["gates"]["G_lam_inh"]["ok"]
    assert a1["labels"]["LOWRANK"]["label"] == "SB2C_LOWRANK_YES", a1["labels"]["LOWRANK"]
    assert a1["labels"]["COMPOSITE"]["label"] == "SB2C_COMPOSITE_NO", a1["labels"]["COMPOSITE"]
    assert a1.get("parent_labels_untouched") is True
    v1 = json.dumps(a1["labels"], sort_keys=True)
    a2 = reanalyze_artifact(a1, smoke, probe, read_vocab(), ref_syn, ref_meta_syn)
    o["idempotent"] = json.dumps(a2["labels"], sort_keys=True) == v1
    o["verdict_history_len"] = len(a2["verdict_history"])
    assert o["idempotent"] and o["verdict_history_len"] == 1
    a3 = reanalyze_artifact(json.loads(json.dumps(art)), smoke, None, read_vocab(),
                            ref_syn, ref_meta_syn)
    o["no_probe_stage"] = {"status": a3["status"],
                           "labels_present": a3["labels"] is not None,
                           "dev": [d["kind"] for d in a3["deviations"] if d["kind"] == "no_probe_stage"],
                           "reasons": a3["stop_reasons"]}
    # c1: без зонда G_anchor_regen — deviation, не STOP (ТЗ §6); при REQUIRE_PROBE=True
    # поведение r3 (STOP) обязано сохраниться — обе ветки проверяются исполнением (AGENTS п.2).
    assert a3["status"] == "ok" and a3["labels"] is not None
    assert o["no_probe_stage"]["dev"] == ["no_probe_stage"], o["no_probe_stage"]
    global REQUIRE_PROBE
    prev_rp = REQUIRE_PROBE
    try:
        REQUIRE_PROBE = True
        a3b = reanalyze_artifact(json.loads(json.dumps(art)), smoke, None, read_vocab(),
                                 ref_syn, ref_meta_syn)
    finally:
        REQUIRE_PROBE = prev_rp
    o["no_probe_stage"]["with_REQUIRE_PROBE_true"] = {"status": a3b["status"],
                                                     "reasons": a3b["stop_reasons"]}
    assert a3b["status"] == "stopped" and a3b["labels"] is None
    bad = json.loads(json.dumps(art))
    bad["points"]["16"]["rescue"]["zero_dense"] = base["zero_dense"] * 1.01      # rel 1e-2 > 1e-4
    a4 = reanalyze_artifact(bad, smoke, probe, read_vocab(), ref_syn, ref_meta_syn)
    o["stop_on_gref_broken"] = {"status": a4["status"], "rel": a4["gates"]["G_ref"]["rel"]}
    assert a4["status"] == "stopped" and a4["labels"] is None
    # ЧАСТЬ СЕТКИ БЕЗ N=16 (ТЗ §9.2 — именно так гибли ядра pb/pc/pd 04.12: гейт якоря
    # объявлялся проваленным и финализация падала в KeyError). Ветка прогоняется ИСПОЛНЕНИЕМ:
    # гейт якоря неприменим ⇒ нет STOP, нет KeyError, метка помечена предварительной, поля §5
    # досчитаны диск-онли (AGENTS п.2).
    part_only = json.loads(json.dumps(art))
    for _N in ("16", "32", "64"):
        part_only["points"].pop(_N)
    for _pt in part_only["points"].values():
        _pt.pop("k_at_95", None)
        (_pt.get("h1c") or {}).pop("uninformative_N", None)
    a_part = reanalyze_artifact(part_only, smoke, probe, read_vocab(), ref_syn, ref_meta_syn)
    o["part_without_anchor"] = {
        "status": a_part["status"],
        "g_ref": {k: a_part["gates"]["G_ref"].get(k) for k in ("applicable", "ok")},
        "g_ef_floor": {k: a_part["gates"]["G_EF_floor"].get(k) for k in ("applicable", "ok")},
        "stop_for_anchor": [q for q in a_part["stop_reasons"] if "G_ref" in q or "G_EF_floor" in q],
        "labels_scope": a_part.get("labels_scope"),
        "k_at_95_backfilled": all("k_at_95" in v for v in a_part["points"].values()),
        "uninformative_N_backfilled": all(
            (v.get("h1c") or {}).get("uninformative_N") is not None for v in a_part["points"].values()),
        "reproduction_ok": a_part["reproduction"]["ok"],
        "g_diag_redundant": a_part["diagnostics"]["g_diag_redundant"]}
    assert a_part["status"] == "ok", a_part["stop_reasons"]
    assert o["part_without_anchor"]["g_ref"]["applicable"] is False
    assert o["part_without_anchor"]["g_ref"]["ok"] is None
    assert not o["part_without_anchor"]["stop_for_anchor"], o["part_without_anchor"]
    assert o["part_without_anchor"]["labels_scope"]["provisional"] is True
    assert o["part_without_anchor"]["k_at_95_backfilled"]
    assert o["part_without_anchor"]["uninformative_N_backfilled"]
    # H3c: dr2=0.01 > 0.005 ⇒ диагональ НЕ избыточна; флаг обязан быть false, а не отсутствовать
    assert o["part_without_anchor"]["g_diag_redundant"] is False

    # полная сетка (все 6 точек) — provisional снимается, флаг H3c считается по N=512
    assert a1.get("labels_scope") is None, a1.get("labels_scope")
    assert a1["diagnostics"]["g_diag_redundant"] is False
    assert a1["reproduction"]["ok"] is True and a1["reproduction"]["per_N"]
    # r3/A1: KL-часть — НЕ STOP, а deviations[]; проверяются ОБЕ ветки флага и способность
    # поведенческого гейта падать (иначе это мёртвый гейт, AGENTS п.9).
    o["g_null_informative"] = {
        "informative": a1["gates"]["G_null"]["g_null_informative"],
        "dev": [d["kind"] for d in a1["deviations"] if d["kind"].startswith("g_null")]}
    assert o["g_null_informative"]["informative"] is True and not o["g_null_informative"]["dev"]
    bad_uninf = json.loads(json.dumps(art))
    bad_uninf["points"]["512"]["kl"]["null"] = 0.1      # KL(null) < KL(uni) ⇒ неинформативен
    a5 = reanalyze_artifact(bad_uninf, smoke, probe, read_vocab(), ref_syn, ref_meta_syn)
    o["g_null_uninformative_not_stop"] = {
        "status": a5["status"], "labels_present": a5["labels"] is not None,
        "g_null_informative": a5["gates"]["G_null"]["g_null_informative"],
        "dev": [d["kind"] for d in a5["deviations"] if d["kind"].startswith("g_null")]}
    assert a5["gates"]["G_null"]["g_null_informative"] is False
    assert "g_null_uninformative" in o["g_null_uninformative_not_stop"]["dev"]
    assert a5["status"] == "ok" and a5["labels"] is not None
    bad_cat = json.loads(json.dumps(art))
    bad_cat["points"]["512"]["rescue"]["null"] = -0.5     # rescue(null) > −1 ⇒ STOP-член
    a6 = reanalyze_artifact(bad_cat, smoke, probe, read_vocab(), ref_syn, ref_meta_syn)
    o["g_null_behavior_stops"] = {"status": a6["status"], "labels": a6["labels"],
                                   "reasons": [r for r in a6["stop_reasons"] if "G_null" in r]}
    assert a6["status"] == "stopped" and a6["labels"] is None
    assert o["g_null_behavior_stops"]["reasons"]
    # r3/A1 (ревью R4 MAJOR-1): старый артефакт зонда с r2-склейкой `ok=false` при честном
    # rescue(null) < −1 НЕ должен глушить сетку; STOP берётся из числа, а не из поля ok.
    probe_r2 = {"machine": "e16s_sb2_probe_relation", "machine_subrevision": "r2", "status": "ok",
                "points": {"16": {"rescue": {"zero_dense": base["zero_dense"],
                                             "null": base["null"]}}},
                "gates": {"G_anchor_regen": {"ok": True}, "G_P": {"ok": True},
                          "G_null": {"ok": False, "ok_per_intent": True}}}
    pinfo_r2, stop_r2 = preflight_probe(probe_r2, smoke, Path("/tmp/sb2b_selfcheck_art.json"))
    o["probe_r2_ok_field_ignored"] = {"stop": stop_r2, "rescue_null": pinfo_r2["probe_rescue_null"],
                                      "ok_field": pinfo_r2["probe_g_null_ok_field"]}
    assert not stop_r2 and pinfo_r2["probe_g_null_ok_field"] is False
    probe_bad = json.loads(json.dumps(probe_r2))
    probe_bad["points"]["16"]["rescue"]["null"] = -0.5          # поведенческий провал зонда
    probe_bad["gates"]["G_null"]["ok"] = True                   # ... при «пройденном» поле ok
    pinfo_bad, stop_bad = preflight_probe(probe_bad, smoke, Path("/tmp/sb2b_selfcheck_art.json"))
    o["probe_null_behavioral_stop"] = {"stop": stop_bad,
                                       "rescue_null": pinfo_bad["probe_rescue_null"],
                                       "ok_field": pinfo_bad["probe_g_null_ok_field"]}
    assert stop_bad and any("G_null" in x for x in stop_bad)

    # --- c1: G-rep падает на подменённой ячейке (иначе гейт мёртв, AGENTS п.9)
    bad_rep = json.loads(json.dumps(art))
    bad_rep["points"]["256"]["rescue"]["id_dense"] += 1e-3
    a7 = reanalyze_artifact(bad_rep, smoke, probe, read_vocab(), ref_syn, ref_meta_syn)
    o["c1_g_rep_catches"] = {"status": a7["status"],
                             "max_abs_diff": a7["gates"]["G_rep"]["max_abs_diff"],
                             "reasons": [x for x in a7["stop_reasons"] if "G-rep" in x]}
    assert a7["status"] == "stopped" and a7["labels"] is None and o["c1_g_rep_catches"]["reasons"]

    # --- c1: H1c UNKNOWN_POWER (N=512 неинформативна: 2·SE > 0.02)
    weak = {str(N): mk_point(N, base, eff, hw if N in N_H4 else None) for N in N_GRID}
    for N in N_GRID:
        weak[str(N)]["se_effect"]["lowrank8_vs_dense"].update(
            {"se_fold_paired": 0.02, "two_se": 0.04})
        weak[str(N)]["h1c"] = _h1c_point(weak[str(N)]["rescue"], weak[str(N)]["se_effect"],
                                         f"id_lowrank_{COMP_RANK}")
    lab_w = derive_labels_c1(weak)
    o["c1_lowrank_unknown_power"] = {"label": lab_w["LOWRANK"]["label"],
                                     "status": lab_w["LOWRANK"]["status"],
                                     "next_step": bool(lab_w["LOWRANK"]["next_step"])}
    assert lab_w["LOWRANK"]["label"] == "SB2C_LOWRANK_UNKNOWN_POWER"

    # --- c1: H1c BETTER (k=8 значимо лучше плотной) и NO (ранг 8 хуже)
    bet = {str(N): mk_point(N, base, eff, hw if N in N_H4 else None) for N in N_GRID}
    for N in N_GRID:
        q = bet[str(N)]
        q["rescue"][f"id_lowrank_{COMP_RANK}"] = q["rescue"]["id_dense"] + 0.05
        q["se_effect"]["lowrank8_vs_dense"].update({"effect": 0.05, "se_fold_paired": 0.002,
                                                    "two_se": 0.004, "significant_gt_2se": True})
        q["h1c"] = _h1c_point(q["rescue"], q["se_effect"], f"id_lowrank_{COMP_RANK}")
    lab_b = derive_labels_c1(bet)
    o["c1_lowrank_better"] = {"label": lab_b["LOWRANK"]["label"], "status": lab_b["LOWRANK"]["status"]}
    assert lab_b["LOWRANK"]["label"] == "SB2C_LOWRANK_BETTER"
    worse = {str(N): mk_point(N, base, eff, hw if N in N_H4 else None) for N in N_GRID}
    for N in (256, 512):
        q = worse[str(N)]
        q["rescue"][f"id_lowrank_{COMP_RANK}"] = q["rescue"]["id_dense"] - 0.10
        q["rescue"][f"id_lowrank_{max(K_GRID)}"] = q["rescue"]["id_dense"] - 0.10
        q["se_effect"]["lowrank8_vs_dense"].update({"effect": -0.10, "se_fold_paired": 0.002,
                                                    "two_se": 0.004, "abs_significant": True})
        q["h1c"] = _h1c_point(q["rescue"], q["se_effect"], f"id_lowrank_{COMP_RANK}")
    lab_n = derive_labels_c1(worse)
    o["c1_lowrank_no"] = {"label": lab_n["LOWRANK"]["label"], "status": lab_n["LOWRANK"]["status"]}
    assert lab_n["LOWRANK"]["label"] == "SB2C_LOWRANK_NO"

    # --- c1: H2c YES / PRED_FAIL / AMBIG (все три ветки — исполнением)
    def _h2(**kw):
        q = {str(N): mk_point(N, base, eff, hw if N in N_H4 else None) for N in N_GRID}
        p5 = q[str(N_H3)]
        p5["rescue"][COMP_NAME] = p5["rescue"][f"id_lowrank_{COMP_RANK}"] + kw.get("delta", 0.0)
        p5["se_effect"]["composite_vs_lowrank8"].update(
            {"effect": kw.get("delta", 0.0), "se_fold_paired": kw.get("se", 0.002),
             "two_se": 2 * kw.get("se", 0.002), "significant_gt_2se": True})
        p5["diag_residual"]["id_lowrank_8"]["dr2"] = kw.get("dr2", 0.01)
        return derive_labels_c1(q)["COMPOSITE"]

    o["c1_composite_yes"] = _h2(delta=0.02, se=0.002, dr2=0.01)["label"]
    o["c1_composite_pred_fail"] = _h2(delta=0.02, se=0.002, dr2=0.001)["label"]
    o["c1_composite_ambig"] = _h2(delta=0.015, se=0.008, dr2=0.01)["label"]
    assert o["c1_composite_yes"] == "SB2C_COMPOSITE_YES"
    assert o["c1_composite_pred_fail"] == "SB2C_COMPOSITE_PRED_FAIL"
    assert o["c1_composite_ambig"] == "SB2C_COMPOSITE_AMBIG"
    return o


def check_merge() -> dict:
    """Склейка частей сетки (--grid/--merge): те же правила, тот же вердикт, что и за один прогон.

    Проверяется исполнением (AGENTS п.2): объединение точек даёт ТОТ ЖЕ labels, что прямой
    реанализ полного артефакта; перекрытие частей и разные сторы — assert; неполная склейка
    честно публикует missing_from_prereg.
    """
    import tempfile
    base = {"EF": 0.17733875, "Q": 0.0, "ro_only": 0.886, "P": -45.8, "null": -12.14,
            "null_id": -12.10, "uni": -0.02, "zero_dense": -1.9019266360807228, "id_diag": 0.4,
            "zero_diag": 0.35, "id_dense": 0.30, "id_block": 0.65}
    hw = {"win_on_B": True, "l0_chosen": 1.0,
          "rescue_B": {"EF": 0.17, "Q": 0.0, "best": 0.20, "w_0.5": 0.21, "w_1": 0.22, "w_2": 0.20,
                       "w_4": 0.19, "w_8": 0.18}, "n_distinct_w_by_fold": 8, "lam_rel_A": 0.1}
    eff = {"anchor_effect": (0.20, 0.02), "structure_effect": (0.35, 0.03)}
    pts = {str(N): mk_point(N, base, eff, hw if N in N_H4 else None) for N in N_GRID}
    smoke = {"label": {"r_max_hid_loo": base["zero_dense"]},
             "points": {"16": {"rescue": {"EF": base["EF"]}}}, "script_sha": "0" * 64}
    probe = {"machine": "e16s_sb2_probe_relation", "machine_subrevision": "r2", "status": "ok",
             "points": {"16": {"rescue": {"zero_dense": base["zero_dense"]}}},
             "gates": {"G_anchor_regen": {"ok": True}, "G_P": {"ok": True},
                       "G_null": {"ok": True, "g_null_informative": True, "rescue_null": -12.1}}}
    ref_syn, ref_meta_syn = _synth_ref(pts)
    art = {"machine": MACHINE, "machine_subrevision": REV, "script_sha": "s" * 64,
           "seed": M.SEED, "V_vocab": read_vocab(), "bits": M.BITS, "group": M.GROUP,
           "points": pts, "labels": None, "status": "ok",
           "run_deviations": [{"kind": "harness_not_rerun", "msg": "синтетика: упряжь не считалась"}],
           "store": {"sha256": "store"}, "store_manifest": {"store_sha256": "store"},
           "meta": {"budget": {"n_pos_sum": 1.0, "tflop_full": 2.0, "tflop_lam_curve": 3.0,
                              "tflop_harness": 4.0, "tflop_total": 9.0, "n_passes_full": 20,
                              "n_passes_lam_curve": 6, "n_passes_harness": 2,
                              "tz_section6": {"tflop": 3.0, "n_pos_sum": 1.0, "passes": 20}}},
           "t_s": 100.0}
    art["parent_labels"] = {"ANCHOR": {"label": "ANCHOR_YES", "status": "ok"}}   # m-9
    art["parent_artifact"], art["parent_sha256"] = str(ref_meta_syn["path"]), "9" * 64
    direct = reanalyze_artifact(json.loads(json.dumps(art)), smoke, probe, read_vocab(),
                                ref_syn, ref_meta_syn)
    o: dict = {"direct": {k: v["label"] for k, v in direct["labels"].items()}}
    keep = [("16", "32", "64"), ("128", "256", "512")]
    with tempfile.TemporaryDirectory() as td:
        paths = []
        for i, ks in enumerate(keep):
            a = json.loads(json.dumps(art))
            a["points"] = {k: pts[k] for k in ks}
            a["grid_used"] = [int(k) for k in ks]
            a["threads"] = 4 + i                    # части могут отличаться потоками
            # m-1: у каждой части своё окно; склейка обязана взять min/max, а не окно первой
            a["started_at"] = f"2026-12-03T10:0{i}:00"
            a["finished_at"] = f"2026-12-03T11:0{i}:00"
            a["t_s"] = 100.0                       # сумма частей = 200.0 (ниже assert)
            q = Path(td) / f"part{i}.json"
            q.write_text(json.dumps(a), encoding="utf-8")
            paths.append(str(q))
        merged = merge_parts(paths, smoke, probe, read_vocab(), ref_syn, ref_meta_syn)
        o["merged"] = {k: v["label"] for k, v in merged["labels"].items()}
        o["merged_equal_direct"] = o["merged"] == o["direct"]
        o["status"] = merged["status"]
        o["merge_scope"] = merged["merge_scope"]
        o["t_s_summed"] = merged["t_s"]
        o["budget_summed"] = merged["meta"]["budget"]["tflop_total"]
        o["parts"] = len(merged["parts"])
        assert o["merged_equal_direct"], (o["merged"], o["direct"])
        assert merged["status"] == "ok" and merged["t_s"] == 200.0
        assert merged["meta"]["budget"]["tflop_total"] == 18.0, merged["meta"]["budget"]
        assert merged["merge_scope"]["missing_from_prereg"] == [], merged["merge_scope"]
        # неполная склейка (одна часть) — метки возможны, но missing_from_prereg обязан быть
        one = merge_parts(paths[:1], smoke, probe, read_vocab(), ref_syn, ref_meta_syn)
        o["partial_missing"] = one["merge_scope"]["missing_from_prereg"]
        assert o["partial_missing"] == [128, 256, 512], o["partial_missing"]
        # перекрытие частей — assert, а не молчаливое усреднение
        try:
            merge_parts([paths[0], paths[0]], smoke, probe, read_vocab(), ref_syn, ref_meta_syn)
            o["overlap_rejected"] = False
        except AssertionError as e:
            o["overlap_rejected"] = "перекрытие" in str(e)
        # часть от ДРУГОГО скрипта: без провенанса --resume — отвергается
        a = json.loads(json.dumps(art))
        a["points"] = {"512": pts["512"]}
        a["script_sha"] = "t" * 64
        q = Path(td) / "other_sha.json"
        q.write_text(json.dumps(a), encoding="utf-8")
        try:
            merge_parts([paths[0], str(q)], smoke, probe, read_vocab(), ref_syn, ref_meta_syn)
            o["sha_mismatch_rejected"] = False
        except AssertionError as e:
            o["sha_mismatch_rejected"] = "провенанса" in str(e)
        # ... с провенансом --resume (prev_script_sha == канонический) — принимается и публикуется
        a["resume"] = {"prev_script_sha": "s" * 64, "points_skipped": ["512"],
                       "prev_sha256": "0" * 64, "prev_t_s": 50.0, "prev_threads": 4,
                       "prev_grid_used": [512], "resumed_at": "2026-01-01T00:00:00"}
        q.write_text(json.dumps(a), encoding="utf-8")
        rm_ = merge_parts([paths[0], str(q)], smoke, probe, read_vocab(), ref_syn, ref_meta_syn)
        o["resume_accepted"] = {k: v["label"] for k, v in rm_["labels"].items()} == o["direct"]
        o["resume_recorded"] = rm_["merge_script_shas"]["script_sha_canonical"] == "s" * 64
        o["resume_deviation"] = [d["kind"] for d in rm_["run_deviations"]
                                 if d["kind"] == "merged_script_sha_differs"]
        assert o["resume_accepted"] and o["resume_recorded"], o
        assert o["sha_mismatch_rejected"], o
        # разные сторы — assert
        a = json.loads(json.dumps(art))
        a["points"] = {"512": pts["512"]}
        a["store"] = {"sha256": "other"}
        q = Path(td) / "other_store.json"
        q.write_text(json.dumps(a), encoding="utf-8")
        try:
            merge_parts([paths[0], str(q)], smoke, probe, read_vocab(), ref_syn, ref_meta_syn)
            o["store_mismatch_rejected"] = False
        except AssertionError as e:
            o["store_mismatch_rejected"] = "сторов" in str(e)
        assert o["overlap_rejected"] and o["store_mismatch_rejected"], o
    # m-N5 (ревью R2): поля, добавленные правками R1, обязаны иметь регрессионный assert —
    # иначе следующая правка снимет их молча (сборка уже 6-точечная, assert'ы бесплатны).
    assert merged["grid_used"] == merged["grid_requested"] == sorted(int(x) for x in merged["points"]), \
        "M-1: скоуп склейки не совпадает со своими точками"
    o["scope_consistent"] = True
    assert merged["started_at"] == min(p_["started_at"] for p_ in merged["parts"]), \
        "m-1: окно склейки ≠ min по частям"
    assert merged["finished_at"] == max(p_["finished_at"] for p_ in merged["parts"]), \
        "m-1: окно склейки ≠ max по частям"
    o["window_union"] = [merged["started_at"], merged["finished_at"]]
    _cost = [d for d in merged["deviations"] if d["kind"] == "cost_above_tz_section6"]
    if _cost:
        assert _cost[0]["tflop_planned"] == round(
            merged["meta"]["budget"]["tflop_total"] - _cost[0]["excluded_from_plan"]
            ["harness_not_rerun"], 1), "m-3: план сметы не исключает непересчитанную упряжь"
        o["cost_excludes_harness"] = _cost[0]["excluded_from_plan"]["harness_not_rerun"]
    assert (merged["verdict_history"] or [{}])[0].get("origin") == "parent", \
        "m-9: родительская копия вердикта не попала в историю"
    o["history_origin"] = merged["verdict_history"][0]["origin"]
    return o


def check_resume() -> dict:
    """--resume: подхват только совместимого частичного артефакта (иначе числа смешаются)."""
    import tempfile
    base = {"EF": 0.17733875, "Q": 0.0, "ro_only": 0.886, "P": -45.8, "null": -12.14,
            "null_id": -12.10, "uni": -0.02, "zero_dense": -1.9019266360807228, "id_diag": 0.4,
            "zero_diag": 0.35, "id_dense": 0.30, "id_block": 0.65}
    eff = {"anchor_effect": (0.20, 0.02), "structure_effect": (0.35, 0.03)}
    pts = {str(N): mk_point(N, base, eff, None) for N in (16, 32)}
    prev = {"machine": MACHINE, "machine_subrevision": REV, "script_sha": "s" * 64,
            "seed": M.SEED, "V_vocab": read_vocab(), "bits": M.BITS, "group": M.GROUP,
            "store": {"sha256": "store"}, "points": pts, "threads": 4, "t_s": 123.0,
            "grid_used": [16, 32]}
    art = {"machine": MACHINE, "machine_subrevision": REV, "seed": M.SEED,
           "V_vocab": read_vocab(), "bits": M.BITS, "group": M.GROUP,
           "store": {"sha256": "store"}}
    o: dict = {}
    with tempfile.TemporaryDirectory() as td:
        q = Path(td) / "partial.json"
        q.write_text(json.dumps(prev), encoding="utf-8")
        rv = resume_provenance(prev, art, [16, 32, 64], q)
        o["skipped"] = rv["points_skipped"]
        o["prev_script_sha_kept"] = rv["prev_script_sha"] == "s" * 64
        assert o["skipped"] == [16, 32], o            # 64 нет в файле — не «пропущено»
        # другая сетка: точки вне новой сетки игнорируются
        assert resume_provenance(prev, art, [32], q)["points_skipped"] == [32]
        # несовместимая машина/сид/стор и битая точка — assert, не «взяли что есть»
        for k, bad in (("seed", M.SEED + 1), ("group", M.GROUP + 1)):
            try:
                resume_provenance(dict(prev, **{k: bad}), art, [16], q)
                o[f"reject_{k}"] = False
            except AssertionError:
                o[f"reject_{k}"] = True
        bad_store = dict(prev, store={"sha256": "other"})
        try:
            resume_provenance(bad_store, art, [16], q)
            o["reject_store"] = False
        except AssertionError:
            o["reject_store"] = True
        broken = json.loads(json.dumps(prev))
        broken["points"]["16"] = {"t_s": 1.0}
        qb = Path(td) / "broken.json"
        qb.write_text(json.dumps(broken), encoding="utf-8")
        try:
            resume_provenance(broken, art, [16], qb)
            o["reject_broken"] = False
        except AssertionError:
            o["reject_broken"] = True
        assert o["reject_seed"] and o["reject_group"] and o["reject_store"] and o["reject_broken"], o
    return o


def self_check() -> dict:
    """--self-check: всё, что не требует стора (агрегаты §2, §3, §4, §5 + 4 сценария меток)."""
    t0 = time.time()
    out = {"script_sha": M.sha256_file(Path(__file__)), "marker": MARKER,
           "shape": "n_pos=1024, D=64, V=16 (V≥10 — наследуемый Acc.add с recall@10), group=8, "
                    "group боевого прогона = 128 (D=1024)",
           "cells": check_cells(), "lowrank": check_lowrank(),
           "uni_and_none": check_uni_and_none(),
           "run_point_synth": check_run_point_synth(), "label_scenarios": synth_scenarios(),
           "reanalyze_disk_only": check_reanalyze(), "merge_parts": check_merge(),
           "resume": check_resume()}
    out["t_s"] = round(time.time() - t0, 1)
    return out


class _PreflightStop(Exception):
    """Плановый STOP-5 до дорогой сетки (не крах): артефакт пишется со status=stopped."""


# ------------------------------------------------------------------------------------------ main
def _anchor_source(smoke_p: Path, smoke: dict, probe_info: dict) -> dict:
    """Провенанс якоря: ОБА script_sha (§4/§5, m5) + флаг, что якорь перегенерирован текущим кодом."""
    return {"path": str(smoke_p), "sha256": M.sha256_file(smoke_p),
            "anchor_field": "label.r_max_hid_loo",
            "script_sha_anchor": smoke["script_sha"],
            "script_sha_machine": M.sha256_file(Path(__file__)),
            "script_sha_probe": probe_info.get("probe_script_sha"),
            "anchor_regenerated": bool(probe_info.get("regen_dev_rel") is not None
                                       and probe_info["regen_dev_rel"] <= TH["rel_tol"]),
            "note": "генератор якоря ef32df8a… недоступен (ни в git, ни на диске, M5) — поэтому "
                    "эквивалентность кода проверяется G-anchor-regen на зонде, а не пересказом "
                    "старого прогона"}


def main() -> int:
    global N_GRID
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-n", type=int, default=512, help="обрезка пререгистрированной сетки")
    ap.add_argument("--grid", default=None,
                    help="подмножество пререгистрированной сетки через запятую (напр. 256,512): "
                         "прогон по частям при лимите ядра 12 ч; склейка — --merge")
    ap.add_argument("--merge", nargs="+", metavar="ARTIFACT", default=None,
                    help="склеить части сетки в --out и пересчитать вердикт (disk-only, стор не "
                         "читается; части обязаны быть от одного скрипта/стора/сида)")
    ap.add_argument("--out", default=str(OUT / OUT_NAME))
    ap.add_argument("--store", default=str(M.STORE))
    ap.add_argument("--manifest", default=str(M.MANIFEST_IN))
    ap.add_argument("--smoke", default=str(OUT / "sb2_sweep_smoke.json"))
    ap.add_argument("--probe", default=str(OUT / "sb2_probe_relation.json"))
    # ШАГ 1 (скелет): эталон SB2b r3 — только проброшен в args, в расчётах пока не участвует
    # (потребитель появится на Шаге 2). Путь и имя эталона не меняются: это артефакт-родитель.
    ap.add_argument("--ref-r3", default=str(OUT / "sb2b_relation_r3.json"),
                    help="артефакт-эталон SB2b r3 (results/E16s/sb2b_relation_r3.json) — "
                         "читается Шагом 2, в Шаге 1 только объявлен")
    ap.add_argument("--threads", type=int, default=M.TORCH_THREADS,
                    help="потоки torch (публикуется в артефакте; Kaggle CPU = 4)")
    ap.add_argument("--trackio-name", default=f"exp110_{MACHINE}_relation_{REV}")
    ap.add_argument("--reanalyze", metavar="ARTIFACT", default=None,
                    help="disk-only пересчёт вердикта из артефакта (стор не читается)")
    ap.add_argument("--smoke-mode", action="store_true",
                    help="локальный смоук: мягкие допуски G-rep (1e-3), status=smoke, метки НЕ "
                         "публикуются (ТЗ §6) — боевой прогон идёт без этого флага")
    ap.add_argument("--resume", action="store_true",
                    help="продолжить прерванный прогон: точки, уже лежащие в --out, НЕ пересчитываются "
                         "(артефакт пишется после каждой точки, поэтому обрыв ядра стоит <=1 точки)")
    ap.add_argument("--self-check", action="store_true", help="синтетика без стора")
    a = ap.parse_args()
    out_p = Path(a.out)
    V_vocab = read_vocab()
    smoke_p = Path(a.smoke)
    assert smoke_p.exists(), f"нет якорного артефакта SB2 {smoke_p} — G-ref не вычислить"
    smoke = json.loads(smoke_p.read_text(encoding="utf-8"))
    probe_p = Path(a.probe)
    probe = json.loads(probe_p.read_text(encoding="utf-8")) if probe_p.exists() else None

    if a.self_check:
        print(json.dumps(M.san(self_check()), ensure_ascii=False, indent=1))
        print(MARKER, flush=True)
        return 0

    if a.merge:
        ref_pm = Path(a.ref_r3)
        assert ref_pm.exists(), f"нет эталона r3 {ref_pm} — G-rep не вычислить"
        refm = json.loads(ref_pm.read_text(encoding="utf-8"))
        ref_metam = {"path": str(ref_pm), "sha256": M.sha256_file(ref_pm),
                     "machine": refm.get("machine"),
                     "machine_subrevision": refm.get("machine_subrevision")}
        pinfo, pre_stop = preflight_probe(probe, smoke, out_p)
        if probe is not None:
            pinfo.update({"path": str(probe_p), "sha256": M.sha256_file(probe_p),
                          "probe_script_sha": probe.get("script_sha")})
        art = merge_parts(list(a.merge), smoke, probe, V_vocab, refm, ref_metam,
                          soft=bool(a.smoke_mode))
        art["log"] = LOG_REL          # m-10: лог склейки лежит в репозитории (tee в run_one/шелле)
        art["probe"] = pinfo
        art["reanalyze_stop_preflight"] = pre_stop
        art = pin_tz(art)
        art["marker"] = MARKER
        dump_json_atomic(M.san(art), out_p)
        M.log(f"склейка частей: {len(a.merge)} → status={art['status']} "
              f"points={sorted(int(N) for N in art['points'])} stop={art['stop_reasons']}")
        for k in ("G_rep", "G_store", "G_lam_inh", "G_power", "G_ref"):
            M.log(f"гейт {k}: {json.dumps(M.san(art['gates'].get(k)), ensure_ascii=False)}")
        why = "null (метки не публикуются при STOP, §3/H3)" if art["labels"] is None else \
            json.dumps(M.san({k: v["label"] for k, v in art["labels"].items()}), ensure_ascii=False)
        M.log("labels: " + why)
        M.log(f"артефакт: {out_p} sha256={M.sha256_file(out_p)}")
        print(MARKER, flush=True)
        return 0

    if a.reanalyze:
        art = json.loads(Path(a.reanalyze).read_text(encoding="utf-8"))
        assert art.get("V_vocab", V_vocab) == V_vocab, "V в артефакте ≠ config — провенанс сломан"
        art["V_vocab"] = V_vocab
        pinfo, pre_stop = preflight_probe(probe, smoke, out_p)
        if probe is not None:
            pinfo.update({"path": str(probe_p), "sha256": M.sha256_file(probe_p),
                          "probe_script_sha": probe.get("script_sha")})
        art["probe"] = pinfo
        art["check_anchor_source"] = _anchor_source(smoke_p, smoke, pinfo)
        ref_p2 = Path(a.ref_r3)
        assert ref_p2.exists(), f"нет эталона r3 {ref_p2} — G-rep не вычислить"
        ref2 = json.loads(ref_p2.read_text(encoding="utf-8"))
        art = reanalyze_artifact(art, smoke, probe, V_vocab, ref2,
                                 {"path": str(ref_p2), "sha256": M.sha256_file(ref_p2)},
                                 soft=bool(a.smoke_mode))
        art["reanalyze_stop_preflight"] = pre_stop
        art = pin_tz(art)
        art["marker"] = MARKER
        dump_json_atomic(M.san(art), out_p)
        M.log(f"реанализ: status={art['status']} stop={art['stop_reasons']}")
        why = ("смоук: метки не публикуются (ТЗ §6)" if art.get("status") == "smoke"
               else "null (метки не публикуются при STOP, §3/H3)")
        M.log("labels: " + (why if art["labels"] is None else
                            json.dumps(M.san({k: v["label"] for k, v in art["labels"].items()}),
                                       ensure_ascii=False)))
        if art.get("smoke_preview_labels"):
            M.log("smoke_preview (НЕ публикуется): " + json.dumps(
                M.san(art["smoke_preview_labels"]), ensure_ascii=False))
        M.log(f"артефакт: {out_p} sha256={M.sha256_file(out_p)}")
        print(MARKER, flush=True)
        return 0

    torch.set_num_threads(a.threads)
    torch.manual_seed(M.SEED)
    t0 = time.time()
    PREREG_GRID = tuple(N_GRID)
    if a.grid:
        want = tuple(int(x) for x in a.grid.split(",") if x.strip())
        assert want, f"--grid={a.grid!r} пуст"
        bad = [N for N in want if N not in PREREG_GRID]
        assert not bad, f"--grid: точек {bad} нет в пререгистрированной сетке {PREREG_GRID}"
        assert len(set(want)) == len(want), f"--grid: повторы {want}"
        N_GRID = want                     # метки/упряжь видят ту же сетку, что и прогон
    grid = [N for N in N_GRID if N <= a.max_n]
    assert grid, f"--max-n={a.max_n} обрезал сетку до пустой"
    if a.grid and N_GRID != PREREG_GRID:
        # порядок вычислений не зависит от того, каким куском гоняем: точки вложенные,
        # n_eval/stride считаются от N, а не от позиции в списке
        assert list(N_GRID) == [N for N in PREREG_GRID if N in set(N_GRID)], "--grid: не подпоследовательность"
    store_p, mani_p = Path(a.store), Path(a.manifest)
    store_sha = M.sha256_file(store_p)
    mani = json.loads(mani_p.read_text(encoding="utf-8"))
    assert mani["store_sha256"] == store_sha, f"STOP-4 (G-store): {store_sha} ≠ {mani['store_sha256']}"
    store = torch.load(store_p, map_location="cpu", weights_only=False)
    E_F = store["E_F"].contiguous()
    n_pos_total = sum(T - M.ROWMIN for T in store["T_d"])
    for k_ in ("h_F", "h_Q", "z_F_rows"):
        assert store[k_].shape[0] == n_pos_total, f"G-store: {k_}"
    assert store["rows"].shape[0] == store["z_F_rows"].shape[1], "G-store: z_F_rows × rows"
    assert len(store["T_d"]) == mani["n_docs"], "G-store: число доков"
    assert E_F.shape[0] == V_vocab and E_F.shape[1] == 1024, f"G-store: E_F {tuple(E_F.shape)}"
    M.log(f"store ok sha={store_sha[:16]}… доков={len(store['T_d'])} позиций={n_pos_total} "
          f"V={V_vocab} D={E_F.shape[1]} rss={M.rss():.2f}G")

    ref_p = Path(a.ref_r3)
    assert ref_p.exists(), f"нет эталона r3 {ref_p} — G-rep не вычислить"
    ref = json.loads(ref_p.read_text(encoding="utf-8"))
    ref_meta = {"path": str(ref_p), "sha256": M.sha256_file(ref_p),
                "machine": ref.get("machine"), "machine_subrevision": ref.get("machine_subrevision")}
    tz_p = Path("docs/TZ_E16S_SB2C.md")
    tz_meta = {"path": str(tz_p), "sha256": M.sha256_file(tz_p) if tz_p.exists() else None}
    M.log(f"эталон r3: {ref_meta['sha256'][:16]}… ({ref_meta['machine']}/"
          f"{ref_meta['machine_subrevision']}) | ТЗ c1 sha={str(tz_meta['sha256'])[:16]}…")

    bud = budget_estimate(store["T_d"], grid)
    M.log(f"СМЕТА ДО ПРОГОНА (§6): точки={grid} позиций={bud['n_pos_sum']} "
          f"проходов={bud['n_passes_full']}(+{bud['n_passes_lam_curve']} на кривой λ, "
          f"+{bud['n_passes_harness']} упряжь H4) "
          f"≈{bud['tflop_total']} TFLOP ≈{bud['min_est']} мин "
          f"(полных {bud['n_passes_full']}: {bud['tflop_full']} TFLOP)")
    # упряжь H4 в c1 объявлена не пересчитанной БЕЗУСЛОВНО (отклонение ниже) ⇒ смета без неё
    run_dev = budget_deviations(bud, harness_not_rerun=True)
    run_dev.append({"kind": "harness_not_rerun",
                    "msg": "упряжь H4 (ℓ₀/leverage) в c1 не пересчитывается: не входит ни в одну "
                           "метку c1, стоит ~9 проходов/точку (ТЗ §5)"})
    if N_H3 not in grid:
        run_dev.append({"kind": "grid_truncated", "max_n": a.max_n, "missing": [N_H3],
                        "msg": f"N={N_H3} нет ⇒ H3 = SB2B_RELATION_INSUFFICIENT (m7), не «NO»"})
    tr = M.Trackio(a.trackio_name, {
        "device": "cpu", "model": str(MODEL_DIR), "log": LOG_REL, "revision": REV,
        "script_sha": M.sha256_file(Path(__file__)), "seed": M.SEED, "bits": M.BITS,
        "group": M.GROUP, "store_sha256": store_sha, "grid": grid, "max_n": a.max_n,
        "grid_requested": list(N_GRID),
        "V_vocab": V_vocab, "k_blocks": M.K_BLOCKS, "lam_grid_rel": list(LAM_GRID_REL),
        "out": str(out_p), "started_at": datetime.now().isoformat(),
    })
    art = {"machine": MACHINE, "machine_subrevision": REV, "revision": REV, "marker": MARKER,
           "status": "running", "script_sha": M.sha256_file(Path(__file__)),
           "script_sha_start": M.sha256_file(Path(__file__)), "seed": M.SEED,
           "tz_sha256": tz_meta["sha256"], "tz": tz_meta,
           "parent_artifact": ref_meta["path"], "parent_sha256": ref_meta["sha256"],
           "started_at": datetime.now().isoformat(), "threads": a.threads,
           "store": {"path": str(store_p), "sha256": store_sha}, "store_manifest": mani,
           "V_vocab": V_vocab, "bits": M.BITS, "group": M.GROUP,
           "lam_grid": list(LAM_GRID_REL), "k_blocks": M.K_BLOCKS,
           "max_eval_pos": M.MAX_EVAL_POS, "rows": int(store["rows"].numel()),
           "estimators": list(EST_KINDS), "candidates": list(FIT_NAMES) + ["uni"],
           "n_grid_preregistered": list(PREREG_GRID), "grid_requested": list(N_GRID),
           "grid_used": grid,
           "run_deviations": run_dev, "deviations": list(run_dev), "points": {},
           "labels": None, "gates": None, "verdict_history": [], "sb2_r1_verdict_untouched": True,
           "meta": {"thresholds": TH, "budget": bud, "l0_grid": list(L0_GRID),
                    "h2_N": list(N_H2), "h3_N": N_H3, "h4_N": list(N_H4),
                    "lam_curve_max_pos": LAM_CURVE_MAX_POS, "lam_descriptive_from": LAM_DESCR_FROM,
                    "chunk_pos": CHUNK_POS,
                    "imported_from_sweep": {"Acc": "sweep.py:222-271 (обёртка AccU)",
                                            "solve_ridge": "sweep.py:200-203 (через Estimator.fit; "
                                                           "для id_block — копия solve_ridge_lam)",
                                            "lam_abs": "sweep.py:196-197", "gram": "sweep.py:190-193",
                                            "kfold/doc_slices/doc_to_fold": "sweep.py:157-189",
                                            "out_of_span": "sweep.py:206-213 (xi, дескриптивно)",
                                            "deff": "sweep.py:216-219 (дескриптивно, §8 m6)",
                                            "fake_quant": "sweep.py:147", "Trackio": "sweep.py:99",
                                            "san/sha256_file/rss/log": "sweep.py:83/59/71/67",
                                            "boot_ci": "в sweep.py ОТСУТСТВУЕТ (grep пуст) — SE "
                                                       "реализована здесь: paired_se (sd/√8)"}},
           "note": "вердикт SB2 r1 (e16s_sb2) этой машиной не пересматривается; публикуются оба"}

    status, pinfo = "crash", {}
    try:
        pinfo, pre_stop = preflight_probe(probe, smoke, out_p)
        if probe is not None:
            pinfo.update({"path": str(probe_p), "sha256": M.sha256_file(probe_p),
                          "probe_script_sha": probe.get("script_sha")})
        art["probe"] = pinfo
        art["check_anchor_source"] = _anchor_source(smoke_p, smoke, pinfo)
        M.log(f"провенанс якоря: {json.dumps(M.san(art['check_anchor_source']), ensure_ascii=False)}")
        if pre_stop:
            art["stop_reasons"], art["status"], art["labels"] = pre_stop, "stopped", None
            for s in pre_stop:
                M.log(s + " — полная сетка НЕ запускается (§7.5)")
            raise _PreflightStop()
        E_Q = M.fake_quant(E_F, M.BITS).contiguous()
        sl = E_F[:4096]
        art["e_q_from_e_f_idempotent_rel"] = float(
            (M.fake_quant(M.fake_quant(sl, M.BITS), M.BITS) - M.fake_quant(sl, M.BITS)).abs().max()) \
            / max(float(sl.abs().max()), 1e-30)
        del sl
        M.log(f"E_Q=fake_quant(E_F): идемпотентность RTN rel={art['e_q_from_e_f_idempotent_rel']:.2e}"
              f" (нормировка общая с SB2, §1.1)")
        assert art["e_q_from_e_f_idempotent_rel"] < 1e-6, "RTN не идемпотентен — нормировка сломана"
        if a.resume and out_p.exists():
            prev = json.loads(out_p.read_text(encoding="utf-8"))
            resume = resume_provenance(prev, art, grid, out_p)
            art["resume"] = resume
            art["run_deviations"].append({
                "kind": "resumed_run", "points_skipped": resume["points_skipped"],
                "prev_script_sha": resume["prev_script_sha"], "prev_t_s": resume["prev_t_s"],
                "msg": "прогон продолжен с частичного артефакта: пропущенные точки взяты из него "
                       "как есть (числа той же машины/стора/сида), t_s — только этого запуска"})
            art["deviations"] = list(art["run_deviations"])
            for N in resume["points_skipped"]:
                art["points"][str(N)] = prev["points"][str(N)]
                M.log(f"N={N}: ПРОПУЩЕНО (--resume, точка из {out_p.name} sha="
                      f"{resume['prev_sha256'][:12]}…, t_s={prev['points'][str(N)].get('t_s')})")
        elif a.resume:
            M.log(f"--resume: {out_p} нет — прогон с нуля")
        for N in grid:
            assert N <= len(store["T_d"]), f"N={N} > доков {len(store['T_d'])}"
            if str(N) in art["points"]:
                continue
            tr.stage(f"N{N}_start")
            art["points"][str(N)] = run_point(N, store, E_F, E_Q, V_vocab, tr)
            art["t_s"] = round(time.time() - t0, 1)
            dump_json_atomic(M.san(art), out_p)
            r = art["points"][str(N)]["rescue"]
            pt = art["points"][str(N)]
            M.log(f"N={N}: " + " ".join(f"{k}={r[k]:+.4f}" for k in EST_KINDS) +
                  f" | EF={r['EF']:+.4f} null={r['null']:+.4f} null_id={r['null_id']:+.4f}"
                  f" uni={r['uni']:+.4f} P={r['P']:+.4f} t_s={pt['t_s']}"
                  f" rss={M.rss():.2f}G")
            M.log(f"N={N} c1: " + " ".join(f"{f'k={k}':7s}={r[f'id_lowrank_{k}']:+.4f}"
                                           for k in K_GRID) +
                  f" comp={r[COMP_NAME]:+.4f} | h1c: delta={pt['h1c']['delta_N']:+.4f}"
                  f" ni_lower={pt['h1c']['ni_lower']:+.4f} power_ok={pt['h1c']['power_ok_N']}"
                  f" | diag_res: dense={pt['diag_residual']['id_dense']['dr2']:+.5f}"
                  f" lr8={pt['diag_residual']['id_lowrank_8']['dr2']:+.5f}"
                  f" | rank_eff_95={pt['rank_spectrum']['rank_eff_95']}"
                  f" | lam_rel_d={pt['fit'][COMP_NAME]['lam_rel_d']:g}")
        art = reanalyze_artifact(art, smoke, probe, V_vocab, ref, ref_meta,
                                 soft=bool(a.smoke_mode))
        status = art["status"]
        # ГЕЙТЫ печатаются ДО меток (AGENTS п.6) и читаются первыми (§4)
        for k in ("G_rep", "G_store", "G_lam_inh", "G_power",
                  "G_ref", "G_anchor_regen", "G_EF_floor", "G_P", "G_null", "G_null_id", "G_lam"):
            M.log(f"гейт {k}: {json.dumps(M.san(art['gates'].get(k)), ensure_ascii=False)}")
        for s in art["stop_reasons"]:
            M.log("STOP: " + s)
        M.log("labels: " + ("null (метки не публикуются при STOP, §3/H3)" if art["labels"] is None else
                            json.dumps(M.san({k: v["label"] for k, v in art["labels"].items()}),
                                       ensure_ascii=False)))
        if art["labels"]:
            M.log("closure: " + json.dumps({k: v["status"] for k, v in art["labels"].items()},
                                           ensure_ascii=False))
    except _PreflightStop:
        status = "stopped"
    except Exception as e:                                       # noqa: BLE001 — статус в артефакт
        art["error"] = f"{type(e).__name__}: {e}"
        status = "crash"
        M.log(f"CRASH: {art['error']}")
    finally:
        art["status"] = status
        art["finished_at"] = datetime.now().isoformat()
        art["t_s"] = round(time.time() - t0, 1)
        art["peak_rss_gb"] = round(M.rss(), 2)
        art["probe"] = pinfo or art.get("probe")
        dump_json_atomic(M.san(art), out_p)
        M.log(f"артефакт: {out_p} sha256={M.sha256_file(out_p)} status={status} t_s={art['t_s']}")
        tr.finish({"duration": art["t_s"], "status": status,
                   "verdict": json.dumps(M.san({k: v["label"] for k, v in (art["labels"] or {}).items()}),
                                         ensure_ascii=False)})
        if status == "crash":
            print("SB2B_RELATION_CRASH", flush=True)
            raise SystemExit(1)
    print(MARKER, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
