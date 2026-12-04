#!/usr/bin/env python3
"""ГЕЙТ для e16s_sb5_fp16_floor*.py: замер гипотезы «тонкая полоса = пол fp16» обязан быть
исполним и непротиворечив.

Зачем файл: общий гейт G1 (`tools/gate_collect.py`) считает любой test_*.py без pytest-тестов
мёртвым; молча не-коллектируемый файл = новый DEAD_TEST в уставе проекта.

Прогон:
    python3 experiments/e16/test_e16s_sb5_fp16_floor.py        → FP16_GATE_OK
    .venv/bin/python -m pytest experiments/e16/test_e16s_sb5_fp16_floor.py -q

Что проверяется (на МАЛЕНЬКОЙ синтетике, без стора — гейт не должен ждать iGPU/диск):
  1. IPR делиранного базиса (Haar) ≈ 3/D — иначе «Haar-нуль» как референс неверен;
  2. IPR локализованного базиса ≫ 3/D — т.е. метрика РЕАЛЬНО различает локализацию
     (иначе вывод «тонкие векторы не локализованы» ничего не значит);
  3. сдвиг спектра от шума амплитуды fp16-шага ≪ уровня тонкой полосы на конструкции,
     где тонкая полоса ЗАДАНА — т.е. направление неравенства, полученное на реальном
     сторе, воспроизводится и на известном примере;
  4. константа u16 = 2⁻¹¹ и наличие артефактной схемы (kind=diagnostic_no_verdict).
"""
from __future__ import annotations

import importlib.util as iu
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))

_spec = iu.spec_from_file_location("fp16mod", str(HERE / "e16s_sb5_fp16_floor.py"))
FP = iu.module_from_spec(_spec)
_spec.loader.exec_module(FP)

MARKER = "FP16_GATE_OK"
FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"{'PASS' if cond else 'FAIL'} {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def ipr_of(V: torch.Tensor) -> float:
    return float((V.double() ** 4).sum(0).median())


def t_haar_reference():
    D = 256
    gen = torch.Generator().manual_seed(3)
    Q = torch.linalg.qr(torch.randn(D, D, dtype=torch.float64, generator=gen))[0]
    got = ipr_of(Q)
    check("Haar-нуль: IPR ≈ 3/D", abs(got / (3.0 / D) - 1.0) < 0.35,
          f"IPR={got:.4e} 3/D={3.0/D:.4e} отнош={got/(3.0/D):.3f}")


def t_localized_detected():
    D = 256
    gen = torch.Generator().manual_seed(5)
    Q = torch.linalg.qr(torch.randn(D, D, dtype=torch.float64, generator=gen))[0]
    Q[:, :8] = 0.0
    Q[:8, :8] = torch.eye(8, dtype=torch.float64)      # 8 векторов, локализованных на 8 каналах
    loc = float((Q[:, :8] ** 4).sum(0).median())
    check("локализация различима метрикой", loc > 10.0 * (3.0 / D),
          f"IPR_локал={loc:.4e} против 3/D={3.0/D:.4e}")


def t_fp16_shift_direction():
    """Тонкая полоса ЗАДАНА (g_thin = 1e-3·g_top): сдвиг от fp16-шума обязан быть ≪ уровня."""
    D, n = 128, 4000
    g = torch.cat([torch.full((D // 2,), 1e-3), torch.full((D // 2,), 1.0)])
    gen = torch.Generator().manual_seed(7)
    X = torch.randn(n, D, dtype=torch.float64, generator=gen) * g.sqrt()
    ev = FP.spectrum(X)
    top = float(ev[-1])
    thin = ev < 1e-3 * top
    amp = 0.5 * float(X.abs().max()) * FP.U16
    X2 = X + torch.empty_like(X).uniform_(-1.0, 1.0, generator=gen) * amp
    ev2 = FP.spectrum(X2)
    shift = float((ev2[thin] - ev[thin]).abs().max())
    level = float(ev[thin].max())
    check("направление неравенства: сдвиг от fp16-шума ≪ уровня тонкой полосы",
          shift < 0.1 * level, f"сдвиг={shift:.3e} уровень={level:.3e} отнош={shift/level:.3e}")


def t_contract():
    check("u16 = 2⁻¹¹", abs(FP.U16 - 2.0 ** -11) < 1e-18, f"{FP.U16:.6e}")
    src = (HERE / "e16s_sb5_fp16_floor.py").read_text(encoding="utf-8")
    check("артефакт подписан как диагностика", '"kind": "diagnostic_no_verdict"' in src)
    check("маркер основного скрипта на месте", 'MARKER = "SB5_FP16_FLOOR_DONE"' in src)


def _group(fn):
    FAILS.clear()
    fn()
    assert not FAILS, FAILS


def test_haar_reference():
    _group(t_haar_reference)


def test_localized_detected():
    _group(t_localized_detected)


def test_fp16_shift_direction():
    _group(t_fp16_shift_direction)


def test_contract():
    _group(t_contract)


def main() -> int:
    torch.set_num_threads(4)
    for fn in (t_haar_reference, t_localized_detected, t_fp16_shift_direction, t_contract):
        print(f"--- {fn.__name__}")
        fn()
    print(f"\nпровалено: {len(FAILS)}")
    print(MARKER if not FAILS else "FP16_GATE_FAIL: " + ", ".join(FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    raise SystemExit(main())
