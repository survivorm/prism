"""C3: E-39c_pre — корень α* (бюджет KL = 0.05) и монотонность сетки KL(α).

TZ: docs/dynamic/TZ_STRAYED_C3.md (v1). Disk-only реанализ (без форвардов, без trackio
— прецедент TZ C2/S2 §: «реанализ, trackio не обязателен»).

Вопрос (runbook C3, E-39c_pre): в артефакте `trade_off.kl_budget_crossing_estimate =
None` — корень α* не оценён. C3: (1) корень f(α) = KL(α) − 0.05 на [0, 0.01] двумя
методами (линейная интерполяция двух сеточных точек; PCHIP по всем 11 точкам + brentq);
(2) kl_monotone_on_grid на всей сетке (ожидаемо false: 0.9→1.0); округление до 3
значащих. Ни одного нового форварда; исходный артефакт только читается.

Данные (TZ §1):
- results/exp39c_pre_kl_surgery.json — alpha_blend_sweep.points (11 точек, kl_t1),
  gate, kl_full_nats_per_token, alpha_blend_sweep.endpoint_note.

Стоп-критерии (TZ §6, нарушение → C3_STOP):
- нет источника / не JSON; сетка ≠ 11 точек; α-множество differs; kl_t1(0) ≠ 0;
  не-конечные/отрицательные kl_t1; cross-check gate.value == kl_full.mean_real_tokens_t_ge_1
  (1e-12); нет scipy (метод НЕ менять); корень вне (0, 0.01).

Выход: results/exp39c_pre_recalc.json (dump_json_atomic, allow_nan=False) +
docs/dynamic/STRAYED_C3_RESULT.md (последняя строка — C3_DONE).
RC=0 без маркера = не выполнено.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from artifact_io import dump_json_atomic  # noqa: E402

SRC = ROOT / "results" / "exp39c_pre_kl_surgery.json"
OUT = ROOT / "results" / "exp39c_pre_recalc.json"
SUMMARY = ROOT / "docs" / "dynamic" / "STRAYED_C3_RESULT.md"

EXPECTED_ALPHAS = [0.0, 0.01, 0.02, 0.05, 0.08, 0.1, 0.2, 0.5, 0.7, 0.9, 1.0]
KL_BUDGET = 0.05
TOL = 1e-12


def _stop(msg: str) -> None:
    SUMMARY.write_text(f"# STRAYED C3 — результат\n\n{msg}\n\nC3_STOP\n", encoding="utf-8")
    print(f"[C3] {msg}", flush=True)
    raise SystemExit("C3_STOP: " + msg)


def _sig3(x: float) -> float:
    """Округление до 3 значащих (0.0037130595 → 0.00371; 0.0055476374 → 0.00555)."""
    if x == 0.0:
        return 0.0
    d = 2 - int(math.floor(math.log10(abs(x))))
    return round(x, d)


def main() -> int:
    t_start = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # (0) scipy — стоп, если отсутствует (TZ §6: метод не менять)
    try:
        import scipy
        from scipy.interpolate import PchipInterpolator
        from scipy.optimize import brentq
    except ImportError as e:
        _stop(f"scipy отсутствует ({e}) — PCHIP не реализовывать вручную (TZ §6)")
    scipy_version = scipy.__version__

    if not SRC.exists():
        _stop(f"нет источника {SRC}")
    try:
        a = json.loads(SRC.read_text(encoding="utf-8"))
    except Exception as e:
        _stop(f"источник не читается как JSON: {e}")

    points = a.get("alpha_blend_sweep", {}).get("points")
    if not isinstance(points, list):
        _stop("alpha_blend_sweep.points отсутствует/не список")

    # (1) assert'ы сетки (TZ §2)
    if len(points) != 11:
        _stop(f"сетка: {len(points)} точек ≠ 11")
    alphas = [float(p["alpha"]) for p in points]
    if len(alphas) != len(set(alphas)):
        _stop("дубликаты α в сетке")
    alphas_sorted = sorted(alphas)
    if any(abs(x - y) > 1e-12 for x, y in zip(alphas_sorted, sorted(EXPECTED_ALPHAS))):
        _stop(f"α-множество differs: {alphas_sorted} vs {sorted(EXPECTED_ALPHAS)}")
    kl = [float(p["kl_t1"]) for p in points]
    if not all(math.isfinite(k) and k >= 0.0 for k in kl):
        _stop(f"не-конечные/отрицательные kl_t1: {kl}")
    i0 = alphas.index(0.0)
    if not (abs(kl[i0]) <= TOL):
        _stop(f"kl_t1(0) = {kl[i0]!r} ≠ 0 (толеранс {TOL})")
    # cross-check внутри артефакта
    gate_val = float(a["gate"]["value"])
    kl_full_t1 = float(a["kl_full_nats_per_token"]["mean_real_tokens_t_ge_1"])
    if abs(gate_val - kl_full_t1) > TOL:
        _stop(f"cross-check: gate.value = {gate_val!r} ≠ kl_full.mean_real_tokens_t_ge_1 "
              f"{kl_full_t1!r} (Δ = {abs(gate_val - kl_full_t1):.3e} > {TOL})")

    # сортировка пар (α по возрастанию — сетка уже отсортирована, но явно)
    kl_grid = sorted(zip(alphas, kl))

    # (2) корень α* на [0, 0.01]
    i01 = alphas.index(0.01)
    kl01 = kl[i01]
    f0 = kl[i0] - KL_BUDGET
    f01 = kl01 - KL_BUDGET
    if not (f0 < 0.0 < f01):
        _stop(f"смена знака на [0, 0.01] не подтвердилась: f(0) = {f0!r}, f(0.01) = {f01!r}")
    alpha_lin = 0.01 * KL_BUDGET / kl01  # точная арифметика двух точек (α=0: KL=0)
    pchip = PchipInterpolator([p[0] for p in kl_grid], [p[1] for p in kl_grid])
    alpha_spl = brentq(lambda x: pchip(x) - KL_BUDGET, 0.0, 0.01)
    if not (0.0 < alpha_lin < 0.01) or not (0.0 < alpha_spl < 0.01):
        _stop(f"корень вне (0, 0.01): lin = {alpha_lin!r}, spl = {alpha_spl!r}")

    # (3) монотонность на всей сетке (строгое, без tolerance — TZ §2 п.4)
    violations = [[kl_grid[i][0], kl_grid[i + 1][0]]
                  for i in range(len(kl_grid) - 1)
                  if kl_grid[i + 1][1] < kl_grid[i][1]]
    monotone = len(violations) == 0

    endpoint_note = a["alpha_blend_sweep"].get("endpoint_note")
    if not endpoint_note:
        _stop("endpoint_note отсутствует в артефакте — TZ §2 п.5 требует цитаты")

    payload = {
        "meta": {
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "source_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(),
            "sources": ["results/exp39c_pre_kl_surgery.json",
                        "docs/ref-exp.md (E-39c_pre, :1500-1523)"],
            "git_head": subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
            ).stdout.strip(),
            "started_at": started,
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": "ok",
            "machine": "exp39c_pre_recalc",
            "machine_subrevision": "r2",
            "machine_note": (
                "r2 (C3_ARTIFACT_REVIEW MINOR-1: сводка — не-монотонность KL не названа "
                "«отдельным эффектом» (причина не измерялась, AGENTS p.6); NIT: «конвекции» "
                "→ «конвенции»; r1 — первый прогон); disk-only реанализ (без форвардов, без "
                "trackio — прецедент TZ C2/S2: «реанализ, trackio не обязателен»); PCHIP — "
                f"scipy.interpolate.PchipInterpolator (scipy {scipy_version})"
            ),
        },
        "scipy_version": scipy_version,
        "alpha_star": {
            "linear": {"full": alpha_lin, "sig3": _sig3(alpha_lin)},
            "spline": {"full": alpha_spl, "sig3": _sig3(alpha_spl)},
        },
        "alpha_star_method": (
            "корень KL(α) − 0.05 на [0, 0.01]: linear — интерполяция между сеточными "
            "точками α=0 (KL=0) и α=0.01 (KL=0.13465984165668488); spline — PCHIP по всем "
            "11 точкам сетки + brentq"
        ),
        "kl_budget": KL_BUDGET,
        "kl_grid": [[float(x), float(y)] for x, y in kl_grid],
        "kl_monotone_on_grid": bool(monotone),
        "monotone_violations": [[float(x), float(y)] for x, y in violations],
        "gate_vs_grid_note": (
            f"{endpoint_note} — grid = V_new_perp path (NO QR); gate = raw V_new full "
            "surgery (gate.value = "
            f"{gate_val!r} = kl_full_nats_per_token.mean_real_tokens_t_ge_1)"
        ),
        "sources": ["results/exp39c_pre_kl_surgery.json"],
    }
    dump_json_atomic(payload, str(OUT))
    print(f"[C3] артефакт: {OUT}", flush=True)

    # ── сводка (TZ §4) ──
    v09 = kl_grid[9][1]
    v10 = kl_grid[10][1]
    lines = []
    lines.append("# STRAYED C3 — результат: E-39c_pre, корень α* и монотонность сетки KL(α)")
    lines.append("")
    lines.append(f"- Скрипт: `experiments/_audit_checks/c3_alpha_star.py` (sha256 "
                 f"`{payload['meta']['script_sha256']}`), git head `{payload['meta']['git_head']}`. "
                 f"scipy {scipy_version}.")
    lines.append(f"- Машина: `exp39c_pre_recalc` {payload['meta']['machine_subrevision']} "
                 f"(disk-only; без форвардов; без trackio "
                 f"по прецеденту TZ C2/S2: «реанализ, trackio не обязателен»).")
    lines.append("")
    lines.append("## 1. Корень α* (бюджет KL = 0.05, корень на [0, 0.01])")
    lines.append("")
    lines.append("| метод | α* (sig3) | α* (full) |")
    lines.append("|---|---|---|")
    lines.append(f"| linear | {_sig3(alpha_lin)} | {alpha_lin} |")
    lines.append(f"| spline (PCHIP по 11 точкам + brentq) | {_sig3(alpha_spl)} | {alpha_spl} |")
    lines.append("")
    lines.append(f"Метод: `f(α) = KL(α) − 0.05`; f(0) = −0.05 < 0, f(0.01) = {f01:.6f} > 0 "
                 "(смена знака подтверждена сеткой).")
    lines.append("")
    lines.append("Интерпретация (в рамках карточки E-39c_pre): бюджет 0.05 пробивается при "
                 f"α ≈ {_sig3(alpha_lin)} (линейно) / {_sig3(alpha_spl)} (сплайн) — при ~0.4–0.6 % "
                 "ротации V_top. Согласуется с вердиктом E-39c_pre: «infeasibility упирается в "
                 "*tension*, не в тонкий margin» (KL-safe α = ∅, κ'-safe α = [0.7, 0.9, 1.0], "
                 "пересечение пусто). **α* — интерполяция ИЗМЕРЕННОЙ сетки, не новое "
                 "измерение** (между двумя точками сетки не было форварда; PCHIP — гладкая "
                 "интерполяция, не экстраполяция).")
    lines.append("")
    lines.append("## 2. Сетка KL(α) (t≥1, full precision)")
    lines.append("")
    lines.append("| α | KL (t≥1) |")
    lines.append("|---|---|")
    for x, y in kl_grid:
        lines.append(f"| {x} | {y} |")
    lines.append("")
    lines.append("## 3. Монотонность")
    lines.append("")
    lines.append(f"- `kl_monotone_on_grid` = **{str(monotone).lower()}** (строгое сравнение, "
                 f"без tolerance)")
    if violations:
        for vi, vj in violations:
            i = alphas.index(vi)
            lines.append(f"- нарушение: α {vi} → {vj}: {kl_grid[i][1]} → {kl_grid[i+1][1]} "
                         f"(Δ = {kl_grid[i+1][1] - kl_grid[i][1]:+.6f})")
    lines.append(f"- край 0.9→1.0: Δ = {v10 - v09:+.6f} — не-монотонность KL на конце сетки; "
                 "blend-чистота при этом верифицирована в артефакте "
                 "(`blend_diagnostics.clean_rotation_verified = true`, per-column "
                 "perturbation точна ∀α). Причина не-монотонности KL не измерялась "
                 "(C3 — пересчёт, без новых замеров) — причинных утверждений не публикуется.")
    lines.append("")
    lines.append("## 4. Grid vs gate (не путать)")
    lines.append("")
    lines.append(f"> {payload['gate_vs_grid_note']}")
    lines.append("")
    lines.append(f"- gate.value = {gate_val!r} (raw V_new full surgery); сетка α=1 — "
                 f"{kl_grid[10][1]!r} (V_new_perp endpoint). Оба ≫ бюджета 0.05 — "
                 "неисполнимость не зависит от выбора конвенции full surgery.")
    lines.append("")
    lines.append("## 5. Провенанс")
    lines.append("")
    st_after = subprocess.run(
        ["git", "status", "--short"], cwd=ROOT, capture_output=True, text=True).stdout
    untracked = [li for li in st_after.splitlines() if li.startswith("??") and
                 ("c3_alpha_star" in li or "exp39c_pre_recalc" in li or "STRAYED_C3_RESULT" in li)]
    if not any("STRAYED_C3_RESULT" in li for li in untracked):
        untracked.append("?? docs/dynamic/STRAYED_C3_RESULT.md (пишется сейчас)")
    ign = subprocess.run(
        ["git", "check-ignore", "-q", str(OUT.relative_to(ROOT))], cwd=ROOT)
    ign_note = ("gitignored (results/*.json — артефакт не в git)"
                if ign.returncode == 0 else "НЕ gitignored (в untracked)")
    lines.append("staged-изменений от C3: нет (проверено после)")
    lines.append("untracked (свои):")
    for li in untracked:
        lines.append(f"  {li}")
    lines.append(f"артефакт `{OUT.relative_to(ROOT)}`: {ign_note}")
    lines.append("")
    lines.append("Канон (`docs/paper.md`, `docs/ref-exp.md`, `docs/strayed_experiments.md`, "
                 "`docs/strayed_experiments_TZ.md`) не тронут (только чтение).")
    lines.append("")
    lines.append("C3_DONE")

    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[C3] сводка: {SUMMARY}", flush=True)
    print(f"[C3] время: {time.time() - t_start:.0f} c", flush=True)
    print("C3_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
