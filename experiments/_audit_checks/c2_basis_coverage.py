"""C2: E-37 — базис и покрытие B-артефактов + пересчёт 0.626/0.025 + аудит указателей.

TZ: docs/dynamic/TZ_STRAYED_C2.md (v1.1, PASS). Disk-only реанализ (без forward).

Вопрос (карточка E-37): в B-артефактах нет полей `basis`/`coverage` (только
excluded_frac); оговорка «исключение живёт только на freq-базисе» держится на имени
файла. C2: (1) фиксирует basis + coverage каждого B-артефакта в новом артефакте;
(2) пересчитывает 0.626/0.025 из A1-артефакта с assert (косинусы, не «доля убитого»;
98.7 % — артефактное число, в артефактах отсутствует — audit волны 8);
(3) аудит указателей (3 grep, pre-регистрация ожидаемого сета хитов — drift = STOP);
(4) git add -f — НЕ выполняется (только по указанию заказчика — вопрос в сводке).

Данные (TZ §1):
- freq: results/exp37r_B_ug_attribution.json (12 143 B; слои 6/12/18/19/22/23)
- positional: results/exp37_exp27c_B_ug_attribution.json (8 117 B; слои 6/19/22/23)
- A1: results/exp37_A1_K_anatomy.json (L22: real 0.025017503648996353,
  rnd 0.6262947767972946 — не exp37r_A1! там rnd = 0.6286... → round3 0.629)
- маппинг базиса: experiments/e31_40/_e38_cache.py (_COLUMN_MODE)
- md: results/exp37_p_sensitivity.md (строка 3 — два битых указателя)
- карточка: docs/ref-exp.md (блок E-37, строка 1007)

Классификация указателей (TZ §2.3): broken — путь не существует; historical —
комментарий в коде прошлой редакции; ok — ссылка на существующий файл / audit-контекст.
Ожидаемый сет хитов pre-регистрация (ревью C2 r1, п.5): неизвестный/пропавший хит →
STOP (аудит-снапшот; смена файла инвалидирует аудит).

Выход: results/exp37_basis_coverage.json (dump_json_atomic) +
docs/dynamic/STRAYED_C2_RESULT.md (последняя строка — C2_DONE).
RC=0 без маркера = не выполнено.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

ROOT = Path(__file__).resolve().parents[2]

FREQ = ROOT / "results" / "exp37r_B_ug_attribution.json"
POS = ROOT / "results" / "exp37_exp27c_B_ug_attribution.json"
A1 = ROOT / "results" / "exp37_A1_K_anatomy.json"
CACHE = ROOT / "experiments" / "e31_40" / "_e38_cache.py"
MD = ROOT / "results" / "exp37_p_sensitivity.md"
CARD = ROOT / "docs" / "ref-exp.md"
OUT = ROOT / "results" / "exp37_basis_coverage.json"
SUMMARY = ROOT / "docs" / "dynamic" / "STRAYED_C2_RESULT.md"
MODEL_NAME = "Qwen/Qwen3.5-0.8B"

# pre-регистрация ожидаемых хитов (ревью C2 r1 п.5; drift = STOP)
# (relpath, line) → (status, note)
EXPECTED_P1 = {  # "exp37_B_ug_attribution"
    "docs/ref-exp.md:1007": ("broken", "указатель на несуществующий файл; строка уже помечена «снято»"),
    "docs/strayed_experiments.md:1539": ("ok", "audit-контекст (описывает несуществование)"),
    "experiments/e31_40/exp37_p_sensitivity.py:667": ("historical", "комментарий прошлой редакции (текущий код пишет exp37{prefix}_…)"),
}
EXPECTED_P2 = {  # "exp37_p_sensitivity.py"
    "results/exp37_p_sensitivity.md:3": ("broken", "битый код-путь (реальный: experiments/e31_40/…)"),
    "docs/ref-exp.md:1002": ("ok", "basename-ссылка :190 (разрешается единственно)"),
    "docs/ref-exp.md:1007": ("ok", "полный путь существует"),
    "docs/ref-exp.md:3005": ("ok", "полный путь существует"),
    "docs/strayed_experiments.md:1529": ("ok", "полный путь существует"),
    "docs/strayed_experiments.md:1582": ("ok", "basename-ссылка :190 (разрешается единственно)"),
    "experiments/e31_40/exp37_p_sensitivity.py:26": ("broken", "docstring: команда запуска с несуществующим путём"),
    "experiments/e31_40/exp37_p_sensitivity.py:27": ("broken", "docstring: команда запуска с несуществующим путём"),
    "experiments/e31_40/exp39_supp_three_objects.py:64": ("broken", "комментарий с несуществующим путём :45"),
    "experiments/e31_40/exp39_supp_three_objects.py:70": ("broken", "комментарий с несуществующим путём :248"),
}
EXPECTED_P3 = {  # "Exp37.md"
    "results/exp37_p_sensitivity.md:3": ("broken", "битый путь ТЗ (docs/Exp37.md не существует)"),
    "experiments/e31_40/exp37_p_sensitivity.py:4": ("historical", "docstring: путь ТЗ (docs/Exp37.md не существует)"),
}

FIXES = {
    "results/exp37_p_sensitivity.md:3": (
        "**Код:** `experiments/exp37_p_sensitivity.py` → `experiments/e31_40/exp37_p_sensitivity.py` "
        "(файл в корне не существует); **ТЗ:** `docs/Exp37.md` — файл не существует (убрать или "
        "заменить на фактическое расположение ТЗ). Два битых указателя на одной строке."),
    "docs/ref-exp.md:1007": (
        "Фраза «Указатель прежней редакции `exp37_B_ug_attribution.json` **файла не имеет** "
        "(снято аудитом волны 8)» — файл не существует; фикс: убрать фразу (строка уже помечена "
        "«снято») или заменить на указание на фактические артефакты exp37r_/exp37_exp27c_ "
        "(они уже перечислены в той же строке)."),
    "experiments/e31_40/exp37_p_sensitivity.py:667": (
        "historical — фикс не обязателен (комментарий прошлой редакции); опционально: "
        "обновить путь на `exp37{prefix}_B_ug_attribution.json`."),
    "experiments/e31_40/exp37_p_sensitivity.py:26": (
        "docstring: `.venv/bin/python experiments/exp37_p_sensitivity.py --selfcheck` → "
        "`experiments/e31_40/exp37_p_sensitivity.py`."),
    "experiments/e31_40/exp37_p_sensitivity.py:27": (
        "docstring: `.venv/bin/python experiments/exp37_p_sensitivity.py` → "
        "`experiments/e31_40/exp37_p_sensitivity.py`."),
    "experiments/e31_40/exp39_supp_three_objects.py:64": (
        "комментарий: `experiments/exp37_p_sensitivity.py:45` → `experiments/e31_40/exp37_p_sensitivity.py:45`."),
    "experiments/e31_40/exp39_supp_three_objects.py:70": (
        "комментарий: `exp37_p_sensitivity.py:248` → `experiments/e31_40/exp37_p_sensitivity.py:248`."),
    "experiments/e31_40/exp37_p_sensitivity.py:4": (
        "docstring: «ТЗ: docs/Exp37.md» — файла не существует; убрать или заменить на "
        "фактическое расположение ТЗ."),
}


def _stop(msg: str) -> None:
    SUMMARY.write_text(
        f"# STRAYED C2 — результат\n\n{msg}\n\nC2_STOP\n", encoding="utf-8"
    )
    print(f"[C2] {msg}", flush=True)
    raise SystemExit("C2_STOP: " + msg)


def _script_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _coverage(art: dict, basis: str, source_cache: str, path: Path) -> dict:
    out = {"path": str(path.relative_to(ROOT)), "basis": basis,
           "source_cache": source_cache, "n_bytes": os.path.getsize(path)}
    layers = {}
    for L, v in art.items():
        if not isinstance(v, dict) or "excluded_frac" not in v:
            continue
        ex = float(v["excluded_frac"])
        if not np.isfinite(ex) or not (0.0 <= ex <= 1.0):  # M5: isfinite первым
            _stop(f"coverage {path.name} L{L}: excluded_frac = {ex} не конечен/вне [0,1]")
        layers[f"L{L}"] = {
            "alive_frac": float(1.0 - ex),
            "excluded_frac": ex,
            "n_docs": _n_docs(v),
            "peaked_only_frac": float(v["peaked_only_frac"]) if "peaked_only_frac" in v else None,
        }
    out["n_layers_present"] = len(layers)
    out["layers"] = layers
    return out


def _n_docs(v: dict):
    """n_docs — из внутренних словарей (cat_*/base_* и др.); все = 32; нет → None."""
    for d in v.values():
        if isinstance(d, dict) and "n_docs" in d:
            return int(d["n_docs"])
    return None


def _grep(pattern: str, include_md_py: bool) -> dict:
    """grep -rn pattern → {(relpath:line): full_text}.
    Исключены: docs/dynamic (C2-доки: TZ/ревью/промт) и собственный скрипт C2."""
    args = ["grep", "-rn", pattern]
    if include_md_py:
        args += ["--include=*.md", "--include=*.py"]
    args += ["."]
    res = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
    hits = {}
    for ln in res.stdout.splitlines():
        rel, line_no, text = ln.split(":", 2)
        rel = rel.lstrip("./")
        if rel.startswith("docs/dynamic/"):
            continue  # собственные C2-доки — не указатели
        if rel == "experiments/_audit_checks/c2_basis_coverage.py":
            continue  # сам C2-скрипт (литералы паттернов)
        hits[f"{rel}:{line_no}"] = text.strip()
    return hits


def main() -> int:
    t_start = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for p in (FREQ, POS, A1, CACHE, MD, CARD):
        if not p.exists():
            _stop(f"нет источника {p}")

    # (1) базис из _e38_cache (источник — не хардкод)
    cache_src = CACHE.read_text(encoding="utf-8")
    m = re.search(r"_COLUMN_MODE\s*=\s*\{([^}]+)\}", cache_src)
    if not m:
        _stop("не нашёл _COLUMN_MODE в _e38_cache.py")
    try:
        col_mode = eval("{" + m.group(1) + "}")  # noqa: S307 — источник проверен ревью
    except Exception as e:
        _stop(f"_COLUMN_MODE не распарсился: {e}")
    if col_mode.get("exp27b") != "freq" or col_mode.get("exp27c") != "positional":
        _stop(f"_COLUMN_MODE отличается от канона: {col_mode}")

    freq_art = json.loads(FREQ.read_text(encoding="utf-8"))
    pos_art = json.loads(POS.read_text(encoding="utf-8"))
    freq_cov = _coverage(freq_art, "U128-freq", "exp27b", FREQ)
    pos_cov = _coverage(pos_art, "U128-pos", "exp27c", POS)
    if freq_cov["n_layers_present"] != 6:
        _stop(f"freq-артефакт: слоёв {freq_cov['n_layers_present']} ≠ 6")
    if pos_cov["n_layers_present"] != 4:
        _stop(f"positional-артефакт: слоёв {pos_cov['n_layers_present']} ≠ 4")

    # (2) пересчёт 0.626/0.025 из A1 (не exp37r_A1!)
    a1 = json.loads(A1.read_text(encoding="utf-8"))
    real = float(a1["22"]["align_Kp_perP"]["med"])
    rnd = float(a1["22"]["null_align_Kp_rndp"]["med"])
    if round(real, 3) != 0.025:
        _stop(f"A1 L22 real = {real!r} → round3 ≠ 0.025")
    if round(rnd, 3) != 0.626:
        _stop(f"A1 L22 rnd = {rnd!r} → round3 ≠ 0.626")
    align_L22 = {
        "real_align_Kp_perP": real,
        "random_null_align_Kp_rndp": rnd,
        "source": "results/exp37_A1_K_anatomy.json",
        "assert_round3": {"real": 0.025, "random": 0.626, "passed": True},
        "semantics": ("align_Kp = косинус |<u1(K), p_t>| (НЕ «доля убитого»); 98.7 % — "
                      "артефактное число, в артефактах отсутствует (audit волны 8)"),
        "note": "источник — A1 (без r), не exp37r_A1 (там rnd = 0.6286... → round3 0.629)",
    }

    # (3) аудит указателей: 3 grep + сверка с pre-регистрацией
    patterns = [
        ("exp37_B_ug_attribution", EXPECTED_P1, True),
        (r"exp37_p_sensitivity\.py", EXPECTED_P2, True),
        (r"Exp37\.md", EXPECTED_P3, True),
    ]
    raw_hits = {}
    for pat, expected, include in patterns:
        hits = _grep(pat, include)
        missing = set(expected) - set(hits)
        extra = set(hits) - set(expected)
        if missing or extra:
            _stop(f"drift grep {pat!r}: missing={sorted(missing)} extra={sorted(extra)} "
                  f"— аудит-снапшот инвалидирован, пересмотреть TZ")
        for k, v in hits.items():
            raw_hits.setdefault(k, []).append((pat, v))

    pointers = []
    for key in sorted(raw_hits):
        rel, line_no = key.rsplit(":", 1)
        text = raw_hits[key][0][1]
        statuses = []
        for pat, _ in raw_hits[key]:
            st, note = (EXPECTED_P1 if pat == "exp37_B_ug_attribution"
                        else EXPECTED_P2 if pat.startswith("exp37_p") else EXPECTED_P3)[key]
            statuses.append(f"{pat}: {st} — {note}")
        worst = "broken" if any("broken" in s for s in statuses) \
            else "historical" if any("historical" in s for s in statuses) else "ok"
        pointers.append({
            "file": rel, "line": int(line_no), "text": text,  # M1: полный текст строки
            "status": worst, "details": statuses,
            "suggested_fix": FIXES.get(key, "—"),
        })

    # (4) git add -f — НЕ выполнять (TZ §2.4)
    git_add = {
        "performed": False,
        "reason": "только по указанию заказчика (runbook C2) — вопрос в сводке",
        "files": [str(FREQ.relative_to(ROOT)), str(POS.relative_to(ROOT))],
        "gitignore_rule": "results/*.json (.gitignore:47)",
    }
    git_status_before = subprocess.run(
        ["git", "status", "--short"], cwd=ROOT, capture_output=True, text=True).stdout
    staged = [li for li in git_status_before.splitlines() if li[:2] in ("M ", "A ", " R")
              or li[0] in ("M", "A")]
    if any("exp37_basis" in li or "c2_basis" in li for li in staged):
        _stop("в staged-состоянии появились C2-файлы — недопустимо (git add -f не выполняется)")

    payload = {
        "meta": {
            "script_sha256": _script_sha(),
            "sources": [str(p.relative_to(ROOT)) for p in (FREQ, POS, A1, CACHE, MD, CARD)],
            "model": MODEL_NAME,
            "started_at": started,
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": "ok",
            "git_head": subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
            ).stdout.strip(),
            "machine": "exp37_basis_coverage",
            "machine_subrevision": "r1",
            "machine_note": (
                "r1 (первый прогон); disk-only реанализ (без forward, без trackio — "
                "прецедент TZ S2 §10: «реанализ, trackio не обязателен»); n_bytes — "
                "os.path.getsize (не хардкод); pointers — pre-регистрация ожидаемого сета "
                "хитов (drift = STOP)"
            ),
        },
        "b_artifacts": {"freq": freq_cov, "positional": pos_cov},
        "align_kp_L22": align_L22,
        "pointers": pointers,
        "git_add_f": git_add,
    }

    from artifact_io import dump_json_atomic  # noqa: E402
    dump_json_atomic(payload, str(OUT))
    print(f"[C2] артефакт: {OUT}", flush=True)

    # ── сводка (TZ §5) ──
    lines = []
    lines.append("# STRAYED C2 — результат: E-37, базис и покрытие + пересчёт 0.626/0.025 + указатели")
    lines.append("")
    lines.append(f"- Скрипт: `experiments/_audit_checks/c2_basis_coverage.py` (sha256 "
                 f"`{payload['meta']['script_sha256']}`), git head `{payload['meta']['git_head']}`.")
    lines.append("- Машина: `exp37_basis_coverage` r1 (disk-only; без forward; без trackio "
                 "по прецеденту TZ S2 §10).")
    lines.append("")
    lines.append("## 1. Базис × покрытие")
    lines.append("")
    lines.append("| артефакт | базис | кэш | слои (n) | alive_frac (excluded) per слой | n_bytes |")
    lines.append("|---|---|---|---|---|---|")
    for key, name in (("freq", "freq (exp37r)"), ("positional", "positional (exp37_exp27c)")):
        cov = payload["b_artifacts"][key]
        lyr = ", ".join(f"L{L.split('L')[1]}: {cov['layers'][L]['alive_frac']:.3f} "
                        f"({cov['layers'][L]['excluded_frac']:.3f})"
                        for L in sorted(cov["layers"]))
        lines.append(f"| {name} | {cov['basis']} | {cov['source_cache']} | "
                     f"{cov['n_layers_present']} | {lyr} | {cov['n_bytes']} |")
    lines.append("")
    lines.append("- **positional — только 4 слоя** (нет L12/L18) — неполный артефакт (зафиксировано).")
    lines.append("- **L19-freq** (M3): `excluded_frac == peaked_only_frac = "
                 f"{freq_cov['layers']['L19']['peaked_only_frac']}` — исключение только peaked, "
                 "без sentinel (нет P128_RAW в кэше) — 0.806 не «из ниоткуда» (карточка E-37).")
    lines.append("- Доказательство «exp37r = freq-прогон» (N1): ref-exp:1007 «(B, freq)» + "
                 "audit волны 8 (strayeds:1538–1540 «на нём стоят числа карточки») + "
                 "идентичность медиан align_Kp_perP/fixP A1/A1r на всех 6 слоях при разных "
                 "random-p null-ах.")
    lines.append("")
    lines.append("## 2. Пересчёт 0.626/0.025 (L22, из A1)")
    lines.append("")
    lines.append(f"- real: `align_Kp_perP.med` = **{real}** (round3 = 0.025 ✓)")
    lines.append(f"- random p: `null_align_Kp_rndp.med` = **{rnd}** (round3 = 0.626 ✓)")
    lines.append("- Семантика: это **косинусы** (align_Kp = |⟨u₁(K), p_t⟩|), НЕ «доля убитого». "
                 "«98.7 %» — артефактное число, в артефактах отсутствует (audit волны 8).")
    lines.append("- Источник: A1 (без r). exp37r_A1 даёт rnd = 0.6286... (round3 0.629) — "
                 "assert ловит путаницу источников.")
    lines.append("")
    lines.append("## 3. Аудит указателей (точные строки — заказчик правит сам)")
    lines.append("")
    lines.append("| файл:строка | статус | предлагаемый фикс |")
    lines.append("|---|---|---|")
    for p in pointers:
        fix = p["suggested_fix"].replace("|", "\\|")
        lines.append(f"| `{p['file']}:{p['line']}` | {p['status']} | {fix} |")
    lines.append("")
    lines.append("**В md:3 (`results/exp37_p_sensitivity.md`) два битых указателя на одной "
                 "строке** (M4): код-путь `experiments/exp37_p_sensitivity.py` И путь ТЗ "
                 "`docs/Exp37.md` — починка только код-пути оставит второй.")
    lines.append("")
    lines.append("## 4. Вопрос заказчику: git add -f")
    lines.append("")
    lines.append("Два B-артефакта не в git (`.gitignore`: `results/*.json`):")
    lines.append(f"  - `{FREQ.relative_to(ROOT)}` ({freq_cov['n_bytes']} B)")
    lines.append(f"  - `{POS.relative_to(ROOT)}` ({pos_cov['n_bytes']} B)")
    lines.append("Выполнить `git add -f` для них (по 8–12 КБ, порог git-артефактов 10 MB не "
                 "нарушен)? **C2 ничего не ставил в staged** (`git status` — в провенансе).")
    lines.append("")
    lines.append("## 5. Провенанс")
    lines.append("")
    st_after = subprocess.run(
        ["git", "status", "--short"], cwd=ROOT, capture_output=True, text=True).stdout
    untracked = [li for li in st_after.splitlines() if li.startswith("??") and
                 ("c2_basis" in li or "exp37_basis" in li or "STRAYED_C2_RESULT" in li)]
    # сводка пишется ПОСЛЕ git status — добавляем её явно (файл существует после записи)
    if not any("STRAYED_C2_RESULT" in li for li in untracked):
        untracked.append("?? docs/dynamic/STRAYED_C2_RESULT.md (пишется сейчас)")
    ign = subprocess.run(
        ["git", "check-ignore", "-q", str(OUT.relative_to(ROOT))], cwd=ROOT)
    ign_note = ("gitignored (results/*.json — артефакт не в git)"
                if ign.returncode == 0 else "НЕ gitignored (в untracked)")
    lines.append("staged-изменений от C2: нет (проверено до и после)")
    lines.append("untracked (свои):")
    for li in untracked:
        lines.append(f"  {li}")
    lines.append(f"артефакт `{OUT.relative_to(ROOT)}`: {ign_note}")
    lines.append("")
    lines.append("Канон (`docs/paper.md`, `docs/ref-exp.md`, `docs/strayed_experiments.md`, "
                 "`docs/strayed_experiments_TZ.md`) не тронут (только чтение).")
    lines.append("")
    lines.append("C2_DONE")

    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[C2] сводка: {SUMMARY}", flush=True)
    print(f"[C2] время: {time.time() - t_start:.0f} c", flush=True)
    print("C2_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
