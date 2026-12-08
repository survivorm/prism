#!/usr/bin/env python
"""phi_report.py — локальный агрегатор стадий конвейера phi (без GPU, без сети).

Читает results/kaggle_out/phi-s*/results/theory_phi/s*.json (что успело скачаться),
печатает сводку по каждой стадии и пишет docs/dynamic/PHI_STAGES_REPORT.md.
Ничего не интерпретирует сверх чисел: это сборочный лист для ручного разбора.

Использование: .venv/bin/python tools/phi_report.py [--md PATH]
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "results", "kaggle_out")
STAGES = ["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11"]
TITLES = {
    "s1": "S1 масштаб/dtype/семейство", "s2": "S2 окно внимания и позиция",
    "s3": "S3 субслой/локальность/главные компоненты", "s4": "S4 структура текста и периоды",
    "s5": "S5 корпус 96 доков (док-уровень)", "s6": "S6 свой текст и длина окна",
    "s7": "S7 колено кривой span (мелкая сетка 1..24)",
    "s8": "S8 длина окна: эффект или артефакт оценщика", "s9": "S9 немонотонность PC-абляции",
    "s10": "S10 конус несёт вязкость?",
    "s11": "S11 «важные» токены против «близких» (равное число видимых)",
}


def load(stage):
    p = os.path.join(BASE, f"phi-{stage}", "results", "theory_phi", f"{stage}.json")
    if not os.path.exists(p):
        return None, p
    try:
        return json.load(open(p)), p
    except Exception as e:
        return {"_broken": f"{type(e).__name__}: {e}"}, p


def fnum(x, w=6, p=3):
    if x is None:
        return " " * (w - 2) + "--"
    if isinstance(x, bool):
        return f"{str(x):>{w}}"
    try:
        return f"{x:>{w}.{p}f}"
    except Exception:
        return f"{str(x):>{w}}"


def sec_s1(d, L):
    L.append("## S1 — масштаб, семейство, dtype\n")
    L.append("| модель | параметров, M | слоёв | phi(mid) | shuffle | rand-пол | tok-корр | контроль |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    rows = []
    for k, r in (d.get("models") or {}).items():
        rows.append((r.get("n_params", 0), k, r))
    for _, k, r in sorted(rows):
        L.append(f"| {k} | {r.get('n_params', 0)/1e6:.1f} | {r.get('n_layers')} | {fnum(r.get('phi_mid'))} | "
                 f"{fnum(r.get('shuf_mid'))} | {fnum(r.get('rand_mid'))} | {fnum(r.get('tok_matched'),6,2)} | "
                 f"{fnum(r.get('tok_mismatch'),6,2)} |")
    bf = [(r["n_params"], r.get("phi_mid")) for r in (d.get("models") or {}).values()
          if r.get("dtype") == "bf16" and r.get("phi_mid")]
    if len(bf) >= 4:
        import math
        xs = [math.log10(a) for a, _ in bf]
        ys = [b for _, b in bf]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
        den = math.sqrt(sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys))
        L.append(f"\ncorr(log параметров, phi) = **{num/den:+.2f}** при n={len(bf)} "
                 f"(phi от {min(ys):.3f} до {max(ys):.3f}).\n")
    dts = {}
    for k, r in (d.get("models") or {}).items():
        b, _, t = k.partition("@")
        dts.setdefault(b, {})[t] = r.get("phi_mid")
    pair = [(b, v) for b, v in dts.items() if len(v) == 2 and None not in v.values()]
    if pair:
        L.append("| dtype-контроль | bf16 | fp32 | Δ |\n| --- | --- | --- | --- |")
        for b, v in pair:
            L.append(f"| {b} | {v['bf16']:.4f} | {v['fp32']:.4f} | {v['fp32']-v['bf16']:+.4f} |")
        L.append("")


def sec_s2(d, L):
    L.append("## S2 — окно внимания и позиционные ручки\n")
    # span живёт per-model (d["models"][name]["span"]), не на топ-уровне
    all_spans = set()
    for r in (d.get("models") or {}).values():
        all_spans.update((r.get("span") or {}).keys())
    spans = sorted(all_spans, key=lambda k: (k != "None", int(k) if k != "None" else 0))
    L.append("| модель | " + " | ".join(f"span {k}" for k in spans) + " |")
    L.append("| --- | " + " | ".join("---" for _ in spans) + " |")
    for name, r in (d.get("models") or {}).items():
        sp = r.get("span") or {}
        L.append(f"| {name} | " + " | ".join(fnum((sp.get(k) or {}).get("text")) for k in spans) + " |")
    L.append("\nПозиционные ручки (текст / перемешанный текст):\n")
    modes = ["arange", "zeros", "reverse", "random", "offset1000"]
    L.append("| модель | " + " | ".join(modes) + " |  | " + " | ".join(modes) + " |")
    L.append("| --- | " + " | ".join("---" for _ in modes) + " |  | " + " | ".join("---" for _ in modes) + " |")
    for name, r in (d.get("models") or {}).items():
        pos = r.get("pos") or {}
        sh = pos.get("_on_shuf") or {}
        L.append(f"| {name} | " + " | ".join(fnum(pos.get(m)) for m in modes) + " |  | "
                 + " | ".join(fnum(sh.get(m)) for m in modes) + " |")
    L.append("")


def sec_s3(d, L):
    L.append("## S3 — субслой, локальность внимания, главные компоненты\n")
    L.append("| модель | corr(локальность, phi) | phi_resid(mid) | phi_attn | phi_mlp | share_attn | share_mlp | PC-абляция k=0/1/3/8/32 |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, r in (d.get("models") or {}).items():
        mid = str((r.get("n_layers") or 2) // 2)
        lay = (r.get("layers") or {}).get(mid, {})
        pcm = (r.get("pc") or {}).get("mid", {})
        cl = r.get("corr_locality_phi")
        L.append(f"| {name} | {fnum(cl[0] if isinstance(cl, list) else cl, 7, 2)} | {fnum(lay.get('phi_resid'))} | "
                 f"{fnum(lay.get('phi_attn'))} | {fnum(lay.get('phi_mlp'))} | {fnum(lay.get('share_attn'),6,2)} | "
                 f"{fnum(lay.get('share_mlp'),6,2)} | " + "/".join(fnum(pcm.get(str(k)),5) for k in
                                                                  (0, 1, 3, 8, 32)) + " |")
    L.append("")


def sec_s4(d, L):
    L.append("## S4 — структура текста (лестница разрушения) и сетка периодов\n")
    order = ["real"] + [f"chunk{c}" for c in (256, 128, 64, 32, 16, 8, 4, 2, 1)] + ["markov2", "markov1", "unigram"]
    L.append("| модель | " + " | ".join(order) + " |")
    L.append("| --- | " + " | ".join("---" for _ in order) + " |")
    for name, r in (d.get("models") or {}).items():
        v = r.get("variants") or {}
        L.append(f"| {name} | " + " | ".join(fnum((v.get(k) or {}).get("phi")) for k in order) + " |")
    L.append("\nПериоды (мотив длины k повторён) и языки:\n")
    per = ["2", "3", "4", "5", "8", "16", "32"]
    L.append("| модель | " + " | ".join(f"k={k}" for k in per) + " | ru | zh | code | json |")
    L.append("| --- | " + " | ".join("---" for _ in per) + " | --- | --- | --- | --- |")
    for name, r in (d.get("models") or {}).items():
        ps = r.get("periods") or {}
        lg = r.get("langs") or {}
        L.append(f"| {name} | " + " | ".join(fnum((ps.get(k) or {}).get("phi")) for k in per) + " | "
                 + " | ".join(fnum((lg.get(k) or {}).get("phi")) for k in ("ru_prose", "zh_prose", "code_py", "json_rows")) + " |")
    L.append("")


def sec_s5(d, L):
    L.append("## S5 — док-уровень на корпусе (n = 96)\n")
    co = d.get("corpus") or {}
    L.append(f"Источник корпуса: `{co.get('source')}`, доков {co.get('n_docs')}.\n")
    L.append("| модель | n | phi(mid) | crit abs(r) | phi~ce | phi~ent | phi~len | phi~parity | phi~emb_cos | phi~rep1 |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, r in (d.get("models") or {}).items():
        c = r.get("corrs") or {}

        def rr(k):
            v = c.get(k) or {}
            return fnum(v.get("r"), 6, 2)
        L.append(f"| {name} | {r.get('n_docs')} | {fnum(r.get('phi_mid_all'))} | {fnum(r.get('crit_r'),6,2)} | "
                 f"{rr('phi~ce')} | {rr('phi~ent')} | {rr('phi~len')} | {rr('phi~parity')} | "
                 f"{rr('phi~emb_cos')} | {rr('phi~rep1')} |")
    L.append("")


def sec_s6(d, L):
    L.append("## S6 — свой текст и длина окна\n")
    L.append("| модель | phi на своём тексте | его shuffle | phi на чужом | длины 320/1024/2048 |")
    L.append("| --- | --- | --- | --- | --- |")
    for name, r in (d.get("models") or {}).items():
        ln = r.get("length") or {}
        L.append(f"| {name} | {fnum(r.get('gen_phi'))} | {fnum(r.get('gen_shuf'))} | {fnum(r.get('corpus_phi'))} | "
                 + " / ".join(fnum((ln.get(k) or {}).get("phi"), 5) for k in ("320", "1024", "2048")) + " |")
    L.append("")


def _docstat(r, key, sub=None):
    """Медиана + std по докам из артефакта (per-doc данные есть во всех стадиях)."""
    import numpy as np
    xs = []
    for dd in (r.get("docs") or {}).values():
        v = dd
        if sub:
            v = (dd.get(sub) or {}) if isinstance(dd, dict) else None
        if isinstance(v, dict):
            v = v.get(key)
        elif not sub:
            v = dd.get(key) if isinstance(dd, dict) else None
        if isinstance(v, (int, float)):
            xs.append(float(v))
    if len(xs) < 2:
        return None, None, len(xs)
    return float(np.median(xs)), float(np.std(xs, ddof=1)), len(xs)


def sec_s7(d, L):
    L.append("## S7 — колено кривой span (текст-only, mid-слой, span 1..24)\n")
    L.append("Колонки: φ по span; **knee** = минимальный span, при котором φ ≥ 0.9·max(φ).\n")
    L.append("**Осторожно с точностью:** разброс φ по докам на самом колене — 0.08..0.17 (см. столбец `±`), "
             "поэтому разница «колено vs пик» внутри шума: у gpt2 зазор 0.0150, у SmolLM2 0.0312, "
             "**у opt колено совпадает с пиком (зазор 0.0000)**. Надёжно только то, что span=1 роняет φ "
             "и что после span 8..10 φ падает (парный по докам t: gpt2 −5.5, SmolLM2 −2.0, opt −6.4). "
             "Абсолютное значение knee (2 vs 3) не установлено: у opt knee скачет 2↔3 при смене порога 0.85→0.90.\n")
    L.append("| модель | " + " | ".join(str(s) for s in [1,2,3,4,5,6,8,10,12,16,24]) + " | knee | max | knee ±“std по докам” |")
    L.append("| --- | " + " | ".join("---" for _ in range(11)) + " | --- | --- | --- |")
    for name, r in (d.get("models") or {}).items():
        span = r.get("span") or {}
        vals = {int(k): (v if isinstance(v, (int, float)) else (v or {}).get("phi"))
                for k, v in span.items()}
        vals = {k: v for k, v in vals.items() if isinstance(v, (int, float))}
        mx = max(vals.values()) if vals else None
        knee = None
        for s in sorted(vals):
            if mx and vals[s] >= 0.9 * mx:
                knee = s
                break
        cells = [fnum(vals.get(s)) for s in [1,2,3,4,5,6,8,10,12,16,24]]
        kmed, kstd, kn = (None, None, 0) if knee is None else _docstat(r, str(knee), sub="span")
        kstr = f"{fnum(kmed)}±{fnum(kstd)} (n={kn})" if kstd is not None else "--"
        L.append(f"| {name} | " + " | ".join(cells) + f" | {knee if knee else '--'} | {fnum(mx,5)} | {kstr} |")
    L.append("")


def sec_s8(d, L):
    L.append("## S8 — длина окна: эффект или артефакт оценщика (1 forward, gutenberg)\n")
    L.append("PREFIX = φ на префиксе длины n (тот же тест, что S6). WINDOWS = φ на неперекрывающихся 320-окнах. FULL = φ на всём.\n")
    L.append("**Мощность (исправлено после ревью):** отношение «размах/std» НЕ является σ-статистикой — "
             "у чистого шума E[range/std] ≈ 2.23 (k=4) и 2.47 (k=5), т.е. значения 1.3–2.2 — это нулевая "
             "гипотеза, а не доказательство. Корректный тест лежит в том же артефакте: `full − mean(окна)` — "
             "эффект длины при ФИКСИРОВАННОМ контенте (окна одной длины 320). Если он ~0, то тренд по "
             "префиксам объясняется порядком контента, а не длиной.\n")
    L.append("| модель | 128 | 256 | 512 | 1024 | 2048 | full | окна 320 (позиции) | std окон | размах префиксов / std | full − mean(окна) |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, r in (d.get("models") or {}).items():
        pref = r.get("prefixes") or {}
        full = (r.get("full") or {}).get("phi")
        wins = r.get("windows") or {}
        wv = [v["phi"] for v in wins.values() if isinstance(v.get("phi"), (int, float))]
        pv = [v["phi"] for v in pref.values() if isinstance(v.get("phi"), (int, float))]
        win_str = ", ".join(f"{k}:{v['phi']:.3f}" for k, v in wins.items() if v.get("phi") is not None) or "--"
        if len(wv) > 1 and len(pv) > 1:
            import numpy as _np
            sd = float(_np.std(wv, ddof=1))
            rng = max(pv) - min(pv)
            sig = f"{rng:.3f} / {sd:.3f} = {rng / max(sd, 1e-9):.2f} (шум≈2.2)"
            sds = f"{sd:.3f}"
        else:
            sig, sds = "--", "--"
        fvw = (full - float(sum(wv) / len(wv))) if (isinstance(full, (int, float)) and wv) else None
        # N7: у gpt2 full буквально равен префиксу 1024 (кламп под n_positions) — помечаем
        clamped = (pref.get("2048") is None) and (full is not None)
        cell_full = fnum(full, 5) + (" (clamped)" if clamped else "")
        L.append(f"| {name} | " + " | ".join(fnum((pref.get(str(n)) or {}).get("phi")) for n in (128, 256, 512, 1024, 2048))
                 + f" | {cell_full} | {win_str} | {sds} | {sig} | {fnum(fvw,5)} |")
    L.append("")


def sec_s9(d, L):
    L.append("## S9 — немонотонность PC-абляции: тип позиций или размер (mid-слой)\n")
    L.append("Колонки: φ при снятии топ-k главных компонент. **рост** = φ выше при k=3, чем при k=0/1 (немонотонность).\n")
    L.append("| модель | k0 | k1 | k3 | k8 | k32 | рост k1->k3 |")
    L.append("| --- | --- | --- | --- | --- | --- | --- |")
    for name, r in (d.get("models") or {}).items():
        pc = r.get("pc") or {}
        ks = ["0", "1", "3", "8", "32"]
        vals = [pc.get(k) for k in ks]
        growth = "да" if (vals[1] is not None and vals[2] is not None and vals[2] > vals[1] + 0.01) else "нет"
        L.append(f"| {name} | " + " | ".join(fnum(v) for v in vals) + f" | {growth} |")
    L.append("")


def sec_s10(d, L):
    L.append("## S10 — конус (среднее направление) несёт вязкость?\n")
    L.append("phi_base = φ(H). phi_decone = φ после вычитания ТОЛЬКО среднего направления (конуса). phi_de32 = φ после снятия топ-32 PC (контроль S3). "
             "|align| = |cos(m,v1)| (знак у v1 произволен — SVD; в таблице модуль), cone = средний cos(H_t,m), var_pc1 = доля дисперсии в топ-PC.\n")
    L.append("**Надёжность столбцов (само-аудит):** `phi_base` и `phi_de32` воспроизводятся в fp32 с точностью 1 шага сетки (0.0025); "
             "`phi_decone` — операция вычитания доминирующей компоненты (катастрофическое сокращение): у отдельных доков bf16-vs-fp32 расходится до 0.08, "
             "а МЕДИАНА сдвигается на 0.0175 между режимами → количественно цитировать как `|Δ| ≤ 0.02, знак decone ≥ base`, не как «−0.005±0.008».\n"
             "**Важно про чтение:** `phi_decone` снимает НЕ PC1, а направление среднего m; реально снятая доля дисперсии PC1 = cos²θ "
             "(0.48–0.89, см. столбец) — у трёх из пяти моделей остаётся ~половина. Поэтому вывод «конус не несёт φ» держится не на этой ветке, "
             "а на (1) синтетической калибровке (`results/local_probe/synth_power.json`: при φ_base реального уровня конусная вязкость дала бы Δ 0.06–0.17, "
             "наблюдается ≤0.014) и (2) ACF1 амплитуды PC1 (0.001–0.010 — белая; измерено на gpt2, 8 доков, `s10b_probe.json`).\n")
    L.append("| модель | phi_base | phi_decone | phi_de32 | |align| | cone | var_pc1 | cos²θ (доля PC1, снимаемая decone) | Δ(база−деконус) med±std | n |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, r in (d.get("models") or {}).items():
        m = r.get("med") or {}
        pb, pd, p32 = m.get("phi_base"), m.get("phi_decone"), m.get("phi_de32")
        drop = (pb - pd) if (pb is not None and pd is not None) else None
        dm, ds, dn = _docstat(r, "phi_base")
        # per-doc Δ = base - decone
        deltas = []
        for dd in (r.get("docs") or {}).values():
            a, b = dd.get("phi_base"), dd.get("phi_decone")
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                deltas.append(a - b)
        if len(deltas) > 1:
            import numpy as _np
            dstr = f"{_np.median(deltas):+.3f}±{_np.std(deltas, ddof=1):.3f}"
        else:
            dstr = fnum(drop, 5)
        al = m.get("alignment")
        al = abs(al) if isinstance(al, (int, float)) else None
        cs2 = (m.get("alignment") ** 2) if isinstance(m.get("alignment"), (int, float)) else None
        L.append(f"| {name} | {fnum(pb,5)} | {fnum(pd,5)} | {fnum(p32,5)} | {fnum(al,4)} "
                 f"| {fnum(m.get('cone'),4)} | {fnum(m.get('var_top_pc'),4)} | {fnum(cs2,3)} | {dstr} | {dn} |")
    L.append("\nЕсли phi_decone >> падает к полу (~0.02-0.05) -> конус несёт вязкость; если phi_decone ~ phi_base -> вязкость в остатке (не в конусе).\n")


def sec_s11(d, L):
    """S11: плечи отбора по вниманию против окна/случайного при равном k.

    Числа — из артефакта стадии; вердикт — из results/local_probe/s11_analysis.json
    (машина вердикта tools/phi_s11_analysis.py, написана до данных).
    """
    L.append("## S11 — «важные» токены против «близких» при равном числе видимых\n")
    L.append("Вопрос: вязкость требует БЛИЗКИХ токенов или ИНФОРМАТИВНЫХ (числа, не расстояния)? "
             "Полный причинный диапазон, видимыми оставлены k токенов: `topk_nosink`/`topk_all`/`topk_mid`/`topk_avg2` — "
             "по весу внимания (sink = токен 0 включён/исключён), `win` — k ближайших (реплика S7), "
             "`rand` — k случайных, `shufrows` — top-k по карте ДРУГОЙ строки (null по содержанию). "
             "`overlap` = доля общих ключей с окном по строкам i≥18; `dist` = медиана |i-j| выбранных ключей.\n")
    ks = ["1", "2", "4", "8"]
    arms = ["win", "rand", "shufrows", "topk_all", "topk_nosink", "topk_mid", "topk_avg2"]
    L.append("| модель | плечо | " + " | ".join(f"k={k}" for k in ks)
             + " | dist@k4 | overlap с win@k4 | junk@k4 |")
    L.append("| --- | --- | " + " | ".join("---" for _ in ks) + " | --- | --- | --- |")
    for name, m in (d.get("models") or {}).items():
        am = m.get("arms_med") or {}
        for arm in arms:
            row = (am.get(arm) or {})
            L.append(f"| {name} | `{arm}` | " + " | ".join(fnum(row.get(k), 5) for k in ks)
                     + f" | {fnum((m.get('dist_sel') or {}).get(arm, {}).get('4'), 4)}"
                     + f" | {fnum((m.get('overlap') or {}).get(arm, {}).get('4'), 4)}"
                     + f" | {fnum((m.get('junk_share') or {}).get(arm, {}).get('4'), 4)} |")
        dd = m.get("desc") or {}
        fp = m.get("fp32") or {}
        L.append(f"| _{name}_ | _base φ={fnum((m.get('base') or {}).get('phi'), 5)}; "
                 f"mid={m.get('mid_layer')}; sink_share(all)={fnum(dd.get('sink_share_all'), 4)}; "
                 f"top1=sink у {fnum(dd.get('top1_sink_frac_all'), 4)} строк; "
                 f"win1swap φ={fnum(m.get('win1swap_phi'), 5)}; rand2 φ={fnum(m.get('rand2_phi'), 5)}; "
                 f"fp32-сдвиг контраста={fnum(fp.get('shift_topk_nosink'), 4)}/{fnum(fp.get('shift_topk_all'), 4)}_ "
                 "| | | | | | | | |")
    ap = os.path.join(ROOT, "results", "local_probe", "s11_analysis.json")
    if os.path.exists(ap):
        a = json.load(open(ap))
        L.append(f"\n**Вердикт машины** (`tools/phi_s11_analysis.py`, k=4, единица — документ, "
                 f"гейт = медиана Δ≥{a['rule']['threshold_delta']} и знак {int(a['rule']['sign_req']*8)}/8): "
                 f"**{a.get('verdict_total')}**\n")
        for name, r in (a.get("models") or {}).items():
            c = (r.get("contrasts") or {})
            ns, al = c.get("topk_nosink") or {}, c.get("topk_all") or {}
            gl = " ".join(f"{k}={v['ok']}" for k, v in (r.get("gates") or {}).items())
            L.append(f"- `{name}`: {r.get('verdict')} — Δ(nosink−win)={fnum(ns.get('median_delta'), 6)} "
                     f"(знак {ns.get('frac_pos', 0):.0%}, t={fnum(ns.get('t'), 5, 2)} описательно), "
                     f"Δ(all−win)={fnum(al.get('median_delta'), 6)}; гейты: {gl}")
    else:
        L.append("\n_Машина вердикта не запускалась: нет `results/local_probe/s11_analysis.json`._\n")


SEC = {"s1": sec_s1, "s2": sec_s2, "s3": sec_s3, "s4": sec_s4, "s5": sec_s5, "s6": sec_s6,
       "s7": sec_s7, "s8": sec_s8, "s9": sec_s9, "s10": sec_s10, "s11": sec_s11}


def main():
    md_path = os.path.join(ROOT, "docs", "dynamic", "PHI_STAGES_REPORT.md")
    if "--md" in sys.argv:
        md_path = sys.argv[sys.argv.index("--md") + 1]
    L = ["# Конвейер phi: сводка стадий (сгенерировано tools/phi_report.py)\n",
         "Числа — только из артефактов `results/kaggle_out/phi-s*/…/s*.json`; отсутствующая стадия "
         "означает, что прогон до неё не дошёл.\n"]
    found = []
    for st in STAGES:
        d, p = load(st)
        print(f"=== {st}: {TITLES[st]} — " + ("нет артефакта" if d is None else
                                             (f"ОШИБКА ЧТЕНИЯ {d['_broken']}" if "_broken" in d else "есть")))
        if d is None or "_broken" in d:
            L.append(f"## {TITLES[st]}\n\nСтадия отсутствует ({p}).\n")
            continue
        found.append(st)
        print(f"    duration={d.get('duration_s')}s models={len(d.get('models') or {})} "
              f"errors={len(d.get('errors') or {})} truncated={d.get('truncated')} sha={d.get('stage_sha256_16')}")
        try:
            SEC[st](d, L)
        except Exception as e:
            L.append(f"\n(сводка по стадии не собралась: {type(e).__name__}: {e})\n")
        L.append(f"_Сводка стадии: duration {d.get('duration_s')} с, моделей {len(d.get('models') or {})}, "
                 f"ошибок {len(d.get('errors') or {})}, truncated={d.get('truncated')}, "
                 f"sha стадии `{d.get('stage_sha256_16')}`._\n")
    os.makedirs(os.path.dirname(md_path), exist_ok=True)
    with open(md_path, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"\nстадий с артефактами: {len(found)}/{len(STAGES)} -> {md_path}")
    return 0 if found else 1


if __name__ == "__main__":
    sys.exit(main())
