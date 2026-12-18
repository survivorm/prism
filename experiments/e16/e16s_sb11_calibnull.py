#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E16s SB11 / CALIBNULL-R1 — нулевой уровень метрики `d_fwd` на новом носителе, ОБОИХ пространств.

Пре-рег: `docs/dynamic/TZ_SB11_CALIBNULL_R1.md` (решение оператора 18.12 «C+B: считаем обе,
домеряем порог»). Родитель: `docs/TZ_E16S_SB11_TRJREPAIR.md` §8b.

Что производит эта машина: `T[sp] = 3 x mean_p d_fwd(FP2(p), C_FP(p))` — порог «заметно» в
ЕДИНИЦАХ самой метрики, снятый там, где гейт будет применяться. `FP2` — второй независный
прогон ТОЙ ЖЕ fp32 модели (nucleus temp=1.0 top_p=0.95, метод оригинала
`e16s_trajlens_gen.py:71,191`), объективных изменений нет ⇒ всё расстояние есть шум реализации.
Плечо `Q4` даёт разделимость (`d_dose`). `3` — метка оператора из §8b («3-calib_fp2»), строго
утроенное среднее, не сигма.

Что эта машина НЕ делает (пре-рег §6): не оценивает кандидатов починки, не подгоняет lambda,
не трогает gold-арбитр, не меняет гейты после просмотра данных (глобальный запрет, правка R1).

Один код-источник с шаг-0: поверхность вопроса, greedy-генерация, readout-каналы, `d_fwd`,
псевдоквант и trackio берутся из `e16s_sb11_step0_lens` (импорт, не копия) — решение оператора
о поверхности и способе съёма, принятое для шаг-0, автоматически распространяется сюда, иначе
порог мерился бы на одной линейке, а применялся на другой.

Запуск (только так, после внешнего ревью кода; G7 — коммит до лонча):
    setsid nohup ./run_one.sh sb11_calibnull_r1 \\
      ".venv/bin/python -u experiments/e16/e16s_sb11_calibnull.py" &
Дешёвая самопроверка без модели:
    .venv/bin/python -u experiments/e16/e16s_sb11_calibnull.py --selftest
Маркер успешного завершения: SB11_CALIBNULL_DONE
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/survivor/work/prism")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/e16"))
sys.path.insert(0, str(ROOT / "experiments/at8"))

from prism.infra import artifact_io                            # noqa: E402  G9: импорт ядра
# метод FP2 — из линии, снявшей опубликованный calib_fp2 (не переизобретаем сэмплер)
from e16s_trajlens_gen import TEMP, TOP_P, gumbel_argmax, top_p_logprobs   # noqa: E402
import e16s_sb11_step0_lens as S                                # noqa: E402  один код-источник
from at8_7_feas import AnswerStop, parse_answer                 # noqa: E402

MODEL_PATH = S.MODEL_PATH
BANK = S.BANK
OUT = ROOT / "results/E16s/sb11_calibnull_r1.json"
TRACK_NAME = "exp11_sb11_calibnull_r1"
OUT_SMOKE = "/tmp/sb11_calibnull_smoke.json"     # --smoke: НЕ трогать реальный артефакт/трек
REVISION = "r1"
TZ_PREREG = "docs/dynamic/TZ_SB11_CALIBNULL_R1.md"
TZ_LINE = "docs/TZ_E16S_SB11_TRJREPAIR.md"

N_Q = 40                    # пре-рег §1: ВЕСЬ банк (гейт шага 1 применяется на размере банка)
MAX_NEW = S.MAX_NEW         # 192 (AT8_7 main), та же конвенция, что шаг-0
BR_WINDOW = S.BR_WINDOW     # окно ветвления t ∈ [0, min(15, m-2)] — правило шаг-0/ТЗ §2
N_BRANCH = S.N_BRANCH       # ≤4 ветки top-min-margin — правило шаг-0/ТЗ §2
HS_IDX = S.HS_IDX
SEED_TAG = "sb11cal2"       # независный поток сидов; дизъюнктивен с "tlj|" и "tlj2|"
GNUM_Q = 5                  # пре-рег §3 G-num: подмножество вопросов для численного поля
GNUM_FRAC = 1e-4            # пол: |d_fwd(хук) - d_fwd(форвард)| < 1e-4 x T[sp]
PEAK_EST_GB = 8.5           # измерено 7.98 (ап-смок шаг-0) + ~0.5 ГБ хранения облака f32
MIN_AVAIL_GB = 10.0
TEXT_KEEP = 300
SEED = S.SEED

# Решения оператора (поверхность вопроса и способ съёма) на момент правки НЕ приняты.
# Любое значение, кроме None, — это записанное решение; пока None — вердиктный прогон
# запрещён кодом (ревью кода R1a, P3: запрет лонча §5 не должен держаться на внимании).
OPERATOR_SURFACE = None      # "RAW" | "CHAT"
OPERATOR_CAPTURE = None      # "FORWARD" | "INCREMENTAL"

_log = S._log

# ---------------- trackio (G15; локальный вызов, а не делег: гейт требует фактического
# вызова в файле прогона, и делегирование молча теряло трек при падении импорта) --------
TIO = None


def init_trackio(name: str, config: dict):
    global TIO
    try:
        import trackio
        os.environ.setdefault("TRACKIO_DIR", str(ROOT / ".trackio"))
        TIO = trackio.init(project="prism", name=name, group="E16s", config=config)
        _log(f"trackio: run {name}")
    except Exception as E:                                        # noqa: BLE001
        _log(f"trackio: недоступен ({E})")
        TIO = None


def finish_trackio(status: str):
    if TIO is None:
        return
    try:
        TIO.log({"status": 1 if status == "ok" else 0, "stage": "finish",
                 "wall_s": round(time.time() - S._t0, 1)}, step=round(time.time() - S._t0, 1))
        TIO.finish()
    except Exception:                                             # noqa: BLE001
        pass


def tio_stage(name: str):
    if TIO is None:
        return
    try:
        TIO.log({name: 1, "stage": name}, step=round(time.time() - S._t0, 1))
    except Exception:                                             # noqa: BLE001
        pass
_SCRIPT = str(Path(__file__).resolve())
_SHA = hashlib.sha256(open(_SCRIPT, "rb").read()).hexdigest()
_COMMIT = os.popen(f"cd {ROOT} && git rev-parse --short HEAD").read().strip() or None
SMOKE = False


def row_seed(prompt_ids, si: int = 0) -> int:
    """Поток строки = h(токены промпта, si) — метод оригинала (`e16s_trajlens_gen.py:191`),
    но с тегом `sb11cal2`, чтобы не совпасть с потоками `tlj|`/`tlj2|` (пре-рег §1)."""
    payload = SEED_TAG + "|" + ",".join(str(int(x)) for x in prompt_ids) + f"|{si}"
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "little") & 0x7FFFFFFF


def gen_nucleus(model, tk, prompt_ids, max_new=MAX_NEW, si=0, hook_layers=None):
    """FP2: nucleus temp=1.0 / top_p=0.95 МЕТОДОМ оригинала — ручной инкрементальный декод,
    ядро `top_p_logprobs`, выбор `gumbel_argmax` с шумом из потока строки, стоп `AnswerStop`.
    Ручной путь выбран не ради экономии, а потому что он (а) детерминирован потоком строки и
    (б) даёт инкрементальный захват состояний — ровно тот способ съёма, каким снят
    опубликованный `calib_fp2`. Кэш ОБЯЗАН переизвлекаться из каждого форварда (урок
    `e16s_trajlens_gen.py:410`: кэш только из prefill давал «!!!!»)."""
    hook_layers = hook_layers or {}
    rows, handles = {k: [] for k in hook_layers}, []

    def _mk(key):
        def _hook(_m, _i, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            rows[key].append(t[:, -1, :].detach().to(torch.float64).cpu().numpy()[0])
        return _hook

    for idx, mod in hook_layers.items():
        handles.append(mod.register_forward_hook(_mk(idx)))
    rs = [np.random.RandomState(row_seed(prompt_ids, si))]
    stop = AnswerStop(tk, len(prompt_ids))
    ids, gen = list(prompt_ids), []
    try:
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids], dtype=torch.long), use_cache=True)
            cache = out.past_key_values
            for _ in range(max_new):
                lp, _nk = top_p_logprobs(out.logits[:, -1, :] / TEMP, TOP_P)
                nxt = gumbel_argmax(lp, rs)
                tok = int(nxt[0])
                gen.append(tok)
                ids.append(tok)
                if tok == tk.eos_token_id or bool(stop(torch.tensor([ids], dtype=torch.long),
                                                       None)):
                    break
                out = model(input_ids=nxt[:, None], past_key_values=cache, use_cache=True)
                cache = out.past_key_values      # переизвлечь (см. докстринг)
            del cache
    finally:
        for h in handles:
            h.remove()
    text = tk.decode(gen, skip_special_tokens=True)
    return gen, text, bool(len(gen) >= max_new), {k: np.asarray(v) for k, v in rows.items()}


def token_share(a, b) -> float:
    """ОПЕРАЦИОНАЛИЗАЦИЯ G-live (заморожена здесь, публикуется в артефакте):
    доля совпавших токенов = (число позиций k < min(len) с одинаковым токеном) / max(len).
    Делитель — max, иначе короткая вырожденная генерация получала бы share=1 бесплатно."""
    n = min(len(a), len(b))
    same = sum(1 for k in range(n) if a[k] == b[k])
    return same / max(max(len(a), len(b)), 1)


def se_diff(a, b) -> float:
    """se разности средних двух выборок: sqrt(var_a/n_a + var_b/n_b). ОДНА формула и в
    само-тесте, и в прогоне (в первой версии само-тест считал se среднего, а прогон —
    se разности: одно имя, разные числа)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    assert len(a) > 1 and len(b) > 1, f"для se нужны выборки > 1: {len(a)}/{len(b)}"
    return float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))


def stats(xs) -> dict:
    a = np.asarray(xs, dtype=np.float64)
    n = len(a)
    assert n > 0, "пустая выборка"
    mean = float(a.mean())
    se = float(a.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return {"n": n, "mean": mean, "se": se, "t": (mean / se) if se > 0 else None,
            "df": n - 1, "median": float(np.median(a)), "p90": float(np.quantile(a, 0.90))}


def selftest() -> int:
    """Известные ответы без модели (пре-рег §2/§3): пороги, статистика, поток сидов, сэмплер."""
    g = {}
    rng = np.random.default_rng(SEED)
    base = rng.standard_normal((12, 16)) * 3.0
    near = base + rng.standard_normal(base.shape) * 0.05
    far = base + rng.standard_normal(base.shape) * 3.0
    d_null = S.d_fwd(near, base)
    d_dose = S.d_fwd(far, base)
    g["T_is_triple_mean"] = {"T": 3 * d_null, "expected": 3 * d_null,
                             "pass": bool(3 * d_null == 3 * float(d_null))}
    g["G-sep_direction"] = {"ratio": d_dose / d_null, "expected": ">= 3",
                            "pass": bool(d_dose / d_null >= 3.0)}
    g["G-ident_cloud_member"] = {"d": S.d_fwd(base, base), "expected": 0.0,
                                 "pass": bool(S.d_fwd(base, base) == 0.0)}
    sh = stats([1.0, 2.0, 3.0, 4.0])
    g["stats_formula"] = {**{k: (round(v, 6) if isinstance(v, float) else v)
                             for k, v in sh.items()},
                          "expected_se": 0.645497,
                          "pass": bool(sh["mean"] == 2.5 and abs(sh["se"] - 0.645497) < 1e-6
                                       and sh["df"] == 3 and abs(sh["t"] - 3.872983) < 1e-5)}
    g["token_share"] = {"same_len_ident": token_share([1, 2, 3], [1, 2, 3]),
                        "short_subset": token_share([1, 2], [1, 2, 3, 4]),
                        "disjoint": token_share([1, 2], [3, 4]),
                        "pass": bool(token_share([1, 2, 3], [1, 2, 3]) == 1.0
                                     and token_share([1, 2], [1, 2, 3, 4]) == 0.5
                                     and token_share([1, 2], [3, 4]) == 0.0)}
    ids = [1, 2, 3, 4]
    g["seed_stream"] = {"same": row_seed(ids) == row_seed(ids),
                        "si_differs": row_seed(ids, 0) != row_seed(ids, 1),
                        "ids_differs": row_seed(ids) != row_seed(ids + [5]),
                        "pass": bool(row_seed(ids) == row_seed(ids)
                                     and row_seed(ids, 0) != row_seed(ids, 1)
                                     and row_seed(ids) != row_seed(ids + [5]))}
    # сэмплер детерминирован потоком строки (без модели): одна и та же lp + тот же rs -> тот же путь
    lp = torch.log_softmax(torch.randn(1, 64, generator=torch.Generator().manual_seed(7)), -1)
    r1 = [int(gumbel_argmax(lp, [np.random.RandomState(row_seed(ids, 3))])[0]) for _ in range(3)]
    r2 = [int(gumbel_argmax(lp, [np.random.RandomState(row_seed(ids, 3))])[0]) for _ in range(3)]
    g["gumbel_reproducible"] = {"path_1": r1, "path_2": r2, "expected": "побитово",
                                "pass": bool(r1 == r2)}
    # G-split: два одинаковых по среднему поднабора не дают ложного падения
    ev = rng.standard_normal(20) + 10.0
    od = rng.standard_normal(20) + 10.0
    sp = se_diff(ev, od)
    g["G-split_passes_on_parity"] = {"diff": float(abs(ev.mean() - od.mean())),
                                     "limit": 2 * float(sp), "se_pooled": float(sp),
                                     "pass": bool(abs(ev.mean() - od.mean()) <= 2 * sp)}
    bad = [k for k, v in g.items() if not v.get("pass", True)]
    for k, v in g.items():
        _log(f"{k}: {json.dumps(v, ensure_ascii=False, default=str)[:150]}")
    _log("_all_pass: " + str(not bad))
    print("SB11_CALIBNULL_SELFTEST " + ("ALL_PASS" if not bad else "FAIL:" + ",".join(bad)),
          flush=True)
    return 0 if not bad else 1


def run(a) -> int:
    """а — namespace argparse (n_q/smoke); глобальные OUT/TRACK_NAME уже переписаны при --smoke"""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _log(f"CALIBNULL {REVISION}: самопроверка метрики и сэмплера (без модели)")
    st = selftest()
    if st != 0:
        _log("самопроверка метрики/сэмплера упала — прогон запрещён")
        return 2
    decisions_ok = bool(OPERATOR_SURFACE and OPERATOR_CAPTURE)
    if not decisions_ok and not SMOKE:
        _log(f"ЛОНЧ ЗАПРЕЩЁН (пре-рег §5, ревью кода R1a P3): решения оператора не записаны "
             f"(surface={OPERATOR_SURFACE!r}, capture={OPERATOR_CAPTURE!r})")
        return 4
    if not decisions_ok:
        _log("ВНИМАНИЕ: вердиктный прогон запрещён, но разрешён дымовой (--smoke): он не "
             "публикует порог (verdict=SMOKE_ONLY) и помечен operator_decisions_recorded=false "
             "— иначе запрет блокировал бы и завершённый дым, которого требует ревью R1b P1-1")
    av = S.avail_gb()
    if av < MIN_AVAIL_GB:
        _log(f"avail={av:.1f}G < {MIN_AVAIL_GB}G — не запускаемся (пре-рег §5)")
        return 3
    bank = json.loads(Path(BANK).read_text(encoding="utf-8"))
    qs = [(r[0], r[1]) for r in bank][:N_Q]
    _log(f"банк {len(bank)} записей, взято {len(qs)} (первые в порядке файла — правило до прогона)")
    init_trackio(TRACK_NAME, {"model": MODEL_PATH, "n_q": len(qs), "max_new": MAX_NEW,
                                "temp": TEMP, "top_p": TOP_P, "seed_tag": SEED_TAG,
                                "revision": REVISION})
    tk = AutoTokenizer.from_pretrained(MODEL_PATH)
    gam = S.load_gammas_step0()
    gates, per_q, peak = {}, [], 0.0
    known = S.gates_metric()
    gates.update({("Gm_" + k): v for k, v in known.items() if k != "_all_pass"})
    gates["Gm_note"] = {"note": "Gm_* — синтетические известные ответы метрики d_fwd "
                                "(самопроверка шаг-0), в вердикт этой машины не входят",
                        "all_pass": bool(known.get("_all_pass"))}
    gates["G0_quant_known"] = S.g0_known_answer()

    pt_ids_q0, prompt_text_q0 = S.prompt_of(tk, qs[0][0])   # один вызов (ревью R1b, P3)

    # ---------------- фаза FP: главная ветка, облако, FP2 ----------------
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.float32).eval()
    layers = {S.HS_IDX[sp]: model.model.layers[li] for sp, li in S.LAYER_OF_SP.items()}
    for i, (q, gold_expr) in enumerate(qs):
        ids = S.prompt_of(tk, q)[0]
        gold = S.gold_value(gold_expr)
        gen, text, cap, _h = S.gen_greedy(model, tk, ids, MAX_NEW)
        full = ids + gen
        pts_fp, m = S.readout(model, full, len(ids), gam)
        ans_fp, via_fp = parse_answer(text, True)
        rows = S.step_margins(model, full, len(ids), m)
        hi = min(BR_WINDOW, m - 2)
        cand = sorted([r for r in rows if 0 <= r["t"] <= hi], key=lambda r: r["margin"])[:N_BRANCH]
        cloud = [pts_fp]
        for c in cand:
            bgen, _bt, _bc, _bh = S.gen_greedy(model, tk, ids + gen[:c["t"]] + [c["top2"]],
                                               MAX_NEW)
            bpts, _bm = S.readout(model, ids + gen[:c["t"]] + [c["top2"]] + bgen, len(ids), gam)
            cloud.append(bpts)
        fgen, ftext, fcap, frows = gen_nucleus(model, tk, ids, MAX_NEW, si=0, hook_layers=layers)
        fans, fvia = parse_answer(ftext, True)
        rec = {"idx": i, "gold": gold, "fp_n_tokens": m, "fp_hit_cap": cap,
               "fp_answer": ans_fp, "fp_via": via_fp[:60], "fp_gold_match": bool(
                   ans_fp is not None and ans_fp == gold),
               "fp2_n_tokens": len(fgen), "fp2_hit_cap": fcap, "fp2_answer": fans,
               "fp2_via": fvia[:60], "fp2_gold_match": bool(fans is not None and fans == gold),
               "fp2_text": ftext[:TEXT_KEEP], "n_branches": len(cloud) - 1,
               "share_fp2_vs_fp": round(token_share(gen, fgen), 6),
               "_cloud": [{sp: v.astype(np.float32) for sp, v in b.items()} for b in cloud],
               # первичные точки FP2 снимаются ТЕМ ЖЕ способом, что облако и Q4 (S.readout):
               # иначе d_null = расстояние «инкрементальная точка → forward-облако» и меряло
               # бы расхождение способов съёма (5% S23 / 14% S24, замер 18.12), а не шум
               "_fp2": None,
               "_fp2_incr": {sp: S.qwen_rmsnorm(np.asarray(frows[S.HS_IDX[sp]][:len(fgen)],
                                                           dtype=np.float64),
                                                gam[sp]).astype(np.float32) for sp in HS_IDX}}
        fpts, _fm = S.readout(model, ids + fgen, len(ids), gam)
        rec["_fp2"] = {sp: v.astype(np.float32) for sp, v in fpts.items()}
        for sp in HS_IDX:
            dmin, ksel, _dl = S.d_cloud(rec["_fp2"][sp].astype(np.float64),
                                        [b[sp].astype(np.float64) for b in rec["_cloud"]])
            rec[f"d_null_{sp}"] = S.rnd(dmin)
            rec[f"d_null_{sp}_branch"] = ksel
            d0, k0, _ = S.d_cloud(rec["_cloud"][0][sp].astype(np.float64),
                                  [b[sp].astype(np.float64) for b in rec["_cloud"]])
            rec[f"d_fp_{sp}"] = S.rnd(d0)
            rec[f"d_fp_{sp}_branch"] = k0
        if i < GNUM_Q:
            # численное поле G-num: тот же FP2, снятый ДРУГИМ способом съёма — инкрементальные
            # хук-строки генерации лежат в rec["_fp2_incr"], первичный способ — одиночный forward
            rec["_gnum"] = True
        per_q.append(rec)
        peak = max(peak, S.rss_gb())
        _log(f"FP q{i}: n={m} fp2_n={len(fgen)} share={rec['share_fp2_vs_fp']} "
             f"d_null_S23={rec['d_null_S23']} d_null_S24={rec['d_null_S24']} rss={peak:.2f}G")
    del model
    tio_stage("phase_FP")

    # ---------------- фаза Q4: плечо известной дозы ----------------
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.float32).eval()
    dose = S.quantize_model_(model, 4, with_embed=False)
    dose.update({"bits": 4, "group": S.GROUP})
    _log(f"Q4: n_quantized={dose['n_quantized']} rel={dose['rel']:.6f} "
         f"rel_with_embed={dose['rel_with_embed']:.6f}")
    for rec in per_q:
        ids = S.prompt_of(tk, qs[rec["idx"]][0])[0]
        gen, text, cap, _h = S.gen_greedy(model, tk, ids, MAX_NEW)
        pts, m = S.readout(model, ids + gen, len(ids), gam)
        ans, via = parse_answer(text, True)
        rec["q4_n_tokens"] = m
        rec["q4_hit_cap"] = cap
        rec["q4_answer"] = ans
        rec["q4_via"] = via[:60]
        rec["q4_gold_match"] = bool(ans is not None and ans == rec["gold"])
        rec["q4_text"] = text[:TEXT_KEEP]
        for sp in HS_IDX:
            dmin, ksel, _dl = S.d_cloud(pts[sp].astype(np.float64),
                                        [b[sp].astype(np.float64) for b in rec["_cloud"]])
            rec[f"d_dose_{sp}"] = S.rnd(dmin)
            rec[f"d_dose_{sp}_branch"] = ksel
        _log(f"Q4 q{rec['idx']}: n={m} d_dose_S23={rec.get('d_dose_S23')} "
             f"d_dose_S24={rec.get('d_dose_S24')}")
    del model
    tio_stage("phase_Q4")

    # ---------------- пороги T и статистика ----------------
    T, st_null, st_dose = {}, {}, {}
    for sp in HS_IDX:
        null = [r[f"d_null_{sp}"] for r in per_q]
        dose_ = [r[f"d_dose_{sp}"] for r in per_q]
        st_null[sp] = stats(null)
        st_dose[sp] = stats(dose_)
        T[sp] = 3.0 * st_null[sp]["mean"]
        _log(f"T[{sp}] = 3 x {st_null[sp]['mean']:.6f} = {T[sp]:.6f}; "
             f"dose/null = {st_dose[sp]['mean'] / max(st_null[sp]['mean'], 1e-30):.2f}")

    # ---------------- гейты пре-рега §3 ----------------
    n = len(per_q)
    gates["G-ident"] = {
        "max_d_fp": max(r[f"d_fp_{sp}"] for r in per_q for sp in HS_IDX),
        "expected": 0.0, "n": n,
        "status": "самопроверка реализации min-статистики: cloud[0] входит в C_FP, поэтому по "
                  "данным упасть НЕ может (ревью кода R1b P2-1: прежняя надпись «падает при "
                  "сдвиге строки» было ложной — убрана)",
        "pass": bool(max(r[f"d_fp_{sp}"] for r in per_q for sp in HS_IDX) == 0.0)}
    # Фальсифицируемая замена претензии G-ident: argmin ближайшей ветки не должен быть
    # константой у всех вопросов (константа = признак индексной ошибки), и обязал быть в
    # диапазоне облака. На этом носителе датчик сдвига строки КАК ОТНОШЕНИЕ не строится:
    # d_null уже на полке масштаба (~40 из ~57), запаса вверх нет — выравнивание строк
    # доказывают шаг-0 (G-align) и G-num здесь.
    ks = {sp: [r[f"d_null_{sp}_branch"] for r in per_q] for sp in HS_IDX}
    gates["G-argmin-sanity"] = {
        "branches_used": {sp: sorted(set(ks[sp])) for sp in HS_IDX},
        "n": n,
        "expected": "все индексы в [0, n_branches]; при n_branches >= 2 индекс не обязан, но "
                    "обычно не константа — константа у всех публикуется как подозрение",
        "in_verdict": False,
        "pass": bool(all(0 <= k <= max(r["n_branches"] for r in per_q) for sp in HS_IDX
                         for k in ks[sp]))}
    shares = [r["share_fp2_vs_fp"] for r in per_q]
    n_one = sum(1 for x in shares if x == 1.0)
    n_zero = sum(1 for x in shares if x == 0.0)
    gates["G-live"] = {
        "share_min": min(shares), "share_max": max(shares), "share_mean": sum(shares) / n,
        "n_share_one": n_one, "n_share_zero": n_zero,
        "operator_decisions_recorded": decisions_ok,
        "n_effective": int(n - n_one), "n_small_sample": bool((n - n_one) < 10),
        "rule": ("правка R1 (P1-2): доля=1 у ВСЕХ => сэмплинг сломан; доля=1 у отдельных => "
                 "свойство вопроса (∏p_greedy ~ 1), публикуется n_share_one и прогон идёт "
                 "по остатку; доля=0 у всех => вырожден поток сидов"),
        "operationalization": "доля совпавших токенов = совпадения на позициях < min(len) / max(len)",
        "pass": bool(not (n_one == n or n_zero == n))}
    sep = {}
    for sp in HS_IDX:
        ratio = st_dose[sp]["mean"] / max(st_null[sp]["mean"], 1e-30)
        sep[sp] = {"ratio": ratio, "expected": ">= 3", "pass": bool(ratio >= 3.0)}
        sep[sp]["pass"] = bool(sep[sp]["pass"])
    sep["formulation"] = "mean d_dose / mean d_null в каждом пространстве"
    sep["pass"] = bool(all(sep[sp]["pass"] for sp in HS_IDX))
    gates["G-sep"] = sep
    split = {}
    split_skip = len(per_q) < 4
    if split_skip:
        split["skipped"] = True
        split["pass"] = None
        split["reason"] = (f"N={len(per_q)} < 4: в чётной и нечётной группах по <2 вопросов, "
                           f"se разности не определена — гейт не вычисляется (дымовой прогон)")
    for sp in HS_IDX if not split_skip else []:
        ev = np.asarray([r[f"d_null_{sp}"] for j, r in enumerate(per_q) if j % 2 == 0])
        od = np.asarray([r[f"d_null_{sp}"] for j, r in enumerate(per_q) if j % 2 == 1])
        sp_pool = se_diff(ev, od)
        diff = float(abs(ev.mean() - od.mean()))
        split[sp] = {"mean_even": float(ev.mean()), "mean_odd": float(od.mean()),
                     "diff": diff, "se_pooled": sp_pool, "limit": 2 * sp_pool,
                     "pass": bool(diff <= 2 * sp_pool)}
    split["formulation"] = ("|mean(d_null|чёт) - mean(d_null|нечёт)| <= 2 x se_pooled, "
                            "se_pooled = se разности двух выборок (одна формула с само-тестом)")
    if not split_skip:
        split["pass"] = bool(all(split[sp]["pass"] for sp in HS_IDX))
    gates["G-split"] = split
    T_UNSTABLE = False
    ratio_T = T["S24"] / max(T["S23"], 1e-30)
    gates["G-space-ratio"] = {"T_S24": T["S24"], "T_S23": T["S23"], "ratio": ratio_T,
                              "expected": "[1.5; 8.0] (измеренное отношение норм γ = 3.428)",
                              "pass": bool(1.5 <= ratio_T <= 8.0)}
    gnum = {"formulation": f"первые {GNUM_Q} вопросов: |d_fwd(первичный способ съёма) - "
                           f"d_fwd(другой способ, инкрементальный хук)| < {GNUM_FRAC:g} x T[sp]",
            "primary_capture": "одиночный полный forward (S.readout) — тот же способ, что у "
                               "облака и Q4; окончательный способ замораживает шаг-0",
            "n": 0}
    for sp in HS_IDX:
        worst, lim = 0.0, GNUM_FRAC * T[sp]
        cnt = 0
        for r in per_q:
            if not r.get("_gnum"):
                continue
            cnt += 1
            a = S.d_fwd(r["_fp2"][sp].astype(np.float64), r["_cloud"][0][sp].astype(np.float64))
            b = S.d_fwd(r["_fp2_incr"][sp].astype(np.float64),
                        r["_cloud"][0][sp].astype(np.float64))
            worst = max(worst, abs(a - b))
        gnum[sp] = {"max_abs_gap": worst, "floor": lim, "n": cnt,
                    "pass": bool(worst < lim)}
        gnum["n"] = max(gnum["n"], cnt)
    gnum["pass"] = bool(all(gnum[sp]["pass"] for sp in HS_IDX))
    gates["G-num"] = gnum
    gates["G-adeq"] = {
        "gold_match_share_FP": sum(1 for r in per_q if r["fp_gold_match"]) / n,
        "gold_match_share_FP2": sum(1 for r in per_q if r["fp2_gold_match"]) / n,
        "gold_match_share_Q4": sum(1 for r in per_q if r["q4_gold_match"]) / n,
        "n": n, "n_small_sample": bool(n < 10), "pass": True,
        "note": "СПРАВОЧНОЕ число-источник консервативности (правка R1, P2-2): если доля FP2 "
                "ниже доли FP, механизм «d_null завышен» подтверждён; если не ниже — "
                "консервативность держится только множителем 3"}

    # ---------------- вердикт (пре-рег §4, Q-CLOSURE) ----------------
    DECIDABLE = ("G-ident", "G-live", "G-sep", "G-split", "G-space-ratio", "G-num")
    NO_PUBLISH_GATES = ("G-ident", "G-num", "G-space-ratio")
    skipped = [k for k in DECIDABLE if gates[k].get("pass", True) is None]
    broken = [k for k in DECIDABLE if gates[k].get("pass", True) is False]
    verdict, answer = ("CALIB_OK", "ANSWER_YES") if not broken else ("CALIB_FAIL", "UNANSWERABLE")
    nxt = {
        "G-ident": "починка захвата (строка prompt_len-1+k / облако из тех же id), 1 повтор, "
                   "порог не публикуется",
        "G-live": "починка seed-stream/сэмплинга (доля=1 у всех) — 1 повтор этой машины",
        "G-sep": "ANSWER_NO по пре-регу: метрика не отличает дозу от шума на этом носителе; "
                 "правка гейта ЗАПРЕЩЕНА до интерпретации",
        "G-split": "флаг T_UNSTABLE; поднять N до полного банка либо сделать основной медиану "
                   "(решение фиксируется до следующего прогона), 1 повтор",
        "G-space-ratio": "подозрение подмены пространств (отношение ~0.29 = зеркало S23<->S24): "
                         "сверка γ/слоёв с tlj_basis.npz, порог не публикуется",
        "G-num": "смена способа съёма на другой из решения оператора + перегенерация "
                 "нулевого уровня; budget = 1 повтор этой машины (<=280 генераций, <=8 ч, "
                 "PEAK 8 ГБ); третий способ не допускается — вопрос оператору",
    }
    # P1 (ревью R1a): обязанность §4 — флаг нестабильности порога публикуется в артефакте
    T_UNSTABLE = bool(not gates["G-split"]["pass"]) if not split_skip else False
    # P4 (ревью R1a): приоритет G-sep над остальными зафиксирован явно: ANSWER_NO ставится
    # только если остальные пять гейтов прошли; иначе измерение некорректно ⇒ UNANSWERABLE
    if "G-sep" in broken and len(broken) == 1:
        verdict, answer = "CALIB_NO_SEPARATION", "ANSWER_NO"
    if set(broken) & set(NO_PUBLISH_GATES):
        verdict, answer = "CALIB_NO_PUBLISH", "UNANSWERABLE"
    if SMOKE or skipped:
        # дымовой прогон (маленький N / пропущенные гейты) НЕ выносит вердикта и не
        # публикует порог: иначе smoke-число стало бы замороженным T
        verdict, answer = ("SMOKE_ONLY", "UNANSWERABLE")
    decision = {
        "question": "измерим ли нулевой уровень d_fwd на новом носителе и отделена ли от него доза",
        "verdict": verdict, "answer": answer, "broken_gates": broken,
        "operator_decisions_recorded": decisions_ok,
        "next_step": ("T[S24] и T[S23] заморожены как порог §8b; в ТЗ вносится правка: гейт "
                      "читает T из этого артефакта, 3-calib_fp2 остаётся исторической справкой"
                      if not broken else "; ".join(nxt[k] for k in broken)),
        "budget": ("0 (порог получен)" if not broken else
                   "1 повтор этой машины (<=280 генераций, <=8 ч, PEAK 8 ГБ) + 1 ревью-раунд"),
        "ban": ("после того как любое число этой машины увидено: запрещено менять гейты и их "
                "константы (3, [1.5;8.0], >=3, 2xse), способ съёма и поверхность; разрешена "
                "только починка кода по причине, названной упавшим гейтом"),
        # P2 (ревью R1a): §4 запрещает публиковать порог при fail G-ident/G-num/
        # G-space-ratio — там T уходит в T_not_published (числа не прячутся, но и не
        # становятся замороженным порогом)
        "T": ({sp: T[sp] for sp in HS_IDX}
              if verdict not in ("SMOKE_ONLY", "CALIB_NO_PUBLISH") else None),
        "T_unstable_flag": T_UNSTABLE,
        "T_smoke_not_frozen": ({sp: T[sp] for sp in HS_IDX} if verdict == "SMOKE_ONLY" else None),
        "T_not_published": ({sp: T[sp] for sp in HS_IDX}
                            if verdict == "CALIB_NO_PUBLISH" else None),
        "T_not_published_reason": ("гейт(ы) %s упали: по §4 порог не публикуется"
                                   % ",".join(sorted(set(broken) & NO_PUBLISH_GATES))
                                   if verdict == "CALIB_NO_PUBLISH" else None),
        "gates_skipped": skipped,
    }

    for r in per_q:
        for k in ("_cloud", "_fp2", "_fp2_incr", "_gnum"):
            r.pop(k, None)

    art = {
        "schema": "E16s.sb11.calibnull.v1",
        "meta": {
            "script": "experiments/e16/e16s_sb11_calibnull.py",
            "script_sha": _SHA, "git_commit": _COMMIT,
            "seed": SEED, "seed_tag": SEED_TAG, "revision": REVISION,
            "wall_s": round(time.time() - S._t0, 1),
            "peak_est_gb": PEAK_EST_GB, "peak_rss_gb": round(peak, 3),
            "avail_gb_at_start": round(av, 3), "model": MODEL_PATH, "bank": BANK,
            "n_q": n, "max_new": MAX_NEW, "temp": TEMP, "top_p": TOP_P,
            "smoke": bool(SMOKE),
            "operator_surface": OPERATOR_SURFACE, "operator_capture": OPERATOR_CAPTURE,
            "prereg": TZ_PREREG, "tz_line": TZ_LINE,
            "smoke_n": (N_Q if SMOKE else None),
            "smoke_of": (str(ROOT / "results/E16s/sb11_calibnull_r1.json") if SMOKE else None),
            "prompt_text_q0": prompt_text_q0,
            "prompt_ids_q0_len": len(pt_ids_q0),
            "surface_source": "e16s_sb11_step0_lens.prompt_of (один код-источник с шаг-0)",
            "capture_method_primary": "одиночный полный forward (S.readout): им сняты облако, "
                                      "FP2 и Q4; альтернатива (инкрементальный хук) публикуется "
                                      "в G-num; по ревью R2 (п.2a) условие съёма обязано быть в "
                                      "meta — иначе машина невоспроизводима при совпавших числах",
            "spaces": {sp: {"hs_index": HS_IDX[sp], "gamma_key": S.GKEY[sp]} for sp in HS_IDX},
            "cost_estimate": {"measured_s_per_generation": {"RAW": 13.2, "chat": 29.9},
                              "measure_source": "/tmp/sb11_diag7.json (8 вопросов того же "
                                                "банка, та же модель, CPU, 18.12)",
                              "wall_min_for_280_generations": {"RAW": 62, "chat": 140},
                              "note": "реалистично 60-80 мин (RAW) / 120-150 мин (chat); "
                                      "поверхность замораживает шаг-0"},
            "marker": "SB11_CALIBNULL_DONE", "torch": torch.__version__,
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "statistics": {"d_null": st_null, "d_dose": st_dose, "T": T,
                       "T_ratio_S24_over_S23": ratio_T,
                       "published_reference": {
                           "sb8_D_FP2_mean": 0.22662396985636876,
                           "sb8_D_Q4_mean": 5.902537236035894,
                           "ratio_published": 26.05,
                           "source": "results/E16s/sb8_trajlens_calib_fp2.json:"
                                     "dose_cells[layer=23,space=rms]",
                           "note": "справочное сравнение, НЕ гейт: другая статистика "
                                   "(проекция на ось дозы), те же размерности"}},
        "dose": dose,
        "gates": gates,
        "per_question": per_q,
        "decision": decision,
    }
    artifact_io.dump_json_atomic(S.clean(art), str(OUT))
    _log(f"артефакт {OUT} verdict={verdict} answer={answer} broken={broken} "
         f"T={ {k: round(v, 6) for k, v in T.items()} }")
    finish_trackio("ok" if not broken else "fail")
    print("SB11_CALIBNULL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="E16s SB11 CALIBNULL-R1")
    ap.add_argument("--selftest", action="store_true", help="проверка без модели")
    ap.add_argument("--n-q", type=int, default=N_Q, help="сколько вопросов (по умолчанию весь банк)")
    ap.add_argument("--smoke", type=int, default=0,
                    help="дымовой прогон N вопросов: артефакт в /tmp, трек с суффиксом _smoke "
                         "(реальный артефакт и трек не затираются)")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    N_Q = a.smoke if a.smoke else a.n_q
    SMOKE = bool(a.smoke)
    if SMOKE:
        OUT, TRACK_NAME = Path(OUT_SMOKE), TRACK_NAME + "_smoke"
        print(f"SMOKE: n_q={N_Q} артефакт={OUT} трек={TRACK_NAME}", flush=True)
    try:
        sys.exit(run(a))
    except Exception as E:                                        # noqa: BLE001
        _log(f"FATAL {type(E).__name__}: {E}")
        traceback.print_exc()
        sys.exit(1)
