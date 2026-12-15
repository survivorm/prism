#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E16s TRAJLENS / GEN2: ВТОРОЙ репликат FP — та же сетка из 32 промптов (окно disc),
но НОВЫЙ поток сидов: seed_строки = sha256("tlj2|токены|si") вместо "tlj|токены|si".

Почему новый файл ревизии, а не правка e16s_trajlens_gen.py: опубликованный артефакт
sb8_trajlens_gen_disc.json несёт script_sha d92c1265… именно gen1 (правило G7: код
обязан быть восстанавливаем из git побайтово), поэтому gen1 не трогается. Всё тяжёлое
(import: generate_free, load_prefixes, гейты памяти/диска, g9b_check, trackio-хелперы)
используется ИЗ gen1 как модуля — единственная замена объекта: строка seed'а.

Зачем (указание оператора от 15.12, «делай оба»): FP-пол (seed-split на 8 сидов 13..20)
измерен на ОДНОМ наборе сидов; «доза vs собственный шум эталона» сейчас наблюдаема только
через расхождение сидов. Второй репликат даёт:
  (1) D_dose(FP2 vs FP) — КАЛИБРОВОЧНЫЙ контроль: прибор не должен видеть чистый
      сэмплинг-шум как дозу (в канале D_dose это число обязано лечь в 95% пояс нуля);
  (2) независимую оценку уровня шума FP (повтор split-half на другом наборе сидов).

Гейты (все с известным ответом ДО данных):
  G-A: потоки сидов различаются на всех (prompt, si) — гарантировано разными payload-
       префиксами, гейт существует, чтобы будущая правка одного из payload'ов не слила
       потоки молча (молчаливая подмена объекта = основной отказ, п.11d).
  G9b: детерминизм строки на НОВОМ потоке (из gen1, выполняется после патча row_seed).
  G-B: FP2 против опубликованного FP: доля строк с побитово совпавшей всей 32-токеновой
       траекторией < 0.5 (на независимом потоке совпадение целой траектории ~вероятностно
       ноль; порог намеренно слабый — это гейт живости, а не ожидание по данным).
  G15: уникальные токены/строку медиана >= 5 (генерация не схлопнулась).
  «сохранено == вычислено»: список ключей npz совпадает с требуемым (тот же класс отказа,
       что с нулевыми toks в gen1).

Память: одна резидентная модель FP (квантования здесь нет — это FP-only прогон).
Пик считается ФОРМУЛОЙ gen1 ДО загрузки (п.13): avail >= PEAK_GB + 4 или FATAL.

Запуск (единственный разрешённый способ):
  setsid nohup ./run_one.sh tl_gen2_fp2 ".venv/bin/python -u experiments/e16/e16s_trajlens_gen2.py" &
"""
from __future__ import annotations

import hashlib
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

t0 = time.time()


def _log(m: str) -> None:
    print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))
import e16s_trajlens_gen as g1          # noqa: E402  (модуль: main() под guard'ом, импорт дешёв)
from artifact_io import dump_json_atomic  # noqa: E402

SEED_TAG = "tlj2"                        # payload-префикс НОВОГО потока (gen1 использует "tlj")
OUT_NPZ = g1.BUNDLE_DIR / "tlj_disc_FP2.npz"
PUB_FP_NPZ = g1.BUNDLE_DIR / "tlj_disc_FP.npz"   # опубликованный FP-бандл gen1 (решающий объект G-B)
ART_PATH = g1.OUT_DIR / "sb8_trajlens_gen2_fp2.json"


def row_seed2(prompt_ids, si: int) -> int:
    """Seed строки на НОВОМ потоке: тот же формат, другой payload-префикс."""
    payload = SEED_TAG + "|" + ",".join(str(int(x)) for x in prompt_ids) + f"|{si}"
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "little") & 0x7FFFFFFF


def main() -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    script_rel = str(Path(__file__).resolve().relative_to(ROOT))
    meta = {"script": script_rel,
            "script_sha": hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
            "git_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                         capture_output=True, text=True).stdout.strip() or None,
            "seed": None,  # сэмплинг детерминирован на строку (row_seed2), глобального torch-seed нет
            "seed_tag": SEED_TAG}

    # ---- trackio (обязателен; имя рана НЕ переиспользуется — ревизия в имени) ----
    try:
        import trackio
    except Exception:
        trackio = None
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    cfg = {"stage": "fp2_replicate", "revision": "r1", "seed_tag": SEED_TAG,
           "script_sha": meta["script_sha"], "seed": None, "device": "cpu",
           "model": g1.MODEL_PATH, "log": "/tmp/tl_gen2_fp2.log", "started_at": started_at}
    if trackio is not None:
        try:
            # trackio 0.45.1: ни init(), ни log() не принимают keyword plot= (проверено по
            # сигнатуре; gen1 молча падал на этом же — его try/except скрывал). step = wall-с.
            trackio.init(project="prism", name="tl_gen2_fp2_r1", group="E16s",
                         config={k: (v if isinstance(v, (int, float, bool)) else str(v))
                                 for k, v in cfg.items()})
            trackio.log({"t": 0.0, "stage": "start"}, step=0)
        except Exception as E:
            _log(f"WARN trackio init: {E}")

    gates, status = {}, "ok"
    try:
        n_prompts = g1.STAGE_N["disc"]   # те же 32 промпта, что и disc-бандл gen1
        n_rows = n_prompts * len(g1.SEEDS)

        # ---- гейты памяти и диска ДО загрузки (п.13) ----
        peak, parts = g1.peak_estimate_gb(n_rows)
        peak = max(peak, g1.PEAK_GB_MIN)
        av = g1.avail_gb()
        assert av >= peak + 4.0, f"avail {av:.1f} GB < {peak + 4.0} (гейт памяти ДО загрузки)"
        fd = g1.free_disk_gb(g1.BUNDLE_DIR)
        assert fd >= 3.0, f"на {g1.BUNDLE_DIR} свободно {fd:.1f} GB < 3.0 GB (гейт диска)"
        _log(f"пик по формуле {peak:.2f} GB {parts}; avail {av:.1f} GB; диск {fd:.1f} GB")
        g1.torch.set_num_threads(g1.N_THREADS)

        tok = AutoTokenizer.from_pretrained(g1.MODEL_PATH)
        lo, hi = g1.STAGE_WIN["disc"]
        prefixes = g1.load_prefixes(lo, hi, tok)
        assert len(prefixes) == n_prompts, f"промптов {len(prefixes)} != {n_prompts}"

        # ---- G-A: потоки сидов различаются на всех (prompt, si) ----
        diff = [g1.row_seed(prefixes[p], si) != row_seed2(prefixes[p], si)
                for p in range(n_prompts) for si in range(len(g1.SEEDS))]
        gates["GA_seed_streams_differ"] = {"n_checked": len(diff), "n_differ": int(sum(diff)),
                                           "pass": bool(all(diff))}
        assert gates["GA_seed_streams_differ"]["pass"], "G-A: потоки сидов совпали — объект подменён"
        _log(f"G-A: потоки сидов различаются на {sum(diff)}/{len(diff)} строках")

        # ---- заменяем объект: seed-поток gen1 -> новый (единственная подмена в этом прогоне) ----
        g1.row_seed = row_seed2

        model = AutoModelForCausalLM.from_pretrained(g1.MODEL_PATH, dtype=g1.torch.float32)
        model.config.use_cache = True
        model.eval()
        _log(f"модель загружена (FP, без квантования; слоёв {len(model.model.layers)})")

        # ---- G9b (из gen1) на НОВОМ потоке: детерминизм строки ----
        g9b = g1.g9b_check(model, prefixes, g1.torch.device("cpu"))
        gates["G9b_row_reproducible"] = g9b
        assert g9b.get("determinism_bitwise", False), "G9b(a): детерминизм строки не подтверждён"
        _log(f"G9b: {g9b}")

        _log(f"генерация: {n_prompts} промптов x {len(g1.SEEDS)} сидов x {g1.MAX_NEW} токенов")
        b = g1.generate_free(model, prefixes, len(g1.SEEDS), g1.torch.device("cpu"), "FP2")

        # ---- G15: генерация живая ----
        u = [len(set(int(x) for x in b["toks"][i])) for i in range(b["toks"].shape[0])]
        med = float(np.median(u))
        gates["G15_generation_sane"] = {"median_unique_tokens_per_row": med,
                                        "min_unique": int(np.min(u)),
                                        "expected": "медиана >= 5", "pass": bool(med >= 5)}
        assert gates["G15_generation_sane"]["pass"], f"G15: генерация схлопнулась (медиана {med})"
        assert int(b["n_keep"].min()) >= 1 and float(b["n_keep"].max()) > 1, "n_keep вырожден"
        _log(f"G15: уникальных токенов/строку медиана {med} (min {int(np.min(u))})")

        # ---- G-B: FP2 против опубликованного FP (независимый поток => целые траектории не совпадают) ----
        pub = np.load(PUB_FP_NPZ)["toks"]
        assert pub.shape == b["toks"].shape, (
            f"форма опубликованного FP {pub.shape} != {b['toks'].shape} — сетка прогонов не совпала")
        row_ident = float(np.mean(np.all(pub == b["toks"], axis=1)))
        tok_overlap = float(np.mean(pub == b["toks"]))
        gates["GB_FP2_vs_published_FP"] = {
            "rows_fully_identical": row_ident, "token_level_overlap": tok_overlap,
            "threshold": "rows_fully_identical < 0.5 (гейт живости, не ожидание по данным)",
            "pass": bool(row_ident < 0.5)}
        assert gates["GB_FP2_vs_published_FP"]["pass"], f"G-B: {row_ident:.0%} строк совпало целиком"
        _log(f"G-B: строк с идентичной траекторией {row_ident:.2%}; токенов совпало {tok_overlap:.2%}")

        # ---- сохранение (тот же набор полей, что в gen1, + гейт «сохранено == вычислено») ----
        g1.BUNDLE_DIR.mkdir(exist_ok=True)
        np.savez_compressed(OUT_NPZ, toks=b["toks"], h=b["h"], ent=b["ent"], margin=b["margin"],
                            top10=b["top10"], nll=b["nll"], step_len=b["step_len"], n_keep=b["n_keep"])
        got = set(np.load(OUT_NPZ).files)
        want = {"toks", "h", "ent", "margin", "top10", "nll", "step_len", "n_keep"}
        assert want <= got, f"в npz нет полей {sorted(want - got)}"
        _log(f"npz {OUT_NPZ} {OUT_NPZ.stat().st_size / 1e6:.1f} МБ sha={g1.sha_file(OUT_NPZ)}")

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
        art = {"schema": "E16s.trajlens.gen2.v1", "kind": "fp2_replicate", "meta": meta,
               "N": n_prompts, "k_seeds": len(g1.SEEDS), "H": g1.MAX_NEW, "layers": str(g1.LAYERS),
               "peak_est_gb": peak, "peak_rss_gb": rss, "gates": gates,
               "note": ("второй репликат FP на том же окне disc gen1; единственный объект, заменённый "
                        "относительно gen1, — строка seed'а (payload-префикс " + SEED_TAG + "). "
                        "Назначение: калибровочный контроль D_dose(FP2 vs FP) и независимая оценка "
                        "уровня шума FP")}
        dump_json_atomic(art, str(ART_PATH))
        _log(f"artifact {ART_PATH}; elapsed={time.time() - t0:.0f} с")
        print("GEN2_FP2_DONE")
    except BaseException as E:
        status = "crash"
        _log(f"CRASH: {type(E).__name__}: {E}")
        raise
    finally:
        if trackio is not None:
            try:
                trackio.log({"t": time.time() - t0, "stage": "end", "status": status},
                            step=int(time.time() - t0))
                trackio.finish()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
