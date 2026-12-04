#!/usr/bin/env python3
"""sb5_export_kaggle.py — собрать само-contained Kaggle-датасет для SB5 analyze (B: полный корпус).

Зачем: машина e16s_sb5 работает с /data (стор 3.0 ГБ, модель 1.7 ГБ), на Kaggle нет ни /data,
ни права качать модель из хаба (провенанс: тот же чекпоинт, что и вся линия E16s, pin_sha256 из
манифеста стора). Поэтому датасет везёт ВСЁ, что нужно ядру: 4 среза стора, токены, пин, модель.

Ограничение платформы: Kaggle dataset-файл ≤ ~300 МБ (free) ⇒ всё > SHARD_MAX режется на части,
ядро склеивает (read_shards в e16s_sb5.py) и сверяет sha256 каждого куска и целого.

Ничего не интерпретирует. Выход: E16S_EXPORT_OK + сводка. Прочие файлы не трогает.

Использование:
  python3 experiments/e16/sb5_export_kaggle.py --out /data/e16s_sb5_kaggle [--verify-only]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools"))

STORE3A = Path("/data/e16s_sb3a/sb3a_layers.pt")
MANIFEST3A = Path("/data/e16s_sb3a/sb3a_layers_manifest.json")
MODEL = Path("/data/Qwen/Qwen3.5-0.8B")
D = 1024                              # hidden_size машины (сверяется со стором ниже)
SHARD_MAX = 220 * 1024 * 1024      # 220 MiB — запас против лимита 300 МБ
# только то, что нужно for_pretrained(fp32, eval) + токенизатору; LICENSE/README не едут
MODEL_FILES = ["config.json", "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt",
               "model.safetensors.index.json", "model.safetensors-00001-of-00001.safetensors",
               "generation_config.json", "chat_template.jinja", "preprocessor_config.json"]
LAYERS_TRIO = [3, 11, 23]          # A_TRIO машины
LAYER_H24 = 24                     # z_F (tied head, post-norm)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sha256_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


def own(t: torch.Tensor) -> torch.Tensor:
    """Отсоединить срез от mmap-storage. БЕЗ этого torch.save пишет ВЕСЬ стор на каждый срез
    (проверено: view h_Q[3] nbytes=63МБ, storage=1574МБ ⇒ экспорт раздувался в 21 раз).
    Признак бага в манифесте: bytes среза >> shape·dtype."""
    c = t.clone().detach()
    if c.untyped_storage().nbytes() > c.numel() * c.element_size() * 2:
        raise RuntimeError(f"own: storage {c.untyped_storage().nbytes()} всё ещё больше tensor "
                           f"{c.numel() * c.element_size()} — срез не скопирован")
    return c


def write_shards(name: str, data: bytes, out: Path) -> tuple[list[dict], int]:
    """Написать bytes частями ≤ SHARD_MAX: <name>.part000.bin… Возврат (описания, всего байт)."""
    parts = []
    n = (len(data) + SHARD_MAX - 1) // SHARD_MAX
    for i in range(n):
        chunk = data[i * SHARD_MAX:(i + 1) * SHARD_MAX]
        fn = f"{name}.part{i:03d}.bin"
        (out / fn).write_bytes(chunk)
        parts.append({"file": fn, "bytes": len(chunk), "sha256": hashlib.sha256(chunk).hexdigest()})
    return parts, len(data)


def write_tensor(name: str, t: torch.Tensor, out: Path) -> dict:
    """Тензор → .pt одним файлом (сам) или частями. Kaggle не любит >300МБ ⇒ режем по байтам."""
    buf = io.BytesIO()
    torch.save(t, buf)
    data = buf.getvalue()
    if len(data) <= SHARD_MAX:
        fn = f"{name}.pt"
        (out / fn).write_bytes(data)
        return {"kind": "single", "file": fn, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                "shape": list(t.shape), "dtype": str(t.dtype)}
    parts, total = write_shards(name, data, out)
    # sha256 кладём и для shards: без него на Kaggle (где стора-оригинала нет) проверка
    # сборки не существовала бы вовсе — побитова сверка со срезом ловит mismatch
    # определений, но не обрыв/перемустку части.
    return {"kind": "shards", "parts": parts, "bytes": total, "shape": list(t.shape),
            "dtype": str(t.dtype), "sha256": hashlib.sha256(data).hexdigest()}


def pack_dir(src: Path, dst_tar: Path) -> dict:
    """Каталог (только мелкие файлы модели) → один tar."""
    files = sorted(p for p in src.iterdir() if p.is_file())
    with tarfile.open(dst_tar, "w") as tf:
        for p in files:
            tf.add(p, arcname=p.name)
    return {"file": dst_tar.name, "bytes": dst_tar.stat().st_size, "sha256": sha256_file(dst_tar),
            "members": {p.name: sha256_file(p) for p in files}}


def build(out: Path) -> int:
    fails = []
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*"):
        if stale.is_file():
            stale.unlink()
    man3a = json.loads(MANIFEST3A.read_text(encoding="utf-8"))
    st = torch.load(STORE3A, map_location="cpu", mmap=True)
    lens = list(st["T_d"])
    n_pos = sum(T - man3a["rowmin"] for T in lens)
    log(f"стор docs={len(lens)} n_pos={n_pos} layers={st['layers']} dtype={st['h_F'].dtype}")

    # --- 1. срезы стора. Экспортируются ВСЕ слои, а не только trio:
    # локальный путь даёт mmap whole-store (25 слоёв), и машина читает h_Q[l+1]
    # (sanity-сдвиг в preflight) и h_Q[24]. Экспорт 4 слоёв делал Kaggle-путь
    # структурно другим (preflight падал на "store layers != 0..24") — класс
    # расхождений «локально/удалённо» лечится полнотой, а не списком разрешённых слоёв.
    desc = {}
# Контракт: h_Q — все слои (машина читает h_Q[l+1] и h_Q[24]), h_F — только trio+h24
# (oracle-плечо и ref берут их по индексам). Полный 25-слойный h_F удвоил бы датасет
# ради слоёв, которые ни в одной ветке не читаются.
    exp_layers = {"h_Q": [int(l) for l in st["layers"]],
                  "h_F": sorted(set(LAYERS_TRIO) | {LAYER_H24})}
    for key, ls in exp_layers.items():
      for l in ls:
        d = write_tensor(f"{key}_l{l}", own(st[key][l]), out)
        desc[f"{key}_l{l}"] = d
    log(f"срезы: {len(desc)} файлов, сумма {sum(v['bytes'] for v in desc.values())/1e9:.2f} ГБ")

    # --- 2. токены (пин + тот же токенизатор ⇒ те же доки; сверка lens↔стор обязательна)
    import e16s_sb5 as SB5
    tok = SB5.build_tokenizer()
    docs, lens_tok, texts = SB5.build_docs(tok, len(lens))
    if lens_tok != lens:
        fails.append(f"токенизация не совпала со стором: расхождений {sum(a != b for a, b in zip(lens_tok, lens))}")
    mx = max(int(d.max()) for d in docs)
    dt = torch.int32 if mx > 32766 else torch.int16
    cap = max(lens)
    ids = torch.full((len(docs), cap), -1, dtype=dt)
    for i, dd in enumerate(docs):
        ids[i, :dd.shape[1]] = dd[0].to(dt)
    desc["ids"] = write_tensor("ids", ids, out)
    log(f"ids {tuple(ids.shape)} dtype={dt} max_id={mx} {desc['ids']['bytes']/1e6:.1f}МБ")
    shutil.copy(SB5.PIN, out / "pin.json")

    # --- 3. модель (только нужные файлы; крупные — шардами)
    big = [f for f in MODEL_FILES if (MODEL / f).is_file() and (MODEL / f).stat().st_size > SHARD_MAX]
    small = [f for f in MODEL_FILES if (MODEL / f).is_file() and (MODEL / f).stat().st_size <= SHARD_MAX]
    missing = [f for f in MODEL_FILES if not (MODEL / f).is_file()]
    log(f"модель: мелких файлов {len(small)}, крупных {big}, нет на диске {missing}")
    (out / "model").mkdir(exist_ok=True)
    mdesc = {}
    if small:
        tmp = out / "model"
        for f in small:
            shutil.copy(MODEL / f, tmp / f)
        mdesc["bundle"] = pack_dir(tmp, out / "model_small.tar")
        for f in small:
            (tmp / f).unlink()
    for f in big:
        parts, total = write_shards(f.replace("/", "_"), (MODEL / f).read_bytes(), out)
        mdesc[f] = {"kind": "shards", "parts": parts, "bytes": total, "sha256_full": sha256_file(MODEL / f)}
        log(f"модель {f}: {len(parts)} шард(ов), {total/1e6:.0f}МБ")

    # --- 4. манифест датасета
    manifest = {
        "machine": "sb5_export_kaggle", "revision": "r1", "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "purpose": "SB5 analyze (полный корпус) на Kaggle T4: датасет везёт стор-срезы, токены, пин, модель",
        "store_src": {"path": str(STORE3A), "sha256": sha256_file(STORE3A),
                      "manifest_sha256": sha256_file(MANIFEST3A), **{k: man3a[k] for k in
                                                                     ("n_docs", "n_pos", "cap", "rowmin",
                                                                      "bits", "group", "model", "pin_sha256",
                                                                      "script_sha")}},
        "model_src": {"path": str(MODEL), "files": {f: sha256_file(MODEL / f) for f in MODEL_FILES
                                                    if (MODEL / f).is_file()}},
        "n_docs": len(lens), "n_pos": n_pos, "T_d": lens, "rowmin": man3a["rowmin"],
        "layers_trio": LAYERS_TRIO, "layer_h24": LAYER_H24, "layers_exported": exp_layers,
        "dtype_store": str(st["h_F"].dtype),
        "ids": {"shape": desc["ids"]["shape"], "dtype": desc["ids"]["dtype"], "pad": -1,
                "max_id": mx, "sha256": desc["ids"].get("sha256")},
        "tensors": desc, "model_bundle": mdesc,
        "pin": {"file": "pin.json", "sha256": sha256_file(out / "pin.json"), "n_texts": len(texts)},
        "shard_max_bytes": SHARD_MAX,
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    # --- 5. гейты
    big_left = [p.name for p in out.rglob("*") if p.is_file() and p.stat().st_size > 300 * 1024 * 1024]
    if big_left:
        fails.append(f"файлы >300МБ (Kaggle не примет): {big_left}")
    exp_one = n_pos * D * 2 * 1.05
    fat = {k: v["bytes"] for k, v in desc.items() if v["bytes"] > exp_one}
    if fat:
        fails.append(f"срез(ы) больше own-size (mview не скопирован): {fat}")
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    if fails:
        for f in fails:
            log(f"FAIL {f}")
        print("E16S_EXPORT_FAIL")
        return 1
    log(f"итого {total/1e9:.2f} ГБ, файлов {sum(1 for p in out.rglob('*') if p.is_file())}")
    print("E16S_EXPORT_OK")
    return 0


def verify(out: Path) -> int:
    """Обратная сборка из записанных кусков + сверка с исходным стором (то, что ядро увидит)."""
    man = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
    fails = []
    st = torch.load(STORE3A, map_location="cpu", mmap=True)
    for key, d in man["tensors"].items():
        if d["kind"] == "single":
            raw = (out / d["file"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != d["sha256"]:
                fails.append(f"{key}: sha цельного файла не совпал")
                continue
            t = torch.load(io.BytesIO(raw), weights_only=True)
        else:
            raw = b"".join((out / p["file"]).read_bytes() for p in d["parts"])
            got = b"".join(__import__("hashlib").sha256((out / p["file"]).read_bytes()).hexdigest().encode()
                           for p in d["parts"])
            exp = b"".join(p["sha256"].encode() for p in d["parts"])
            if got != exp:
                fails.append(f"{key}: sha шарда(ов) не совпал")
                continue
            t = torch.load(io.BytesIO(raw), weights_only=True)
        if list(t.shape) != d["shape"] or str(t.dtype) != d["dtype"]:
            fails.append(f"{key}: shape/dtype {tuple(t.shape)}/{t.dtype} != {d['shape']}/{d['dtype']}")
        name, ls = key.split("_l") if key != "ids" else ("", "")
        if key.startswith("h_"):
            src = st[name][int(ls)]
            if not torch.equal(t, src):
                fails.append(f"{key}: воссозданный тензор != срез стора (побитово)")
    ids = man["tensors"]["ids"]
    if ids["kind"] == "shards":
        raw = b"".join((out / p["file"]).read_bytes() for p in ids["parts"])
        ti = torch.load(io.BytesIO(raw), weights_only=True)
    else:
        ti = torch.load(out / ids["file"], weights_only=True)
    if int(ti.numel()) != ids["shape"][0] * ids["shape"][1]:
        fails.append("ids: numel не сходится")
    if int(ti[ti >= 0].max()) != man["ids"]["max_id"]:
        fails.append("ids: max_id не совпал")
    if not all(int((ti[i] >= 0).sum()) == T for i, T in enumerate(man["T_d"])):
        fails.append("ids: длины доков != T_d стора")
    for f, h in man["model_src"]["files"].items():
        if f in man["model_bundle"]:                          # крупный — сверка склейки с оригиналом
            d = man["model_bundle"][f]
            raw = b"".join((out / p["file"]).read_bytes() for p in d["parts"])
            if hashlib.sha256(raw).hexdigest() != d["sha256_full"]:
                fails.append(f"модель {f}: склейка != исходный файл")
        elif "bundle" in man["model_bundle"] and f in man["model_bundle"]["bundle"]["members"]:
            if man["model_bundle"]["bundle"]["members"][f] != h:
                fails.append(f"модель {f}: sha в tar-манифесте != исходный файл")
    b = man["model_bundle"].get("bundle")
    if b:                                                    # tar реально читаем и сверяем побайтово
        with tempfile.TemporaryDirectory() as td:
            with tarfile.open(out / b["file"]) as tf:
                tf.extractall(td, filter="data")
            got = {p.name: sha256_file(p) for p in Path(td).iterdir() if p.is_file()}
            if got != b["members"]:
                fails.append(f"model_small.tar: содержимое != манифест ({sorted(set(got) ^ set(b['members']))})")
    if fails:
        for f in fails:
            log(f"VERIFY FAIL {f}")
        print("E16S_EXPORT_VERIFY_FAIL")
        return 1
    log(f"verify OK: тензоров {len(man['tensors'])}, docs={man['n_docs']}, n_pos={man['n_pos']}, "
        f"модель {len(man['model_src']['files'])} файлов")
    print("E16S_EXPORT_VERIFY_OK")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/e16s_sb5_kaggle")
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    sys.exit(verify(Path(a.out)) if a.verify_only else build(Path(a.out)))
