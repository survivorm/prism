#!/usr/bin/env python3
"""Build a single kernel.ipynb for one experiment.

Usage:
    uv run python3 build_kernel.py --exp exp13 --out kaggle_kernel/kernel-exp13/
"""

import argparse
import hashlib
import importlib
import inspect
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# ---- Template metadata ----
METADATA_TEMPLATE = {
    "kernel_type": "notebook",
    "is_gpu_enabled": True,
    "machine_shape": "NvidiaTeslaT4",
    "accelerator": "gpu",
    "language": "python",
    "code_file": "kernel.ipynb",
}


def get_source(module_path):
    mod = importlib.import_module(module_path)
    return inspect.getsource(mod)


def strip_docstring(code: str) -> str:
    m = re.match(r'^\s*(""".*?"""|\'\'\'.*?\'\'\')\s*\n', code, re.DOTALL)
    return code[m.end() :] if m else code


def strip_main_block(code: str) -> str:
    code = re.sub(r"^import argparse\n?", "", code, flags=re.MULTILINE)
    code = re.sub(r"^if __name__ == .*$[\s\S]*$", "", code, flags=re.MULTILINE)
    return code


def strip_prism_imports(code: str) -> str:
    """Drop `from prism.X import ...` lines (incl. multi-line paren blocks).

    Line-based so adjacent code lines are never fused (the old regex's `\n?`
    gobbled a blank line and glued `Fn` to the next import = SyntaxError).
    """
    out: list[str] = []
    skip_depth = 0
    for raw in code.split("\n"):
        s = raw.strip()
        if skip_depth > 0:
            skip_depth += raw.count("(") - raw.count(")")
            if skip_depth <= 0:
                skip_depth = 0
            continue
        if s.startswith("from prism.") or s.startswith("import prism"):
            # Мультистрочный импорт: балансом скобок, а не endswith("(") —
            # хвостовой комментарий вида «noqa» ломал endswith и оставлял
            # сиротские строки-продолжения (K1 v3: SyntaxError).
            depth = raw.count("(") - raw.count(")")
            if depth > 0:
                skip_depth = depth
            continue
        out.append(raw)
    res: list[str] = []
    blank = 0
    for ln in out:
        if ln.strip() == "":
            blank += 1
            if blank <= 1:
                res.append(ln)
        else:
            blank = 0
            res.append(ln)
    return "\n".join(res)


def strip_local_imports(code: str, names: list[str]) -> str:
    """Drop `from <name> import ...` lines for inlined local helpers.

    Same line-based discipline as strip_prism_imports (multi-line paren
    blocks included). `names` = helper module basenames (e.g. ' _e38_cache').

    Относительные формы (`from .jacobian import X`) строги так же: ядро инлайнит
    все модули в ОДНО пространство имён без пакета, поэтому относительный импорт
    внутри модуля (`prism/bridge.py:_weighted_cosine_loss`) в flattening-ядре обязан
    падать с `ImportError: attempted relative import with no known parent package`
    — на этом упал exp3 (очередь R2), хотя локально, как пакет, код работал.
    Если модуля в списке нет (не инлайнится), строка НЕ удаляется: падение громче,
    чем NameError на неопределённое имя.
    """
    prefixes = tuple(
        f"{kw}{n} import" for n in names for kw in ("from ", "from .")
    ) + tuple(f"from . import {n}" for n in names)
    out: list[str] = []
    skip_depth = 0
    for raw in code.split("\n"):
        s = raw.strip()
        if skip_depth > 0:
            skip_depth += raw.count("(") - raw.count(")")
            if skip_depth <= 0:
                skip_depth = 0
            continue
        if any(s.startswith(p) for p in prefixes):
            # Мультистрочный импорт: балансом скобок, а не endswith("(") —
            # хвостовой комментарий вида «noqa» ломал endswith и оставлял
            # сиротские строки-продолжения (K1 v3: SyntaxError).
            depth = raw.count("(") - raw.count(")")
            if depth > 0:
                skip_depth = depth
            continue
        out.append(raw)
    res: list[str] = []
    blank = 0
    for ln in out:
        if ln.strip() == "":
            blank += 1
            if blank <= 1:
                res.append(ln)
        else:
            blank = 0
            res.append(ln)
    return "\n".join(res)


def rename_main(code: str, new_name: str) -> str:
    code = re.sub(r"\bdef main\b", f"def {new_name}", code)
    code = re.sub(r"\bmain\s*\(", f"{new_name}(", code)
    return code


def code_cell(src: str) -> dict:
    lines = src.split("\n")
    result = [line + "\n" if line else "" for line in lines]
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": result,
    }


def assert_no_bare_prism(cells: list[dict]) -> None:
    """Fail the build if any code cell still contains a bare `prism.*` import.

    build_kernel inlines every prism module and strips prism imports only from
    the EXPERIMENT cell — not from inlined modules. A prism module with a bare
    cross-import (e.g. `from prism.calibration import X`) would survive into the
    notebook and crash on Kaggle (no `prism` package) with ModuleNotFoundError.
    This guard turns that T4-time crash into a local build failure.
    """
    pat = re.compile(r"^\s*(?:from\s+prism[.\w]*\s+import|import\s+prism)")
    bad: list[str] = []
    for ci, c in enumerate(cells):
        if c.get("cell_type") != "code":
            continue
        for line in (c.get("source") or []):
            if pat.match(line):
                bad.append(f"cell {ci}: {line.strip()}")
    if bad:
        raise ValueError(
            "bare prism import(s) survived into the notebook (would crash on "
            "Kaggle, no prism package). Make that prism module standalone or "
            "list its dependency: " + "; ".join(bad)
        )


def assert_cells_compile(cells: list[dict]) -> None:
    """Fail the build if any code cell has a Python syntax error.

    (Ревью R1 AT8_7-nudge, Б1/Б2: пустое `try:` (strip_prism_imports выбросил
    единственный импорт) и поздний `from __future__` (преамбула перед ним)
    прошли билдер и умерли бы на T4 — Status: Complete без артефакта.
    compile() по каждой клетке — дешёвый локальный гейт, та же философия,
    что assert_no_bare_prism.) Пайпинг-клетки (pip install) не Python — skip.
    """
    for ci, c in enumerate(cells):
        if c.get("cell_type") != "code":
            continue
        src = "".join(c.get("source") or [])
        first = next((ln for ln in src.splitlines()
                      if ln.strip() and not ln.strip().startswith("#")), "")
        # Пайпинг-клетки — shell-магия IPython (`!pip ...`) или `pip ...`,
        # не Python — не компилируются по определению
        if first.startswith("pip ") or first.startswith("!"):
            continue
        try:
            compile(src, f"<kernel cell {ci}>", "exec")
        except SyntaxError as e:
            raise ValueError(
                f"cell {ci} не компилируется ({e.msg}, line {e.lineno}): "
                f"{e.text!r} — билдер остановлен (ловим локально, не на T4)"
            ) from e


def build_driver_kernel(driver_file: str, bundle_files: list[str], out_dir: str,
                        kernel_id: str, kernel_title: str,
                        kernel_sources: list[str] | None):
    """Driver-mode notebook: writer-cell (все исходники инлайном) + driver-cell."""
    cells = []
    w = ["# ---------- inline code bundle (written verbatim; no dataset) ----------\n",
         "import os, pathlib\n",
         "ROOT = '/kaggle/working/code'\n"]
    n = 0
    for rel in bundle_files:
        path = os.path.join(ROOT, rel)
        rels = [rel]
        if os.path.isdir(path):      # каталог → все *.py рекурсивно
            rels = []
            for dirpath, _dn, fns in os.walk(path):
                for fn in sorted(fns):
                    if fn.endswith(".py"):
                        rels.append(os.path.relpath(os.path.join(dirpath, fn), ROOT))
        for r in rels:
            with open(os.path.join(ROOT, r), encoding="utf-8") as fh:
                src = fh.read()
            w.append(f"p = pathlib.Path(ROOT, {r!r}); p.parent.mkdir(parents=True, exist_ok=True)\n")
            w.append(f"p.write_text({src!r}, encoding='utf-8')\n")
            n += 1
    w.append(f"print('[bundle] wrote {n} files under', ROOT)\n")
    cells.append(code_cell("".join(w)))
    with open(driver_file, encoding="utf-8") as fh:
        drv = fh.read()
    cells.append(code_cell("# ---------- driver ----------\n" + drv))

    nb = {"cells": cells, "metadata": {"kernelspec": {
        "display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4, "nbformat_minor": 4}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "kernel.ipynb"), "w") as f:
        json.dump(nb, f, indent=None, separators=(",", ":"))
    meta = dict(METADATA_TEMPLATE)
    meta["is_private"] = True
    meta["enable_internet"] = True
    if kernel_id:
        # slug обязан совпадать с титлом (Kaggle 400 иначе): генерим id из title
        slug = re.sub(r"[^a-z0-9]+", "-", kernel_title.lower()).strip("-")
        ns = kernel_id.split("/")[0] if "/" in kernel_id else kernel_id
        meta["id"] = f"{ns}/{slug}"
    meta["title"] = kernel_title
    ks = list(kernel_sources or [])
    if kernel_id and kernel_id not in ks:
        ks.append(kernel_id)   # self-source: прошлые working-выходы (модели!) в /kaggle/input
    meta["kernel_sources"] = ks
    meta["dataset_sources"] = []
    meta["competition_sources"] = []
    meta["model_sources"] = []
    with open(os.path.join(out_dir, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"driver-kernel written: {out_dir} ({len(cells)} cells, {n} bundle files)")


def build_kernel(
    exp_file: str,
    out_dir: str,
    kernel_id: str = "",
    kernel_title: str = "Prism Experiment",
    kernel_sources: list[str] | None = None,
    dataset_sources: list[str] | None = None,
    runner_extra: str = "",
    extra_modules: list[str] | None = None,
    extra_local: list[str] | None = None,
    calib_pins: list[str] | None = None,
    driver_file: str = "",
    bundle_files: list[str] | None = None,
):
    """Build kernel.ipynb and kernel-metadata.json for one experiment.

    DRIVER MODE (--driver + --files): no pip/setup/runner cells and NO DATASET.
    Every bundled file пишется дословно writer-cell'ом в /kaggle/working/code,
    затем идёт driver-cell (свои pip, свои импорты, свои модель-загрузки).
    """
    if driver_file:
        return build_driver_kernel(driver_file, bundle_files or [], out_dir,
                                   kernel_id, kernel_title, kernel_sources)
    # Read deps from pyproject.toml
    with open(os.path.join(ROOT, "pyproject.toml")) as f:
        pyproject = f.read()

    deps_match = re.search(r"dependencies\s*=\s*\[([^\]]+)\]", pyproject, re.DOTALL)
    deps = re.findall(r'"([^"]+)"', deps_match.group(1)) if deps_match else []

    pip_cell = (
        "!pip uninstall -y -q torch torchvision torchaudio cudf easyocr numba-cuda dask-cuda pylibraft-cu12 raft-dask-cu12 pylibcudf-cu12 rmm-cu12 quantecon cuvs-cu12 ucxx-cu12 cuml-cu12 cuda-python cuml libcuml libcuvs libraft numba ydata-profiling google-colab\n"
        "!pip install -q torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121\n"
        "!pip install -q " + " ".join(deps) + "\n"
        # GDN optimized kernels (user-recommended). MUST run AFTER the torch install
        # with --no-build-isolation: both build against the installed torch, and pip's
        # build isolation hides it (ModuleNotFoundError: No module named 'torch').
        # Two SEPARATE lines: one `pip install A B` aborts on the first build failure,
        # so a causal_conv1d (CUDA) build failure would also kill fla. `!` in a notebook
        # cell does not halt on non-zero exit; fallback = reference GDN.
        # NOTE: NO [cuda] extra — it pulls torch>=2.7 and upgrades the preinstalled
        # torch 2.5.1+cu121, breaking torchvision 0.20.1 (nms operator) -> transformers
        # import chain dies (exp27 v13, 09-23). Plain fla is a pure wheel.
        "!pip install -q flash-linear-attention==0.4.2 --no-build-isolation\n"
        # causal_conv1d REMOVED (v14): the CUDA build succeeds (17 min nvcc) and then
        # crashes under vmap with 'Batching rule not implemented for
        # DaoAILab::_causal_conv1d_bwd_cpp' — harmful, not helpful. GDN chunk kernels
        # come from fla only; the conv1d fallback is reference-attention quality.

        # Pin transformers: 5.20.0+ requires torch>=2.6 (disables the
        # preinstalled torch 2.5.1+cu121 -> AutoModelForCausalLM ImportError).
        # 5.15.1 matches the dev venv and supports torch 2.5 (exp16 v5, 10-23).
        "!pip install -q transformers==5.15.1\n"
    )

    # Read exp file
    with open(exp_file) as f:
        exp_src = f.read()
    exp_name = os.path.basename(exp_file).replace(".py", "")
    # sha ИСХОДНИКА на момент сборки: в инлайне `__file__` нет, поэтому скрипты
    # (script_sha в артефактах) читают его из env, а не из файла.
    exp_sha256 = hashlib.sha256(exp_src.encode("utf-8")).hexdigest()
    main_name = f"main_{exp_name.replace('exp', '').replace('_', '')}"

    cells = [
        # Cell 0: pip install
        code_cell(f"# Install dependencies\n{pip_cell}\n"),
        # Cell 1: imports + GPU setup
        code_cell(
            "import os\n"
            "import sys\n"
            "import time\n"
            "import traceback\n"
            "import torch\n"
            "\n"
            "# Fix allocator fragmentation (exp16r OOM: reserved-but-unallocated\n"
            "# grew to 1.1GB across alphas) — set BEFORE any CUDA use.\n"
            'os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")\n'
            "\n"
            "# KAGGLEHUB_CACHE: persist models across sessions\n"
            'os.environ["KAGGLEHUB_CACHE"] = "/kaggle/working/.model_cache"\n'
            'os.makedirs("/kaggle/working/.model_cache", exist_ok=True)\n'
            "\n"
            'WORKING = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.expanduser("~/.kaggle_test")\n'
            "sys.path.insert(0, WORKING)\n"
            "\n"
            "num_gpus = torch.cuda.device_count()\n"
            "if num_gpus >= 2:\n"
            '    device_L, device_S = "cuda:0", "cuda:1"\n'
            "    dtype_L = dtype_S = torch.float32\n"
            "elif num_gpus == 1:\n"
            '    device_L = device_S = "cuda:0"\n'
            "    dtype_L = torch.float16\n"
            "    dtype_S = torch.float32\n"
            "else:\n"
            '    device_L = device_S = "cpu"\n'
            "    dtype_L = dtype_S = torch.float32\n"
            "\n"
            "if num_gpus > 0:\n"
            '    print(f"GPU: {torch.cuda.get_device_name(0)}")\n'
            'print(f"torch {torch.__version__} | L={device_L}, S={device_S}")\n'
            "\n"
            'RES = os.path.join(WORKING, "results")\n'
            "os.makedirs(RES, exist_ok=True)\n"
            "\n"
            "\n"
            "# Resolve models: kernel_sources (prev commit outputs) -> working -> HF\n"
            "def resolve_model(hf_id):\n"
            '    model_dir = "qwen35-08b" if "0.8B" in hf_id else "qwen35-4b"\n'
            "    # 1. Check each slug in /kaggle/input/ — listdir only (isdir lies on mounts)\n"
            '    input_dir = "/kaggle/input"\n'
            "    try:\n"
            "        slugs = os.listdir(input_dir)\n"
            '        print(f"resolve {hf_id}: slugs={slugs}")\n'
            "        for slug in slugs:\n"
            "            p_sub = os.path.join(input_dir, slug)\n"
            "            try:\n"
            "                contents = os.listdir(p_sub)\n"
            "            except OSError:\n"
            "                continue\n"
            "            if model_dir in contents:\n"
            "                p = os.path.join(p_sub, model_dir)\n"
            '                print(f"Found {hf_id} at {p} (via {slug})")\n'
            "                return p\n"
            "    except Exception as e:\n"
            '        print(f"DEBUG: /kaggle/input/ check failed: {e}")\n'
            "    # 2. Check WORKING\n"
            "    wf = os.path.join(WORKING, model_dir)\n"
            "    if os.path.isdir(wf):\n"
            '        print(f"Found {hf_id} at {wf}")\n'
            "        return wf\n"
            "    # 3. Return HF ID - will download + persist\n"
            '    print(f"Need to download {hf_id} from HF")\n'
            "    return hf_id\n"
            "\n"
            "# Load + save for persistence (calls from_pretrained, then save_pretrained if from HF)\n"
            "def load_model(cls, hf_id, **kw):\n"
            "    path = resolve_model(hf_id)\n"
            "    model = cls.from_pretrained(path, **kw)\n"
            "    # Persist if loaded from HF\n"
            "    if path == hf_id:\n"
            '        dst = os.path.join(WORKING, "qwen35-08b" if "0.8B" in hf_id else "qwen35-4b")\n'
            "        if not os.path.isdir(dst):\n"
            '            print(f"Saving {hf_id} to {dst}...")\n'
            "            model.save_pretrained(dst)\n"
            "            ensure_tokenizer(hf_id, dst)\n"
            '            print(f"Saved")\n'
            "    return model\n"
            "\n"
            "# Ensure tokenizer files exist in a persisted model dir\n"
            "def ensure_tokenizer(hf_id, dst):\n"
            "    import transformers\n"
            '    if not os.path.exists(os.path.join(dst, "tokenizer.json")):\n'
            '        print(f"Saving tokenizer for {hf_id}...")\n'
            "        transformers.AutoTokenizer.from_pretrained(hf_id).save_pretrained(dst)\n"
            "\n"
            "\n"
            'SMALL = resolve_model("Qwen/Qwen3.5-0.8B")\n'
            'LARGE = resolve_model("Qwen/Qwen3.5-4B")\n'
        ),
    ]

    # Prism modules
    prism_mods = [
        "prism.model.jacobian",
        "prism.model.bridge",
        "prism.model.esg",
        "prism.model.calibration",
        "prism.infra.cache_io",
        "prism.infra.layer_selection",
    ] + list(extra_modules or [])
    # Basenames of everything inlined into the flat namespace: относительные импорты
    # между ними — мертвый код после инлайна, и именно они роняли ядро.
    inlined_names = [m.rsplit(".", 1)[-1] for m in prism_mods] + list(extra_local or [])
    for mod in prism_mods:
        src = get_source(mod)
        src = strip_docstring(src)
        src = strip_local_imports(src, inlined_names)
        cells.append(code_cell(src))

    # Local experiment helpers (e.g. experiments/_e38_cache.py) — inlined the
    # same way so the exp cell can use them without the repo on Kaggle.
    # strip_main_block: в notebook `__name__ == '__main__'`, и хвостовой блок
    # `if __name__ == "__main__": ap.parse_args()` линяет на argv IPython-кернела
    # (K1 v2: SystemExit: 2) — те же причины, что и для main-exp.
    for name in extra_local or []:
        local_path = os.path.join(ROOT, "experiments", f"{name}.py")
        with open(local_path) as f:
            src = strip_docstring(f.read())
        src = strip_main_block(src)
        cells.append(code_cell(src))

    # Закреплённые calibration-пулы (R1b). В flattening-ядре `__file__` нет, поэтому
    # `_default_pin_dir()` там возвращает None и пины не найти даже когда они закоммичены:
    # единственный канал — положить тексты прямо в notebook и указать PRISM_CALIB_PIN_DIR.
    # REQUIRE_PIN=1 нарочно: ядро, которому не хватило пина, должно упасть, а не молча
    # поехать на потоке с Hub (урок R1: при идентичных params другой пул сдвинул C_b на ×31).
    for dom in calib_pins or []:
        import glob as _glob
        import json as _json

        # Все пины домена (не один): локально в data/calib_pins/ у домена лежит по одному
        # файлу на протокол (n/min/max/offset), а `prism.calibration` выбирает по ключу.
        # Значит и в ядро кладём все — пусть рантайм решит по ключу и упадёт, если ключа нет
        # (REQUIRE_PIN=1 ниже).
        hits = sorted(_glob.glob(os.path.join(ROOT, "data", "calib_pins", f"{dom}__*.json")))
        if not hits:
            raise SystemExit(
                f"--calib-pins {dom}: в data/calib_pins/ нет ни одного пина этого домена"
            )
        for hit in hits:
            pin_obj = _json.loads(open(hit, encoding="utf-8").read())
            _pin_cell = (
                f"# ---------- pinned calibration pool: {dom} ----------\n"
                f"import json as _json, os as _os, pathlib as _pathlib\n"
                f"_PIN = {pin_obj!r}\n"
                f"_pin_dir = _os.environ.get('PRISM_CALIB_PIN_DIR', '/kaggle/working/calib_pins')\n"
                f"_pathlib.Path(_pin_dir).mkdir(parents=True, exist_ok=True)\n"
                f"_pathlib.Path(_pin_dir, {os.path.basename(hit)!r}).write_text(\n"
                f"    _json.dumps(_PIN, ensure_ascii=False), encoding='utf-8')\n"
                f"_os.environ['PRISM_CALIB_PIN_DIR'] = _pin_dir\n"
                f"_os.environ['PRISM_CALIB_REQUIRE_PIN'] = '1'\n"
                f"print('[calib-pin] {dom}: fp=' + _PIN['fp'] + ' n=' + str(len(_PIN['texts'])) + ' ключ=' + str(_PIN['protocol']))\n"
            )
            cells.append(code_cell(_pin_cell))

    # Experiment file
    src = strip_docstring(exp_src)
    src = strip_prism_imports(src)
    if extra_local:
        src = strip_local_imports(src, list(extra_local))
    src = strip_main_block(src)
    src = rename_main(src, main_name)
    # sha исходника ДО модульного кода: script-клетка исполняется раньше runner-клетки,
    # env из runner'а модуль бы не увидел (cell-order-баг r1, AT8_7).
    # (Б2, ревью R1 AT8_7-nudge: преамбула ПЕРЕД исходником ломает `from __future__`
    #  — она перестает быть первым исполняемым утверждением и клетка не компилируется
    #  на Kaggle. Если строка `from __future__` есть — вставляем после неё.)
    sha_pre = (f"import os as _os_prism\n"
               f"_os_prism.environ['PRISM_EXP_SCRIPT_SHA'] = {exp_sha256!r}\n")
    m_fut = re.search(r"(?m)^(from __future__ import .+)$", src)
    if m_fut:
        src = src[: m_fut.end()] + "\n" + sha_pre + src[m_fut.end():]
    else:
        src = sha_pre + src
    cells.append(code_cell(src))

    # Runner cell — inspect main() signature, pass appropriate kwargs
    runner_code = (
        f"# ---------- run {exp_name} ----------\n"
        f"import gc\n"
        f"# Hard cleanup from previous kernel version (same session, different code)\n"
        f"gc.collect()\n"
        f"if torch.cuda.is_available(): torch.cuda.empty_cache()\n"
        f"import inspect\n"
        f"sig = inspect.signature({main_name})\n"
        f"kwargs = {{}}\n"
        f"params = list(sig.parameters)\n"
        f"if 'small_model' in params: kwargs['small_model'] = SMALL\n"
        f"if 'large_model' in params: kwargs['large_model'] = LARGE\n"
        f"if 'model' in params: kwargs['model'] = SMALL\n"
        f"if 'device_L' in params: kwargs['device_L'] = device_L\n"
        f"if 'device_S' in params: kwargs['device_S'] = device_S\n"
        f"if 'device' in params: kwargs['device'] = device_S\n"
        f"if 'results_dir' in params: kwargs['results_dir'] = RES\n"
        f"if 'targets_dir' in params: kwargs['targets_dir'] = os.path.join(RES, 'targets')\n"
        f"# Remove conflicting keys: if both model and small_model, prefer specific\n"
        f"if 'small_model' in kwargs and 'model' in kwargs: del kwargs['model']\n"
        + runner_extra.rstrip("\n") + "\n"
        + f"os.environ['PRISM_EXP_SCRIPT_SHA'] = {exp_sha256!r}\n"
        + f"# Memory diagnostic before experiment\n"
        f"if torch.cuda.is_available():\n"
        f"    print(f'cuda:0 alloc={{torch.cuda.memory_allocated(0)/1024**3:.1f}}GiB reserved={{torch.cuda.memory_reserved(0)/1024**3:.1f}}GiB')\n"
        f"    print(f'cuda:1 alloc={{torch.cuda.memory_allocated(1)/1024**3:.1f}}GiB reserved={{torch.cuda.memory_reserved(1)/1024**3:.1f}}GiB')\n"
        f"t0 = time.time()\n"
        f"try:\n"
        f"    {main_name}(**kwargs)\n"
        f"    elapsed = time.time() - t0\n"
        f'    print(f"[OK] {exp_name} {{elapsed:.0f}}s")\n'
        f"    # Persist models (in case experiment loaded from HF but didn't save)\n"
        f"    try:\n"
        f'        dst_s = os.path.join(WORKING, "qwen35-08b")\n'
        f'        dst_l = os.path.join(WORKING, "qwen35-4b")\n'
        f"        if os.path.isdir(dst_s):\n"
        f'            print(f"Small model persisted at {{dst_s}}")\n'
        f"        if os.path.isdir(dst_l):\n"
        f'            print(f"Large model persisted at {{dst_l}}")\n'
        f"    except Exception:\n"
        f"        pass\n"
        f"except Exception as e:\n"
        f'    print(f"[FAIL] {exp_name}: {{e}}")\n'
        f"    traceback.print_exc()\n"
        f"\n"
        f'print("\\nResults:")\n'
        f"if os.path.isdir(RES):\n"
        f"    try:\n"
        f"        for fn in sorted(os.listdir(RES)):\n"
        f'            print(f"  {{fn}} {{os.path.getsize(os.path.join(RES, fn)):,}} bytes")\n'
        f"    except OSError:\n"
        f"        pass\n"
    )
    cells.append(code_cell(runner_code))

    assert_no_bare_prism(cells)
    assert_cells_compile(cells)

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    out_path = os.path.join(out_dir, "kernel.ipynb")
    with open(out_path, "w") as f:
        json.dump(nb, f, indent=None, separators=(",", ":"))

    meta_path = os.path.join(out_dir, "kernel-metadata.json")
    meta = dict(METADATA_TEMPLATE)
    if kernel_id:
        meta["id"] = kernel_id
    if kernel_title:
        meta["title"] = kernel_title
    # slug omitted — let Kaggle derive from title to avoid 409 on stale slugs
    # if "/" in kernel_id:
    #     meta["slug"] = kernel_id.split("/")[-1]
    # If 409 persists: remove meta["id"] to force Kaggle to create new kernel
    # Self-source habit: list our own kernel id in kernel_sources so the
    # previous version's /kaggle/working (checkpoints!) is mounted at
    # /kaggle/input/<slug>/ on the next run (survives the working wipe).
    ks = list(kernel_sources or [])
    if kernel_id and kernel_id not in ks:
        ks.append(kernel_id)
    meta["kernel_sources"] = ks
    if dataset_sources:
        meta["dataset_sources"] = dataset_sources
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(
        f"Written {out_path} ({os.path.getsize(out_path):,} bytes, {len(cells)} cells)"
    )
    print(f"Written {meta_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--exp",
        required=False, default="",
        help="Path to exp file, e.g. experiments/exp13_domain_esg.py",
    )
    parser.add_argument(
        "--out", required=True, help="Output dir, e.g. kaggle_kernel/kernel-exp13/"
    )
    parser.add_argument(
        "--id", default="", help="Kaggle kernel id, e.g. voroninmichael/prism-exp13"
    )
    parser.add_argument("--title", default="Prism Experiment", help="Kernel title")
    parser.add_argument(
        "--sources", default=[], nargs="*", help="kernel_sources for persistence"
    )
    parser.add_argument(
        "--datasets",
        default=[],
        nargs="*",
        help="dataset_sources, e.g. voroninmichael/prism-exp16-targets",
    )
    parser.add_argument(
        "--runner-extra",
        default="",
        help="extra lines injected into the runner cell before the memory diagnostic",
    )
    parser.add_argument(
        "--extra-modules", default=[], nargs="*",
        help="extra prism modules to inline, e.g. prism.spectral prism.holonomy",
    )
    parser.add_argument(
        "--extra-local", default=[], nargs="*",
        help="local experiment helpers to inline (basenames), e.g. _e38_cache",
    )
    parser.add_argument(
        "--calib-pins", default=[], nargs="*",
        help="домены чьи закреплённые пулы (data/calib_pins/<dom>__*.json) инлайнятся в ядро",
    )
    parser.add_argument("--driver", default="",
                        help="DRIVER MODE: файл-драйвер (инлайнится последним cell'ом)")
    parser.add_argument("--files", default=[], nargs="*",
                        help="DRIVER MODE: rel-пути файлов в /kaggle/working/code (writer-cell)")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    build_kernel(
        args.exp,
        args.out,
        args.id,
        args.title,
        args.sources,
        args.datasets,
        runner_extra=args.runner_extra,
        extra_modules=args.extra_modules,
        extra_local=args.extra_local,
        calib_pins=args.calib_pins,
        driver_file=args.driver,
        bundle_files=args.files,
    )
