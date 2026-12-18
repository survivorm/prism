"""CORE2: `import prism` обязан быть лёгким (PEP 562 lazy `__init__`).

Контракт (PROMPT_CORE2_LAZY_INIT.md):
(a) в процессе, где torch/datasets/transformers недоступны, `import prism` проходит и
    `prism.artifact_io.dump_json_atomic` пишет валидный JSON;
(b) там же обращение к символу, которому нужен torch, падает `ModuleNotFoundError`,
    в тексте которого есть ИМЯ отсутствующего модуля и ИМЯ запрошенного символа;
(c) без блокировки резолвится каждый публичный символ — список сверяется с замороженным
    снимком публичного API (73 имени, снят механически с `prism/__init__.py` до ленивости),
    плюс `from prism.<mod> import ...` работает как работал;
(d) мутационная пара: та же петля (c) на подменённой записи таблицы маршрутизации обязана
    упасть. Без падающей мутации (c) — тавтология.

Каждый сценарий — в отдельном процессе: блокировка модулей и кэш `__getattr__` должны быть
честными, а не унаследованными от pytest-процесса (в нём torch уже импортирован).
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])

# Замороженный снимок публичного API: [a-z_A-Z]+ имена из `__all__` до ленивости
# (git show HEAD~:prism/__init__.py, ast-разбор). Править можно только добавлением символа
# и обязаны then править docs/prism_api.
FROZEN_PUBLIC_API = [
    "jacobian_gap",
    "compute_esg",
    "compute_esg_per_sample",
    "cross_positional_gramian",
    "compute_jacobian_for_tokens",
    "compute_hidden_jacobian",
    "compute_hidden_jacobian_rows",
    "softmax_jacobian",
    "uniform_centered",
    "bridge_rows_backward",
    "h_norm_at_perturbed_h",
    "load_calibration_data",
    "extract_embeddings",
    "uniform_layer_mapping",
    "get_layer_types",
    "build_global_token_set",
    "run_layer_diagnostics",
    "run_identity_test",
    "run_heatmap",
    "select_pairs",
    "classify_pair",
    "find_targets_dir",
    "SVDCache",
    "MetricCache",
    "bootstrap_ci",
    "bootstrap_ci_paired",
    "deterministic_mode",
    "iter_position_pairs",
    "top_r_svd",
    "spectrum_from_gramian",
    "eigengap",
    "eigengap_min",
    "entropy_effective_rank",
    "stable_rank",
    "participation_ratio",
    "snr_top1_vs_rest",
    "snr_e14",
    "snr_e14_parts",
    "gauge_share",
    "gauge_share_top1",
    "procrustes_align",
    "holonomy_accumulate",
    "holonomy_spectrum",
    "geodesic_curvature",
    "eigenframe_basis",
    "holonomy_along_path",
    "holonomy_along_2d_loop",
    "build_M_K",
    "decompose_w_vs_uhat",
    "v_pred_from_JT",
    "EditSpec",
    "make_base",
    "make_readout_pull",
    "make_random_ortho",
    "make_random_matched",
    "make_tail_only",
    "apply_edit",
    "apply_edit_and_cache",
    "calibrate_noise_floor",
    "validate_signal",
    "permutation_max_statistic",
    "generate_null",
    "cluster_based_permutation",
    "zigzag_persistence",
    "project_to_subspace",
    "project_to_pca_subspace",
    "ExperimentSpec",
    "OutputArtifacts",
    "run_spec",
    "run_many",
    "validate_spec",
    "load_artifacts",
    "default_output_subdir",
    # 16.12 — осознанное расширение API: LOPO-машина в ядре (prism/lopo.py),
    # вынесена из experiments/e16/e16s_lopo_proj_floor.py по указанию оператора.
    "lopo_direction",
    "row_channels",
    "cluster_multiset_stats",
    "mix_band_power",
]

# Имитация Kaggle-light (тот же механизм, что в /tmp/noheavy.py родителя).
BLOCK = """
import sys, importlib.abc
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in ('torch', 'datasets', 'transformers'):
            raise ModuleNotFoundError(f"NO {name} В ЛЁГКОМ ОКРУЖЕНИИ (имитация Kaggle-light)")
        return None
sys.meta_path.insert(0, Block())
for m in list(sys.modules):
    if m.split('.')[0] in ('torch', 'datasets', 'transformers'):
        del sys.modules[m]
"""

# Общая петля теста (c) — её же использует мутационная пара (d), чтобы падение было
# падением именно этого кода, а не его копии.
LOOP = """
import json, prism
bad = []
for name in list(prism.__all__):
    try:
        getattr(prism, name)
    except Exception as e:
        bad.append(f"{name}: {type(e).__name__}: {e}")
print("BAD " + json.dumps(bad, ensure_ascii=False), flush=True)
print("API " + json.dumps(list(prism.__all__)), flush=True)
"""

# Догрузка к (c): `from prism.<mod> import ...` и attribute-доступ работают как раньше.
TAIL = """
from prism.model.jacobian import softmax_jacobian as _sj
from prism.core.permutation import generate_null as _gn
import prism as _p
assert _p.softmax_jacobian is _sj and _p.generate_null is _gn
assert _p.permutation.generate_null is _gn
print("TAIL_OK")
"""


def _run(code, block=True):
    src = (BLOCK if block else "") + code
    return subprocess.run(
        [sys.executable, "-c", src],
        capture_output=True, text=True, cwd=ROOT, timeout=600,
    )


def _tag(stdout, tag):
    for line in stdout.splitlines():
        if line.startswith(tag + " "):
            return json.loads(line[len(tag) + 1:])
    raise AssertionError(f"нет строки {tag} в выводе:\n{stdout}")


def test_a_light_import_and_dump():
    """(a) без torch/datasets/transformers: import prism проходит, dump пишет JSON."""
    out = Path(ROOT) / ".tmp_core2_light.json"
    r = _run(
        "import sys, json, prism\n"
        "for h in ('torch', 'datasets', 'transformers'):\n"
        "    assert h not in sys.modules, f'{h} всё ещё в sys.modules после import prism'\n"
        f"prism.artifact_io.dump_json_atomic({{'name': 'core2-light', 'v': [1, 2.5, None, 'ю']}}, {str(out)!r})\n"
        "print('LIGHT_OK', len(sys.modules))\n"
    )
    try:
        assert r.returncode == 0, f"rc={r.returncode}\nSTDOUT{r.stdout}\nSTDERR{r.stderr}"
        assert "LIGHT_OK" in r.stdout
        assert json.loads(out.read_text(encoding="utf-8")) == {
            "name": "core2-light", "v": [1, 2.5, None, "ю"]
        }
    finally:
        out.unlink(missing_ok=True)


def test_b_missing_dep_error_names_symbol_and_module():
    """(b) позитивный контроль громкости: в тексте ошибки — имя модуля и имя символа."""
    r = _run("from prism import compute_jacobian_for_tokens\n")
    assert r.returncode != 0, f"ожидали падение, получили:\n{r.stdout}"
    err = r.stderr
    assert "ModuleNotFoundError" in err, err
    assert "torch" in err, f"в ошибке нет имени отсутствующего модуля:\n{err}"
    assert "compute_jacobian_for_tokens" in err, f"в ошибке нет имени символа:\n{err}"


def test_c_public_api_fully_resolves():
    """(c) все публичные символы резолвятся; список == замороженный снимок API."""
    r = _run(LOOP + TAIL, block=False)
    # порядок проверок важен: сначала сам результат петли (c), потом rc-косвенности
    bad = _tag(r.stdout, "BAD")
    assert bad == [], f"не разрешились символы: {bad}\nSTDERR{r.stderr}"
    api = _tag(r.stdout, "API")
    assert api == FROZEN_PUBLIC_API, (
        "публичный API изменился относительно снимка: "
        f"было {len(FROZEN_PUBLIC_API)}, стало {len(api)}; "
        f"разница {sorted(set(FROZEN_PUBLIC_API) ^ set(api))}"
    )
    assert r.returncode == 0, f"rc={r.returncode}\nSTDOUT{r.stdout}\nSTDERR{r.stderr}"
    assert "TAIL_OK" in r.stdout


def test_d_mutation_pair_broken_route_is_caught():
    """(d) мутационная пара: битая запись таблицы -> петля (c) обязана упасть.

    Иначе (c) не чувствительна к содержимому таблицы маршрутизации, т.е. тавтология.
    """
    r = _run(
        "import prism\n"
        "prism._LAZY['softmax_jacobian'] = 'no_such_module_core2_mutation'\n"
        "prism.__dict__.pop('softmax_jacobian', None)\n"
        + LOOP,
        block=False,
    )
    assert r.returncode == 0, f"rc={r.returncode}\nSTDOUT{r.stdout}\nSTDERR{r.stderr}"
    bad = _tag(r.stdout, "BAD")
    assert bad, (
        "МУТАЦИЯ НЕ ОБНАРУЖЕНА: битая запись таблицы маршрутизации не сломала петлю (c) — "
        "тест (c) бессилен"
    )
    assert any("no_such_module_core2_mutation" in m for m in bad), bad
