# pylint: skip-file
"""Regression tests for HF ``weight_map`` shard filename validation.

The conversion modules import heavy training-only dependencies (torch,
transformers, distributed checkpoint).  These tests load the *real* source
files with lightweight stubs so the validation logic is exercised on a plain
CPU Python, without installing the Ascend training stack or downloading any
model weights.

Layout (one definition per top-level package, no cross-package import):

  checkpoint/   -> definition in checkpoint/common/merge_dcp_to_hf.py
                   consumer: checkpoint/fsdp/custom_model_converter/magihuman.py
  mindspeed_mm/ -> definition in mindspeed_mm/fsdp/checkpoint/shard_name.py
                   consumers: mindspeed_mm/fsdp/tasks/checkpoint/utils.py
                              mindspeed_mm/fsdp/checkpoint/hf_checkpointer.py
"""

import ast
import importlib.abc
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file as np_save_file

REPO_ROOT = Path(__file__).resolve().parents[2]

# The only two places that may define the validator.
DEFINITIONS = [
    "checkpoint/common/merge_dcp_to_hf.py",
    "mindspeed_mm/fsdp/checkpoint/shard_name.py",
]

# Modules that must import (not re-define) the validator, and the exact
# package-local import each one is expected to use.
CONSUMERS = {
    "checkpoint/fsdp/custom_model_converter/magihuman.py": {
        "import_line": (
            "from checkpoint.common.merge_dcp_to_hf import "
            "find_safetensors_index, _safe_shard_name"
        ),
        "definition": "checkpoint/common/merge_dcp_to_hf.py",
        "call_sites": 1,
    },
    "mindspeed_mm/fsdp/tasks/checkpoint/utils.py": {
        "import_line": (
            "from mindspeed_mm.fsdp.checkpoint.shard_name import _safe_shard_name"
        ),
        "definition": "mindspeed_mm/fsdp/checkpoint/shard_name.py",
        "call_sites": 3,
    },
    "mindspeed_mm/fsdp/checkpoint/hf_checkpointer.py": {
        "import_line": (
            "from mindspeed_mm.fsdp.checkpoint.shard_name import _safe_shard_name"
        ),
        "definition": "mindspeed_mm/fsdp/checkpoint/shard_name.py",
        "call_sites": 1,
    },
}

# A definition source is also a caller of its own validator.
DEFINITION_CALL_SITES = {
    "checkpoint/common/merge_dcp_to_hf.py": 2,
    "mindspeed_mm/fsdp/checkpoint/shard_name.py": 0,
}

VALID_NAMES = [
    "model.safetensors",
    "model-00001-of-00005.safetensors",
    "model_00001-of-00002.safetensors",
    "shard.0.safetensors",
]

INVALID_NAMES = [
    "/etc/cron.d/evil.safetensors",
    "/tmp/evil.safetensors",
    "../../outside.safetensors",
    "sub/dir/model.safetensors",
    "..\\windows.safetensors",
    "model.safetensors.bak",
    "model.pt",
    ".hidden.safetensors",
    "model\x00.safetensors",
    "模型.safetensors",
    "model;rm -rf.safetensors",
    "a" * 250 + ".safetensors",
    "",
    None,
    123,
]


# --------------------------------------------------------------------------- #
# 1. Unit-level: extract and execute the real validator from each definition
# --------------------------------------------------------------------------- #
def _validator_source(rel):
    path = REPO_ROOT / rel
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    assigns = [
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id.startswith("_SHARD_") for t in node.targets)
    ]
    funcs = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_safe_shard_name"
    ]
    assert len(assigns) == 2, f"{rel}: expected 2 validator constants"
    assert len(funcs) == 1, f"{rel}: expected exactly one _safe_shard_name"
    module = ast.Module(body=assigns + funcs, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace["_safe_shard_name"], ast.dump(funcs[0], include_attributes=False)


@pytest.mark.parametrize("rel", DEFINITIONS)
def test_safe_shard_name_table(rel):
    validator, _ = _validator_source(rel)
    for good in VALID_NAMES:
        assert validator(good, "layer.0.weight") == good
    for bad in INVALID_NAMES:
        with pytest.raises(ValueError):
            validator(bad, "layer.0.weight")


def test_validator_definitions_are_identical():
    """The two package-local definitions must stay behaviourally identical."""
    dumps = {_validator_source(rel)[1] for rel in DEFINITIONS}
    assert len(dumps) == 1, "the two validator definitions have diverged"


def test_exactly_one_definition_per_package():
    """No consumer may re-introduce a fourth (or fifth) local copy."""
    total = 0
    for rel in list(DEFINITIONS) + list(CONSUMERS):
        source = (REPO_ROOT / rel).read_text(encoding="utf-8")
        total += source.count("def _safe_shard_name(")
    assert total == 2, f"expected 2 definitions repo-wide, found {total}"
    for rel in DEFINITIONS:
        source = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert source.count("def _safe_shard_name(") == 1, rel
        assert source.count("_SHARD_SUFFIX = ") == 1, rel


def test_consumers_import_package_local_validator():
    """Each consumer imports its own package's definition, never defines one."""
    for rel, spec in CONSUMERS.items():
        source = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert spec["import_line"] in source, f"{rel}: missing package-local import"
        assert "def _safe_shard_name" not in source, f"{rel}: local copy reintroduced"
        assert "_SHARD_SUFFIX" not in source, f"{rel}: local constants reintroduced"
        # The import source and the consumer belong to the same top-level
        # package: this is what keeps the patch free of cross-package coupling.
        assert spec["definition"].split("/")[0] == rel.split("/")[0], rel


def test_no_cross_package_validator_import():
    """mindspeed_mm must not reach back into checkpoint (and vice versa)."""
    for rel in list(CONSUMERS) + list(DEFINITIONS):
        source = (REPO_ROOT / rel).read_text(encoding="utf-8")
        if rel.startswith("mindspeed_mm/"):
            assert "from checkpoint." not in source, rel
            assert "import checkpoint" not in source, rel
        else:
            assert "from mindspeed_mm.fsdp.checkpoint.shard_name" not in source, rel


def _call_sites(rel):
    source = (REPO_ROOT / rel).read_text(encoding="utf-8")
    count = source.count("_safe_shard_name(")
    if rel in DEFINITIONS:
        count -= 1  # exclude the def itself
    return count


def test_every_module_wires_the_validator():
    """Guard against importing the validator but forgetting to call it."""
    for rel, expected in DEFINITION_CALL_SITES.items():
        assert _call_sites(rel) >= expected, (rel, _call_sites(rel), expected)
    for rel, spec in CONSUMERS.items():
        assert _call_sites(rel) >= spec["call_sites"], (rel, _call_sites(rel))


# --------------------------------------------------------------------------- #
# 2. Integration-level: load real modules with stubs and exercise write paths
# --------------------------------------------------------------------------- #
class _StubClass:
    """Universal stand-in: usable as a base class, callable, and attribute bag."""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return None

    def __getattr__(self, name):
        return _StubClass()


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        return _StubClass


_PRESETS = {
    "pydantic": {
        "validate_arguments": lambda func: func,
        "DirectoryPath": Path,
        "FilePath": Path,
    },
    "tqdm": {"tqdm": lambda iterable, *a, **k: iterable},
    "transformers.utils": {
        "SAFE_WEIGHTS_INDEX_NAME": "model.safetensors.index.json",
        "SAFE_WEIGHTS_NAME": "model.safetensors",
    },
}

_STUB_PREFIXES = (
    "torch", "transformers", "pydantic", "tqdm", "accelerate", "diffusers",
    "datasets", "checkpoint", "mindspeed_mm", "jsonargparse", "rich", "yaml",
    "einops", "numba", "av", "ftfy", "pandas", "pyarrow", "peft",
    "torchvision", "torchdata", "qwen_vl_utils",
)

# Importing these stub modules must yield the REAL validator, otherwise the
# consumers would silently receive a no-op stub and the integration checks
# below would pass without exercising any validation at all.
_SHARED_MODULES = {
    "checkpoint.common.merge_dcp_to_hf": "checkpoint/common/merge_dcp_to_hf.py",
    "mindspeed_mm.fsdp.checkpoint.shard_name": "mindspeed_mm/fsdp/checkpoint/shard_name.py",
}


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in _STUB_PREFIXES:
            return importlib.util.spec_from_loader(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        module = _StubModule(spec.name)
        module.__path__ = []
        return module

    def exec_module(self, module):
        for key, value in _PRESETS.get(module.__name__, {}).items():
            setattr(module, key, value)
        rel = _SHARED_MODULES.get(module.__name__)
        if rel is not None:
            module._safe_shard_name = _validator_source(rel)[0]


class _Recorder:
    def __init__(self):
        self.saved = []
        self.loaded = []

    def load_file(self, path, *args, **kwargs):
        self.loaded.append(Path(path))
        return {}

    def save_file(self, state_dict, path, metadata=None):
        target = Path(path)
        self.saved.append(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        np_save_file(
            {key: np.asarray(value) for key, value in state_dict.items()},
            str(target),
            metadata=metadata or {"format": "pt"},
        )


@pytest.fixture(scope="module")
def stub_env():
    recorder = _Recorder()
    fake_torch_safetensors = types.ModuleType("safetensors.torch")
    fake_torch_safetensors.load_file = recorder.load_file
    fake_torch_safetensors.save_file = recorder.save_file
    sys.modules["safetensors.torch"] = fake_torch_safetensors

    finder = _StubFinder()
    sys.meta_path.insert(0, finder)
    try:
        yield recorder
    finally:
        sys.meta_path.remove(finder)
        sys.modules.pop("safetensors.torch", None)


def _load_module(rel):
    path = REPO_ROOT / rel
    name = "_patched_" + rel.replace("/", "_").replace(".py", "")
    sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_merge_dcp_update_safetensors_files_blocks_traversal(tmp_path, stub_env):
    module = _load_module("checkpoint/common/merge_dcp_to_hf.py")
    save_dir = tmp_path / "out_merge"
    save_dir.mkdir()
    weight = np.zeros(4, dtype=np.float32)

    # absolute path + parent traversal must be rejected before any write
    for malicious in (str(tmp_path / "escape.safetensors"), "../escape.safetensors"):
        stub_env.saved.clear()
        with pytest.raises(ValueError):
            module.update_safetensors_files(save_dir, {"w": weight}, {"w": malicious})
        assert not (tmp_path / "escape.safetensors").exists()
        assert stub_env.saved == []

    # a normal shard still works
    shard = "model-00001-of-00001.safetensors"
    stub_env.saved.clear()
    module.update_safetensors_files(save_dir, {"w": weight}, {"w": shard})
    assert (save_dir / shard).is_file()
    assert all(str(p).startswith(str(save_dir)) for p in stub_env.saved)


def test_fsdp_utils_update_safetensors_files_blocks_traversal(tmp_path, stub_env):
    module = _load_module("mindspeed_mm/fsdp/tasks/checkpoint/utils.py")
    save_dir = tmp_path / "out_utils"
    save_dir.mkdir()
    index = save_dir / "model.safetensors.index.json"
    weight = np.zeros(4, dtype=np.float32)

    index.write_text(json.dumps({"weight_map": {"w": "../escape.safetensors"}}), encoding="utf-8")
    stub_env.saved.clear()
    with pytest.raises(ValueError):
        module.update_safetensors_files(save_dir, {"w": weight})
    assert not (tmp_path / "escape.safetensors").exists()
    assert stub_env.saved == []

    index.write_text(json.dumps({"weight_map": {"w": "model.safetensors"}}), encoding="utf-8")
    stub_env.saved.clear()
    module.update_safetensors_files(save_dir, {"w": weight})
    assert (save_dir / "model.safetensors").is_file()


def test_worker_entry_rejects_malicious_shard_name(tmp_path, stub_env):
    """Both _process_single_dcp_shard workers validate before touching disk."""
    cases = [
        # merge_dcp_to_hf.py: 8 positional args (definition source)
        ("checkpoint/common/merge_dcp_to_hf.py",
         (0, "../../escape.safetensors", [], tmp_path, tmp_path,
          None, None, {})),
        # tasks/checkpoint/utils.py: 9 positional args (extra to_bf16)
        ("mindspeed_mm/fsdp/tasks/checkpoint/utils.py",
         (0, "../../escape.safetensors", [], tmp_path, tmp_path,
          None, None, False, {})),
    ]
    for rel, args in cases:
        module = _load_module(rel)
        with pytest.raises(ValueError):
            module._process_single_dcp_shard(*args)
        assert not (tmp_path / "escape.safetensors").exists()
