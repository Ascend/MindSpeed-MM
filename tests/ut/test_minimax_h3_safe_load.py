# pylint: skip-file
"""Regression tests for MiniMax-H3 precomputed-cache safe loading.

The dataset module imports the Ascend training stack (torch, torch_npu,
data_register). These tests load the REAL source with lightweight stubs via
``ast`` extraction, so the validation logic is exercised on a plain CPU
Python without installing the training stack or deserializing any real cache.

Scope note: this patch fixes ONE unsafe loader. The other six
``weights_only=False`` sites in the repository are explicitly registered as
residual in another case; these tests do not claim the whole repo is clean.
"""

import ast
import pickle
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

H3 = "mindspeed_mm/fsdp/data/datasets/minimax_h3/minimax_h3_precomputed_dataset.py"
README = "examples/minimax_h3/README.md"
PEERS = [
    "mindspeed_mm/fsdp/data/datasets/magihuman/magihuman_precomputed_dataset.py",
    "mindspeed_mm/fsdp/data/datasets/ltx2/ltx2_precomputed_dataset.py",
]
DCP_CHECKPOINTER = "mindspeed_mm/fsdp/checkpoint/dcp_checkpointer.py"


def source(rel):
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def tree_of(rel):
    path = REPO_ROOT / rel
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def class_of(tree):
    nodes = [n for n in tree.body
             if isinstance(n, ast.ClassDef)
             and n.name == "MiniMaxH3PrecomputedDataset"]
    assert len(nodes) == 1
    return nodes[0]


def method_of(tree, name):
    nodes = [n for n in class_of(tree).body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
             and n.name == name]
    assert len(nodes) == 1, f"expected exactly one {name}"
    return nodes[0]


# --------------------------------------------------------------------------- #
# lightweight real-module harness
# --------------------------------------------------------------------------- #
class _FakeDataset:
    pass


class _FakeRegister:
    def register(self, name):
        return lambda cls: cls


class _FakeTensor(str):
    """Stand-in for a tensor: behaves as its tag for assertions, and exposes
    the minimal geometry API used by ``__getitem__`` / ``_fill_packed_fields``.

    The upstream master added a geometry validation step that calls ``dim()``,
    ``shape``, ``numel()`` and indexing on the cached tensors. Keeping those
    methods on the stub lets the same test exercise the safe loader on both
    the PR base and any newer master without coupling to torch internals.
    """

    def __new__(cls, tag="TENSOR", shape=()):
        obj = super().__new__(cls, tag)
        obj.shape = tuple(shape)
        return obj

    def dim(self):
        return len(self.shape)

    def numel(self):
        result = 1
        for size in self.shape:
            result *= size
        return result

    def contiguous(self):
        return self

    def view(self, *args, **kwargs):
        return self

    def __getitem__(self, key):
        if not self.shape:
            return self
        if isinstance(key, tuple):
            return self.shape[key[0]]
        return self.shape[key]


class _TorchStub(types.ModuleType):
    def __init__(self):
        super().__init__("torch")
        self.int64 = "int64"
        self.bool = "bool"
        self.calls = []
        self.result = None
        self.error = None

    def load(self, path, **kwargs):
        self.calls.append((Path(path), dict(kwargs)))
        if self.error is not None:
            raise self.error
        return self.result

    def cat(self, tensors, dim=0):
        return ("CAT", tuple(tensors))

    def ones(self, size, dtype=None):
        return _FakeTensor("ONES", (size,))

    def zeros(self, size, dtype=None):
        return _FakeTensor("ZEROS", (size,))


def load_real_class(torch_stub):
    """Exec the real module-level constants, _param and the dataset class."""
    tree = tree_of(H3)
    keep = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id.startswith("_PACKED_")
            for t in node.targets
        ):
            keep.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "_param":
            keep.append(node)
        elif (isinstance(node, ast.ClassDef)
              and node.name == "MiniMaxH3PrecomputedDataset"):
            keep.append(node)
    assert len(keep) == 4, "unexpected module layout"
    module = ast.Module(body=keep, type_ignores=[])
    ast.fix_missing_locations(module)
    ns = {
        "pickle": pickle,
        "Path": Path,
        "torch": torch_stub,
        "Dataset": _FakeDataset,
        "data_register": _FakeRegister(),
    }
    exec(compile(module, str(REPO_ROOT / H3), "exec"), ns)
    return ns["MiniMaxH3PrecomputedDataset"], ns


def sample_triple(ns):
    # Geometry values are chosen so that the master-side
    # ``_fill_packed_fields`` validation holds: 1*1*1 video rows and
    # 1*1 audio rows match the single-row position tensors below.
    packed = {k: _FakeTensor("TENSOR", (1,)) for k in ns["_PACKED_TENSOR_KEYS"]}
    packed.update({k: 1 for k in ns["_PACKED_INT_KEYS"]})
    packed["img_position_ids"] = _FakeTensor("POS")
    shared = {
        "input_latents": _FakeTensor("IL", (1, 1, 1, 1, 1)),
        "audio_input_latents": _FakeTensor("AIL", (1, 1, 1)),
    }
    positive = {"prompt_embeds": "PE", "packed": packed}
    return shared, positive, None


def make_dataset(cls, path):
    ds = object.__new__(cls)
    ds.cache_files = [Path(path)]
    ds.dataset_repeat = 1
    return ds


# --------------------------------------------------------------------------- #
# 1. static source invariants
# --------------------------------------------------------------------------- #
def test_no_unrestricted_loader_in_production_source():
    text = source(H3)
    assert "weights_only=False" not in text
    assert "weights_only = False" not in text
    assert "add_safe_globals" not in text
    assert "safe_globals" not in text


def test_only_one_torch_load_and_it_is_safe():
    func = method_of(tree_of(H3), "_safe_torch_load")
    calls = [
        n for n in ast.walk(func)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "load"
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "torch"
    ]
    assert len(calls) == 1, "exactly one torch.load, no fallback branch"
    kw = {k.arg: k.value for k in calls[0].keywords}
    assert isinstance(kw["weights_only"], ast.Constant)
    assert kw["weights_only"].value is True
    assert isinstance(kw["map_location"], ast.Constant)
    assert kw["map_location"].value == "cpu"


def test_import_set_stays_minimal():
    """Only the stdlib pickle import is added; no framework / shared module."""
    mods = []
    for node in ast.walk(tree_of(H3)):
        if isinstance(node, ast.Import):
            mods.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.append(node.module)
    assert set(mods) == {
        "pickle", "pathlib", "torch", "torch.utils.data",
        "mindspeed_mm.fsdp.utils.register",
    }, mods
    text = source(H3)
    assert "import re" not in text


def test_getitem_delegates_to_safe_loader():
    func = method_of(tree_of(H3), "__getitem__")
    segment = ast.get_source_segment(source(H3), func)
    assert "_safe_torch_load(" in segment
    assert "torch.load(" not in segment


def test_readme_matches_implementation():
    text = source(README)
    assert "weights_only=False" not in text, "README still documents unsafe load"
    assert "weights_only=True" in text
    assert "重新生成" in text
    assert "不会回退" in text


def test_peer_loaders_keep_the_safe_baseline():
    for rel in PEERS:
        assert "weights_only=True" in source(rel), rel


def test_residual_sites_are_not_claimed_clean():
    """This patch changes ONE loader; dcp_checkpointer stays as residual."""
    assert "weights_only=False" in source(DCP_CHECKPOINTER)


# --------------------------------------------------------------------------- #
# 2. real execution of the extracted production code
# --------------------------------------------------------------------------- #
def test_safe_load_passes_weights_only_true():
    stub = _TorchStub()
    cls, ns = load_real_class(stub)
    stub.result = sample_triple(ns)
    result = cls._safe_torch_load(Path("/tmp/cache/one.pth"))
    assert result == stub.result
    assert len(stub.calls) == 1
    path, kwargs = stub.calls[0]
    assert path == Path("/tmp/cache/one.pth")
    assert kwargs == {"map_location": "cpu", "weights_only": True}


def test_safe_load_error_is_actionable_and_preserves_cause():
    stub = _TorchStub()
    cls, _ = load_real_class(stub)
    stub.error = pickle.UnpicklingError("Weights only load failed")
    legacy = Path("/tmp/cache/legacy.pth")
    with pytest.raises(RuntimeError) as exc:
        cls._safe_torch_load(legacy)
    msg = str(exc.value)
    assert str(legacy) in msg
    assert "weights_only=True" in msg
    assert "Regenerate" in msg
    assert "no fallback to an unrestricted loader" in msg
    assert isinstance(exc.value.__cause__, pickle.UnpicklingError)


def test_safe_load_does_not_swallow_unrelated_errors():
    """A too-broad except would silently hide real I/O failures."""
    stub = _TorchStub()
    cls, _ = load_real_class(stub)
    stub.error = FileNotFoundError("cache removed")
    with pytest.raises(FileNotFoundError):
        cls._safe_torch_load(Path("/tmp/cache/missing.pth"))


def test_getitem_builds_output_with_safe_loader():
    stub = _TorchStub()
    cls, ns = load_real_class(stub)
    stub.result = sample_triple(ns)
    ds = make_dataset(cls, "/tmp/cache/one.pth")
    out = ds.__getitem__(0)
    assert out["input_latents"] == "IL"
    assert out["audio_input_latents"] == "AIL"
    assert out["prompt_embeds"] == "PE"
    assert out["packed_cond_rows"] == 0
    assert isinstance(out["packed_img_position_ids_bits"], _FakeTensor)
    for key in ns["_PACKED_TENSOR_KEYS"]:
        assert out[f"packed_{key}"] == "TENSOR"
    for key in ns["_PACKED_INT_KEYS"]:
        assert out[f"packed_{key}"] == 1
    assert stub.calls[0][1] == {"map_location": "cpu", "weights_only": True}


def test_getitem_rejects_legacy_cache_before_unpacking():
    stub = _TorchStub()
    cls, _ = load_real_class(stub)
    stub.error = pickle.UnpicklingError("PIL object not allowed")
    ds = make_dataset(cls, "/tmp/cache/legacy.pth")
    with pytest.raises(RuntimeError) as exc:
        ds.__getitem__(0)
    assert "Regenerate" in str(exc.value)
    assert len(stub.calls) == 1  # no retry / no fallback load


def test_collate_fn_contract_unchanged():
    """The patch must not alter the dataset's batch-size contract."""
    stub = _TorchStub()
    cls, _ = load_real_class(stub)
    assert cls.collate_fn(["ONLY_ONE"]) == "ONLY_ONE"
    with pytest.raises(ValueError):
        cls.collate_fn(["a", "b"])
