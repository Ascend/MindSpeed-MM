# pylint: skip-file
"""Regression tests for PMCC annotation ``image`` path validation.

``pmcc_qwen3vl.py`` imports training-only dependencies (transformers,
ai_asset_obfuscate, mindspeed_mm data utils). These tests compile only the
module-level constants, the two local helpers and the ``Qwen3VLPMCC`` class
from the *real* source file, injecting lightweight stubs for the heavy
globals. No Ascend stack, NPU or model weights are required.
"""

import ast
import json
import os
import stat
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE = REPO_ROOT / "mindspeed_mm" / "tools" / "pmcc" / "pmcc_qwen3vl.py"

VALID_IMAGES = [
    "a.jpg",
    "a.JPEG",
    "sub/a.png",
    "dir.name/x.webp",
    "x-y_z.bmp",
    "a.jpeg",
]

INVALID_IMAGES = [
    "/etc/passwd",
    "/tmp/a.jpg",
    "../../outside.jpg",
    "sub/../../outside.jpg",
    "sub/../a.jpg",
    "./a.jpg",
    "a//b.jpg",
    "x.jpg/",
    "sub/",
    "..\\windows.jpg",
    "a\\b.jpg",
    "a.txt",
    "a.jpg.bak",
    "a.jpg\x00.png",
    "",
    None,
    123,
    b"a.jpg",
]


class _Tokenizer:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()


class _Processor:
    pass


class _Template:
    def encode_multiturn(self, *args, **kwargs):
        return [(1, 2), (3, 4)]


class _Plugin:
    def process_messages(self, *args, **kwargs):
        return []


class _ProcessorArguments:
    def __init__(self, *args, **kwargs):
        pass


class _ImageObj:
    def __init__(self, *args, **kwargs):
        pass

    def set_seed_content(self, *args, **kwargs):
        pass

    def image_bytearray_obf(self, data):
        return b"OBF:" + bytes(data)


class _TextObj:
    def __init__(self, *args, **kwargs):
        pass

    def set_seed_content(self, *args, **kwargs):
        pass

    def data_1d_obf(self, token):
        return int(token) if isinstance(token, int) else 0


class _ModelAssetObfuscation:
    @staticmethod
    def create_model_obfuscation(*args, **kwargs):
        return _Template()


class _ModelType:
    QWEN3_VL = object()


def _load_module():
    """Compile a slimmed copy of the real source (no heavy imports)."""
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
    kept = []
    const_names = {"VOCAB_SIZE", "IMAGE_MAX_PIXELS", "TOKEN_WHITE_LIST", "_IMAGE_EXT"}
    helper_names = {"_resolve_within", "_write_new_file"}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in const_names for t in node.targets):
            kept.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in helper_names:
            kept.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "Qwen3VLPMCC":
            kept.append(node)
    assert len([n for n in kept if isinstance(n, ast.ClassDef)]) == 1

    module = ast.Module(body=kept, type_ignores=[])
    ast.fix_missing_locations(module)
    ns = {
        "__name__": "_pmcc_under_test",
        "__file__": str(SOURCE),
        "os": os,
        "json": json,
        "stat": stat,
        "AutoTokenizer": _Tokenizer,
        "ModelAssetObfuscation": _ModelAssetObfuscation,
        "ModelType": _ModelType,
        "DataAssetObfuscation": _TextObj,
        "ImageDataAssetObfuscation": _ImageObj,
        "get_template_and_fix_tokenizer": lambda *a, **k: _Template(),
        "get_mm_plugin": lambda *a, **k: _Plugin(),
        "ProcessorArguments": _ProcessorArguments,
        "load_tokenizer": lambda *a, **k: {"processor": _Processor()},
    }
    exec(compile(module, str(SOURCE), "exec"), ns)
    return ns


NS = _load_module()
resolve_within = NS["_resolve_within"]
write_new_file = NS["_write_new_file"]
Qwen3VLPMCC = NS["Qwen3VLPMCC"]


def _make_pmcc():
    return Qwen3VLPMCC("fake-model", "seed")


def _annotation(image):
    return {
        "image": image,
        "conversations": [
            {"from": "human", "value": "q"},
            {"from": "gpt", "value": "a"},
        ],
    }


@pytest.mark.parametrize("image", VALID_IMAGES)
def test_resolve_within_accepts_valid(image, tmp_path):
    base = tmp_path / "images"
    base.mkdir()
    resolved = resolve_within(str(base), image)
    assert os.path.isabs(resolved)
    assert os.path.commonpath(
        [os.path.realpath(str(base)), resolved]) == os.path.realpath(str(base))
    assert resolved.endswith(image)


@pytest.mark.parametrize("image", INVALID_IMAGES)
def test_resolve_within_rejects_invalid(image, tmp_path):
    base = tmp_path / "images"
    base.mkdir()
    with pytest.raises(ValueError):
        resolve_within(str(base), image)


def test_resolve_within_blocks_symlinked_subdir(tmp_path):
    base = tmp_path / "images"
    base.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (base / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes base"):
        resolve_within(str(base), "link/a.jpg")


def test_write_new_file_creates_owner_only(tmp_path):
    path = tmp_path / "out.bin"
    write_new_file(str(path), b"payload")
    assert path.read_bytes() == b"payload"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_write_new_file_refuses_overwrite(tmp_path):
    path = tmp_path / "out.bin"
    path.write_bytes(b"original")
    with pytest.raises(OSError):
        write_new_file(str(path), b"replacement")
    assert path.read_bytes() == b"original"


def test_write_new_file_refuses_symlink(tmp_path):
    target = tmp_path / "target.bin"
    target.write_bytes(b"original")
    link = tmp_path / "link.bin"
    link.symlink_to(target)
    with pytest.raises(OSError):
        write_new_file(str(link), b"replacement")
    assert target.read_bytes() == b"original"


def test_obf_image_writes_obfuscated_bytes(tmp_path):
    src = tmp_path / "a.jpg"
    src.write_bytes(b"RAW")
    dst = tmp_path / "obf" / "a.jpg"
    dst.parent.mkdir()
    _make_pmcc()._obf_image(str(src), str(dst), _ImageObj())
    assert dst.read_bytes() == b"OBF:RAW"
    assert stat.S_IMODE(dst.stat().st_mode) == 0o600


def test_obf_image_refuses_existing_target(tmp_path):
    src = tmp_path / "a.jpg"
    src.write_bytes(b"RAW")
    dst = tmp_path / "keep.bin"
    dst.write_bytes(b"KEEP")
    with pytest.raises(OSError):
        _make_pmcc()._obf_image(str(src), str(dst), _ImageObj())
    assert dst.read_bytes() == b"KEEP"


def test_obfuscate_data_normal_flow(tmp_path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "a.jpg").write_bytes(b"RAW")
    src_json = tmp_path / "ann.json"
    src_json.write_text(json.dumps([_annotation("a.jpg")]), encoding="utf-8")
    obf_json = tmp_path / "obf.json"
    _make_pmcc().obfuscate_data(
        str(src_json), str(src_dir), str(obf_json), str(tmp_path / "obf"))
    data = json.loads(obf_json.read_text(encoding="utf-8"))
    assert len(data) == 1
    assert data[0]["images"] == ["a.jpg"]
    assert data[0]["messages"]
    assert (tmp_path / "obf" / "a.jpg").read_bytes() == b"OBF:RAW"
    assert stat.S_IMODE(obf_json.stat().st_mode) == 0o600


def test_obfuscate_data_rejects_traversal_and_absolute(tmp_path, capsys):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "a.jpg").write_bytes(b"RAW")
    victim = tmp_path / "victim.jpg"
    victim.write_bytes(b"KEEP")
    src_json = tmp_path / "ann.json"
    src_json.write_text(json.dumps([
        _annotation("../../victim.jpg"),
        _annotation(str(victim)),
        _annotation("a.jpg"),
    ]), encoding="utf-8")
    obf_json = tmp_path / "obf.json"
    with pytest.raises(RuntimeError, match="invalid image entries rejected"):
        _make_pmcc().obfuscate_data(
            str(src_json), str(src_dir), str(obf_json), str(tmp_path / "obf"))
    out = capsys.readouterr().out
    assert "[WARNING]" in out
    assert "index 0" in out and "index 1" in out
    assert "../../victim.jpg" in out
    data = json.loads(obf_json.read_text(encoding="utf-8"))
    assert len(data) == 1
    assert data[0]["images"] == ["a.jpg"]
    assert victim.read_bytes() == b"KEEP"


def test_obfuscate_data_refuses_existing_output(tmp_path, capsys):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "a.jpg").write_bytes(b"RAW")
    obf_dir = tmp_path / "obf"
    obf_dir.mkdir()
    (obf_dir / "a.jpg").write_bytes(b"KEEP")
    src_json = tmp_path / "ann.json"
    src_json.write_text(json.dumps([_annotation("a.jpg")]), encoding="utf-8")
    obf_json = tmp_path / "obf.json"
    with pytest.raises(RuntimeError, match="invalid image entries rejected"):
        _make_pmcc().obfuscate_data(
            str(src_json), str(src_dir), str(obf_json), str(obf_dir))
    assert (obf_dir / "a.jpg").read_bytes() == b"KEEP"
    assert "[WARNING]" in capsys.readouterr().out


def test_source_has_no_unsafe_join_or_wb_write():
    text = SOURCE.read_text(encoding="utf-8")
    assert 'os.path.join(src_img_dir, item["image"])' not in text
    assert 'os.path.join(obf_img_dir, item["image"])' not in text
    assert "open(dst_img_path, 'wb')" not in text
    assert "except Exception as e:" not in text


def test_helpers_are_wired():
    text = SOURCE.read_text(encoding="utf-8")
    assert text.count("_resolve_within(") >= 3
    assert text.count("_write_new_file(") >= 2
    assert "_IMAGE_EXT" in text


def test_obfuscate_data_creates_parent_for_nested_image(tmp_path):
    src_dir = tmp_path / "src"
    (src_dir / "sub").mkdir(parents=True)
    (src_dir / "sub" / "a.png").write_bytes(b"RAW")
    src_json = tmp_path / "ann.json"
    src_json.write_text(json.dumps([_annotation("sub/a.png")]), encoding="utf-8")
    obf_json = tmp_path / "obf.json"
    _make_pmcc().obfuscate_data(
        str(src_json), str(src_dir), str(obf_json), str(tmp_path / "obf"))
    data = json.loads(obf_json.read_text(encoding="utf-8"))
    assert len(data) == 1
    assert data[0]["images"] == [os.path.join("sub", "a.png")]
    assert (tmp_path / "obf" / "sub" / "a.png").read_bytes() == b"OBF:RAW"


def test_obfuscate_data_missing_source_is_rejected(tmp_path, capsys):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    src_json = tmp_path / "ann.json"
    src_json.write_text(json.dumps([_annotation("missing.jpg")]), encoding="utf-8")
    obf_json = tmp_path / "obf.json"
    with pytest.raises(RuntimeError, match="invalid image entries rejected"):
        _make_pmcc().obfuscate_data(
            str(src_json), str(src_dir), str(obf_json), str(tmp_path / "obf"))
    out = capsys.readouterr().out
    assert "[WARNING]" in out
    assert "index 0" in out
    assert "source file is missing" in out
    assert json.loads(obf_json.read_text(encoding="utf-8")) == []


def test_output_parent_is_created_before_write():
    text = SOURCE.read_text(encoding="utf-8")
    assert "os.makedirs(os.path.dirname(obf_img_path), exist_ok=True)" in text


def test_static_repro_after_fix(tmp_path):
    base = tmp_path / "obf_images"
    base.mkdir()

    def escaped(image):
        try:
            target = resolve_within(str(base), image)
        except ValueError:
            return False
        return os.path.commonpath(
            [os.path.realpath(str(base)), target]) != os.path.realpath(str(base))

    assert escaped("a.jpg") is False
    assert escaped("../../../home/op/.ssh/authorized_keys") is False
    assert escaped(os.path.abspath(str(tmp_path / "authorized_keys"))) is False
