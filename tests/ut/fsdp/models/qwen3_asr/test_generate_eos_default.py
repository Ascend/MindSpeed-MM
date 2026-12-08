import ast
import copy
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

SOURCE = Path(__file__).resolve().parents[5] / "mindspeed_mm/fsdp/models/qwen3_asr/modeling_qwen3_asr.py"


def test_generate_creates_eos_list_per_call_and_preserves_explicit_none():
    tree = ast.parse(SOURCE.read_text(), filename=str(SOURCE))
    method = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "generate")
    captured = []
    thinker = SimpleNamespace(generate=lambda **kwargs: captured.append(kwargs) or "result")
    namespace = {
        "Optional": Optional,
        "torch": SimpleNamespace(Tensor=object, no_grad=lambda: (lambda function: function)),
        "self": SimpleNamespace(thinker=thinker),
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(SOURCE), "exec"), namespace)

    assert namespace["generate"](namespace["self"], input_ids=None) == "result"
    assert namespace["generate"](namespace["self"], input_ids=None) == "result"
    assert namespace["generate"](namespace["self"], input_ids=None, eos_token_id=None) == "result"
    assert captured[0]["eos_token_id"] == [151645, 151643]
    assert captured[1]["eos_token_id"] == [151645, 151643]
    assert captured[0]["eos_token_id"] is not captured[1]["eos_token_id"]
    assert captured[2]["eos_token_id"] is None

    default = inspect.signature(namespace["generate"]).parameters["eos_token_id"].default
    assert default == (151645, 151643)
    assert json.loads(json.dumps(default)) == [151645, 151643]
    assert namespace["generate"](namespace["self"], input_ids=None, eos_token_id=copy.deepcopy(default)) == "result"
    assert captured[3]["eos_token_id"] == [151645, 151643]
    assert isinstance(captured[3]["eos_token_id"], list)
