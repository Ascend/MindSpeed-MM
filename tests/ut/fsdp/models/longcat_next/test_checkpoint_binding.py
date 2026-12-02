import ast
from pathlib import Path

SOURCE = (
    Path(__file__).resolve().parents[5]
    / "mindspeed_mm/fsdp/models/longcat_next/modular_longcat_next_visual.py"
)


def test_checkpoint_forward_binds_current_layer():
    tree = ast.parse(SOURCE.read_text(), filename=str(SOURCE))
    function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "custom_forward"
    )
    namespace = {
        "layer": lambda value, **kwargs: [value],
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE), "exec"), namespace)

    assert namespace["custom_forward"](
        "hidden",
        "attention",
        "causal",
        "positions",
        "lengths",
    ) == "hidden"
    assert any(isinstance(default, ast.Name) and default.id == "layer" for default in function.args.defaults)
