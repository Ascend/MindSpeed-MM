# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

SOURCE = (
    Path(__file__).resolve().parents[6]
    / "mindspeed_mm/fsdp/data/datasets/moss_tts_delay/dataset.py"
)


class DataArguments:
    def __init__(self, **kwargs):
        self.dataset_dir = kwargs.get("dataset_dir", "/data/empty.jsonl")


class ProcessorArguments:
    def __init__(self, **kwargs):
        pass


def test_empty_records_error_contains_dataset_dir():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
    dataset_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "MossTTSSFTDataset"
    )
    data_register = SimpleNamespace(register=lambda name: (lambda cls: cls))
    namespace = {
        "Dataset": object,
        "DataArguments": DataArguments,
        "ProcessorArguments": ProcessorArguments,
        "Any": Any,
        "Dict": Dict,
        "List": List,
        "Optional": Optional,
        "torch": SimpleNamespace(Tensor=object),
        "envs": SimpleNamespace(RANK=0, WORLD_SIZE=1),
        "data_register": data_register,
        "load_jsonl_for_rank": lambda *args, **kwargs: ([], [], [], False),
    }
    exec(
        compile(ast.Module(body=[dataset_class], type_ignores=[]), str(SOURCE), "exec"),
        namespace,
    )

    with pytest.raises(ValueError, match="No records found in /data/empty.jsonl"):
        namespace["MossTTSSFTDataset"]({}, {})
