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

"""Shared validation for HF safetensors shard filenames in ``mindspeed_mm``.

``weight_map`` values come from model assets that may be untrusted.  Keeping
this check in one dependency-free module lets every checkpoint reader and
writer in the ``mindspeed_mm`` package apply the same rule without duplicating
it.  The leading underscore marks it as package-internal: it is not part of
the public API and is intentionally not exported.
"""

_SHARD_SUFFIX = ".safetensors"
_SHARD_NAME_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
)


def _safe_shard_name(name, key=""):
    """Validate a shard filename coming from an HF ``weight_map``.

    ``weight_map`` values are read from model assets that may be untrusted.
    Only a plain ``*.safetensors`` basename is allowed before the value is
    joined with a checkpoint directory, so a crafted index cannot escape the
    output directory or overwrite arbitrary files.
    """
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ValueError(f"invalid shard name for {key!r}: {name!r}")
    if "/" in name or "\\" in name or ".." in name or name.startswith("."):
        raise ValueError(f"shard name must be a plain filename for {key!r}: {name!r}")
    if len(name) > 200 or not name.endswith(_SHARD_SUFFIX):
        raise ValueError(f"invalid shard name for {key!r}: {name!r}")
    stem = name[: -len(_SHARD_SUFFIX)]
    if not stem or not all(char in _SHARD_NAME_CHARS for char in stem):
        raise ValueError(f"invalid shard name for {key!r}: {name!r}")
    return name
