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

import argparse

from mindspeed_mm.fsdp.checkpoint.convert import build_weight_transform
from mindspeed_mm.fsdp.tasks.checkpoint.utils import (
    has_mtp_expert_weights,
    hf_to_dcp_sharded,
    load_origin_mtp_weights,
    merge_dcp_to_hf_sharded,
    update_safetensors_files,
)


def hf_to_dcp(
    model_id: str,
    hf_dir: str,
    dcp_dir: str,
    num_workers: int = 0,
    trust_remote_code: bool = False,
) -> None:
    """Convert a Hugging Face checkpoint to DCP with an optional weight pipeline."""
    weight_transform = build_weight_transform(
        model_id, hf_dir=hf_dir, trust_remote_code=trust_remote_code
    )
    hf_to_dcp_sharded(
        hf_dir=hf_dir,
        dcp_dir=dcp_dir,
        weight_transform=weight_transform,
        num_workers=num_workers,
    )


def dcp_to_hf(
    model_id: str,
    dcp_dir: str,
    hf_dir: str,
    origin_hf_dir: str,
    to_bf16: bool = False,
    num_workers: int = 0,
    keep_origin_mtp_weights: bool = False,
    trust_remote_code: bool = False,
) -> None:
    """Convert a DCP checkpoint to Hugging Face with an optional weight pipeline."""
    weight_transform = build_weight_transform(
        model_id, hf_dir=origin_hf_dir, trust_remote_code=trust_remote_code
    )
    merge_dcp_to_hf_sharded(
        load_dir=dcp_dir,
        save_dir=hf_dir,
        model_assets_dir=origin_hf_dir,
        select_key_convert_func=lambda key: f"model.{key}",
        weight_transform=weight_transform,
        trust_remote_code=trust_remote_code,
        to_bf16=to_bf16,
        num_workers=num_workers,
    )

    if keep_origin_mtp_weights and not has_mtp_expert_weights(dcp_dir):
        mtp_state_dict = load_origin_mtp_weights(origin_hf_dir)
        if mtp_state_dict:
            update_safetensors_files(hf_dir, mtp_state_dict)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert checkpoints with a registered weight transform pipeline")
    parser.add_argument("command", choices=("hf_to_dcp", "dcp_to_hf"), help="Conversion direction.")
    parser.add_argument("--model_id", required=True, help="Select an optional model-specific weight transform pipeline by model ID.")
    parser.add_argument("--hf_dir", required=True, help="HF input directory for hf_to_dcp; HF output directory for dcp_to_hf.")
    parser.add_argument("--dcp_dir", required=True, help="DCP output directory for hf_to_dcp; DCP input directory for dcp_to_hf.")
    parser.add_argument("--origin_hf_dir", help="Original HF assets directory for dcp_to_hf.")
    parser.add_argument("--to_bf16", action="store_true", help="Convert exported HF weights to BF16.")
    parser.add_argument("--keep_origin_mtp_weights", action="store_true", help="Keep original MTP weights if absent in DCP.")
    parser.add_argument("--num_workers", type=int, default=0, help="Parallel shard workers; 0 means serial.")
    parser.add_argument("--trust_remote_code", action="store_true",
                        help="Allow custom modeling files when loading HF config and processor. "
                             "Off by default; enable only for models whose HF assets contain a reviewed auto_map.")
    parser.add_argument("--plugin", nargs="*", default=None,
                        help="Optional plugin packages to import before conversion, so models can register "
                             "their weight transform pipelines (e.g. mindspeed_mm/fsdp/models/wan2_2).")

    args = parser.parse_args()

    if args.plugin:
        from mindspeed_mm.fsdp.utils.register import import_plugin
        import_plugin(args.plugin)

    if args.command == "hf_to_dcp":
        hf_to_dcp(
            model_id=args.model_id,
            hf_dir=args.hf_dir,
            dcp_dir=args.dcp_dir,
            num_workers=args.num_workers,
            trust_remote_code=args.trust_remote_code,
        )
    else:
        if args.origin_hf_dir is None:
            parser.error("--origin_hf_dir is required for dcp_to_hf")
        dcp_to_hf(
            model_id=args.model_id,
            dcp_dir=args.dcp_dir,
            hf_dir=args.hf_dir,
            origin_hf_dir=args.origin_hf_dir,
            to_bf16=args.to_bf16,
            keep_origin_mtp_weights=args.keep_origin_mtp_weights,
            num_workers=args.num_workers,
            trust_remote_code=args.trust_remote_code,
        )


if __name__ == "__main__":
    main()
