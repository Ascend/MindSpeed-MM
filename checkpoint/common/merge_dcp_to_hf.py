import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import shutil
from pathlib import Path
from typing import Dict, Optional
from tqdm import tqdm

from pydantic import validate_arguments, DirectoryPath, FilePath
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.metadata import STATE_DICT_TYPE
from torch.distributed.checkpoint.state_dict_loader import _load_state_dict
from torch.distributed.checkpoint.default_planner import _EmptyStateDictLoadPlanner

from transformers import AutoConfig, AutoProcessor, GenerationConfig
from safetensors.torch import load_file, save_file

from checkpoint.common.permissions import set_directory_permissions
from checkpoint.common.dcp_utils import load_metadata, extract_metadata, partial_load_dcp_state_dict


@validate_arguments
def load_dcp_state_dict(dcp_checkpoint_dir: DirectoryPath) -> STATE_DICT_TYPE:
    sd: STATE_DICT_TYPE = {}
    _load_state_dict(
        sd,
        storage_reader=FileSystemReader(str(dcp_checkpoint_dir)),
        planner=_EmptyStateDictLoadPlanner(),
        no_dist=True,
    )
    return sd['model'] if 'model' in sd else sd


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


def find_safetensors_index(directory: Path) -> Optional[FilePath]:
    """Find the .safetensors.index.json file in the given directory."""
    if not directory.is_dir():
        return None
    for file in directory.iterdir():
        if file.is_file() and file.name.endswith(".safetensors.index.json"):
            return file
    return None


def get_single_safetensors_filename(directory: Path) -> str:
    """Return the single HF safetensors filename when no index file exists."""
    if directory.is_dir():
        safetensor_files = sorted(
            file.name
            for file in directory.iterdir()
            if file.is_file()
            and file.name.endswith(".safetensors")
            and not file.name.endswith(".safetensors.index.json")
        )
        if len(safetensor_files) == 1:
            return safetensor_files[0]
    return "model.safetensors"


@validate_arguments
def save_hf_weights(
    save_path: Path,
    model_assets_dir: DirectoryPath,
    state_dict: Dict,
    prefix: str = "",
):
    save_path.mkdir(parents=True, exist_ok=True)

    index_file: Optional[FilePath] = find_safetensors_index(Path(model_assets_dir))
    if index_file is None:
        raise FileNotFoundError(f"Could not find safetensors index file in directory {model_assets_dir}")

    # Copy index file
    shutil.copy2(index_file, save_path)

    with open(index_file, "r", encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]

    state_dicts = []
    for key, value in weight_map.items():
        index = int(value.split("-")[1])
        while index > len(state_dicts):
            state_dicts.append({})
        full_key = f"{prefix}{key}"
        if full_key in state_dict:
            state_dicts[index - 1][key] = state_dict[full_key]
        else:
            print(f"Missing key: '{full_key}' in state_dict")

    metadata = {"format": "pt"}
    for idx, sd in enumerate(state_dicts, start=1):
        name = f"model-{idx:05d}-of-{len(state_dicts):05d}.safetensors"
        save_file(sd, save_path / name, metadata=metadata)

    set_directory_permissions(save_path)


def update_safetensors_files(
    save_dir: Path,
    state_dict: Dict,
    weight_map: Dict[str, str],
):
    """
    Update existing safetensors files with new state_dict entries.

    This function groups new entries by their target file (from weight_map),
    loads each file, merges in the new entries, and saves back.

    Args:
        save_dir (Path): Directory containing existing HF safetensors checkpoint.
        state_dict (Dict): New state dict entries to merge into existing files.
        weight_map (Dict[str, str]): Mapping from key name to target safetensors filename.
    """
    file_to_new_weights: Dict[str, Dict] = {}
    for key, tensor in state_dict.items():
        if key in weight_map:
            target_file = _safe_shard_name(weight_map[key], key)
            file_to_new_weights.setdefault(target_file, {})[key] = tensor

    for target_file, new_weights in file_to_new_weights.items():
        file_path = Path(save_dir) / target_file
        existing_state_dict = load_file(file_path)
        existing_state_dict.update(new_weights)
        save_file(existing_state_dict, file_path, metadata={"format": "pt"})


def _process_single_dcp_shard(
    idx,
    safetensor_file,
    selected_keys,
    load_dir,
    save_dir,
    metadata,
    state_dict_convert_func,
    hf_metadata,
):
    """
    Process a single HF safetensors shard: partial-load DCP weights, convert, and save.
    This function is designed to be called in a worker thread.

    Args:
        idx: File index, used to restore task ordering in logs/errors.
        safetensor_file: Target safetensors filename.
        selected_keys: DCP keys needed by this target safetensors shard.
        load_dir: Directory path to load the DCP checkpoint.
        save_dir: Directory path to save the HF shard.
        metadata: Full DCP metadata. It is read-only in this worker.
        state_dict_convert_func: Optional function to convert the loaded state dict.
        hf_metadata: Metadata written into the target safetensors file.
    """
    load_dir = Path(load_dir)
    save_dir = Path(save_dir)
    safetensor_file = _safe_shard_name(safetensor_file)

    # Each worker creates its own storage_reader to avoid thread-safety issues.
    storage_reader = FileSystemReader(str(load_dir))

    partial_metadata = extract_metadata(selected_keys, metadata)
    partial_state_dict = partial_load_dcp_state_dict(partial_metadata, storage_reader)
    partial_state_dict = partial_state_dict["model"] if "model" in partial_state_dict else partial_state_dict

    if state_dict_convert_func:
        partial_state_dict = state_dict_convert_func(partial_state_dict)

    save_file(partial_state_dict, save_dir / safetensor_file, metadata=hf_metadata)

    return idx, safetensor_file


@validate_arguments
def merge_dcp_to_hf(
    load_dir: DirectoryPath,
    save_dir: str | Path,
    model_assets_dir: DirectoryPath,
    prefix: str = "",
    trust_remote_code: bool = False,
):
    """
    Load model in torch DCP format and save in Hugging Face format.
    """
    state_dict = load_dcp_state_dict(load_dir)

    config = AutoConfig.from_pretrained(str(model_assets_dir), trust_remote_code=trust_remote_code)
    processor = AutoProcessor.from_pretrained(str(model_assets_dir), trust_remote_code=trust_remote_code)

    save_path = Path(save_dir)
    config.save_pretrained(save_path)
    processor.save_pretrained(save_path)
    try:
        GenerationConfig.from_pretrained(str(model_assets_dir)).save_pretrained(save_path)
    except (OSError, ValueError):
        pass

    save_hf_weights(
        save_path=save_path,
        model_assets_dir=str(model_assets_dir),
        state_dict=state_dict,
        prefix=prefix,
    )


def merge_dcp_to_hf_sharded(
    load_dir: DirectoryPath,
    save_dir: str | Path,
    model_assets_dir: DirectoryPath,
    select_key_convert_func: Optional[callable],
    state_dict_convert_func: Optional[callable],
    trust_remote_code: bool = False,
    num_workers: int = 0,
):
    """
    Load DCP weights in shards and save them as sharded checkpoints in Hugging Face (HF) format.

    Args:
        load_dir: Path to DCP checkpoint directory.
        save_dir: Path to save HF format model.
        model_assets_dir: Path to model assets (config, tokenizer, index, etc.).
        select_key_convert_func: Optional function to map HF keys to DCP keys for selection.
        state_dict_convert_func: Optional function to convert loaded DCP state dict back to HF.
        trust_remote_code: Whether to trust remote code when loading HF assets.
        num_workers: Number of parallel workers. Default is 0 (serial execution).
    """
    load_dir = Path(load_dir)
    save_dir = Path(save_dir)
    model_assets_dir = Path(model_assets_dir)

    config = AutoConfig.from_pretrained(model_assets_dir, trust_remote_code=trust_remote_code)
    processor = AutoProcessor.from_pretrained(model_assets_dir, trust_remote_code=trust_remote_code)
    config.save_pretrained(save_dir)
    processor.save_pretrained(save_dir)
    try:
        GenerationConfig.from_pretrained(model_assets_dir).save_pretrained(save_dir)
    except (OSError, ValueError):
        pass

    storage_reader = FileSystemReader(str(load_dir))
    metadata = load_metadata(storage_reader)
    hf_metadata = {"format": "pt"}

    index_file: Optional[FilePath] = find_safetensors_index(Path(model_assets_dir))
    if index_file is not None:
        shutil.copy2(index_file, save_dir)
        with open(index_file, "r", encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]

        file_to_selected_keys = {
            safetensor_file: [
                select_key_convert_func(k) if select_key_convert_func else k
                for k, v in weight_map.items()
                if v == safetensor_file
            ]
            for safetensor_file in set(weight_map.values())
        }
    else:
        safetensor_file = get_single_safetensors_filename(Path(model_assets_dir))
        file_to_selected_keys = {safetensor_file: list(metadata.state_dict_metadata.keys())}

    # Prepare task arguments
    tasks = []
    for i, (safetensor_file, selected_keys) in enumerate(file_to_selected_keys.items()):
        tasks.append((
            i,
            safetensor_file,
            selected_keys,
            load_dir,
            save_dir,
            metadata,
            state_dict_convert_func,
            hf_metadata,
        ))

    if num_workers >= 1 and len(tasks) > 1:
        # Parallel execution using threads (threads share memory, so closures work)
        failed_tasks = []

        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {executor.submit(_process_single_dcp_shard, *task) for task in tasks}

            for future in tqdm(as_completed(futures), total=len(tasks), desc="Processing files (parallel)"):
                try:
                    future.result()
                except Exception as e:
                    failed_tasks.append((future, e))
                    print(f"Warning: Task failed with error: {e}")

        if failed_tasks:
            print(f"Error: {len(failed_tasks)} task(s) failed. Check the warnings above for details.")
            raise RuntimeError(f"{len(failed_tasks)} task(s) failed during parallel processing")
    else:
        # Serial execution: reuse _process_single_dcp_shard in main thread
        for task in tqdm(tasks, desc="Processing files"):
            _process_single_dcp_shard(*task)

    set_directory_permissions(save_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--load-dir", type=str, required=True, help="Path to DCP checkpoint directory")
    parser.add_argument("--save-dir", type=str, required=True, help="Path to save HF format model")
    parser.add_argument("--model-assets-dir", type=str, required=True, help="Path to model assets (config, tokenizer, etc.)")
    parser.add_argument("--prefix", type=str, default="", help="Key prefix for state dict (e.g., 'model.')")
    parser.add_argument("--sharded", action="store_true", help="Enable sharded conversion to reduce memory usage (process one shard at a time)")
    parser.add_argument("--num-workers", type=int, default=0, help="Number of parallel workers for sharded conversion. Default is 0 (serial execution).")
    parser.add_argument("--trust-remote-code", action="store_true", help="Allow custom modeling files when loading config and processor. Off by default; enable only for models whose model_assets_dir contains a reviewed auto_map.")

    args = parser.parse_args()

    print(f"Merge Args: {args}")
    if args.sharded:
        merge_dcp_to_hf_sharded(
            load_dir=args.load_dir,
            save_dir=args.save_dir,
            model_assets_dir=args.model_assets_dir,
            select_key_convert_func=lambda key: f"model.{args.prefix}" + key,
            state_dict_convert_func=lambda sd: {
                (k[len(args.prefix):] if k.startswith(args.prefix) else k): v
                for k, v in sd.items()
            },
            trust_remote_code=args.trust_remote_code,
            num_workers=args.num_workers
        )
    else:
        merge_dcp_to_hf(
            load_dir=args.load_dir,
            save_dir=args.save_dir,
            model_assets_dir=args.model_assets_dir,
            prefix=args.prefix,
            trust_remote_code=args.trust_remote_code,
        )
    print(f"Merge to HF format success! Saved to: {args.save_dir}")
