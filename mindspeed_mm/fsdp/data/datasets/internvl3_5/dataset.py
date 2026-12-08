# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""InternVL3.5 dataset adapter for the pure FSDP2 backend."""

import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from transformers import AutoTokenizer

from mindspeed_mm.data.data_utils.conversation import get_conv_template
from mindspeed_mm.fsdp.utils.register import data_register


IGNORE_INDEX = -100
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"
IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _preprocess_conversation(
    conversations,
    tokenizer,
    num_image_tokens,
    cutoff_len,
    group_by_length=False,
):
    # Extract the system turn; fall back to the internvl2_5 template's default
    # system message when absent.
    if conversations[0]["from"] == "system":
        system_prompt = conversations.pop(0)["value"]
    else:
        system_prompt = get_conv_template("internvl2_5").system_message

    # Only single-image samples are supported: exactly one <image> placeholder.
    placeholder_count = sum(
        message["value"].count("<image>")
        for message in conversations
        if message["from"] == "human"
    )
    if placeholder_count != 1:
        raise ValueError(
            "InternVL3.5 pure FSDP2 currently supports one image per sample"
        )

    # Expand <image> into <img> + num_image_tokens x <IMG_CONTEXT> + </img>.
    image_tokens = (
        IMG_START_TOKEN
        + IMG_CONTEXT_TOKEN * num_image_tokens
        + IMG_END_TOKEN
    )
    for message in conversations:
        if message["from"] == "human":
            message["value"] = message["value"].replace(
                "<image>", image_tokens, 1
            )

    # Concatenate turn by turn per the ChatML template into
    # <|im_start|>/<|im_end|> segments.
    batches = [f"<|im_start|>system\n{system_prompt}<|im_end|>\n"]
    roles = ["system"]
    for message in conversations:
        role = message["from"]
        if role == "human":
            batches.append(
                f"<|im_start|>user\n{message['value']}<|im_end|>\n"
            )
        elif role == "gpt":
            batches.append(
                f"<|im_start|>assistant\n{message['value']}<|im_end|>\n"
            )
        else:
            raise ValueError(f"unsupported conversation role: {role}")
        roles.append(role)

    # If the tokenizer auto-adds BOS: prepend BOS to the first segment, then
    # strip the first token of each segment after tokenization, so the whole
    # sequence keeps exactly one BOS at the start.
    add_bos_token = getattr(tokenizer, "add_bos_token", False)
    if add_bos_token:
        batches[0] = tokenizer.bos_token + batches[0]
    tokenized = tokenizer(
        batches,
        return_tensors="np",
        padding=False,
        truncation=False,
    ).input_ids
    if add_bos_token:
        tokenized = [item[1:] for item in tokenized]

    # The assistant segment's labels must mask the role prefix
    # "<|im_start|>assistant\n"; the length is adjusted for the optional BOS.
    assistant_prefix = tokenizer(
        "<|im_start|>assistant\n", return_tensors="np"
    ).input_ids[0]
    ignore_len = (
        assistant_prefix.shape[0] - 1
        if add_bos_token
        else assistant_prefix.shape[0]
    )
    # Build labels: mask system/human segments entirely; for gpt segments also
    # mask the role prefix and the trailing token.
    input_segments, label_segments = [], []
    for role, input_ids in zip(roles, tokenized):
        input_segments.append(input_ids)
        if role in ("system", "human"):
            label_segments.append(
                np.full(input_ids.shape, IGNORE_INDEX, dtype=np.int64)
            )
        else:
            labels = input_ids.copy()
            labels[:ignore_len] = IGNORE_INDEX
            labels[-1:] = IGNORE_INDEX
            label_segments.append(labels)

    # Concatenate into one sequence and truncate to cutoff_len.
    input_ids = torch.tensor(
        np.concatenate(input_segments), dtype=torch.long
    )[:cutoff_len]
    labels = torch.tensor(
        np.concatenate(label_segments), dtype=torch.long
    )[:cutoff_len]
    # Without group_by_length, pad directly to cutoff_len; otherwise leave it
    # to collate_fn to align to the longest sample in the batch.
    if not group_by_length:
        padding_length = cutoff_len - input_ids.size(0)
        input_ids = F.pad(
            input_ids, (0, padding_length), value=tokenizer.pad_token_id
        )
        labels = F.pad(
            labels, (0, padding_length), value=IGNORE_INDEX
        )
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": input_ids.ne(tokenizer.pad_token_id),
    }


@data_register.register("internvl3_5")
class InternVL3_5Dataset(torch.utils.data.Dataset):
    def __init__(self, basic_param, preprocess_param, dataset_param=None):
        del dataset_param
        self.data_path = Path(basic_param["data_path"])
        self.data_folder = Path(basic_param["data_folder"])
        # Preprocessing parameters: sequence length, image size, and patch
        # downsampling.
        self.cutoff_len = int(preprocess_param.get("cutoff_len", 1024))
        self.image_size = int(preprocess_param.get("image_size", 448))
        patch_size = int(preprocess_param.get("patch_size", 14))
        down_sample_ratio = float(
            preprocess_param.get("down_sample_ratio", 0.5)
        )
        self.group_by_length = bool(
            preprocess_param.get("group_by_length", False)
        )
        max_dynamic_patch = int(
            preprocess_param.get("max_dynamic_patch", 1)
        )
        if max_dynamic_patch != 1:
            raise ValueError(
                "This adapter currently supports max_dynamic_patch=1 only"
            )
        # Load the official HF tokenizer and align model_max_length with
        # cutoff_len.
        self.tokenizer = AutoTokenizer.from_pretrained(
            preprocess_param["tokenizer_path"],
            trust_remote_code=False,
            use_fast=False,
        )
        self.tokenizer.model_max_length = self.cutoff_len
        # Visual token count per image; must match the ViT + pixel shuffle
        # output count.
        self.num_image_token = int(
            (self.image_size // patch_size) ** 2
            * down_sample_ratio**2
        )
        # Single-patch preprocessing: resize -> ImageNet normalize.
        self.image_transform = transforms.Compose(
            [
                transforms.Resize(
                    (self.image_size, self.image_size),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
        # Load ShareGPT-format JSONL annotations line by line.
        with self.data_path.open(encoding="utf-8") as file:
            self.data_samples = [
                json.loads(line) for line in file if line.strip()
            ]

    def __len__(self):
        return len(self.data_samples)

    def __getitem__(self, index):
        item = self.data_samples[index]
        conversations = copy.deepcopy(item["conversations"])
        image_path = self.data_folder / item["image"]
        # Read and preprocess the image, adding the batch dim [1, C, H, W].
        with Image.open(image_path) as image:
            pixel_values = self.image_transform(image.convert("RGB")).unsqueeze(0)
        result = _preprocess_conversation(
            conversations,
            self.tokenizer,
            self.num_image_token,
            self.cutoff_len,
            self.group_by_length,
        )
        result["pixel_values"] = pixel_values
        # image_flags marks image entries so the model can select valid items
        # from the batched visual features.
        result["image_flags"] = torch.ones(1, dtype=torch.long)
        return result

    def collate_fn(self, features):
        # Assemble the batch: pad input_ids/labels to the longest in the batch
        # and concat vision tensors along the batch dim.
        max_item_length = max(
            feature["input_ids"].shape[0] for feature in features
        )
        pad_id = self.tokenizer.pad_token_id
        input_ids = torch.stack(
            [
                F.pad(
                    feature["input_ids"],
                    (0, max_item_length - feature["input_ids"].shape[0]),
                    value=pad_id,
                )
                for feature in features
            ]
        )
        labels = torch.stack(
            [
                F.pad(
                    feature["labels"],
                    (0, max_item_length - feature["labels"].shape[0]),
                    value=IGNORE_INDEX,
                )
                for feature in features
            ]
        )
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": input_ids.ne(pad_id),
            "pixel_values": torch.cat(
                [feature["pixel_values"] for feature in features]
            ),
            "image_flags": torch.cat(
                [feature["image_flags"] for feature in features]
            ),
        }
