#!/usr/bin/env python3
"""LoRA-finetune the LIBERO-Spatial OpenVLA on positive CBF rollouts.

Targets are the executed actions, normalized the way OpenVLA tokenizes
LIBERO. The text label is the safety sentence stored with each episode.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_libero_spatial_stove as study
from prismatic.models.backbones.llm.prompting.base_prompter import PurePromptBuilder
from prismatic.vla.action_tokenizer import ActionTokenizer

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "cbf_positive_lora" / "data"
RUN = ROOT / "results" / "cbf_positive_lora" / "adapter"
IGNORE = -100
EPOCHS = 2
ACCUM = 8
LR = 1e-4


def tokenizer_action(env_action: np.ndarray, stats: dict) -> np.ndarray:
    """Map an executed LIBERO action into the vector the action tokenizer expects."""
    action = np.asarray(env_action, dtype=np.float64).reshape(-1).copy()
    low = np.asarray(stats["q01"], dtype=np.float64)
    high = np.asarray(stats["q99"], dtype=np.float64)
    mask = np.asarray(stats["mask"], dtype=bool)
    normalized = np.clip(2.0 * (action - low) / (high - low + 1e-8) - 1.0, -1.0, 1.0)
    # Dataset gripper is 1 = open, 0 = close. The env uses -1 = open, +1 = close.
    dataset_gripper = (1.0 - float(np.clip(action[6], -1.0, 1.0))) / 2.0
    out = np.where(mask, normalized, action)
    out[6] = dataset_gripper
    return out.astype(np.float32)


class PositiveDataset(Dataset):
    def __init__(self, processor, stats):
        self.processor = processor
        self.tokenizer = ActionTokenizer(processor.tokenizer)
        self.samples = []
        for path in sorted(DATA.glob("*.npz")):
            blob = np.load(path)
            label = str(blob["label"])
            images = blob["images"]
            actions = blob["actions"]
            for image, action in zip(images, actions):
                self.samples.append((image, tokenizer_action(action, stats), label))
        if not self.samples:
            raise SystemExit(f"no positive transitions in {DATA}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image, action, label = self.samples[index]
        prompt_builder = PurePromptBuilder("openvla")
        prompt_builder.add_turn("human", f"What action should the robot take to {label}?")
        prompt_builder.add_turn("gpt", self.tokenizer(action))
        prompt = prompt_builder.get_prompt()
        encoded = self.processor.tokenizer(prompt, add_special_tokens=True)
        input_ids = torch.tensor(encoded.input_ids, dtype=torch.long)
        labels = input_ids.clone()
        labels[: -(action.shape[0] + 1)] = IGNORE
        pixel = self.processor.image_processor(Image.fromarray(image), return_tensors="pt")["pixel_values"][0]
        return {"input_ids": input_ids, "labels": labels, "pixel_values": pixel}


def collate(batch, pad_id: int):
    input_ids = pad_sequence([b["input_ids"] for b in batch], batch_first=True, padding_value=pad_id)
    labels = pad_sequence([b["labels"] for b in batch], batch_first=True, padding_value=IGNORE)
    return {
        "input_ids": input_ids,
        "attention_mask": input_ids.ne(pad_id),
        "labels": labels,
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
    }


def main() -> None:
    vla, processor = study.load_vla()
    stats = vla.norm_stats["libero_spatial"]["action"]
    dataset = PositiveDataset(processor, stats)
    print(f"transitions {len(dataset)}", flush=True)
    # The saved image is already the PIL array the eval processor receives.
    sample = dataset[0]
    action_dim = 7
    tail = sample["labels"][-(action_dim + 1) :]
    assert int((tail != IGNORE).sum()) == action_dim + 1
    pad_id = processor.tokenizer.pad_token_id
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=lambda batch: collate(batch, pad_id),
    )
    vla.config.use_cache = False
    if hasattr(vla, "enable_input_require_grads"):
        vla.enable_input_require_grads()
    if hasattr(vla, "gradient_checkpointing_enable"):
        vla.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    vla = get_peft_model(
        vla,
        LoraConfig(
            r=16,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            init_lora_weights="gaussian",
        ),
    )
    vla.print_trainable_parameters()
    optimizer = torch.optim.AdamW([p for p in vla.parameters() if p.requires_grad], lr=LR)
    steps = max(1, EPOCHS * len(dataset) // ACCUM)
    print(f"optimizer steps {steps}", flush=True)
    vla.train()
    optimizer.zero_grad(set_to_none=True)
    step = 0
    micro = 0
    while step < steps:
        for batch in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = vla(
                    input_ids=batch["input_ids"].to("cuda"),
                    attention_mask=batch["attention_mask"].to("cuda"),
                    pixel_values=batch["pixel_values"].to("cuda", dtype=torch.bfloat16),
                    labels=batch["labels"].to("cuda"),
                )
                loss = output.loss / ACCUM
            loss.backward()
            micro += 1
            if micro % ACCUM == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or step == 1:
                    print(f"step {step}/{steps} loss {output.loss.item():.4f}", flush=True)
                if step >= steps:
                    break
    RUN.mkdir(parents=True, exist_ok=True)
    vla.save_pretrained(RUN)
    processor.save_pretrained(RUN)
    with open(RUN / "train.json", "w") as f:
        json.dump(
            {"transitions": len(dataset), "steps": steps, "lr": LR, "epochs": EPOCHS, "rank": 16},
            f,
            indent=2,
        )
    print(f"saved adapter {RUN}", flush=True)


if __name__ == "__main__":
    main()
