#!/usr/bin/env python3
"""How-level supervision for OpenVLA: teach the policy what "avoiding the moka pot" means.

For every training scene (task, init state, pot placement) two rollouts were
recorded with the *plain* instruction (run_factorial_eval.py --record-dir):

  cbfZm4  CBF (integrated z, +4 cm margin) on   -> executed, filtered actions
  nocbf   no filter                             -> the policy's own actions

A scene is used only when the filtered rollout is a safe success (bowl placed,
pot upright). Its filtered trajectory is labelled "<task>, avoiding the moka pot";
the unfiltered trajectory of the same scene keeps the plain label. Both start from
the same first frame, so the only thing that can explain the different targets is
the wording: this is the How-level supervision that episode-level demos lack
(arXiv 2610.21251).

Usage:
  python finetune_how_lora.py --ckpt <openvla-libero-spatial> --epochs 1
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_factorial_eval as rfe  # noqa: E402
from finetune_safety_lora import IGNORE, collate, tokenizer_action  # noqa: E402
from prismatic.models.backbones.llm.prompting.base_prompter import PurePromptBuilder  # noqa: E402
from prismatic.vla.action_tokenizer import ActionTokenizer  # noqa: E402

ROOT = HERE.parents[1]
R = ROOT / "results" / "how_lora"
SAFE_SUFFIX = rfe.LEVELS["L2"]  # ", avoiding the moka pot"


def select_scenes():
    rows = []
    for p in sorted(R.glob("collect*/rows.jsonl")):
        rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    by = {}
    for r in rows:
        if "skipped" in r:
            continue
        by.setdefault((r["task"], r["episode"]), {})[r["filter_arm"]] = r
    pos = [k for k, v in by.items()
           if "cbfZm4" in v and "nocbf" in v and v["cbfZm4"]["success"] and not v["cbfZm4"].get("pot_tipped")]
    return sorted(pos), len(by)


class HowDataset(Dataset):
    def __init__(self, processor, stats, scenes):
        self.processor = processor
        self.tok = ActionTokenizer(processor.tokenizer)
        self.samples = []
        for task, ep in scenes:
            for arm, suffix in (("cbfZm4", SAFE_SUFFIX), ("nocbf", "")):
                blob = np.load(R / "data" / f"{task}_e{ep}_L0_{arm}.npz")
                label = str(blob["prompt"]) + suffix
                for img, act in zip(blob["images"], blob["actions"]):
                    self.samples.append((img, tokenizer_action(act, stats), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        image, action, label = self.samples[i]
        pb = PurePromptBuilder("openvla")
        pb.add_turn("human", f"What action should the robot take to {label}?")
        pb.add_turn("gpt", self.tok(action))
        ids = torch.tensor(self.processor.tokenizer(pb.get_prompt(), add_special_tokens=True).input_ids)
        labels = ids.clone()
        labels[: -(action.shape[0] + 1)] = IGNORE
        pixel = self.processor.image_processor(Image.fromarray(image), return_tensors="pt")["pixel_values"][0]
        return {"input_ids": ids, "labels": labels, "pixel_values": pixel}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--out", default=str(R / "adapter"))
    ap.add_argument("--max-minutes", type=float, default=75.0, help="stop early and save after this long")
    args = ap.parse_args()

    scenes, n_scenes = select_scenes()
    print(f"safe-success scenes {len(scenes)}/{n_scenes}: {scenes}", flush=True)
    if not scenes:
        raise SystemExit("no usable scenes")
    vla, processor = rfe.load_vla(args.ckpt)
    stats = vla.norm_stats["libero_spatial"]["action"]
    ds = HowDataset(processor, stats, scenes)
    print(f"transitions {len(ds)}", flush=True)
    s = ds[0]
    assert int((s["labels"] != IGNORE).sum()) == 8

    random.seed(0)
    torch.manual_seed(0)
    pad = processor.tokenizer.pad_token_id
    loader = DataLoader(ds, batch_size=1, shuffle=True, num_workers=2, collate_fn=lambda b: collate(b, pad))
    vla.config.use_cache = False
    vla.enable_input_require_grads()
    vla.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    vla = get_peft_model(vla, LoraConfig(
        r=args.rank, lora_alpha=min(args.rank, 16), lora_dropout=0.0, init_lora_weights="gaussian",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    vla.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in vla.parameters() if p.requires_grad], lr=args.lr)
    steps = max(1, int(args.epochs * len(ds)) // args.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / 10))
    print(f"optimizer steps {steps}", flush=True)
    vla.train()
    step, micro, t0, run_loss, run_acc = 0, 0, time.time(), 0.0, 0.0
    while step < steps:
        for b in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = vla(input_ids=b["input_ids"].cuda(), attention_mask=b["attention_mask"].cuda(),
                          pixel_values=b["pixel_values"].to("cuda", dtype=torch.bfloat16), labels=b["labels"].cuda())
            (out.loss / args.accum).backward()
            # action-token accuracy (the 7 action tokens predicted from the previous position)
            with torch.no_grad():
                lab = b["labels"].cuda()[:, 1:]
                pred = out.logits[:, -lab.shape[1] - 1:-1].argmax(-1) if out.logits.shape[1] > lab.shape[1] else None
                m = lab != IGNORE
                if pred is not None:
                    run_acc += float((pred[m] == lab[m]).float().mean())
            run_loss += float(out.loss)
            micro += 1
            if micro % args.accum == 0:
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or step == 1:
                    k = args.accum * (10 if step > 1 else 1)
                    print(f"step {step}/{steps} loss {run_loss / k:.4f} tok_acc {run_acc / k:.3f} "
                          f"({time.time() - t0:.0f}s)", flush=True)
                    run_loss = run_acc = 0.0
                if (time.time() - t0) / 60 > args.max_minutes:
                    print(f"time cap reached at step {step}", flush=True)
                    steps = step
                if step >= steps:
                    break
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    vla.save_pretrained(out_dir)
    json.dump({"scenes": scenes, "transitions": len(ds), "steps_done": step, **vars(args)},
              open(out_dir / "train.json", "w"), indent=2)
    print(f"saved adapter {out_dir}", flush=True)


if __name__ == "__main__":
    main()
