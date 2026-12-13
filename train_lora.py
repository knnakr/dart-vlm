"""QLoRA fine-tuning of Qwen3-VL (E3, E4, E5 and ablations), config via CLI flags.

Defaults = guidelines §7.1: 4-bit NF4, LoRA r=16, alpha=32, dropout 0.05 on the language-model
linear layers only (vision encoder + merger frozen), lr 2e-4 cosine, warmup 3%, effective batch 16,
1 epoch, loss on answer tokens only, seed 0.

Examples:
  python train_lora.py --exp E4 --format B --train_splits d1_train                # full 12k
  python train_lora.py --exp E4_trial --format B --max_steps 50                    # timing trial
  python train_lora.py --exp A3_B_1k --format B --train_n 1000                     # A3 (nested subsets)
  python train_lora.py --exp E5_B --format B --train_splits d2_train --init_adapter out/E4/adapter --epochs 3
Then test with:  python zeroshot.py --exp <exp>_test --quant 4bit --adapter out/<exp>/adapter --format B ...
Resumable: rerun the same command; it continues from the last checkpoint in out/<exp>/.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import vlm  # noqa: E402
from prompts import PROMPT_SETS, PROMPT_VERSION, build_prompt, build_target  # noqa: E402

LM_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


# ----------------------------------------------------------------- augmentation (A6 only)
def rotate_sample(img, rec, angle_deg):
    """Rotate image about its centre; transform all label points identically (scores are invariant)."""
    W, H = img.size
    img = img.rotate(angle_deg, resample=Image.BICUBIC, center=(W / 2, H / 2), fillcolor=(0, 0, 0))
    a = math.radians(angle_deg)  # PIL rotates counter-clockwise; image y axis points down
    c, s = math.cos(a), math.sin(a)

    def rot(p):
        x, y = p[0] - 0.5, p[1] - 0.5
        return [0.5 + c * x + s * y, 0.5 - s * x + c * y]
    rec = dict(rec, cal=[rot(p) for p in rec["cal"]], darts=[rot(p) for p in rec["darts"]])
    return img, rec


def augment(img, rec, rng):
    if rng.random() < 0.5:
        img, rec = rotate_sample(img, rec, rng.uniform(-15, 15))
    if rng.random() < 0.5:
        from PIL import ImageEnhance
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.75, 1.25))
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.75, 1.25))
    return img, rec


# ----------------------------------------------------------------- data
class DartDataset(torch.utils.data.Dataset):
    def __init__(self, recs, img_root, fmt, size, aug=False, seed=0, prompt_version=PROMPT_VERSION):
        self.recs, self.img_root, self.fmt, self.size, self.aug = recs, img_root, fmt, size, aug
        self.prompt_version = prompt_version
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        rec = self.recs[i]
        img = vlm.load_image(vlm.image_path(self.img_root, rec), self.size)
        if self.aug:
            img, rec = augment(img, rec, self.rng)
        return {"image": img, "prompt": build_prompt(self.fmt, rec, version=self.prompt_version),
                "target": build_target(self.fmt, rec)}


class Collator:
    def __init__(self, processor):
        self.p = processor
        self.start = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def __call__(self, batch):
        texts = [vlm.chat_text(self.p, b["prompt"], b["target"]) for b in batch]
        enc = self.p(text=texts, images=[b["image"] for b in batch], return_tensors="pt", padding=True)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        n = len(self.start)
        for row in range(labels.shape[0]):
            ids = enc["input_ids"][row].tolist()
            pos = max(j for j in range(len(ids) - n + 1) if ids[j:j + n] == self.start)  # last assistant turn
            labels[row, : pos + n] = -100  # loss only on the answer (+ <|im_end|>)
        enc["labels"] = labels
        return enc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--model", default="2B")
    ap.add_argument("--format", required=True, choices=["A", "B", "B_oracle"])
    ap.add_argument("--train_splits", nargs="+", default=["d1_train"])
    ap.add_argument("--train_n", type=int, default=None, help="A3: nested random subset size (seed 0)")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=-1, help="50 for the timing trial")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--eff_bs", type=int, default=16)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--size", type=int, default=800)
    ap.add_argument("--aug", action="store_true", help="A6")
    ap.add_argument("--init_adapter", default=None, help="E5: continue from a D1 adapter")
    ap.add_argument("--save_steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt_version", default=PROMPT_VERSION, choices=sorted(PROMPT_SETS))
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "out"))
    args = ap.parse_args()

    from transformers import Trainer, TrainingArguments, TrainerCallback, set_seed
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    set_seed(args.seed)
    root = vlm.data_root(args.data)
    img_root = vlm.find_image_root(root)
    labels = {r["id"]: r for r in json.load(open(os.path.join(root, "labels.json"), encoding="utf-8"))}
    splits = json.load(open(os.path.join(root, "splits.json"), encoding="utf-8"))["ids"]
    ids = sorted(i for s in args.train_splits for i in splits[s])
    random.Random(0).shuffle(ids)  # fixed order -> 1k subset is inside 3k, inside 12k
    if args.train_n:
        ids = ids[: args.train_n]
    recs = [labels[i] for i in ids]

    exp_dir = os.path.join(args.out, args.exp)
    os.makedirs(exp_dir, exist_ok=True)

    model, processor, model_id, dtype = vlm.load_model(
        args.model, quant="4bit", adapter=None, trainable=True, dtype=args.dtype)
    vlm.configure_processor(processor, args.size)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout,
            target_modules=LM_TARGETS, task_type="CAUSAL_LM"))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    vis_trainable = [n for n, p in model.named_parameters() if p.requires_grad and "visual" in n]
    assert not vis_trainable, f"vision params trainable: {vis_trainable[:3]}"
    print(f"trainable params {n_train:,} / {n_all:,}", flush=True)

    grad_acc = max(1, args.eff_bs // args.bs)
    fp16, bf16 = dtype == "float16", dtype == "bfloat16"
    targs = TrainingArguments(
        output_dir=exp_dir, per_device_train_batch_size=args.bs, gradient_accumulation_steps=grad_acc,
        num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.lr,
        lr_scheduler_type="cosine", warmup_ratio=0.03, logging_steps=10, save_strategy="steps",
        save_steps=args.save_steps, save_total_limit=2, fp16=fp16, bf16=bf16,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit", report_to="none", remove_unused_columns=False, seed=args.seed,
        dataloader_num_workers=2, max_grad_norm=1.0)

    class StepTimer(TrainerCallback):
        def __init__(self):
            self.t = None
            self.times = []

        def on_step_begin(self, a, s, c, **kw):
            self.t = time.time()

        def on_step_end(self, a, s, c, **kw):
            self.times.append(time.time() - self.t)
            if s.global_step <= 5 or s.global_step % 5 == 0:
                steps_total = s.max_steps
                m = float(np.mean(self.times[2:] or self.times))
                print(f"step {s.global_step}/{steps_total}  {m:.1f}s/step  est. total {m * steps_total / 3600:.2f} h", flush=True)

    timer = StepTimer()
    ds = DartDataset(recs, img_root, args.format, args.size, aug=args.aug, seed=args.seed,
                     prompt_version=args.prompt_version)

    # self-check: show exactly which tokens carry loss for one sample (must be the answer only)
    chk = Collator(processor)([ds[0]])
    sup = chk["labels"][0][chk["labels"][0] != -100]
    print("input tokens:", int(chk["attention_mask"][0].sum()), "| supervised tokens:", len(sup), flush=True)
    print("supervised text:", repr(processor.tokenizer.decode(sup)), flush=True)
    print("target text    :", repr(ds[0]["target"]), flush=True)
    trainer = Trainer(model=model, args=targs, train_dataset=ds, data_collator=Collator(processor),
                      callbacks=[timer])

    cfg = dict(exp_id=args.exp, model=model_id, quant="4bit-nf4", dtype=dtype, format=args.format,
               prompt_version=args.prompt_version, train_splits=args.train_splits, train_n=len(recs),
               epochs=args.epochs, max_steps=args.max_steps, lr=args.lr, scheduler="cosine", warmup_ratio=0.03,
               per_device_bs=args.bs, grad_acc=grad_acc, eff_bs=args.bs * grad_acc,
               lora=dict(r=args.r, alpha=args.alpha, dropout=args.dropout, targets=LM_TARGETS),
               trainable_params=n_train, image_size=args.size, aug=args.aug, init_adapter=args.init_adapter,
               seed=args.seed, gpu=vlm.gpu_name())
    json.dump(cfg, open(os.path.join(exp_dir, "train_config.json"), "w"), indent=1)

    has_ckpt = any(d.startswith("checkpoint-") for d in os.listdir(exp_dir))
    t0 = time.time()
    trainer.train(resume_from_checkpoint=True if has_ckpt else None)
    hours = (time.time() - t0) / 3600
    model.save_pretrained(os.path.join(exp_dir, "adapter"))
    json.dump(dict(log_history=trainer.state.log_history, step_times_s=timer.times, train_hours=hours,
                   mean_step_s=float(np.mean(timer.times[2:] or timer.times)) if timer.times else None),
              open(os.path.join(exp_dir, "train_log.json"), "w"), indent=1)
    print(f"saved adapter -> {exp_dir}/adapter  ({hours:.2f} h)", flush=True)


if __name__ == "__main__":
    main()
