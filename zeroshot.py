"""Inference with a (zero-shot or LoRA-tuned) Qwen3-VL model -> results/<exp_id>/raw_outputs.jsonl + config.json.

E1 (Format A) and E2 (Format B) zero-shot; also used to run fine-tuned adapters on the test sets.
Resumable: images already in raw_outputs.jsonl are skipped (Kaggle sessions can stop).

Examples:
  python zeroshot.py --exp E1_2B_A --model 2B --format A --splits d1_test d2_test
  python zeroshot.py --exp E2_8B_B --model 8B --format B --splits d1_test d2_test --batch 4
  python zeroshot.py --exp probe_2B_B --model 2B --format B --splits d1_val --limit 20
  python zeroshot.py --exp E4_test --model 2B --quant 4bit --adapter out/E4/adapter --format B --splits d1_test d2_test
Speed: use --batch 1 for the per-image time reported in the paper (--speed_only N times N images, bs 1).
"""
import argparse
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import vlm  # noqa: E402
from prompts import PROMPT_SETS, PROMPT_VERSION, build_prompt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--model", default="2B")
    ap.add_argument("--quant", default="none", choices=["none", "4bit"])
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--format", required=True, choices=["A", "B", "B_oracle"])
    ap.add_argument("--splits", nargs="+", default=["d1_test", "d2_test"])
    ap.add_argument("--limit", type=int, default=None, help="first N images per split after seeded shuffle (probes)")
    ap.add_argument("--size", type=int, default=800, help="image side in px fed to the model (A5)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=None)
    ap.add_argument("--coord_scale", type=float, default=1000, help="divisor to map model coords to 0-1 (recorded)")
    ap.add_argument("--prompt_version", default=PROMPT_VERSION, choices=sorted(PROMPT_SETS))
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    ap.add_argument("--prompt_override", default=None, help="file with an alternative prompt text (probes only)")
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = vlm.data_root(args.data)
    img_root = vlm.find_image_root(root)
    labels = {r["id"]: r for r in json.load(open(os.path.join(root, "labels.json"), encoding="utf-8"))}
    splits = json.load(open(os.path.join(root, "splits.json"), encoding="utf-8"))["ids"]
    ids = []
    for s in args.splits:
        sid = list(splits[s])
        if args.limit:
            random.Random(args.seed).shuffle(sid)
            sid = sorted(sid[: args.limit])
        ids += sid

    exp_dir = os.path.join(args.out, args.exp)
    os.makedirs(exp_dir, exist_ok=True)
    raw_path = os.path.join(exp_dir, "raw_outputs.jsonl")
    done = set()
    if os.path.exists(raw_path):
        done = {json.loads(l)["id"] for l in open(raw_path, encoding="utf-8") if l.strip()}
    todo = [i for i in ids if i not in done]
    print(f"{args.exp}: {len(ids)} images, {len(done)} done, {len(todo)} to go", flush=True)

    model, processor, model_id, dtype = vlm.load_model(args.model, args.quant, adapter=args.adapter, dtype=args.dtype)
    vlm.configure_processor(processor, args.size)
    override = open(args.prompt_override, encoding="utf-8").read().strip() if args.prompt_override else None
    max_new = args.max_new_tokens or (96 if args.format == "A" else 160)

    cfg = dict(exp_id=args.exp, model=model_id, quant=args.quant, dtype=dtype, adapter=args.adapter,
               format=args.format, prompt_version=args.prompt_version if not override else "override",
               prompt_text=override or build_prompt(args.format, labels[ids[0]], version=args.prompt_version) if args.format != "B_oracle"
               else "PROMPT_B_ORACLE (per-image calibration)",
               coord_scale=args.coord_scale, image_size=args.size, splits=args.splits, limit=args.limit,
               n_images=len(ids), batch=args.batch, max_new_tokens=max_new, decoding="greedy",
               seed=args.seed, gpu=vlm.gpu_name(), kaggle_kernel=os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))
    json.dump(cfg, open(os.path.join(exp_dir, "config.json"), "w"), indent=1)

    t_start = time.time()
    with open(raw_path, "a", encoding="utf-8") as f:
        for b in range(0, len(todo), args.batch):
            chunk = todo[b: b + args.batch]
            recs = [labels[i] for i in chunk]
            images = [vlm.load_image(vlm.image_path(img_root, r), args.size) for r in recs]
            prompts = [override or build_prompt(args.format, r, version=args.prompt_version) for r in recs]
            t0 = time.time()
            outs = vlm.generate(model, processor, images, prompts, max_new)
            dt = (time.time() - t0) / len(chunk)
            for i, o in zip(chunk, outs):
                f.write(json.dumps({"id": i, "raw_output": o, "time_s": dt, "batch": len(chunk)}) + "\n")
            f.flush()
            if (b // args.batch) % 10 == 0:
                el = time.time() - t_start
                n = b + len(chunk)
                print(f"  {n}/{len(todo)}  {el / n:.2f}s/img  eta {(len(todo) - n) * el / n / 60:.1f} min | {outs[0][:120]!r}", flush=True)
    print("done", exp_dir, f"{(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
