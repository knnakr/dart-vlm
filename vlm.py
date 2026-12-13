"""Shared Qwen3-VL helpers: model loading, image preprocessing, chat formatting, batched greedy generation.

Used by zeroshot.py and train_lora.py so zero-shot and fine-tuned models see identical inputs.
"""
import os

import torch
from PIL import Image

MODEL_IDS = {
    "2B": "Qwen/Qwen3-VL-2B-Instruct",
    "4B": "Qwen/Qwen3-VL-4B-Instruct",
    "8B": "Qwen/Qwen3-VL-8B-Instruct",
}
PATCH_FACTOR = 32  # Qwen3-VL: 16 px patches, 2x2 merge -> one visual token per 32x32 px


_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def pick_dtype(name="auto"):
    """bf16 only on GPUs with native bf16 (compute capability >= 8, Ampere+). Do NOT trust
    torch.cuda.is_bf16_supported(): on a T4 (sm_75) recent torch returns True and *emulates* bf16,
    which made every N1 run ~10-20x slower (log N1). T4 -> fp16."""
    if name in (None, "auto"):
        name = os.environ.get("DART_DTYPE", "auto")
    if name != "auto":
        return _DTYPES[name]
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        return torch.bfloat16
    return torch.float16 if torch.cuda.is_available() else torch.float32


def load_model(model, quant="none", device_map="auto", adapter=None, trainable=False, dtype="auto"):
    """model: '2B' | '4B' | '8B' or a HF id. quant: 'none' | '4bit' (QLoRA-style NF4).
    dtype: 'auto' | 'fp16' | 'bf16' | 'fp32' (see pick_dtype)."""
    from transformers import AutoModelForImageTextToText, AutoProcessor
    model_id = MODEL_IDS.get(model, model)
    dtype = pick_dtype(dtype)
    kw = dict(dtype=dtype, device_map=device_map)
    if quant == "4bit":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
    try:
        m = AutoModelForImageTextToText.from_pretrained(model_id, **kw)
    except TypeError:  # older transformers: torch_dtype instead of dtype
        kw["torch_dtype"] = kw.pop("dtype")
        m = AutoModelForImageTextToText.from_pretrained(model_id, **kw)
    processor = AutoProcessor.from_pretrained(model_id)
    processor.tokenizer.padding_side = "left"
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter, is_trainable=trainable)
    if not trainable:
        m.eval()
    return m, processor, model_id, str(dtype).replace("torch.", "")


def load_image(path, size=800):
    """Square crop images are resized to `size` (multiple of 32) so the processor does not resize again."""
    img = Image.open(path).convert("RGB")
    size = int(round(size / PATCH_FACTOR) * PATCH_FACTOR)
    if img.size != (size, size):
        img = img.resize((size, size), Image.BICUBIC)
    return img


def configure_processor(processor, size=800):
    """Keep the processor from rescaling our already-sized image (pixel budget = exactly size x size)."""
    ip = processor.image_processor
    px = size * size
    if hasattr(ip, "size") and isinstance(ip.size, dict) and "longest_edge" in ip.size:
        ip.size = {"longest_edge": px, "shortest_edge": min(px, 32 * 32 * 4)}
    if hasattr(ip, "max_pixels"):
        ip.max_pixels = px
    if hasattr(ip, "min_pixels"):
        ip.min_pixels = min(px, 32 * 32 * 4)
    return processor


def messages(prompt, answer=None):
    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    if answer is not None:
        msg.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return msg


def chat_text(processor, prompt, answer=None):
    if answer is None:
        return processor.apply_chat_template(messages(prompt), tokenize=False, add_generation_prompt=True)
    return processor.apply_chat_template(messages(prompt, answer), tokenize=False, add_generation_prompt=False)


@torch.no_grad()
def generate(model, processor, images, prompts, max_new_tokens=256):
    texts = [chat_text(processor, p) for p in prompts]
    inputs = processor(text=texts, images=images, return_tensors="pt", padding=True)
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         temperature=None, top_p=None, top_k=None)
    gen = out[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def data_root(default=None):
    """Find the dataset root (folder containing labels.json and cropped_images/800)."""
    cands = [default, os.environ.get("DART_DATA"), "/kaggle/input/deepdarts-vlm", "data"]
    for c in cands:
        if c and os.path.exists(os.path.join(c, "labels.json")):
            return c
    # Kaggle may nest dataset folders; search /kaggle/input
    for base, dirs, files in os.walk("/kaggle/input") if os.path.exists("/kaggle/input") else []:
        if "labels.json" in files:
            return base
    raise FileNotFoundError("labels.json not found; set --data or DART_DATA")


def find_image_root(root, probe_folder="d1_02_04_2020"):
    """Directory that directly contains the session folders (handles extra nesting on Kaggle)."""
    p = os.path.join(root, "cropped_images", "800")
    if os.path.isdir(os.path.join(p, probe_folder)):
        return p
    search = [root] + (["/kaggle/input"] if os.path.exists("/kaggle/input") else [])
    for s in search:
        for base, dirs, _ in os.walk(s):
            if probe_folder in dirs:
                return base
    raise FileNotFoundError(f"no folder {probe_folder} under {search}")


def image_path(img_root, rec):
    return os.path.join(img_root, rec["folder"], rec["name"])
