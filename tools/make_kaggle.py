"""Build Kaggle upload bundles and notebooks.

  python tools/make_kaggle.py code        -> kaggle_upload/dart-vlm-code.zip   (small; re-upload as new version when code changes)
  python tools/make_kaggle.py data        -> kaggle_upload/dart-vlm-data.zip   (3.4 GB; upload once)
  python tools/make_kaggle.py notebooks   -> kaggle/<NB>.ipynb from NOTEBOOKS below

Each notebook: installs libs, copies code, runs one or two GPU queues in parallel (one per T4),
then zips results/ + adapters to /kaggle/working/<NB>_outputs.zip for download.
"""
import json
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UP = os.path.join(ROOT, "kaggle_upload")
NB_DIR = os.path.join(ROOT, "kaggle")
CODE_FILES = ["scoring.py", "prompts.py", "parse.py", "evaluate.py", "vlm.py", "zeroshot.py", "train_lora.py"]

ZS = "python zeroshot.py --out /kaggle/working/results"
TR = "python train_lora.py --out /kaggle/working/out"

# name -> dict(title, phases=[{gpu_queue_0: [...], gpu_queue_1: [...]} or {"both": [...]}])
NOTEBOOKS = {
    "N1_probe": dict(
        title="N1 - probe: zero-shot output format on 20 VAL images + 50-step LoRA timing trial",
        phases=[
            {"0": [
                f"{ZS} --exp probe_2B_A_d1val --model 2B --format A --splits d1_val --limit 20 --batch 4",
                f"{ZS} --exp probe_2B_B_d1val --model 2B --format B --splits d1_val --limit 20 --batch 4",
                f"{ZS} --exp probe_2B_A_d2val --model 2B --format A --splits d2_val --limit 20 --batch 4",
                f"{ZS} --exp probe_2B_B_d2val --model 2B --format B --splits d2_val --limit 20 --batch 4",
                f"{TR} --exp trial_B --model 2B --format B --max_steps 50 --save_steps 50",
                f"{ZS} --exp probe_trialB_d1val --model 2B --quant 4bit --adapter /kaggle/working/out/trial_B/adapter --format B --splits d1_val --limit 20 --batch 4",
                f"{TR} --exp trial_A --model 2B --format A --max_steps 20 --save_steps 20",
              ],
             "1": [
                f"{ZS} --exp probe_4B_A_d1val --model 4B --format A --splits d1_val --limit 20 --batch 4",
                f"{ZS} --exp probe_4B_B_d1val --model 4B --format B --splits d1_val --limit 20 --batch 4",
                f"{ZS} --exp probe_4B_B_d2val --model 4B --format B --splits d2_val --limit 20 --batch 4",
                f"{ZS} --exp speed_2B_B_bs1 --model 2B --format B --splits d1_val --limit 30 --batch 1",
              ]},
            {"both": [
                f"{ZS} --exp probe_8B_A_d1val --model 8B --format A --splits d1_val --limit 20 --batch 4",
                f"{ZS} --exp probe_8B_B_d1val --model 8B --format B --splits d1_val --limit 20 --batch 4",
                f"{ZS} --exp probe_8B_B_d2val --model 8B --format B --splits d2_val --limit 20 --batch 4",
            ]},
        ]),
    "N2_check": dict(
        title="N2 - check: fp16 speed + same answers as bf16; prompt v2 on 20 VAL images; 20-step LoRA timing (fp16)",
        phases=[
            {"max_min": 100, "queues": {"0": [
                # fp16 vs N1 (bf16, emulated on T4): same images, same prompt v1 -> answers should match
                f"{ZS} --exp check_2B_B_v1_fp16 --model 2B --format B --prompt_version v1 --splits d1_val --limit 20 --batch 4",
                f"{ZS} --exp check_2B_B_v1_fp32 --model 2B --format B --prompt_version v1 --dtype fp32 --splits d1_val --limit 8 --batch 4",
                f"{ZS} --exp probe_2B_A_v2_d1val --model 2B --format A --splits d1_val --limit 20 --batch 4",
                f"{ZS} --exp probe_2B_B_v2_d1val --model 2B --format B --splits d1_val --limit 20 --batch 4",
                f"{ZS} --exp probe_2B_A_v2_d2val --model 2B --format A --splits d2_val --limit 20 --batch 4",
                f"{ZS} --exp probe_2B_B_v2_d2val --model 2B --format B --splits d2_val --limit 20 --batch 4",
                f"{TR} --exp trial_B_fp16 --model 2B --format B --max_steps 20 --save_steps 20",
                f"{ZS} --exp speed_2B_B_v2_bs1 --model 2B --format B --splits d1_val --limit 30 --batch 1",
              ],
             "1": [
                f"{ZS} --exp check_4B_B_v1_fp16 --model 4B --format B --prompt_version v1 --splits d1_val --limit 20 --batch 4",
                f"{ZS} --exp probe_4B_A_v2_d1val --model 4B --format A --splits d1_val --limit 20 --batch 4",
                f"{ZS} --exp probe_4B_B_v2_d1val --model 4B --format B --splits d1_val --limit 20 --batch 4",
                f"{ZS} --exp probe_4B_A_v2_d2val --model 4B --format A --splits d2_val --limit 20 --batch 4",
                f"{ZS} --exp probe_4B_B_v2_d2val --model 4B --format B --splits d2_val --limit 20 --batch 4",
              ]}},
            {"max_min": 60, "queues": {"both": [
                f"{ZS} --exp check_8B_B_v1_fp16 --model 8B --format B --prompt_version v1 --splits d1_val --limit 20 --batch 4",
                f"{ZS} --exp probe_8B_A_v2_d1val --model 8B --format A --splits d1_val --limit 20 --batch 4",
                f"{ZS} --exp probe_8B_B_v2_d1val --model 8B --format B --splits d1_val --limit 20 --batch 4",
                f"{ZS} --exp probe_8B_A_v2_d2val --model 8B --format A --splits d2_val --limit 20 --batch 4",
                f"{ZS} --exp probe_8B_B_v2_d2val --model 8B --format B --splits d2_val --limit 20 --batch 4",
            ]}},
        ]),
    # ---- E1/E2: zero-shot on the full test sets. Prompt v2 FROZEN (log N2), fp16, greedy, batch 4.
    # Timing from N2 (s/img at batch 4): 2B A 1.0 / B 2.1, 4B A 1.5 / B 3.7, 8B (2 GPUs) A 2.3 / B 5.3 -> ~7.5 h.
    "N3_zeroshot": dict(
        title="N3 - E1/E2: zero-shot Qwen3-VL 2B/4B/8B, Formats A and B, full D1 test (2000) + D2 test (150)",
        phases=[
            {"max_min": 240, "queues": {"0": [
                f"{ZS} --exp E1_2B_A --model 2B --format A --splits d1_test d2_test --batch 4",
                f"{ZS} --exp E2_2B_B --model 2B --format B --splits d1_test d2_test --batch 4",
                f"{ZS} --exp E1_4B_A --model 4B --format A --splits d1_test d2_test --batch 4",
                f"{ZS} --exp speed_2B_A_bs1 --model 2B --format A --splits d1_val --limit 30 --batch 1",
                f"{ZS} --exp probe_2B_Boracle_v2_d1val --model 2B --format B_oracle --splits d1_val --limit 20 --batch 4",
              ],
             "1": [
                f"{ZS} --exp E2_4B_B --model 4B --format B --splits d1_test d2_test --batch 4",
                f"{ZS} --exp speed_4B_A_bs1 --model 4B --format A --splits d1_val --limit 30 --batch 1",
                f"{ZS} --exp speed_4B_B_bs1 --model 4B --format B --splits d1_val --limit 30 --batch 1",
                f"{ZS} --exp probe_4B_Boracle_v2_d1val --model 4B --format B_oracle --splits d1_val --limit 20 --batch 4",
              ]}},
            {"max_min": 360, "queues": {"both": [
                f"{ZS} --exp E1_8B_A --model 8B --format A --splits d1_test d2_test --batch 4",
                f"{ZS} --exp E2_8B_B --model 8B --format B --splits d1_test d2_test --batch 4",
                f"{ZS} --exp speed_8B_A_bs1 --model 8B --format A --splits d1_val --limit 30 --batch 1",
                f"{ZS} --exp speed_8B_B_bs1 --model 8B --format B --splits d1_val --limit 30 --batch 1",
                f"{ZS} --exp probe_8B_Boracle_v2_d1val --model 8B --format B_oracle --splits d1_val --limit 20 --batch 4",
            ]}},
        ]),
    # ---- E3/E4: QLoRA 2B on full D1 train (12k, 1 epoch = 750 steps, 21.4 s/step in N2 -> ~4.5 h each),
    # A on GPU 0 and B on GPU 1 in parallel; then each adapter on the test sets + batch-1 speed.
    # Resumable: if phase 1 hits its limit, rerunning the notebook continues from the last checkpoint (every 100 steps)
    # -- but only if /kaggle/working/out is kept, which Kaggle does not do across sessions; see README.
    "N4_lora_main": dict(
        title="N4 - E3/E4: QLoRA Qwen3-VL-2B on D1 train (12k, 1 epoch), Format A (GPU 0) and B (GPU 1); test on D1/D2 test",
        phases=[
            {"max_min": 420, "queues": {
                "0": [f"{TR} --exp E3 --model 2B --format A --train_splits d1_train"],
                "1": [f"{TR} --exp E4 --model 2B --format B --train_splits d1_train"]}},
            {"max_min": 180, "queues": {
                "0": [f"{ZS} --exp E3_test --model 2B --quant 4bit --adapter /kaggle/working/out/E3/adapter --format A --splits d1_test d2_test --batch 4",
                      f"{ZS} --exp speed_E3_bs1 --model 2B --quant 4bit --adapter /kaggle/working/out/E3/adapter --format A --splits d1_val --limit 30 --batch 1"],
                "1": [f"{ZS} --exp E4_test --model 2B --quant 4bit --adapter /kaggle/working/out/E4/adapter --format B --splits d1_test d2_test --batch 4",
                      f"{ZS} --exp speed_E4_bs1 --model 2B --quant 4bit --adapter /kaggle/working/out/E4/adapter --format B --splits d1_val --limit 30 --batch 1"]}},
        ]),
    # ---- E5 (A and B): continue the E3/E4 adapters on D2 train (830 imgs, 3 epochs = 156 steps) and
    # A3 (Format B, nested 1k / 3k subsets of D1 train, 1 epoch; the 12k point is E4).
    # Needs the extra dataset dart-vlm-adapters (E3/adapter, E4/adapter from N4). E5 is tested on D1 too
    # (forgetting). Estimated per GPU: ~4.2 h (s/step 17.7 A, 21.3 B; test 39 min A, 88 min B).
    "N5_e5_a3": dict(
        title="N5 - E5: E3/E4 adapters continued on D2 train (3 epochs); A3: Format B on 1k / 3k D1 train images",
        extra_data="dart-vlm-adapters",
        setup_extra=r'''ad = glob.glob("/kaggle/input/**/E4/adapter/adapter_config.json", recursive=True)
assert ad, "attach the dart-vlm-adapters dataset (E3/adapter, E4/adapter from N4)"
os.makedirs("/kaggle/working/init", exist_ok=True)
for e in ["E3", "E4"]:
    shutil.copytree(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(ad[0]))), e, "adapter"),
                    f"/kaggle/working/init/{e}", dirs_exist_ok=True)
print(os.listdir("/kaggle/working/init"), os.listdir("/kaggle/working/init/E4"))''',
        phases=[
            {"max_min": 330, "queues": {
                "0": [f"{TR} --exp E5_A --model 2B --format A --train_splits d2_train --epochs 3 --save_steps 50 --init_adapter /kaggle/working/init/E3",
                      f"{ZS} --exp E5_A_test --model 2B --quant 4bit --adapter /kaggle/working/out/E5_A/adapter --format A --splits d2_test d1_test --batch 4",
                      f"{TR} --exp A3_B_3k --model 2B --format B --train_splits d1_train --train_n 3000",
                      f"{ZS} --exp A3_B_3k_test --model 2B --quant 4bit --adapter /kaggle/working/out/A3_B_3k/adapter --format B --splits d1_test d2_test --batch 4"],
                "1": [f"{TR} --exp E5_B --model 2B --format B --train_splits d2_train --epochs 3 --save_steps 50 --init_adapter /kaggle/working/init/E4",
                      f"{ZS} --exp E5_B_test --model 2B --quant 4bit --adapter /kaggle/working/out/E5_B/adapter --format B --splits d2_test d1_test --batch 4",
                      f"{TR} --exp A3_B_1k --model 2B --format B --train_splits d1_train --train_n 1000",
                      f"{ZS} --exp A3_B_1k_test --model 2B --quant 4bit --adapter /kaggle/working/out/A3_B_1k/adapter --format B --splits d1_test d2_test --batch 4"]}},
        ]),
    # ---- bonus ablations at the 3k scale, each changes ONE thing vs A3_B_3k (2B, Format B, 3k D1 train, 800 px):
    # A4 = 4B model (bs 2 x grad-acc 8 to fit T4 memory), A5 = 448 px input (196 vs 625 visual tokens),
    # A6 = rotation +-15 deg + brightness/contrast augmentation. Tests: full D1 test (2000) + D2 test (150), same as A3_B_3k.
    # Estimated: GPU 0 ~4.5-5 h (4B train ~2-2.5 h, test ~2.5-3 h), GPU 1 ~3.7 h.
    "N6_ablations": dict(
        title="N6 - bonus ablations on 3k D1 train, Format B: A4 (4B), A5 (448 px), A6 (augmentation)",
        phases=[
            {"max_min": 360, "queues": {
                "0": [f"{TR} --exp A4_4B_B_3k --model 4B --format B --train_splits d1_train --train_n 3000 --bs 2",
                      f"{ZS} --exp A4_4B_B_3k_test --model 4B --quant 4bit --adapter /kaggle/working/out/A4_4B_B_3k/adapter --format B --splits d1_test d2_test --batch 4"],
                "1": [f"{TR} --exp A5_B_3k_448 --model 2B --format B --train_splits d1_train --train_n 3000 --size 448",
                      f"{ZS} --exp A5_B_3k_448_test --model 2B --quant 4bit --adapter /kaggle/working/out/A5_B_3k_448/adapter --format B --splits d1_test d2_test --size 448 --batch 4",
                      f"{TR} --exp A6_B_3k_aug --model 2B --format B --train_splits d1_train --train_n 3000 --aug",
                      f"{ZS} --exp A6_B_3k_aug_test --model 2B --quant 4bit --adapter /kaggle/working/out/A6_B_3k_aug/adapter --format B --splits d1_test d2_test --batch 4"]}},
        ]),
    # ---- N7: robustness + spec-definition A2.
    # GPU 0: E4 repeated with seed 1 (spec §7 "repeat main results with 2 seeds if time"); ~4.4 h train + 1.5 h test.
    # GPU 1: A2 as defined in spec §8 = GT calibration points given in the prompt, model trained to output only the
    # dart tips (Format B_oracle), 3k D1 train -> compare with A3_B_3k (same data, model must find the board itself).
    "N7_seed_oracle": dict(
        title="N7 - E4 repeated with seed 1 (12k, Format B); A2: Format B_oracle (GT calibration in the prompt) on 3k",
        phases=[
            {"max_min": 420, "queues": {
                "0": [f"{TR} --exp E4_seed1 --model 2B --format B --train_splits d1_train --seed 1",
                      f"{ZS} --exp E4_seed1_test --model 2B --quant 4bit --adapter /kaggle/working/out/E4_seed1/adapter --format B --splits d1_test d2_test --batch 4"],
                "1": [f"{TR} --exp A2_Boracle_3k --model 2B --format B_oracle --train_splits d1_train --train_n 3000",
                      f"{ZS} --exp A2_Boracle_3k_test --model 2B --quant 4bit --adapter /kaggle/working/out/A2_Boracle_3k/adapter --format B_oracle --splits d1_test d2_test --batch 4"]}},
        ]),
}


def build_adapters():
    """dart-vlm-adapters.zip = E3/adapter + E4/adapter from kaggle_runs/N4_lora_main/out (for N5)."""
    import zipfile
    src = os.path.join(ROOT, "kaggle_runs", "N4_lora_main", "out")
    p = os.path.join(UP, "dart-vlm-adapters.zip")
    with zipfile.ZipFile(p, "w", zipfile.ZIP_STORED) as z:
        for e in ["E3", "E4"]:
            for f in os.listdir(os.path.join(src, e, "adapter")):
                z.write(os.path.join(src, e, "adapter", f), f"{e}/adapter/{f}")
    print("wrote", p, os.path.getsize(p) // 2**20, "MB")


def build_code():
    os.makedirs(UP, exist_ok=True)
    p = os.path.join(UP, "dart-vlm-code.zip")
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
        for f in CODE_FILES:
            z.write(os.path.join(ROOT, f), f)
    print("wrote", p, os.path.getsize(p), "bytes")


def build_data():
    os.makedirs(UP, exist_ok=True)
    p = os.path.join(UP, "dart-vlm-data.zip")
    img_root = os.path.join(ROOT, "data", "cropped_images", "800")
    n = 0
    with zipfile.ZipFile(p, "w", zipfile.ZIP_STORED) as z:  # JPGs do not compress
        z.write(os.path.join(ROOT, "data", "labels.json"), "labels.json")
        z.write(os.path.join(ROOT, "data", "splits.json"), "splits.json")
        for folder in sorted(os.listdir(img_root)):
            for f in sorted(os.listdir(os.path.join(img_root, folder))):
                z.write(os.path.join(img_root, folder, f), f"cropped_images/800/{folder}/{f}")
                n += 1
    print("wrote", p, n, "images", round(os.path.getsize(p) / 2**30, 2), "GB")


def _cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


SETUP = r'''import os, subprocess, sys, json, glob, shutil
# 1) libraries (Qwen3-VL needs a recent transformers)
subprocess.run("pip install -q 'transformers==4.57.1' 'peft==0.17.1' 'accelerate>=1.10' 'bitsandbytes>=0.45'", shell=True, check=True)
import torch, transformers, peft
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
# 2) code + data
code_zip = glob.glob("/kaggle/input/**/dart-vlm-code*/**/zeroshot.py", recursive=True) or glob.glob("/kaggle/input/**/zeroshot.py", recursive=True)
assert code_zip, "attach the dart-vlm-code dataset"
shutil.copytree(os.path.dirname(code_zip[0]), "/kaggle/working/code", dirs_exist_ok=True)
lab = glob.glob("/kaggle/input/**/labels.json", recursive=True)
assert lab, "attach the dart-vlm-data dataset"
os.environ["DART_DATA"] = os.path.dirname(lab[0])
os.environ["TOKENIZERS_PARALLELISM"] = "false"
print("DART_DATA =", os.environ["DART_DATA"])
os.makedirs("/kaggle/working/results", exist_ok=True); os.makedirs("/kaggle/working/logs", exist_ok=True)
json.dump({"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
           "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]},
          open("/kaggle/working/results/env.json", "w"), indent=1)'''

RUNNER = r'''import subprocess, time, os, re, shutil, glob
NB_NAME = "{NB}"
def pack():
    """results + adapters + logs (no optimizer checkpoints) -> one zip. Called after every phase,
    so a run that is stopped or times out still leaves the finished parts in Output."""
    os.makedirs("/kaggle/working/pack", exist_ok=True)
    shutil.copytree("/kaggle/working/results", "/kaggle/working/pack/results", dirs_exist_ok=True)
    shutil.copytree("/kaggle/working/logs", "/kaggle/working/pack/logs", dirs_exist_ok=True)
    for d in glob.glob("/kaggle/working/out/*"):
        name = os.path.basename(d)
        for f in ["train_config.json", "train_log.json"]:
            if os.path.exists(f"{d}/{f}"):
                os.makedirs(f"/kaggle/working/pack/out/{name}", exist_ok=True); shutil.copy(f"{d}/{f}", f"/kaggle/working/pack/out/{name}/")
        if os.path.isdir(f"{d}/adapter"):
            shutil.copytree(f"{d}/adapter", f"/kaggle/working/pack/out/{name}/adapter", dirs_exist_ok=True)
        else:  # training stopped early: keep the latest checkpoint (adapter + optimizer, small) to resume later
            ck = sorted(glob.glob(f"{d}/checkpoint-*"), key=lambda c: int(c.rsplit("-", 1)[1]))
            if ck:
                shutil.copytree(ck[-1], f"/kaggle/working/pack/out/{name}/{os.path.basename(ck[-1])}", dirs_exist_ok=True)
    shutil.make_archive(f"/kaggle/working/{NB_NAME}_outputs", "zip", "/kaggle/working/pack")
    print(f"packed /kaggle/working/{NB_NAME}_outputs.zip", os.path.getsize(f"/kaggle/working/{NB_NAME}_outputs.zip") // 2**20, "MB", flush=True)
def _last_line(path):
    try:
        txt = open(path, errors="replace").read()[-4000:]
    except OSError:
        return ""
    parts = [p.strip() for p in re.split(r"[\r\n]+", txt) if p.strip()]
    return parts[-1][:160] if parts else ""
def run_phase(queues, max_min=None):
    """queues: {gpu_spec: [cmd, ...]}; gpu_spec '0', '1' or 'both'. Queues run in parallel, commands in order.
    max_min: hard time limit for the phase; on timeout all its jobs are killed (finished results stay,
    zeroshot.py writes per batch and is resumable) and the outputs are packed anyway."""
    import signal
    procs = []
    for gpu, cmds in queues.items():
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1" if gpu == "both" else gpu)
        script = " ; ".join(f"echo '>>> {c}' ; {c}" for c in cmds)
        log = open(f"/kaggle/working/logs/gpu{gpu}_{int(time.time())}.log", "w")
        procs.append((gpu, subprocess.Popen(script, shell=True, cwd="/kaggle/working/code", env=env,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True), log))
    t0 = time.time()
    while any(p.poll() is None for _, p, _ in procs):
        time.sleep(60)
        for g, p, log in procs:  # show where each queue is (last log line), not just "running"
            if p.poll() is None:
                log.flush()
                print(f"[{(time.time()-t0)/60:.0f} min] GPU {g}: {_last_line(log.name)}", flush=True)
        if max_min and (time.time() - t0) / 60 > max_min:
            print(f"!!! phase time limit {max_min} min reached -> stopping its jobs", flush=True)
            for g, p, log in procs:
                if p.poll() is None:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            time.sleep(5)
    for g, p, log in procs:
        log.close()
        print(f"===== GPU {g} exit {p.returncode}: last lines =====")
        print("".join(open(log.name).readlines()[-40:]))
    pack()'''

PACK = r'''pack()
print("download: /kaggle/working/{NB}_outputs.zip")'''


def build_notebooks():
    os.makedirs(NB_DIR, exist_ok=True)
    for name, nb in NOTEBOOKS.items():
        cells = [_cell(f"# {nb['title']}\n\nSettings: **Accelerator GPU T4 x2**, **Internet on**, "
                       "add datasets **dart-vlm-data** and **dart-vlm-code**"
                       + (f" and **{nb['extra_data']}**" if nb.get("extra_data") else "")
                       + ". Then *Save Version -> Save & Run All*.\n"
                       f"When finished, download **{name}_outputs.zip** from the Output tab.", "markdown"),
                 _cell(SETUP + ("\n" + nb["setup_extra"] if nb.get("setup_extra") else "")),
                 _cell(RUNNER.replace("{NB}", name))]
        for i, ph in enumerate(nb["phases"]):
            q, lim = (ph["queues"], ph.get("max_min")) if "queues" in ph else (ph, None)
            cells.append(_cell(f"# phase {i + 1}\nrun_phase({json.dumps(q, indent=1)}, max_min={lim})"))
        cells.append(_cell(PACK.replace("{NB}", name)))
        doc = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                            "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
        p = os.path.join(NB_DIR, f"{name}.ipynb")
        json.dump(doc, open(p, "w", encoding="utf-8"), indent=1)
        print("wrote", p)


if __name__ == "__main__":
    what = sys.argv[1:] or ["code", "notebooks"]
    if "code" in what:
        build_code()
    if "data" in what:
        build_data()
    if "notebooks" in what:
        build_notebooks()
    if "adapters" in what:
        build_adapters()
