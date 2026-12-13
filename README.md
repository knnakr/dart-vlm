# Dart Score Estimation from a Single Image with Vision-Language Models

Course project (Deep Learning, Akdeniz University, Computer Engineering) — Hakan Berkiten, Kenan Akar, Emirhan Atar.

Can a general vision-language model (Qwen3-VL) score darts from one photo? We compare zero-shot models (2B/4B/8B) with QLoRA fine-tuning, and two output formats:
- **Format A — direct:** the model writes the dart regions and the total (`darts: T20, 20, D6 | total: 92`).
- **Format B — point-then-score:** the model writes the 4 board calibration points and the dart tips as JSON (0–1000 grid), and the DeepDarts geometry computes the score.

Data: the [DeepDarts](https://github.com/wmcnally/deep-darts) dataset (McNally et al., CVPRW 2021) with its official splits — D1 (12,000 / 1,000 / 2,000) and D2 (830 / 70 / 150, different board and camera).

Paper draft: [`paper/main.pdf`](paper/main.pdf). Full experiment record: [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md).

## Main results (PCS = % of images with the exact correct total)

| Method | Format | D1 test | D2 test |
|---|---|---|---|
| DeepDarts (reported) | – | 94.7 | 84.0 |
| Constant "0" | – | 8.8 | 0.7 |
| Best zero-shot (Qwen3-VL-4B / 8B) | B | 15.6 | 8.7 |
| Qwen3-VL-2B + QLoRA on D1 (E3) | A | 50.8 | 19.3 |
| Qwen3-VL-2B + QLoRA on D1 (E4) | B | **69.5** (seed 1: 69.5) | 22.7 (seed 1: 17.3) |
| E4 continued on D2 train (E5_B) | B | 48.1 | **51.3** |

Ablations (Format B, 3k training images, D1 / D2 PCS): base 56.8 / 16.0 · true board in prompt (A2) 59.1 / 28.7 · 4B model (A4) 67.2 / 24.0 · 448 px (A5) 42.6 / 0.7 · augmentation (A6) 56.9 / 16.0 · data size (A3) 1k 41.8, 3k 56.8, 12k 69.5.
Error analysis: remaining errors are boundary errors — 45% of darts within 1 mm of a wire get the wrong region vs. 3% beyond 8 mm.

## Repository layout

```
scoring.py          DeepDarts scoring (copied with attribution, verified identical on all 16,050 labels)
prompts.py          all prompts (v2 = used for every reported run)
parse.py            model output -> regions / points
evaluate.py         PCS (+Wilson CI), MASE (+bootstrap CI), parse errors, keypoint errors, speed
vlm.py              model / processor loading (Qwen3-VL, 4-bit, fp16 on T4)
zeroshot.py         inference (E1, E2 and testing of every fine-tuned adapter)
train_lora.py       QLoRA training (E3, E4, E5, ablations), config via CLI flags
data/               prepare_labels.py, labels.json + splits.json (DeepDarts labels as JSON, official splits)
tools/              e0_sanity, a2_rescore, error_analysis, wire_distance, mcnemar, make_figures, export_error_examples, make_kaggle
kaggle/             the Kaggle notebooks N1–N7 that produced all results + runbook (README.md)
kaggle_runs/<NB>/   outputs of each notebook:
    results/<exp>/  metrics.json, predictions.jsonl, config.json (+ error_analysis.json, a2_rescore.json, wire_distance.json)
    out/<exp>/      train_config.json, train_log.json   (LoRA adapters are not in the repo)
    logs/           run logs
results/E0/         sanity-check report (labels as predictions -> PCS 100%)
figures/            paper figures (PDF + PNG), error_examples/
paper/              main.tex, main.pdf (IEEEtran)
docs/               EXPERIMENT_LOG.md (every step, settings, results, deviations), PROJECT_SPEC.md
```

| Experiment | Folder |
|---|---|
| E1 / E2 zero-shot | `kaggle_runs/N3_zeroshot/results/E1_*`, `E2_*` |
| E3 / E4 (A1) | `kaggle_runs/N4_lora_main/results/E3_test`, `E4_test` |
| E5 | `kaggle_runs/N5_e5_a3/results/E5_A_test`, `E5_B_test` |
| A2 (trained) / seed repeat | `kaggle_runs/N7_seed_oracle/results/A2_Boracle_3k_test`, `E4_seed1_test` |
| A3 | `kaggle_runs/N5_e5_a3/results/A3_B_1k_test`, `A3_B_3k_test` |
| A4 / A5 / A6 | `kaggle_runs/N6_ablations/results/*` |

## Reproducing

**Images** are not in the repo: download `cropped_images.zip` from IEEE DataPort ([DeepDarts Dataset, DOI 10.21227/05e7-xs69](https://ieee-dataport.org/open-access/deepdarts-dataset)) and extract to `data/cropped_images/800/<session>/*.JPG`. `data/labels.json` is already included (to rebuild it, put the official `labels.pkl` in `reference/deepdarts/dataset/` and run `python data/prepare_labels.py`).

**Local (CPU, no GPU needed)** — Python 3.10+, `numpy scipy pillow matplotlib` (`opencv-python` optional):
```
python tools/e0_sanity.py                                   # E0: scoring/evaluation pipeline check
python evaluate.py kaggle_runs/N4_lora_main/results/E4_test # recompute metrics from predictions
python tools/error_analysis.py kaggle_runs/N4_lora_main/results/E4_test
python tools/mcnemar.py kaggle_runs/N4_lora_main/results/E3_test kaggle_runs/N4_lora_main/results/E4_test
python tools/make_figures.py                                # needs the images for fig_errors
```

**Training / inference (GPU)** — `transformers==4.57.1`, `peft==0.17.1`, `bitsandbytes`, `accelerate`, `torch`. All reported runs were made on Kaggle (2× T4) with the notebooks in `kaggle/` (see `kaggle/README.md`). Example:
```
python train_lora.py --exp E4 --format B --train_splits d1_train
python zeroshot.py --exp E4_test --quant 4bit --adapter out/E4/adapter --format B --splits d1_test d2_test
python evaluate.py results/E4_test
```
Recipe: 4-bit NF4 QLoRA, LoRA r 16 / α 32 / dropout 0.05 on the language-model linear layers (vision encoder frozen), lr 2e-4 cosine, warm-up 3%, effective batch 16, 1 epoch, fp16, seed 0, loss on answer tokens only, greedy decoding.

## Acknowledgements
Scoring functions and labels come from DeepDarts — W. McNally, P. Walters, K. Vats, A. Wong, J. McPhee, "DeepDarts: Modeling keypoints as objects for automatic scorekeeping in darts using a single camera," CVPRW 2021 ([code](https://github.com/wmcnally/deep-darts)). Model: Qwen3-VL (Qwen team).
