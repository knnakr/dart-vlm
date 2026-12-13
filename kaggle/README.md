# Kaggle runbook

## One-time: two private datasets
Kaggle → Datasets → New Dataset → upload the zip (Kaggle extracts it) → keep **Private**.

| Dataset name (exactly) | File | Notes |
|---|---|---|
| `dart-vlm-data` | `kaggle_upload/dart-vlm-data.zip` (3.4 GB) | images + labels.json + splits.json. Upload once. |
| `dart-vlm-code` | `kaggle_upload/dart-vlm-code.zip` (16 KB) | our scripts. When Claude says "code changed", upload the new zip as a **New Version** of this dataset. |
| `dart-vlm-adapters` | `kaggle_upload/dart-vlm-adapters.zip` (133 MB) | E3 + E4 LoRA adapters from N4 (for N5 only). |

## Each run
1. Kaggle → Code → New Notebook → File → Import Notebook → pick `kaggle/<NB>.ipynb`.
2. Right panel: **Accelerator = GPU T4 x2**, **Internet = On** (needs a phone-verified account).
3. Add Input → your datasets → add `dart-vlm-data` and `dart-vlm-code` (latest version).
4. **Save Version → Save & Run All (Commit)**. It runs in the background; you can close the tab.
5. When it finishes: open the version → Output → download `<NB>_outputs.zip`.
6. Unzip it into `dl_project/kaggle_runs/<NB>/` and tell Claude.

If a run fails, download whatever is in Output anyway (the `logs/` folder shows why) and tell Claude.

## Notebooks
| NB | Purpose | Est. GPU time |
|---|---|---|
| N1_probe | DONE 2026-12-06 (~9.5 h: ran in emulated bf16 by mistake, see log N1) | – |
| N2_check | DONE 2026-12-06 (~40 min): fp16 fix confirmed, prompt v2 frozen | – |
| N3_zeroshot | DONE 2026-12-07 (~6.7 h) | – |
| N4_lora_main | DONE 2026-12-07 (~6.2 h): E3 A 50.8%, E4 B 69.5% PCS on D1 test | – |
| N5_e5_a3 | DONE 2026-12-08 (~4.2 h): E5_B 51.3% D2; A3 1k 41.8 / 3k 56.8% D1 | – |
| N6_ablations | DONE 2026-12-12 (~4.6 h): A4 4B 67.2, A5 448px 42.6, A6 aug 56.9 (vs 3k base 56.8) | – |
| N7_seed_oracle | **DONE** — E4 seed 1: D1 69.5 / D2 17.3 (seed 0: 69.5 / 22.7); A2 B_oracle 3k: D1 59.1 / D2 28.7 (vs A3_B_3k 56.8 / 16.0) | ~5.7 h |
