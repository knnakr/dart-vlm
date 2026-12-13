# Experiment Log

Lab notebook for the paper. One entry per step: what we did, setup, outcome (numbers + observations), decisions, and pointers to raw files.
Raw outputs per experiment stay in `results/<exp_id>/` (predictions.jsonl, metrics.json, config.json, run log).
Newest entries at the bottom. Never edit old outcomes — add a new entry if something changes.

Entry template:
```
## <step id> — <title>
- What: 
- Setup: (model, data split, prompt version, config, seed, hardware)
- Outcome: (numbers, observations, surprises)
- Decisions: 
- Files: 
- For the paper: (sentence/figure/table this feeds)
```

---

## S0 — Project setup and planning
- What: Read proposal + guidelines; merged them into `docs/PROJECT_SPEC.md`.
- Outcome: Work order fixed by guidelines §11 with E0 as a gate; minimum paper = E0, E1, E2 (≥2B & 8B), E3, E4, A1, + A2 or A3.
- Decisions:
  - Whole pipeline built by us; code in this folder; Kaggle for GPU.
  - Earlier open points already covered by the guidelines: D2 train/test = E5 (D1→D2), full test sets for zero-shot, visual label check (§2.3), 20-image coordinate probe (§6.2).
  - Gaps the documents leave open, filled with our own choices (spec §14): dart order in targets, labels missing a calibration point, no-training A2 variant, confidence intervals, 4B zero-shot rows.
- Files: `docs/PROJECT_SPEC.md`
- For the paper: Method/Setup section — mark spec §14 items as our design choices.

## S1 — Data acquisition and integrity check (2026-12-05)
- What: User downloaded `cropped_images` (IEEE DataPort). Claude fetched official DeepDarts files (labels.pkl, annotate.py, dataloader.py, configs, crop_images.py, predict.py, train.py, utils.py, README) into `reference/deepdarts/`.
- Setup: repo wmcnally/deep-darts @ d064a823f044 (official, not a fork); labels.pkl blob hash matches GitHub. Pickle opcodes inspected first; loaded with allowlisted Unpickler (numpy, pandas, builtins.slice only).
- Outcome:
  - Images: 16,050 JPG, all 800×800, in `data/cropped_images/800/<session>/`, 51 session folders (36 D1, 15 D2).
  - Official split sizes reproduced exactly from folder lists: D1 val 1,000 / test 2,000 / train 12,000; D2 val 70 / test 150 / train 830.
  - labels.pkl = pandas DataFrame, 16,050 rows, columns `img_folder, img_name, bbox, xy`. 1:1 match with image files (0 missing either way, 0 duplicates).
  - `xy`: first 4 = calibration, rest = darts, normalized 0–1. Every row has all 4 calibration points (none missing / NaN / out of range) → open point "labels missing a calibration point" is moot.
  - Darts per image: 0 → 9 images, 1 → 5,382, 2 → 5,332, 3 → 5,327.
  - 84 dart points lie outside [0,1] (outside the crop) — to examine.
  - First rows suggest calibration order top/bottom/left/right as guidelines say, and that darts are listed in throw order (consecutive images keep earlier darts first). To confirm visually.
  - `bbox` = crop box in the raw image (not needed for us).
- Decisions: keep reference files untouched in `reference/deepdarts/` (provenance in SOURCE.md).
- Files: `reference/deepdarts/`, `data/cropped_images/800/`
- For the paper: Dataset paragraph (counts, splits, dart-count distribution).

## S2 — Label conversion, visual check, dart order (2026-12-05)
- What: `data/prepare_labels.py` → `data/labels.json` (16,050 records: id, folder, name, dataset, split, cal, darts) + `data/splits.json` (official folder lists + ids). `tools/visual_check.py` draws labels + the board model (rings and sector wires back-projected through the scoring homography).
- Outcome:
  - Visual check on 16 images (6 D1, 6 D2, 3 with out-of-crop darts, 1 empty) + 3 zoomed: calibration order (1 = 5/20 top, 2 = 17/3 bottom, 3 = 8/11 left, 4 = 13/6 right), 0–1 normalization and scoring geometry are all correct — projected rings/wires lie on the real ones in every image, D1 and D2. Figures: `figures/visual_check/`.
  - The 84 out-of-crop darts (82 images, all D1: 69 train / 8 test / 5 val) are darts outside the scoring area (e.g. in the surround below the board); all score 0 (miss).
  - Dart order in labels = throw order: in 99.7% of 10,477 consecutive (n → n+1 darts) image pairs the previous darts are kept as a prefix. Throw order is not visible in one photo.
- Decisions (our additions, spec §14):
  - Training targets list darts in a visual order: top-to-bottom (y), then left-to-right (x). Evaluation is order-free (total score; Hungarian matching for keypoints).
  - Out-of-crop darts keep their label; in Format B targets their coordinates are clipped to [0, 1000] — still scored 0 (verified in E0).
- Files: `data/labels.json`, `data/splits.json`, `figures/visual_check/`.
- For the paper: Dataset paragraph; a footnote on dart order.

## E0 — Sanity check (2026-12-05) — PASSED
- What: `tools/e0_sanity.py` with `scoring.py` (DeepDarts functions copied, attributed), `prompts.py`, `parse.py`, `evaluate.py`.
- Outcome:
  - Label scores plausible: 16,050 images, 0 invalid calibrations, empty boards → 0; totals 0–140, mean 23.5, median 20, 118 distinct totals. Dart regions: single 22,406 · double 2,070 · treble 2,445 · outer bull 311 · bullseye 79 · miss 4,716.
  - Perfect predictions, Format A (target strings → parse → total): **PCS 100% on every split**.
  - Perfect predictions, Format B with exact float coordinates: **PCS 100% on every split** → scoring/parse/evaluate pipeline is exact.
  - Perfect predictions, Format B through the 0–1000 integer grid (our fine-tune target format): PCS D1 test 99.65, D1 val 99.90, D1 train 99.74, D2 test 99.33, D2 train 99.52, D2 val 100 (44/16,050 images flip). Mean rounding error ≈ 0.3 px. = **ceiling of Format B**: some tips lie within <0.5 px of a wire. B_oracle ceiling: D1 test 99.65, D2 test 99.33.
  - Equivalence (run with OpenCV 5.1.0 in `.venv`): our `scoring.py` vs. the untouched original DeepDarts `get_dart_scores` → **0 mismatches on all 16,050 images**; cv2 vs. NumPy homography max abs diff 2.2e-8. Results identical with and without OpenCV.
- Files: `results/E0/e0_report.json`, `results/E0_perfect_{A,B,B_oracle,B_exact}/`.
- For the paper: Setup — "the 0–1000 coordinate format caps PCS at 99.65% (D1) / 99.33% (D2)", shows how close to wires real tips are.

## S3 — GPU pipeline + Kaggle N1 prepared (2026-12-05)
- What: `vlm.py` (Qwen3-VL load / image prep / chat format / greedy batched generation), `zeroshot.py` (E1/E2 and adapter testing; resumable), `train_lora.py` (QLoRA, guidelines §7.1 defaults; prints which tokens carry loss as a self-check; A3 nested subsets; A5 `--size`; A6 `--aug`; E5 `--init_adapter`), `tools/make_kaggle.py` (bundles + notebooks), `kaggle/README.md` (runbook).
- Setup decisions:
  - Model ids `Qwen/Qwen3-VL-{2B,4B,8B}-Instruct` (verified on HF). transformers pinned 4.57.1, peft 0.17.1 (latest is 5.x with API changes).
  - Images fed at exactly 800×800 (= 25×25 = 625 visual tokens; processor resizing disabled). A5 uses a smaller side.
  - Zero-shot precision: fp16 on T4 (no bf16); 8B fp16 split over both T4s. Fine-tuning: 4-bit NF4 base, LoRA on `language_model` q/k/v/o/gate/up/down only (asserted: no vision params trainable).
  - Two T4s used in parallel (one queue per GPU) to save quota.
  - Prompt development only on **val** images (probes); test sets untouched until prompts are frozen.
- Local testing not possible: network to HF ≈ 90 KB/s (2B weights ≈ 13 h), PyPI ≈ 26 KB/s → N1 doubles as the code test. Parsers/targets unit-tested locally.
- Files: `kaggle_upload/dart-vlm-{data,code}.zip`, `kaggle/N1_probe.ipynb`.
- Kaggle GPU hours used so far: 0.

## N1 — Kaggle probe run (2026-12-05/06) — code works, but ran in emulated bf16
- What: `kaggle/N1_probe.ipynb` on Kaggle T4×2 (run by the user). Zero-shot 2B/4B/8B on 20 **val** images per split, prompt v1, Formats A and B; 50-step LoRA trial (B) + 20-step (A); batch-1 speed run. Outputs in `kaggle_runs/N1_probe/`.
- Setup: torch 2.11.0+cu130, transformers 4.57.1, peft 0.17.1, greedy decoding, 800×800 input.
- Outcome:
  - **Everything ran, no crash.** Session took ~9.5 h (≈ 9.5 of the ~30 GPU h/week).
  - **Bug: every run used bfloat16.** `torch.cuda.is_bf16_supported()` returns True on the T4 (sm_75) in this torch version, but the T4 has no bf16 hardware → emulated → ~25 s/img for 2B and 4B, 30–41 s/img for 8B, 400 s per training step (16 images). Time is dominated by the prefill (25 s for ~100 output tokens vs 30 s for ~250). **These speeds are not valid for the paper.** Fix: bf16 only for compute capability ≥ 8, else fp16 (`vlm.pick_dtype`), plus a `--dtype` flag.
  - Training self-check OK: supervised text = exactly the target + `<|im_end|>`; trainable 17.4 M / 1.24 B params (1.4%), vision frozen. Loss: B 0.54 mean → 0.41 at step 50; A 0.60 mean → 0.51 at step 20.
  - Zero-shot probes, prompt v1, n = 20 each (PCS % / MASE / parse error %), strict parser:

    | model | A d1val | A d2val | B d1val | B d2val |
    |---|---|---|---|---|
    | 2B | 10 / 28.0 / 30 | 0 / 25.9 / 35 | 0 / 28.0 / 95 | 0 / 27.2 / 100 |
    | 4B | 5 / 17.7 / 5 | – | 0 / 24.8 / 100 | 0 / 27.2 / 100 |
    | 8B | 0 / 23.0 / 0 | – | 5 / 17.6 / 5 | 15 / 17.4 / 0 |
    | 2B LoRA 50 steps (B) | – | – | 25 / 14.0 / 5 | – |

  - Output-format observations: Qwen3-VL answers in its native **0–1000 relative coordinates** (8B gives values ~100–900) → keep coord_scale = 1000 for zero-shot too. 8B writes proper `[x, y]` pairs inside ```json fences (parser handles fences). **4B writes flat lists** `[x1, y1, x2, y2, …]` (8 numbers for cal) → 100% parse errors; 2B writes 4 single numbers for cal and often loops (`700, 700, 700, …`) until max tokens. Format A: 2B lists 5–18 "regions" with totals that do not add up; 4B/8B give 1–3 regions, often a template answer (`18, 18, 18 | total: 54`). 8B zero-shot calibration error median 78 px, darts 31 px (800-px frame).
  - After only 50 LoRA steps the 2B model emits the exact target format (0 format problems) but predicts an almost constant calibration (the mean board position) — the model first learns format + prior.
- Decisions:
  - **Parser: accept flat even-length number lists as points** (applies to every version and every model; same spirit as accepting `{x, y}` dicts). Re-scoring N1 with it: 4B B d1val 0 → 20% PCS (parse error 100 → 0%), 4B B d2val 0 → 15% (100 → 0%); 2B unchanged (95/100% parse errors are real: 4 numbers for 4 points). The table above keeps the strict numbers; files now hold the lenient ones.
  - **Prompt v2 (the one allowed revision, guidelines §11/§12 "add example to prompt"):** A: "(at most 3)" darts; B and B_oracle: "Each point is [x, y]" + an explicit JSON example + "at most 3 darts; if none use []". v1 is kept for the v1-vs-v2 comparison; v2 becomes the default (zero-shot and fine-tuning use the same prompt).
  - Notebook runner: progress (last log line per GPU) printed every minute, outputs packed after each phase, and a hard time limit per phase (jobs killed, partial results kept).
  - Next run N2_check (val only): fp16 vs bf16 answers on the same 20 images (fp16 must not change answers; fp32 on 8 images as a reference), prompt v2 probes for 2B/4B/8B, 20-step fp16 training timing, batch-1 speed. Then freeze v2 and plan E1–E4 from the real timings.
- Files: `kaggle_runs/N1_probe/` (results/, logs/, out/trial_{A,B}/ with train logs + adapters).
- For the paper: Setup footnote on precision (T4 = fp16); Results/discussion — zero-shot format failures by model size (flat lists, repetition loops), the v1→v2 prompt revision and its effect, "LoRA learns the format within 50 steps".

## N2 — Kaggle check run (2026-12-06): fp16 fix confirmed, prompt v2 frozen
- What: `kaggle/N2_check.ipynb` (user-run, T4×2; queued ~4 h at Kaggle, then ~40 min of GPU). 20 **val** images per run. Outputs in `kaggle_runs/N2_check/`.
- Outcome:
  - **Speed fixed (fp16):** training 21.4 s/step (16 images) vs 400 s in N1 → 1 epoch of D1 train (750 steps) ≈ 4.5 h. Inference at batch 4 (s/img): 2B A 1.0 / B 2.1; 4B A 1.5 / B 3.7; 8B on 2 GPUs A 2.3 / B 5.3. Batch 1: 2B B ≈ 4.8 s/img (zero-shot B answers are long, pretty-printed JSON).
  - **fp16 is numerically fine and closer to full precision than bf16:** on the same 8 images, fp16 vs fp32 → 7/8 identical answer text, 8/8 identical totals; bf16 (N1) vs fp32 → 2/8 identical text, 7/8 totals. 4B/8B fp16 vs N1 bf16: 16/20 and 12/20 same totals (greedy answers flip where the model is unsure). No NaN/garbage.
  - **Prompt v2 removes all format failures:** parse error 0% in all 12 v2 probes (v1: 2B 30–100%, 4B 100% with the strict parser). Accuracy stays near the floor — PCS / MASE (n = 20 each):

    | model | A d1val | A d2val | B d1val | B d2val |
    |---|---|---|---|---|
    | 2B v2 | 5 / 18.7 | 0 / 29.7 | 0 / 20.5 | 0 / 28.7 |
    | 4B v2 | 5 / 18.0 | 0 / 17.1 | 15 / 14.4 | 15 / 13.1 |
    | 8B v2 | 0 / 20.7 | 0 / 25.5 | 10 / 19.4 | 10 / 22.2 |

    v1→v2 changes in PCS are within the noise of n = 20 (Wilson CI ≈ ±15 points).
  - Zero-shot B keypoints (v2, median px at 800): calibration 2B 293 / 4B 100 / 8B 79–84; darts 2B 44 / 4B 27–50 / 8B 26–50. The calibration answers look like a generic template board (e.g. 8B `[499,100],[499,900],[100,499],[900,499]`), not this board → the models roughly find darts but not the board geometry. (A2 will test this.)
  - fp16 training trial: same supervised text as N1 (loss only on the answer); loss 0.72 mean, 0.50 at step 20.
- Decisions:
  - **fp16 on T4 for everything** (zero-shot and QLoRA compute dtype).
  - **Prompt v2 frozen** for all remaining experiments (zero-shot and fine-tuning). v1 results stay in the log as the "before" of the one revision.
  - Next notebooks generated: **N3_zeroshot** (E1/E2 full test, 2B/4B/8B × A/B + batch-1 speed + B_oracle v2 val probes, ≈ 7.5 h, limits 240 + 360 min) and **N4_lora_main** (E3 = A on GPU 0, E4 = B on GPU 1 in parallel, 1 epoch each ≈ 4.5 h; then test both adapters + speed; limits 420 + 180 min; latest checkpoint packed if stopped early).
  - Prompt-based A2 with a fine-tuned model: decided after E4 (the no-training re-score variant needs no GPU and also works on zero-shot E2 outputs).
- Kaggle GPU hours: N1 ≈ 9.5 + N2 ≈ 0.7 → **≈ 10.2 h used**.
- For the paper: Setup — fp16 on T4, prompt revision v1→v2 (format only); Results — zero-shot format robustness by size; speeds.

## E1/E2 — Zero-shot on the full test sets (N3, 2026-12-07)
- What: `kaggle/N3_zeroshot.ipynb` (user-run, T4×2, ≈ 6.7 GPU h). Qwen3-VL-{2B,4B,8B}-Instruct, prompt v2 (frozen), fp16, greedy, batch 4, 800×800. D1 test (2,000) + D2 test (150). Outputs `kaggle_runs/N3_zeroshot/`. All 6 runs complete (2,150/2,150 each).
- Evaluation fix found here: some 2B Format-B answers give a degenerate calibration (repeated/collinear points) → homography NaN → crash in scoring. `scoring.score_sample` now treats non-finite/singular boards as invalid → total 0 (same as DeepDarts with a missing calibration point). E0 re-run: still 0 mismatches vs original DeepDarts, all perfect-prediction checks unchanged. New metric `invalid_cal_rate` (2B: 1.3% D1 / 4.7% D2; 4B/8B ≈ 0).
- Outcome — PCS % / MASE (parse error ≤ 1.9% everywhere):

  | model | fmt | D1 test | D2 test | s/img (bs 1) |
  |---|---|---|---|---|
  | 2B | A | 2.8 / 23.5 | 1.3 / 26.8 | 1.4 |
  | 2B | B | 5.0 / 23.3 | 0.0 / 25.7 | 4.9 |
  | 4B | A | 9.6 / 21.6 | 1.3 / 21.4 | 1.8 |
  | 4B | B | **15.6** / **17.9** | 4.7 / 18.1 | 5.5 |
  | 8B | A | 8.8 / 24.8 | 1.3 / 25.0 | 2.4 |
  | 8B | B | 7.5 / 27.0 | **8.7** / 20.8 | 9.5 |
  | const. "0" | – | 8.8 / 22.8 | 0.7 / 33.8 | – |
  | const. "19" (train median) | – | 3.8 / **14.5** | 1.3 / **18.4** | – |

  PCS 95% Wilson CI on D1 ≈ ±1.5 points; on D2 ≈ ±4 points. Speeds = mean s/img at batch 1, 30 val images, single T4 (8B: two T4s).
- Observations:
  - **Zero-shot is at the level of trivial baselines.** Always answering 0 gives 8.8% PCS on D1 (empty-ish boards are common); always answering the train median (19) gives MASE 14.5 — lower than every zero-shot model. Only 4B Format B beats "always 0" on D1 PCS.
  - **Bigger is not better:** 4B > 8B on D1 in both formats. **Point-then-score (B) ≥ direct (A)** for 2B and 4B; for 8B mixed (A 8.8 vs B 7.5 on D1, B better on D2). D2 is near zero for all.
  - Keypoints (median px at 800): calibration 2B 262–403, 4B 91–100, 8B 84–102 (template-like boards); darts 22 px on D1 for 4B/8B (D2 54–56). Dart-count accuracy only 36–41% on D1 vs 70–86% on D2.
- **A2, no-training variant** (`tools/a2_rescore.py`: predicted dart tips scored with the ground-truth calibration), PCS pred-cal → GT-cal:
  - D1 test: 2B 5.0 → 10.6, 4B 15.6 → 23.9, **8B 7.5 → 24.7** (MASE 27.0 → 20.0).
  - D2 test: 2B 0.0 → 3.3, 4B 4.7 → 6.7, 8B 8.7 → 6.7 (n = 150, within noise).
  - → On D1, wrong board geometry costs 8B two-thirds of its correct answers, but even with a perfect board ≤ 25% are right: dart localization (≈ 22 px median, and the wrong number of darts in ~60% of images) is the second, larger limit.
- B_oracle (prompt-based A2) zero-shot val probes, n = 20: 2B 5%, 4B 25%, 8B 30% PCS (v.s. 0/15/10 for plain B v2 probes) — consistent with the re-score.
- Kaggle GPU hours: ≈ 10.2 + 6.7 = **≈ 16.9 h used**.
- Files: `kaggle_runs/N3_zeroshot/results/E{1,2}_*/` (metrics.json, predictions.jsonl, a2_rescore.json), speed_*, probe_*_Boracle_*.
- For the paper: main table zero-shot rows (incl. 4B, spec §14) + constant baselines; RQ1/RQ2 answer; A2 paragraph (board vs. darts); speed column.

## E3/E4 — QLoRA Qwen3-VL-2B on D1 train, Format A vs B (N4, 2026-12-07) — also A1 and A2 (no-training)
- What: `kaggle/N4_lora_main.ipynb` (user-run, T4×2). 4-bit NF4 QLoRA, r 16 / α 32 / dropout 0.05, LM layers only (17.4 M trainable params), lr 2e-4 cosine, warm-up 3%, effective batch 16, 1 epoch on all 12,000 D1 train images (750 steps), fp16, prompt v2, seed 0. E3 = Format A (GPU 0), E4 = Format B (GPU 1), trained in parallel. Then tested with 4-bit + adapter, greedy, batch 4, on D1 test (2,000) + D2 test (150). Outputs: `kaggle_runs/N4_lora_main/`.
- Training: E3 17.7 s/step → 3.69 h; E4 21.3 s/step → 4.44 h (longer answers). Loss (10-step means) E3 0.79 → 0.12, E4 1.38 → 0.26; smooth, no spikes. No validation loss was logged (not needed: fixed 1-epoch budget, no early stopping).
- Test time: E3 38.7 min, E4 87.6 min for 2,150 images (batch 4).
- Outcome — PCS % [95% Wilson CI] / MASE, parse errors 0.0% everywhere:

  | run | fmt | D1 test | D2 test | s/img (bs 1, 4-bit) |
  |---|---|---|---|---|
  | E3 | A | 50.8 [48.6, 53.0] / 8.73 | 19.3 [13.8, 26.4] / 12.83 | 2.2 |
  | E4 | B | **69.5** [67.5, 71.5] / **5.95** | **22.7** [16.7, 30.0] / 13.57 | 6.9 |

  E4 keypoints (median px at 800): calibration D1 0.76 (mean 1.0), D2 20.4; darts D1 6.6 (mean 12.4), D2 11.4 (mean 44.7). Dart-count accuracy D1 87.5%, D2 92.7%. invalid_cal_rate 0%.
- **A1 (E3 vs E4, same images, McNemar exact test):** D1 — only A correct 112, only B correct 487, p ≈ 1e-56 → **point-then-score is clearly better after fine-tuning** (+18.7 PCS, MASE 8.7 → 6.0). D2 — 17 vs 22, p = 0.52 (no significant difference, n = 150).
  - By number of darts on D1 (A / B PCS): 1 dart 75.8 / 87.2; 2 darts 47.2 / 68.5; 3 darts 29.0 / 52.7. The B advantage grows with the number of darts (direct A must get every region and the arithmetic right in one pass).
  - D2 test is dominated by 3-dart images (115/150), where both give 13.9%.
- **A2, no-training re-score of E4** (`tools/a2_rescore.py`, GT calibration with E4's dart tips), PCS pred-cal → GT-cal: D1 69.5 → 69.7 (MASE 5.95 → 5.99) — after fine-tuning, the board is no longer an error source on D1. D2 22.7 → **36.0** (MASE 13.6 → 10.1) — on the unseen D2 board/camera, calibration still costs a third of the correct answers.
- Observation (important for the paper): in the D1 crops the 4 calibration points are almost at fixed positions (the crops are centred on the board). E4 outputs nearly the same calibration for every image (e.g. `[[442,128],[559,873],[128,559],[871,440]]`), which is right on D1 (≈ 1 px) but is a D1 template on D2 (≈ 20 px). So "finding the board" on D1 is mostly learned as a constant; D2 tests whether it generalizes, and it does not (yet) — E5 trains on D2.
- Compared with zero-shot (E1/E2 best: 15.6% D1, 8.7% D2): fine-tuning the 2B model with 12k images gives +54 PCS on D1, about ×4.5 vs the best zero-shot model and ×8 vs the 2B model's own Format-B zero-shot (5.0 → 69.5). D2 without D2 training stays low (19–23%).
- Speed note: 4-bit inference at batch 1 is slower than fp16 zero-shot for the same 2B model (A 2.2 vs 1.4 s, B 6.9 vs 4.9 s): bitsandbytes dequantization overhead. Report as measured; for deployment the adapter could be merged into fp16 weights.
- Kaggle GPU hours: N4 ≈ 4.4 h train + 1.5 h test + setup ≈ 6.2 h → **≈ 23.1 h used** this week.
- Next: N5 (`kaggle/N5_e5_a3.ipynb`) = E5_A / E5_B (E3/E4 adapters continued on D2 train, 3 epochs = 156 steps, tested on D2 and D1 for forgetting) + A3 (Format B, nested 1k / 3k D1 subsets; 12k = E4). Needs the new dataset `dart-vlm-adapters` (`kaggle_upload/dart-vlm-adapters.zip`, 133 MB). Estimated ≈ 4.2 h per GPU, phase limit 330 min.
- Files: `kaggle_runs/N4_lora_main/results/{E3_test,E4_test,speed_E3_bs1,speed_E4_bs1}/` (metrics.json, predictions.jsonl, E4 a2_rescore.json), `out/{E3,E4}/` (adapter, train_config.json, train_log.json).
- For the paper: main table LoRA rows; A1 paragraph with McNemar + per-dart-count breakdown; A2 (board vs darts, D1 vs D2); training-curve figure from train_log.json; speed column.

## E5 + A3 — D1→D2 continuation and training-set size (N5, 2026-12-08)
- What: `kaggle/N5_e5_a3.ipynb` (user-run, T4×2, ≈ 4.2 h). Same QLoRA recipe as E3/E4 (prompt v2, fp16, seed 0), tested with 4-bit + adapter, greedy, batch 4 on D2 test (150) and D1 test (2,000).
  - **E5_A / E5_B:** start from the E3 / E4 adapter (new dataset `dart-vlm-adapters`), continue on D2 train (830 images, 3 epochs = 156 steps, same lr 2e-4 cosine, warm-up 3%) — mirrors DeepDarts' D2 model initialized from D1. D1 test is also evaluated to measure forgetting.
  - **A3:** Format B from scratch on nested random subsets of D1 train (seed-0 shuffle, 1k ⊂ 3k ⊂ 12k), 1 epoch each (63 / 188 steps). The 12k point is E4.
- Training: E5_A 0.78 h (loss 0.28 → 0.07), E5_B 0.89 h (1.01 → 0.20; the high start is the D1-template calibration being wrong on D2), A3_1k 0.35 h (0.98 → 0.40), A3_3k 1.01 h (1.11 → 0.31). E4 (12k) ended at 0.26. Steps 17.9 (A) – 20.5 (B) s.
- Evaluation was re-run locally with the current evaluate.py / a2_rescore.py (all 4 × 2,150 outputs complete).
- Outcome **E5** — PCS % [95% Wilson CI] / MASE, parse errors 0%:

  | run | init → train | D2 test | D1 test (forgetting) |
  |---|---|---|---|
  | E3 | – → D1 | 19.3 / 12.83 | 50.8 / 8.73 |
  | E5_A | E3 → D2 | 27.3 [20.8, 35.0] / 11.17 | 40.8 / 11.18 |
  | E4 | – → D1 | 22.7 / 13.57 | 69.5 / 5.95 |
  | E5_B | E4 → D2 | **51.3** [43.4, 59.2] / **7.34** | 48.1 / 9.54 |

  - D2 gain from D2 training, McNemar on the same 150 images: B 22.7 → 51.3 (only E4 right 4, only E5_B right 47, p ≈ 2e-10); A 19.3 → 27.3 (7 vs 19, p = 0.03).
  - **A1 on D2 after E5:** E5_B vs E5_A 46 vs 10 images only-correct, p ≈ 1e-6 → point-then-score also wins on D2 once the model has seen D2 (before E5 the D2 difference was not significant).
  - E5_B keypoints on D2 (median px): calibration 20.4 → 6.9, darts 11.4 → 3.8; dart-count accuracy 84.7%. By number of darts (D2 PCS, E4 → E5_B): 1 dart 64.7 → 100, 2 darts 41.2 → 64.7, 3 darts 13.9 → 41.7 (3-dart images = 115/150).
  - **Forgetting:** D1 drops by 10 (A) and 21 (B) points. E5_B now outputs a D2-like calibration on D1 images (median D1 cal error 0.8 → 11.4 px; same near-constant template, shifted) and dart-count accuracy on D1 falls 87.5 → 72.4%. A2 re-score of E5_B on D1: 48.1 → 54.0 with GT calibration — so part of the forgetting is the board template moving, the rest is dart finding. DeepDarts also uses a separate D2 model, so E5 is the fair D2 comparison; a mixed D1+D2 run would be the fix (not done).
  - **A2 re-score of E5_B on D2:** 51.3 → **60.0** (MASE 7.3 → 6.1): calibration still costs ~9 points on D2.
- Outcome **A3** (Format B, PCS / MASE):

  | train images | steps | D1 test | D2 test | D1 cal px (median) | D1 dart px (median) | D1 dart-count acc |
  |---|---|---|---|---|---|---|
  | 1,000 | 63 | 41.8 [39.6, 43.9] / 11.09 | 3.3 / 20.65 | 2.1 | 16.5 | 70.6 |
  | 3,000 | 188 | 56.8 [54.6, 59.0] / 7.75 | 16.0 / 15.02 | 1.3 | 10.0 | 80.3 |
  | 12,000 (E4) | 750 | 69.5 [67.5, 71.5] / 5.95 | 22.7 / 13.57 | 0.8 | 6.6 | 87.5 |

  - D1 PCS grows about linearly in log(#images): +15.0 for ×3 (1k → 3k), +12.7 for ×4 (3k → 12k); not saturated at 12k → more data would still help. Gains come from dart localization (16.5 → 6.6 px) and counting; the board is already learned at 1k (A2 re-score: 41.8 → 41.2, 56.8 → 57.2).
  - 1k gives 0.4% (D1) / 2.7% (D2) parse errors; ≥ 3k ≈ 0.
  - Even 1k fine-tuning images (21 min of training) beat every zero-shot model by a wide margin (41.8 vs best 15.6).
- Note vs. spec §7: "model selection on D1 val" was not used — every run has a fixed budget (1 epoch, E5 3 epochs) and the final adapter is tested; no test-set peeking. One seed only (seed 0).
- Kaggle GPU hours: N5 ≈ 4.2 h → **≈ 27.3 h cumulative** (N1–N5).
- Status vs. spec §8: minimum paper complete (E0–E5, A1, A2 [no-training re-score + zero-shot B_oracle probes], A3). Bonus A4 (4B LoRA), A5 (resolution), A6 (augmentation) not run yet.
- Files: `kaggle_runs/N5_e5_a3/results/{E5_A,E5_B,A3_B_1k,A3_B_3k}_test/`, `out/*/` (adapters, train logs).
- For the paper: last main-table row (E5_B, D2 51.3 vs DeepDarts 84.0); A3 line plot; forgetting sentence; A1 on D2.

## A4 / A5 / A6 — model size, resolution, augmentation at 3k (N6, 2026-12-12)
- What: `kaggle/N6_ablations.ipynb` (user-run, T4×2, ≈ 4.6 h; new weekly quota). Each run = A3_B_3k (2B, Format B, nested 3k D1 train subset, 1 epoch, 800 px, seed 0) with ONE change; tested on full D1 test (2,000) + D2 test (150), 4-bit + adapter, greedy, batch 4.
  - **A4:** Qwen3-VL-4B (bs 2 × grad-acc 8 = eff. 16 to fit T4 memory; LoRA on LM layers as before).
  - **A5:** 448 × 448 input for training and test (196 vs 625 visual tokens).
  - **A6:** augmentation — with p 0.5 rotation ±15° about the centre (all label points rotated identically; checked locally: score unchanged on 2,000/2,000 train labels), with p 0.5 brightness/contrast ×[0.75, 1.25].
- Training: A4 47 s/step → 2.45 h (loss 0.35 mean); A5 10 s/step → 0.52 h (0.43); A6 21 s/step → 1.10 h (0.45). Test time for 2,150 images: A4 120 min (3.35 s/img at batch 4 vs 2.44 for 2B), A5 74 min, A6 84 min.
- Outcome — PCS % [95% Wilson CI] / MASE; McNemar vs A3_B_3k on the same images ("only base right" vs "only variant right"):

  | run | D1 test | D2 test | D1 dart px (med.) | D1 count acc. | McNemar D1 | McNemar D2 |
  |---|---|---|---|---|---|---|
  | A3_B_3k (2B, 800 px) | 56.8 [54.6, 59.0] / 7.75 | 16.0 / 15.02 | 10.0 | 80.3 | – | – |
  | A4 4B | **67.2** [65.1, 69.2] / 6.42 | **24.0** / 12.66 | 6.7 | 85.0 | 167 vs 374, p ≈ 3e-19 | 9 vs 21, p = 0.04 |
  | A5 448 px | 42.6 [40.4, 44.8] / 11.00 | 0.7 / 18.87 | 18.0 | 71.5 | 468 vs 184, p ≈ 2e-29 | 23 vs 0, p ≈ 2e-7 |
  | A6 augmentation | 56.9 [54.7, 59.1] / 7.97 | 16.0 / 16.10 | 10.2 | 77.0 | 144 vs 146, p = 0.95 | 10 vs 10, p = 1 |
  | E4 (2B, 12k) | 69.5 / 5.95 | 22.7 / 13.57 | 6.6 | 87.5 | | |

  A2 re-score (GT calibration): A4 D1 67.2 → 67.0, D2 24.0 → 31.3; A5 D2 0.7 → 4.7; A6 D2 16.0 → 14.7. Parse errors ≤ 0.1%.
- Observations:
  - **A4 — size helps after fine-tuning** (unlike zero-shot, where 4B ≈/> 8B were all weak): 4B on 3k ≈ 2B on 12k (67.2 vs 69.5 on D1, McNemar 201 vs 249, p = 0.03; D2 24.0 vs 22.7, p = 0.86) — 4× less data for the same accuracy, but 2.3× slower training per step and 1.4× slower inference. The gain is dart localization (10.0 → 6.7 px) and counting, not the board.
  - **A5 — resolution matters most:** 448 px loses 14 PCS on D1 and nearly everything on D2; dart error almost doubles (10 → 18 px on D1, 21 → 53 px on D2). The board (calibration) is still found (1.8 px) — small dart tips need the visual tokens. Supports keeping 800 px (and suggests higher resolution could help).
  - **A6 — augmentation has no effect** on D1 or D2 (identical PCS, McNemar p ≈ 1). Rotation ±15° does not create the D2 viewpoint/board shift; D2 generalization needs D2-like data (E5), not generic augmentation.
- Kaggle GPU hours: ≈ 4.6 h this week (cumulative ≈ 31.9 h over two weeks).
- Next: N7 (`kaggle/N7_seed_oracle.ipynb`): E4 with seed 1 (main-result variance) + A2 as defined in the spec (Format B_oracle trained on 3k: GT calibration in the prompt, model outputs dart tips only; compare with A3_B_3k).
- Files: `kaggle_runs/N6_ablations/results/{A4_4B_B_3k,A5_B_3k_448,A6_B_3k_aug}_test/`, `out/*/`.
- For the paper: ablation table (A3 + A4/A5/A6 rows at 3k), one sentence each.

## Error analysis + figures (local, 2026-12-12)
- What: `tools/error_analysis.py` (spec §9) gives every WRONG Format-B image one primary cause, checked in order: parse → count (missing/extra dart) → cal (would be right with the GT calibration) → ring / sector / ring+sector (dart regions computed with the GT calibration after Hungarian matching, so the dart error is separated from the board error). No image fell into "other". `tools/wire_distance.py`: per matched dart, region right/wrong (GT calibration) vs. distance of the TRUE tip to the nearest wire in mm (BDO board dimensions), plus ring confusions. Outputs `error_analysis.json`, `wire_distance.json` in each run folder.
- Causes, % of wrong images:

  | run | split | wrong | ring | sector | ring+sector | missing | extra | cal |
  |---|---|---|---|---|---|---|---|---|
  | E4 (2B, 12k) | D1 | 609 | 36.5 | 28.2 | 10.2 | 16.6 | 5.7 | 2.8 |
  | E4 | D2 | 116 | 18.1 | 25.9 | 25.9 | 3.4 | 5.2 | 21.6 |
  | E5_B (D1→D2) | D2 | 73 | 17.8 | 20.5 | 12.3 | 27.4 | 1.4 | 20.5 |
  | A4 4B 3k | D1 | 657 | 33.2 | 28.3 | 8.1 | 22.2 | 4.7 | 3.5 |
  | E2 4B zero-shot | D1 | 1689 | 7.0 | 12.2 | 6.7 | 61.1 | 1.9 | 11.1 |

  Sector errors are almost always the ADJACENT sector on D1 (E4 97.8%, A4 95.0%); on D2 before D2 training only 43% (E4) — large, not boundary, errors — and 83% after E5.
- Dart-level region error vs. distance of the true tip to the nearest wire (E4, D1, 3,779 matched darts, 16.2% wrong overall): < 1 mm 44.7%, 1–2 mm 42.2%, 2–4 mm 24.2%, 4–8 mm 8.0%, > 8 mm 3.1%. E5_B on D2: 38.5 / 32.5 / 14.8 / 11.0 / 7.6%. Ring confusions (E4 D1) are mostly between neighbouring rings: T↔S 140, D↔S 90, D↔miss 79, bull→S 11.
- Interpretation: after fine-tuning on D1 the model has a **boundary-precision** problem, not a recognition problem — median tip error 6.6 px ≈ 3–4 mm on the board (≈ 1.75 px/mm), so darts within a few mm of a wire fall on the wrong side; the board itself is solved on D1 (cal 2.8%). Zero-shot is dominated by missing darts (61%). On unseen D2, calibration (22%) and large dart errors join in; D2 training (E5_B) fixes those, and the remaining errors are again boundary errors plus missed darts (27%, D2 has mostly 3-dart images with occlusion).
- Figures (`tools/make_figures.py` → `figures/*.pdf|png`): `fig_errors` (ring, sector, missing-dart, D2 calibration examples, E4; green = GT, red = prediction), `fig_data_size` (A3 PCS vs. #images with Wilson CIs, D1 + D2, 4B point, best zero-shot line), `fig_train_curves` (E3/E4/E5 losses), `fig_wire` (region error vs. wire distance).
- For the paper: Discussion paragraph + fig_errors + fig_wire (or a 2-line table); fig_data_size in the ablation section.

## Seed repeat of E4 + trained A2 (N7, 2026-12-13)
- What (`kaggle/N7_seed_oracle.ipynb`, 2×T4, everything else identical to E4 / A3_B_3k):
  - **E4_seed1:** E4 (2B, Format B, 12k D1 train, 1 epoch) with `--seed 1` (LoRA init, data order, dropout). Same nested data, same prompt v2. Training 20.5 s/step, 4.28 h (final loss 0.27, as E4).
  - **A2_Boracle_3k:** A2 as defined in the spec — Format **B_oracle**: the 4 GT calibration points are given in the prompt (0–1000), the model outputs only the dart tips; trained on the same 3k D1 subset as A3_B_3k (1 epoch, 188 steps, 20.8 s/step, 1.09 h), tested with GT calibration in the prompt. Comparison partner: A3_B_3k (same data/budget, model must also output the calibration points).
- Paired tests: `tools/mcnemar.py` (new; exact McNemar on the same images, optional GT-calibration re-score of either side).
- Outcome — PCS % [95% Wilson CI] / MASE; dart error = mean / median px after Hungarian matching:

  | run | D1 test | D2 test | D1 dart px | D2 dart px | D1 count acc. | s/img (bs 4) |
  |---|---|---|---|---|---|---|
  | E4 (seed 0) | 69.5 [67.5, 71.5] / 5.95 | 22.7 / 13.57 | 12.4 / 6.6 | 44.7 / 11.4 | 87.5 | 2.4 |
  | E4_seed1 | 69.5 [67.4, 71.5] / 5.98 | 17.3 [12.1, 24.2] / 15.09 | 11.8 / 6.6 | 49.7 / 12.6 | 88.1 | 2.35 |
  | A3_B_3k (B) | 56.8 [54.6, 59.0] / 7.75 | 16.0 / 15.02 | 20.1 / 10.0 | 53.1 / 21.0 | 80.3 | 2.31 |
  | A3_B_3k, GT-cal re-score | 57.2 / 7.82 | 20.7 / 14.69 | – | – | – | – |
  | **A2_Boracle_3k** | **59.1** [56.9, 61.2] / 7.43 | **28.7** [22.0, 36.4] / 12.94 | 20.0 / 9.3 | 49.4 / 16.9 | 80.8 | 1.41 |

  McNemar ("only first right" vs "only second right"):
  - E4 vs E4_seed1: D1 109 vs 108, p = 1 (both right 1,282); D2 10 vs 2, p = 0.04.
  - A3_B_3k vs A2_Boracle_3k: D1 124 vs 170, p = 0.009; D2 7 vs 26, p = 0.001.
  - A3_B_3k re-scored with GT cal vs A2_Boracle_3k: D1 127 vs 164, p = 0.03; D2 5 vs 17, p = 0.02.
  - A2 re-score of E4_seed1: D1 69.5 → 69.6, D2 17.3 → 28.7 (seed 0: 36.0).
- Error analysis (% of wrong images): E4_seed1 D1 — ring 37.5, sector 30.0 (95% adjacent), missing 13.0, ring+sector 9.8, extra 7.2, cal 2.5 (same profile as seed 0). A2_Boracle_3k D1 — ring 34.5, sector 27.9, missing 18.8, ring+sector 9.7, extra 9.2 (no cal category by construction).
- Observations:
  - **Seed variance:** on D1 the headline result is reproducible to the decimal (69.5 vs 69.5, MASE 5.95 vs 5.98). The two seeds disagree on ~11% of images, symmetrically (109 vs 108), so this is per-image noise around a stable mean — differences ≳ 3 PCS on D1 (n = 2,000) are real. On D2 (n = 150, unseen domain) the seeds differ by 5.4 points (22.7 vs 17.3, p = 0.04): out-of-domain numbers before D2 training are seed-sensitive and should be read as ≈ 20 ± 3. Conclusions that rest on D2 differences of a few points (E3 A 19.3 vs E4 B 22.7 on D2; A4 24.0 vs E4 22.7) are not robust; the large ones (E5_B 51.3 vs ≈ 20, A1 on D1, A5) are.
  - **A2 (trained oracle):** giving the model the true board helps more than just correcting its board estimate afterwards: on D1 +2.3 PCS (+1.9 over the GT-cal re-score of A3_B_3k), on D2 +12.7 (+8.0 over the re-score). So the benefit is not only the calibration itself — on D2 the dart tips are also more accurate (median 21.0 → 16.9 px), i.e. reading the board and locating the darts compete in one output; the model that does not need to output the board localizes darts better. Still, even with a perfect board the model reaches only 59% on D1 at 3k, so **dart localization is the main bottleneck**, consistent with the error analysis (boundary errors + missing darts). Side benefit: 39% faster inference (shorter answer).
- Kaggle GPU hours: ≈ 5.7 h session (GPU 0 path: 4.3 h train + 1.4 h test); cumulative ≈ 37.6 h over two weeks.
- Files: `kaggle_runs/N7_seed_oracle/results/{E4_seed1,A2_Boracle_3k}_test/` (metrics, predictions, a2_rescore (E4_seed1), error_analysis), `out/*/`; `tools/mcnemar.py`.
- For the paper: main-table note "seed 1: 69.5 / 17.3"; A2 row in the ablation table; one sentence each in Discussion.

## Paper draft (local, 2026-12-13)
- `paper/main.tex` (IEEEtran conference, compiles with MiKTeX `pdflatex main.tex` twice, figures read from `../figures/`) → `paper/main.pdf`, 4 pages incl. references (≈ 0.5 column free on page 4).
- Contents: abstract; intro with RQ1–RQ3; data/scoring/metrics (E0, Wilson CI, McNemar); method (Formats A/B, prompt frozen after one revision, QLoRA recipe, fixed budget = no val model selection); Table I main results (DeepDarts, constant baselines, all zero-shot 2B/4B/8B × A/B, E3, E4, E4 seed 1, E5 A/B with D1 forgetting, s/img); Results per RQ; Table II ablations at 3k (A2 trained oracle, A4, A5, A6, A3 row) + A2 no-training re-score in text; Fig. 1 error examples, Fig. 2 A3 data size, Fig. 3 wire distance; Error analysis; Conclusion + limitations; 9 references.
- Figure update: `fig_data_size` now also shows the A2 (GT board) points at 3k.
- To check by the team: author list/affiliation, missing initials in refs [2]–[4] (only surnames known from the proposal), title wording.
