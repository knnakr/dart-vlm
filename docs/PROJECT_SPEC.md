# Dart Score Estimation from a Single Image — Project Spec

Merged, complete Markdown version of the two source PDFs (so they don't need re-reading):
- `DL_Project_Proposal.pdf` — course proposal (Route 2), English.
- `Dart_VLM_Experiment_Guidelines.pdf` — "Deney Yönergesi", Turkish, Dec 2026; detailed runbook. Tables are designed as they will appear in the paper.

Team (Akdeniz Univ., Computer Eng.): **Hakan Berkiten** (LoRA fine-tuning + training pipeline), **Kenan Akar** (data loading, scoring function, zero-shot eval), **Emirhan Atar** (ablations, error analysis, paper writing). All write the paper.
Deliverable: **4-page IEEE paper** + code (single GitHub repo) + last-lecture presentation of first results.

---

## 1. Problem & motivation
- Score steel-tip darts automatically from one photo. Needs mm-precise tip localization: thin rings multiply (double ×2 outer thin ring, treble ×3 middle thin ring, single ×1 wide areas; outer bull 25, inner bull/bullseye 50); a tip on the other side of a wire changes sector. 20 sectors, number = base score. Example: T20 (60) + 20 (20) + D6 (12) = 92.
- VLM = vision encoder (patches → vectors) + merger/projector + LLM generating tokens. Qwen3-VL uses this. VLMs are weak at precise localization (neighbouring patches compressed into one token; coordinates generated as text).
- Related work:
  - **DeepDarts [1]** (CVPRW 2021): task-specific SOTA, YOLOv4-tiny keypoint detector for dart tips + 4 calibration points, score computed geometrically. Test PCS **D1 94.7%, D2 84.0%**.
  - **MeasureBench [2]** (CVPR 2026): VLMs read digits on instruments but mislocalize pointers — gauges, not a real-game scoring task.
  - **ChessQueries [3]** (arXiv 2608.30762, 2026): zero-shot Qwen3-VL-8B very low on chessboard recognition, LoRA-tuned high — but chess is a discrete 8×8 grid.
- **Novelty claim:** to our knowledge, no prior work evaluates VLMs on dart scoring, a real-world task needing continuous mm-level localization; also test whether *pointing* (keypoints + geometry) beats asking the score *directly*. The paper is writable whatever the outcome (close to DeepDarts → "general models adapt with little data"; far behind → report gap size and which strategy closes how much, with error analysis).

## 2. Research questions
- **RQ1** How accurately can zero-shot VLMs estimate dart score from a photo?
- **RQ2** Direct score vs point-then-score (model points, our geometry scores) — which is better?
- **RQ3** How much does LoRA PEFT close the gap to DeepDarts — especially on unseen camera angles (train D1 → test D2)?

## 3. Data: DeepDarts dataset
- Code + labels: https://github.com/wmcnally/deep-darts — `dataset/labels.pkl`; scoring code in `dataset/annotate.py`; splits in `dataloader.py`; `crop_images.py`; `predict.py`.
- Images: IEEE DataPort "DeepDarts Dataset", DOI 10.21227/05e7-xs69, https://ieee-dataport.org/open-access/deepdarts-dataset (free IEEE account).
  - **Use `cropped_images.zip`** (800×800 crops around the board — same as DeepDarts, fair comparison). `images.zip` = raw, large (crop with `crop_images.py`, size 800, if needed).
  - `models.zip` = trained DeepDarts models (only for optional baseline B2).
  - Risk: a DataPort page may demand a subscription → tell team immediately. Roboflow subset exists but only a few thousand images, different splits → not for main experiments.
- 16,050 images, 32,027 darts. No people → no consent needed.

| Set | Description | Train | Val | Test |
|---|---|---|---|---|
| D1 | iPhone XR, face-on, fixed setup (~15k) | 12,000 | 1,000 | 2,000 |
| D2 | different board, Nikon DSLR, varied angles, 15 sessions (1,050) | 830 | 70 | 150 |

- **Splits are by session folder. Never make our own split.** Use exactly:
```python
d1_val  = ['d1_02_06_2020', 'd1_02_16_2020', 'd1_02_22_2020']
d1_test = ['d1_03_03_2020', 'd1_03_19_2020', 'd1_03_23_2020', 'd1_03_27_2020',
           'd1_03_28_2020', 'd1_03_30_2020', 'd1_03_31_2020']
d2_val  = ['d2_02_03_2021', 'd2_02_05_2021']
d2_test = ['d2_03_03_2020', 'd2_02_10_2021', 'd2_02_03_2021_2']
# train = all other folders of the same set
```
- **Label format** (inferred from code — must be verified visually on 10–20 images first day): per image a point list (`xy` column).
  - First 4 rows = calibration points on outer edge of double ring at sector boundaries, order per `transform`: (0) 5/20 boundary – top, (1) 17/3 – bottom, (2) 8/11 – left, (3) 13/6 – right.
  - Remaining rows = dart tips (0–3).
  - Coordinates appear normalized to 0–1 w.r.t. the cropped image.
  - Open `labels.pkl` only from the official repo, once with `pd.read_pickle`, convert to JSON/CSV, then always use that.
- **Scoring** (`annotate.py`: `transform`, `get_circle`, `board_radii`, `get_dart_scores` + `BOARD_DICT`, NumPy/OpenCV only): copy into our `scoring.py` with attribution (do NOT install the TF2.3/Py3.7 repo).
  1. Homography from 4 cal points → face-on board.
  2. Center = mean of cal points; double radius = mean distance to center; other ring radii scaled from BDO standard dims (config).
  3. Distance → ring, angle → sector.
  4. Any calibration point missing → score not computable.
  - Labels and model predictions are scored with the **same** function.

## 4. Method
- Baselines:
  - **B1** DeepDarts reported numbers (D1 94.7, D2 84.0) — main reference; same splits so directly comparable.
  - **B2** (optional) rerun DeepDarts `predict.py --cfg deepdarts_d1 --split test` with models.zip, to get MASE & speed on same hardware. Skip if old TF setup is painful.
  - **B3** zero-shot Qwen3-VL 2B/4B/8B (Instruct) — lower bound.
- Proposed: fine-tune **Qwen3-VL-2B** (and 4B in ablation) with **LoRA/QLoRA 4-bit** on free Kaggle GPU, two output formats. Training targets generated automatically from labels.
- **Format A – Direct**: model outputs per-dart regions + total; only total used in eval.
```
PROMPT: This is a photo of a steel-tip dartboard. For every dart stuck in
the board, give its region (e.g. T20 = treble 20, D6 = double 6, 20 = single
20, B = outer bull 25, DB = bullseye 50, 0 = outside). Then give the total.
Answer exactly in this format: darts: <r1>, <r2>, <r3> | total: <number>
If there are no darts, answer: darts: none | total: 0
TARGET: darts: T20, 20, D6 | total: 92
```
- **Format B – Point-then-score**: model outputs only points as JSON; `scoring.py` computes score (arithmetic & rules removed from the model).
```
PROMPT: This is a photo of a steel-tip dartboard. Return JSON with:
"cal": the 4 calibration points on the outer edge of the double ring, in this
order: [boundary 5/20 (top), boundary 17/3 (bottom), boundary 8/11 (left),
boundary 13/6 (right)];
"darts": the tip of every dart stuck in the board.
Use integer coordinates in [0, 1000] relative to image width and height.
TARGET: {"cal": [[470,60],[530,940],[60,530],[940,470]], "darts": [[500,180],[512,301]]}
```
  - Fine-tune targets: ints 0–1000 (label 0–1 × 1000, rounded). Zero-shot: model's native coord system may differ (pixels or 0–1000) — test on 20 images first, adapt prompt if needed, **record the choice**.
- All prompts in `prompts.py`, one place; zero-shot and fine-tune use the same prompt.
- **Parse rules** (`parse.py`): A → first number after `total:`. B → first valid JSON object; `cal` ≠ 4 points → parse error; >3 darts → take first 3. **Greedy decoding (temp 0) always.**

## 5. Environment
- Kaggle Notebooks: free, ~30 GPU h/week per account, P100 or 2×T4 (16 GB). Each team account has its own quota → split long training across accounts.
- Upload `cropped_images.zip` + JSON labels once as a private Kaggle Dataset; "Add Data" to each notebook.
- Libs: transformers, peft, trl, bitsandbytes, accelerate; optional unsloth. Recent versions for Qwen3-VL; run HF model-card example first.
- Models: Qwen3-VL dense 2B/4B/8B/32B; we use 2B & 4B (fine-tune), 8B (zero-shot only). Instruct versions.
- Repo layout (`dart-vlm/`):
```
data/          prepare_labels.py, splits.json
scoring.py     DeepDarts scoring functions (attributed)
prompts.py     all prompt templates
parse.py       model output -> score / points
zeroshot.py    E1, E2
train_lora.py  E3, E4, E5 and ablations (config-driven)
evaluate.py    PCS, MASE, parse error, keypoint error
results/       per experiment: predictions.jsonl + metrics.json
```

## 6. Metrics
| Metric | Definition |
|---|---|
| **PCS** (main) | % test images whose predicted total exactly equals label total [1]. Close ≠ correct. |
| MASE | mean |pred − true| score (DeepDarts code computes it too). |
| Parse error | % outputs from which no score/points could be extracted. Counted wrong in PCS, reported separately. |
| Keypoint error | Format B only: mean pixel distance (800×800) pred vs GT; calibration and dart tips reported separately; darts matched with Hungarian matching. |
| Speed | mean inference time/image, same GPU. |

Proposal evaluation settings: train/test D1, train/test D2, train D1 → test D2. Compare vs DeepDarts reported PCS and zero-shot VLMs.

## 7. Experiments
**E0 – Sanity check (gate, before anything):** apply copied scoring to labels → plausible scores (e.g. typical 20–60, empty board 0). Feed labels as "perfect predictions" → evaluate.py must give **PCS = 100%**. No experiment before E0 passes.

| ID | Model | Training | Test | Format |
|---|---|---|---|---|
| E0 | – | – | D1/D2 labels | sanity check |
| E1 | Qwen3-VL 2B, 4B, 8B | none (zero-shot) | D1 test, D2 test | A (direct) |
| E2 | Qwen3-VL 2B, 4B, 8B | none (zero-shot) | D1 test, D2 test | B (point) |
| E3 | Qwen3-VL-2B + LoRA | D1 train | D1 test, D2 test | A |
| E4 | Qwen3-VL-2B + LoRA | D1 train | D1 test, D2 test | B |
| E5 | E3/E4 checkpoint | + continue on D2 train | D2 test | A and B |

- E1–E2: RQ1 & RQ2 zero-shot; expect very low PCS (starting point).
- E3–E4: heart of RQ2 & RQ3; D1→D2 test measures generalization (new board, camera, angles) — most interesting column.
- E5: mirrors DeepDarts' own strategy (D2 model initialized from D1 weights, which notably improved D2) → fair D2 comparison.

**LoRA starting config:** QLoRA 4-bit; r=16, α=32, dropout 0.05; LoRA on LLM layers only, vision encoder frozen; lr 2e-4, cosine, warmup 3%; effective batch 16 (grad accumulation); 1 epoch; loss on answer tokens only (prompt masked); model selection on D1 val, never look at test during training; seed 0 (repeat main results with 2 seeds if time).
**Timing:** measure, don't guess — 50-step trial run before each experiment, compute per-step time, plan vs 30 h/week quota. If 12k full epoch too long, start with 3k subset (also an A3 point).

## 8. Ablations (default: 2B, D1 train, D1 val/test + D2 test). Instructor requires ≥1.
| ID | Change | Question | Priority |
|---|---|---|---|
| A1 | direct vs point-then-score | RQ2; = E3 vs E4 | Mandatory |
| A2 | Oracle calibration points (give GT cal, model predicts only tips) | Is error from finding the board or the darts? Cheap, very informative | High |
| A3 | Training data 1k / 3k / 12k | Data efficiency of VLMs | High |
| A4 | Model size 2B vs 4B (LoRA) | Does size help precise localization? If quota short, 4B only with best format | Medium |
| A5 | Image resolution low vs 800×800 | More visual tokens → better localization? via processor `max_pixels` | Medium |
| A6 | Augmentation on/off (rotate/flip with label transform, DeepDarts dataloader logic) | Effect esp. on D2 generalization | Low |

**Minimum paper if quota is short:** E0, E1, E2 (at least 2B and 8B), E3, E4, A1, and at least one of A2/A3. Rest is bonus.
(Proposal's ablation list: direct vs point; 2B vs 4B; training data amount; input resolution.)

## 9. Error analysis (Discussion section, best model; automatic for Format B)
- Sector error: ring right, sector wrong (angular, usually adjacent).
- Ring error: sector right, ring wrong (e.g. single vs treble, radial).
- Missing/extra dart: wrong count (usually occlusion).
- Calibration error: large cal error corrupts all scores.
- Save 3–4 example images per category with predicted & GT points drawn → one paper figure. DeepDarts also cites occlusion & hidden tips as difficulties. (Proposal also names: wire boundaries, occluded darts.)

## 10. Reporting
Per experiment:
- `results/<exp_id>/predictions.jsonl`: image name, raw model output, parsed score/points, true score.
- `results/<exp_id>/metrics.json`: PCS, MASE, parse error, keypoint error, speed.
- Config used (model, prompt version, LoRA settings, seed, data amount) + Kaggle notebook link.

**Main paper table:**
| Method | Format | D1 PCS | D2 PCS | D1 MASE | D2 MASE |
|---|---|---|---|---|---|
| DeepDarts [1] | – | 94.7 | 84.0 | | |
| Qwen3-VL-2B zero-shot | A | | | | |
| Qwen3-VL-2B zero-shot | B | | | | |
| Qwen3-VL-8B zero-shot | A | | | | |
| Qwen3-VL-8B zero-shot | B | | | | |
| Qwen3-VL-2B + LoRA (D1) | A | | | | |
| Qwen3-VL-2B + LoRA (D1) | B | | | | |
| Qwen3-VL-2B + LoRA (D1→D2) | best | – | | – | |

D2 PCS for LoRA (D1) rows = zero D2 exposure (generalization). Last row = E5. Ablations in separate small tables (A3 possibly a line plot: #train images vs PCS).

## 11. Timeline
Proposal (original): Nov 12–22 data + scoring + Kaggle pipeline; Nov 23–Dec 6 zero-shot; Dec 7–last lecture LoRA both formats + first results; until final: D1→D2, ablations, error analysis, paper + code.
Guidelines (current, supersedes):
| When | Work |
|---|---|
| Week 1 (Dec 1–7) | download data, labels → JSON, visual format check, scoring.py, evaluate.py, E0, Kaggle Dataset & env |
| Week 2 (Dec 8–14) | E1, E2 all sizes; inspect parse errors, improve prompt **once**, then freeze |
| Week 3 (Dec 15–21) | E3, E4 (LoRA 2B). Last-lecture talk: zero-shot + first LoRA results |
| Weeks 4–5 | E5, ablations (A2, A3 first), error analysis, figures |
| Until final | tables, clean code, README, write 4-page paper together |
Shift weeks to actual last-lecture / final dates.

## 12. Risks & fallbacks
| Risk | Fix |
|---|---|
| GPU memory | 4-bit QLoRA, smaller batch + grad accumulation, lower resolution, gradient checkpointing |
| Quota | 3k training subset, split across team accounts, follow priority list |
| Model misses format | add example to prompt; usually vanishes after fine-tune; report parse error separately |
| Zero-shot coords meaningless | that's a finding; use A2 to separate error source |
| VLMs far behind DeepDarts | fine — it's the finding; report gap and how much each strategy closes |
(Proposal also: unreliable coordinates → normalize to fixed range + constrain output format.)

## 13. Checklist
- [ ] Splits from official folder lists; test never seen in training.
- [ ] E0 passed: PCS = 100% on labels.
- [ ] All experiments evaluated with the same scoring.py and evaluate.py.
- [ ] Prompt version, seed, config stored in each result file.
- [ ] Parse errors reported separately.
- [ ] Every experiment's predictions.jsonl kept (for error analysis).
- [ ] DeepDarts functions used with attribution.

## 14. Our additions (not in the source documents; agreed 2026-12-05)
These fill gaps the proposal/guidelines leave open. Mark them as our choices in the paper.
1. **Dart order in training targets** (Formats A and B): a fixed deterministic rule (e.g. clockwise from the top), or the label order if it proves consistent. Decided after inspecting labels, before E3/E4.
2. **Labels with a missing calibration point:** count them in E0; if any exist, handle them the same way DeepDarts did so the comparison stays fair.
3. **A2 oracle calibration:** besides the prompt-based A2 from §8, a no-training variant — re-score E4's predicted dart tips with the ground-truth calibration points.
4. **Confidence intervals** for PCS (bootstrap or Wilson), especially D2 test (150 images; 1 image = 0.67 pp).
5. **Qwen3-VL-4B zero-shot rows** in the main table when E1/E2 run 4B.

Paper style: emphasis on a detailed experimental explanation (setup, procedure, observations per experiment).

## References
[1] McNally et al., "DeepDarts: Modeling keypoints as objects for automatic scorekeeping in darts using a single camera," CVPRW 2021, pp. 4542–4551.
[2] Lin et al., "Do vision-language models measure up? Benchmarking visual measurement reading with MeasureBench," CVPR 2026, pp. 38544–38553.
[3] Seytre, "ChessQueries: Toward better chess board recognition," arXiv:2608.30762, 2026.
[4] Bai et al., "Qwen3-VL technical report," arXiv:2511.21631, 2025.
[5] Hu et al., "LoRA: Low-rank adaptation of large language models," ICLR 2022 / arXiv:2106.09685.
