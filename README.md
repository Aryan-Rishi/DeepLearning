# CrisisMMD multimodal classification: Parts A, B and C (C1)

This is a reproducible PyTorch pipeline for the CrisisMMD v2.0 coursework.

- **Part A**: informative vs not_informative.
- **Part B**: five humanitarian classes.
- **Part C (option C1)**: fusion under missing modalities (25%/50% missing images or text), see §12.

**Contents:** 1 Environment · 2 Data · 3 Image features · 4 Running · 5 Configuration · 6 Experiment matrix ·
7 Evaluation rules · 8 Outputs · 9 Reproducibility and hardware · 10 Smoke tests · 11 Layout ·
12 Part C (C1) · 13 Running on Modal · 14 Results

The models are text-only (TextCNN / BiLSTM), image-only (an MLP on cached features from a frozen ImageNet ResNet18) and late fusion of both. Each task is trained from scratch with seeds 0, 1 and 2. Selection uses validation macro-F1 only, and the test split is used once, for final evaluation.

Part C uses option **C1** (missing modalities): a 2×2 factorial of {concat, gated} fusion × {without, with} modality dropout on Part A's splits, evaluated under identical fixed masks (§12).

---

## 1. Environment

The pipeline was tested with **Python 3.11.14** on Windows 11 (CPU). The reported results were produced on Modal with Python 3.11.12 and the same package pins (§9). Versions are pinned in `requirements.txt`.

**With uv (recommended).** `pyproject.toml` and `uv.lock` pin the same versions as `requirements.txt`, and torch comes from the CPU wheel index:

```bash
uv sync                          # creates .venv/ with Python 3.11 and the locked dependencies
uv sync --group data             # + huggingface_hub (download fallback)
uv sync --group cloud            # + modal
uv run python tests/test_smoke.py
uv run python run_all.py         # prefix any command in this README with `uv run`
```

**With conda/pip.**

```bash
conda create -n crisismmd python=3.11 -y
conda activate crisismmd
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu   # CPU wheels
pip install -r requirements.txt
```

A CUDA build of the same torch version also works. The GPU is auto-detected (`device: auto`); add `--set device=cpu` to force the CPU.

## 2. Data preparation

1. Download CrisisMMD **v2.0** images and the official **agreed-label** splits:

   ```bash
   python scripts/download_data.py            # -> data/CrisisMMD_v2.0 (about 1.9 GB of images)
   python scripts/download_data.py --splits-only   # just the six TSVs (1.6 MB), e.g. to inspect labels
   ```

   The official host `crisisnlp.qcri.org` stopped resolving in late 2026, so the script tries, in order:
   the official URL → the Internet Archive snapshot of **the same official files** → the authors' Hugging Face
   mirror ([`QCRI/CrisisMMD`](https://huggingface.co/datasets/QCRI/CrisisMMD), images only). The splits zip is
   verified against the official SHA-256 (`32f2203b…843ff`), so the split membership is exactly the official one.
   The archive throttles single connections (~0.5 MB/s), so the script fetches the 1.9 GB image tarball as 32 byte
   ranges, 12 at a time (about 10–25 MB/s, roughly 3–5 minutes on a cloud machine), and resumes any range that drops.
   Hugging Face only hosts the *all-label* splits (13,608/2,237/2,237), which are **not** the splits the brief uses.
   The row counts match the brief exactly (A 9,601/1,573/1,534; B 6,126/998/955, with 9 `affected_individuals` test
   examples) and every referenced image exists, so no rows are excluded.
2. The script produces this layout (you can move the root with `--set paths.data_root=...`):

```
data/CrisisMMD_v2.0/
├── crisismmd_datasplit_agreed_label/
│   ├── task_informative_text_img_agreed_lab_{train,dev,test}.tsv
│   └── task_humanitarian_text_img_agreed_lab_{train,dev,test}.tsv
└── data_image/<event>/<date>/<image_id>.jpg
```

- **TSV reading:** every column is read with `dtype=str`, so `tweet_id` and `image_id` are never cast to numbers. Quoting is `csv.QUOTE_NONE` (configurable). The target is the `label` column, and the split names `train/dev/test` follow the official files (`dev` = validation).
- **Image path rule:** `paths.image_root / <TSV "image" column>`. For example, `data_image/hurricane_harvey/10_10_2017/<image_id>.jpg`.
- **Exclusions:** a single set is applied to **every model and both tasks**. The first matching reason is recorded for each row:
  - `exclusion_file`: the `image_id` or image path is listed in `paths.exclusion_file`. Point this at the teaching team's list, either a `.txt` with one entry per line (`#` comments allowed) or a `.csv` with an `image_id` or `image` column.
  - `missing_image` / `invalid_image`: the file is missing, or PIL cannot decode it as RGB (`data.check_images: decode`; the other options are `exists` and `none`).
  - `missing_feature`: a feature cache exists but has no entry for this `image_id`. This applies when you only have a provided cache.
- **`prepare` outputs:**
  - `data/processed/{task}_manifest.csv`: every row, with `excluded` and `exclude_reason`.
  - `data/processed/exclusions_applied.txt`
  - `data/processed/data_report.json`: expected / loaded / excluded / final counts per split.

  The same table is logged, and any deviation from the brief's sizes (A: 9,601/1,573/1,534, B: 6,126/998/955) triggers a loud warning.
- **Identical examples:** every run stores a `data_hash` of the rows it saw (split, row_idx, tweet_id, image_id). Aggregation fails if runs of the same task disagree.

### Tokenizer (`crisismmd/data/tokenizer.py`)

The steps run in this order:
1. `html.unescape`
2. lowercase
3. strip a leading `rt` marker
4. URLs → `<url>`
5. `@mentions` → `<user>`
6. `#tag` → `<hashtag> tag` (keeps the word)
7. numbers (`3`, `3,000`, `7.5`) → `<num>`
8. tokens are placeholders, words (`\w+`, plus an optional apostrophe part) and `!` / `?`. Other punctuation and emoji are dropped.

The vocabulary is built from **the training split of the task only**, ordered by (−frequency, token), with `min_freq=2`. `<pad>` is 0 and `<unk>` is 1. Sequences are truncated to the first **64** tokens.

## 3. Image features (frozen ResNet18)

```bash
python -m crisismmd extract-features          # writes features/resnet18_imagenet1k_v1.npz (+ .meta.json)
```

- **Model:** `resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)` with `fc = Identity`, `requires_grad_(False)`, `eval()` and `torch.no_grad()`.
- **Preprocessing:** `weights.transforms()` (resize 256 → centre-crop 224 → ImageNet normalisation).
- **Cache:** 512-d float32 features keyed by `image_id` (string). Each unique image is extracted once for both tasks. Training reads **only** this cache, never the images.
- **Standardisation:** features are standardised per dimension with mean and std fitted on the task's training rows.
- **Weights download:** the ImageNet weights download once into the torch hub cache.

### Using a provided feature cache

```bash
python run_all.py --feature-cache path/to/provided_cache.npz
# or for any stage:  --set paths.feature_cache=path/to/cache
```

Accepted formats:

| Format | Content | Config |
|---|---|---|
| `.npz` / `.pt` keyed by id | arrays `image_ids` + `features` (N×512). Rename the keys with `--set features.id_key=... --set features.feat_key=...` | default |
| `.pt` dict | `{image_id: tensor(512)}` | default |
| row-keyed `.npz` / `.pt` | one array per split named `{stem}_{split}` (e.g. `informative_train`), rows in official TSV order | `--set features.keying=row` |

If the cache already exists, extraction is skipped (`--force` rebuilds it). Run `prepare` *with the cache in place*: any rows whose `image_id` is missing from the cache are then excluded consistently for all models.

## 4. Running

### Everything, in one command

```bash
# Full run: seeds 0,1,2, up to 20 epochs, Parts A, B and C (estimated 2–3 h on a laptop CPU, §9)
python run_all.py

# Quick CPU sanity run: seed 0 only, 3 epochs, writes to outputs_quick/ and results_quick/
python run_all.py --profile configs/profiles/quick.yaml

# Resume after an interruption (reuses finished runs whose data_hash matches)
python run_all.py --skip-existing
```

`run_all.py` runs these stages in order: prepare → extract-features (skipped if the cache exists) → run-matrix taskA → run-matrix taskB → Part C runs → aggregate + tables → figures → export-errors → check-outputs → Part C report → energy. It exits non-zero if a required output is missing. Add `--skip-partc` to run Parts A and B only.

On a laptop CPU we estimate about 1–1.5 h for Parts A + B and 2–3 h with Part C (not measured, see §9). On Modal it took 15.9 min: 6.2 min download + `prepare`, 6.0 min feature extraction, 2.4 min for all 51 training runs (19 parallel T4 jobs) and 1.3 min of reporting (§9, §13).

### Stage by stage

```bash
python -m crisismmd prepare                       # manifests + data_report.json
python -m crisismmd extract-features              # feature cache
python -m crisismmd run-matrix --task taskA       # 1 majority + 5 models x 3 seeds
python -m crisismmd run-matrix --task taskB       # 1 majority + 4 models x 3 seeds
python -m crisismmd train --task taskA --model fusion_cnn --seed 0     # a single run
python -m crisismmd aggregate                     # runs.csv, selection.json, summary, tables, checkpoints
python -m crisismmd figures                       # confusion matrices, learning curves, bar charts
python -m crisismmd export-errors                 # error-analysis md/html/csv
python -m crisismmd check-outputs                 # verifies every required file exists
python -m crisismmd run-partc                     # Part C: 4 models (+ modality-dropout grid) x 3 seeds
python -m crisismmd run-partc --models c1_gated_md --p 0.5 --seeds 0   # one Part C variant
python -m crisismmd report-partc                  # Part C tables, deltas, factorial effects, figures
python -m crisismmd energy                        # environmental impact: run log, kWh / kgCO2e, scaling, figures (§15)
python -m crisismmd environment                   # energy / CO2e run log, tables, figures, report section (§15)
```

Every command accepts `--profile <yaml>`, `--set key.sub=value` (repeatable) and `--tasks taskA taskB`. On Windows PowerShell, use the same commands with `python`.

## 5. Configuration

All hyperparameters live in YAML files; none are hard-coded in Python. A file inherits from its parents through `defaults:`.

| File | Purpose |
|---|---|
| `configs/base.yaml` | paths, tokenizer, vocab, model sizes, optimiser, early stopping, analysis sizes |
| `configs/tasks/task{A,B}.yaml` | TSV stem, class order, positive class, expected counts, experiment list, report settings |
| `configs/experiments/{task}_{model}.yaml` | one file per experiment: text encoder, image on/off, loss |
| `configs/profiles/quick.yaml`, `smoke.yaml` | overlays for the quick run and the synthetic smoke test |
| `configs/published_baselines.yaml` | Ofli et al. (2020) accuracies and the differences text |

The resolved config of every run is saved next to its checkpoint (`outputs/runs/<task>/<model>/seed<n>/config.yaml`).

### Fixed hyperparameters (identical for all learned models)

| Setting | Value |
|---|---|
| Embedding | 128-d, random init, `padding_idx=0`, dropout 0.2 |
| TextCNN | Conv1d kernels {2,3,4,5} × 64 filters, ReLU, masked max-over-time → **256** |
| BiLSTM | 1 layer, 128 units per direction, packed sequences, concat of final fwd/bwd states → **256** |
| Image branch | cached 512-d frozen-ResNet18 features (train-fit standardisation), no trainable params |
| Head (all models) | Dropout 0.5 → Linear(in→256) → ReLU → Dropout 0.5 → Linear(256→C); in = 256 (text), 512 (image), 768 (fusion) |
| Optimiser | Adam, lr 1e-3, weight decay 0, grad-norm clip 5.0 |
| Batching | batch 64, ≤ 20 epochs, early stopping on **val macro-F1**, patience 3 (strict improvement; ties keep the earlier epoch) |
| Loss | CE; Part B intervention = class-weighted CE with **w_c = N_train / (C · n_c)** |
| Seeds | 0, 1, 2 |

Both text encoders output 256-d, so `fusion_cnn` and `fusion_bilstm` share a byte-identical image branch and head. Each component is initialised from its own seeded RNG stream, so for a given seed the head and embedding even **start from the same weights**. The smoke test asserts this.

Approximate trainable parameters, where V is the vocab size (see `vocab_size` and `trainable_params` in `results/runs.csv` for exact counts):

| Model | Trainable params |
|---|---|
| text_cnn | 128V + 114,944 + 66,306 |
| text_bilstm | 128V + 264,192 + 66,306 |
| image_mlp | 131,842 (A) / 132,613 (B) |
| fusion_cnn | 128V + 114,944 + 197,378 |
| fusion_bilstm | 128V + 264,192 + 197,378 |

These figures are for C=2; for C=5, add 771 to the head. The frozen ResNet18 (11,176,512 params) is reported separately as `frozen_params`.

## 6. Experiment matrix

| Task | Model | Text | Image | Loss | Runs |
|---|---|---|---|---|---|
| A | majority (train labels) | – | – | – | 1 |
| A | text_cnn (primary text model) | TextCNN | – | CE | 3 |
| A | text_bilstm (supplementary) | BiLSTM | – | CE | 3 |
| A | image_mlp | – | ✓ | CE | 3 |
| A | fusion_cnn | TextCNN | ✓ | CE | 3 |
| A | fusion_bilstm (same image branch, head and budget) | BiLSTM | ✓ | CE | 3 |
| B | majority (reference) | – | – | – | 1 |
| B | text_cnn | TextCNN | – | CE | 3 |
| B | image_mlp | – | ✓ | CE | 3 |
| B | fusion_cnn | TextCNN | ✓ | CE | 3 |
| B | fusion_cnn_wce (imbalance intervention) | TextCNN | ✓ | weighted CE | 3 |

That is **27 learned runs + 2 majority baselines**. `fusion_cnn_wce` differs from `fusion_cnn` only in `loss.type`. The majority baseline is deterministic, so it gets one row with an empty seed.

Part C adds **24 runs**: `c1_concat` and `c1_gated` × 3 seeds, plus `c1_concat_md` and `c1_gated_md` × 3 modality-dropout rates × 3 seeds (the rate is chosen on validation, so 12 of those 18 runs are tuning runs). See §12.

## 7. Evaluation rules as implemented

- **Training-only fitting:** the vocabulary, feature standardiser and class weights are fitted on **train** only.
- **Checkpoint selection:** after each epoch the model is evaluated on **dev** only. The best-dev-macro-F1 state is restored before **test is predicted exactly once**. `run.json` keeps an `eval_log` that proves this.
- **Macro-F1:** computed over **all** classes with explicit `labels=` and `zero_division=0`, so a class that is never predicted counts as F1 = 0.
- **Median seed:** for every (task, model), seeds are sorted by (val macro-F1, seed) and element `(n−1)//2` is taken. `select_median_seeds` receives only validation columns and raises an error if any `test_*` column is present. It writes `results/selection.json` *before* test metrics are loaded. Confusion matrices and error analyses use these seeds.
- **Selected checkpoint per task:** the learned model with the highest mean val macro-F1, at its median seed. It is copied to `results/checkpoints/<task>/`.
- **Reporting:** all comparisons are mean ± sample std over the three seeds.
- **Timing:** `train_time_s` is wall-clock time from the start of epoch 1 to the end of the last epoch, including per-epoch dev evaluation. It excludes data loading, vocab building and final test inference.

## 8. Outputs

| Path | Content |
|---|---|
| `results/runs.csv` | one row per (task, model, seed): val macro-F1, selected epoch, all test metrics (incl. per-class P/R/F1/support/correct), trainable/frozen params, train time, device and hardware, data hash |
| `results/summary.csv`, `summary.json` | mean, std and "m ± s" per (task, model) |
| `results/selection.json` | median-validation seeds and the selected model per task (validation only) |
| `results/predictions/{task}_{model}_seed{n}.csv` | dev and test rows: `tweet_id`, `image_id` (strings), gold, prediction, class probabilities |
| `results/curves/{task}_{model}_seed{n}.{csv,png}` | train loss, val loss (criterion and unweighted CE) and val macro-F1 per epoch |
| `results/confusion/{task}_{model}_seed{n}.{csv,png}` | test confusion matrix (raw counts, gold × predicted, class order) for the median-val seed |
| `results/tables/taskA_main.*`, `taskB_main.*`, `*_per_class.*` | report tables (mean ± std) |
| `results/tables/taskB_affected_individuals.*` | k/9 correct next to F1, per seed and as a mean |
| `results/tables/taskB_tradeoff.*` | common vs rare classes: per-class F1 for CE vs weighted CE, Δ of means and seed-paired Δ |
| `results/tables/published_comparison.*` | Ofli et al. accuracy vs ours (accuracy only, with a differences column); our macro-F1 in a separate table |
| `results/figures/*.png` | macro-F1 and accuracy bars per task; per-class F1, CE vs weighted CE |
| `results/error_analysis/task{A,B}_errors.{md,html,csv}` | **A:** cases where fusion helps (fusion right, both unimodal wrong) and fails (fusion wrong, a unimodal model right). **B:** stratified misclassifications, cases fixed or broken by weighting, top confusions |
| `results/checkpoints/{task}/` | selected `model_best.pt` (self-contained: state_dict, vocab, classes, standardiser, config), `vocab.json`, `config.yaml`, `selection.json` |
| `results/partC/` | Part C (C1): `main.*` (test macro-F1 per condition), `delta_vs_baseline.*`, `factorial_effects.*`, `tuning.*`, `selection.json`, `val_by_condition.*`, `gate_by_condition.*`, `masks.csv`, `runs.csv`, per-run `predictions/` and `curves/`, `figures/` |
| `results/data_prep/` | `data_report.json` (expected / loaded / excluded / final counts), `exclusions_applied.txt`, feature-cache metadata, download provenance |
| `results/compute_log.json` | Modal runs only: per-stage and per-job wall-clock, GPU type |
| `results/energy/` | environmental impact (§15): `experiment_log.csv` (one row per run, every compulsory field), stage / family / model tables, marginal carbon cost, 10×/100× scaling, sensitivity, `energy_report.md`, `figures/` |
| `results/environment/` | the second environmental-impact implementation (`python -m crisismmd environment`, §15): experiment log, stage / model tables, scaling, sensitivity, `environmental_impact.md`, `figures/` (used by `report/main.tex`) |

`outputs/runs/...` holds every run's checkpoint and `run.json` (git-ignored). Raw images are never copied: the HTML error pages link to your local image files by path.

> **Reading prediction CSVs yourself:** always pass `dtype=str` (or use `crisismmd.io_utils.read_predictions`). Otherwise pandas turns 18–19-digit IDs into floats.

Reload a selected model:

```python
from crisismmd.models.classifier import load_checkpoint
model, ckpt = load_checkpoint("results/checkpoints/taskA/model_best.pt")   # ckpt["vocab"], ckpt["classes"], ckpt["standardizer"]
```

The committed checkpoints come from the Modal run, so the `paths.*` entries in their `config.yaml` (and `source_run_dir` in `selection.json`) point at the Modal volume. `load_checkpoint` only uses the model settings from the config, so this does not affect loading.

## 9. Reproducibility

- **Seeding:** Python, NumPy and torch (CPU and CUDA) are seeded. The settings are `torch.use_deterministic_algorithms(True, warn_only=True)`, `cudnn.deterministic=True`, `cudnn.benchmark=False` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Shuffling uses a seeded generator, and there are no DataLoader workers.
- **CPU:** results are bit-identical on the same machine and thread count. The smoke test checks this.
- **GPU:** a few CUDA kernels (e.g. the embedding backward pass) have no deterministic variant, so results may differ in the last digits.
- **Memory:** the pipeline fits in 8 GB of RAM. The feature cache is about 26 MB, and extraction streams batches of 32 under `no_grad`.

### Hardware and runtime (the reported results)

| Item | Value |
|---|---|
| Platform | Modal cloud containers (`modal_app.py`), one GPU per training job |
| GPU | Tesla T4 (16 GB), one per job; 19 jobs ran in parallel |
| CPU / RAM per training container | x86_64, 4 vCPU and 16 GB memory requested (the `ram_gb` column in runs.csv shows the host's memory, not the container's) |
| OS / Python / torch | Debian slim / Python 3.11.12 / torch 2.10.0+cu128 |
| Image check (`prepare`, decode, 16 threads) | 17 s for 12,708 images |
| Feature extraction (12,708 images, T4, 8 loader workers) | 343 s (37 img/s; bounded by JPEG reads from the network volume) |
| Task A mean train time per run (s): text_cnn / text_bilstm / image_mlp / fusion_cnn / fusion_bilstm | 13 / 10 / 4 / 12 / 7 |
| Task B mean train time per run (s): text_cnn / image_mlp / fusion_cnn / fusion_cnn_wce | 10 / 2 / 8 / 11 |
| Part C mean train time per run (s): concat / concat+MD / gated / gated+MD | 12 / 14 / 14 / 10 |
| Data download (splits + 1.9 GB images) | 5.7 min (32 byte ranges, 12 at a time, from the Internet Archive) + 3 s for the splits |
| Training stage wall-clock (19 parallel jobs) | 2.4 min (slowest job 1.0 min) |
| Full `modal_app.py::pipeline` wall-clock | 15.9 min (setup 6.2, extraction 6.0, training 2.4, report 1.3) |

Estimates for a laptop CPU with cached features (not measured; the numbers above are from the T4 run):

| Item | Estimate |
|---|---|
| TextCNN-based runs | ≈1–2 min each |
| BiLSTM-based runs | ≈3–6 min each |
| image_mlp | < 20 s |
| Feature extraction | ≈6–15 min |
| Parts A + B | ≈1–1.5 h |
| Parts A + B + C | ≈2–3 h |

`train_time_s` for each run is recorded in `runs.csv`, and the extraction time is in `features/*.meta.json`.

## 10. Smoke test (synthetic data only)

```bash
python tests/test_smoke.py            # add --keep to inspect the generated artefacts
```

The test generates a tiny CrisisMMD-shaped dataset with:
- 18/19-digit IDs and leading zeros
- a tweet with two images
- corrupt, missing and excluded images
- cross-modal label noise

It then runs every stage for both tasks with seeds 0–2. It uses a randomly initialised ResNet18, so no weights are downloaded. The assertions cover:
- exclusions and their reasons
- string IDs throughout
- cache adapters
- tokenizer and vocab
- encoder dimensions and padding invariance
- identical heads across encoders
- macro-F1 with an unpredicted class
- weighted-CE weights
- selected epoch = first argmax
- test evaluated once
- CPU determinism
- a **no-leakage check**: permuting the test labels changes nothing in training or selection
- median-seed selection
- presence of all required outputs
- checkpoint reload

The test finishes in about 30 s on a CPU.

```bash
python tests/test_partc_smoke.py      # Part C: masks, zeroed missing inputs, tuning on validation only, outputs
```

Run both smoke tests after any code change. They need no real data and no downloads.

## 11. Repository layout

```
run_all.py                  top-level pipeline
crisismmd/cli.py            stage CLI (python -m crisismmd ...)
crisismmd/config.py         YAML inheritance, overrides, path resolution
crisismmd/io_utils.py       string-safe CSV/JSON I/O, data hash, required-output list
crisismmd/repro.py          seeding, determinism, device, hardware info
crisismmd/data/             prepare (TSVs, exclusions), tokenizer, vocab, in-memory datasets
crisismmd/features/         frozen-ResNet18 extraction, cache formats, train-only standardiser
crisismmd/models/           TextCNN, BiLSTM, image branch, MLP head, MultimodalClassifier
crisismmd/training/         trainer (early stopping), losses, majority baseline, matrix runner
crisismmd/eval/             metrics, aggregation/selection, tables, figures, error analysis
crisismmd/partc/            Part C (C1): fixed masks, missing-aware fusion models, trainer, report, figures
configs/                    all YAML configs (tasks/taskC.yaml + experiments/taskC_*.yaml for Part C)
scripts/download_data.py    data download with verified fallbacks
modal_app.py                cloud run on Modal (detached; T4 GPUs)
tests/                      synthetic data generator + smoke tests (Parts A/B and Part C)
```

Citations and licences are in `CITATIONS_AND_LICENSES.md`.

## 12. Part C (C1): missing modalities

**Question.** Fusion models are trained on complete tweet–image pairs, but in deployment an image fails to load or a tweet is empty. How much does simple fusion lose when one modality is missing, and does training for it help?

**Hypothesis** (`configs/tasks/taskC.yaml`). Simple fusion trained only on complete pairs degrades sharply when a modality is missing at test time. Training with *modality dropout* makes fusion robust to 25%/50% missing images or text at little cost on complete inputs, and a *gated* fusion unit that sees the availability indicators adds further robustness.

**Design: a 2×2 factorial.** Every cell uses Part A's official splits, manifest, vocabulary rule, feature cache, TextCNN, optimiser, budget (≤ 20 epochs, patience 3) and seeds 0, 1, 2.

| | no modality dropout | modality dropout (rate tuned on validation) |
|---|---|---|
| **concat fusion** | `c1_concat` — **baseline** | `c1_concat_md` — ablation: no gate |
| **gated fusion (GMU)** | `c1_gated` — ablation: no modality dropout | `c1_gated_md` — **proposed** |

- **Missing inputs** are *zeroed representations*: the 256-d TextCNN output or the 512-d standardised image feature (0 = the training mean) is multiplied by its availability bit.
- **Availability indicators** `[text_available, image_available]` go to every model. They are concatenated after the head's input dropout so they are never randomly erased.
- **Gated fusion** is a Gated Multimodal Unit (Arevalo et al., 2017): `h = g·tanh(W_t t) + (1−g)·tanh(W_v v)` with `g = σ(W_g [t; v; a])`.
- **Modality dropout** (Neverova et al., 2016): in each training batch, a share *p* of examples loses one modality (text or image, 50/50). The draws come from a seeded generator kept separate from the shuffling generator. *p* ∈ {0.25, 0.5, 0.75} is chosen per model on validation only.
- **Evaluation conditions:** complete; images missing for 25% / 50% of rows; text missing for 25% / 50% of rows.
  - The masks are fixed (`partc.mask_seed`), identical for every model and seed, and nested (the 25% set is a subset of the 50% set). They are saved to `results/partC/masks.csv`.
  - Each condition removes only one modality.
- **Tuning on validation conditions:** early stopping, checkpoint choice and the dropout rate all use the *mean dev macro-F1 over the five conditions*. Test is predicted once per condition, after selection.
- **Reported:** test macro-F1 for every condition (mean ± std over seeds) in `main.md`, seed-paired differences from the baseline in `delta_vs_baseline.md`, and the factorial main effects and interaction in `factorial_effects.md`. Validation scores per condition and the mean GMU gate per condition are also reported.

## 13. Running on Modal (cloud GPU, laptop can sleep)

`modal_app.py` runs the whole pipeline in the cloud. Its orchestrator function also runs remotely, so with `--detach` nothing depends on your laptop staying awake.

```bash
pip install modal && modal setup                                   # once
MODAL_PROFILE=<your-profile> modal run modal_app.py::smoke          # both smoke tests in the cloud image (~2 min)
MODAL_PROFILE=<your-profile> modal run --detach modal_app.py::pipeline
MODAL_PROFILE=<your-profile> modal app logs crisismmd-coursework   # follow progress
MODAL_PROFILE=<your-profile> modal volume get crisismmd-coursework /project/results ./results   # when done
```

- **Stages:** download + `prepare` (CPU) → feature extraction (T4) → 19 training jobs in parallel (T4, one per task/model, or per Part C model and dropout rate; 3 seeds each) → merge, aggregate, figures, error analysis, output checks and the Part C report (CPU).
- **Parallel jobs:** each job writes only under `/vol/jobs/<job>/` and the merge step combines them, so parallel writers never touch the same file.
- **GPU:** T4. These models are tiny, so step time is Python and kernel-launch overhead. Larger GPUs cost more per second and finish these runs no faster.
- **Cost:** one full run costs well under US$2.
- **Determinism:** CUDA runs are deterministic except for a few kernels (§9), so GPU numbers can differ from CPU runs in the last digits.

## 14. Results

The full tables are in `results/tables/*.md` and `results/partC/*.md`, with figures in `results/figures/` and `results/partC/figures/`. All numbers are test scores, mean ± std over seeds 0, 1 and 2, from the Modal run of 2026-12-01.

**Part A (informativeness)**

| model | macro-F1 | accuracy |
|---|---|---|
| majority | 0.402 | 67.1% |
| text_cnn | 0.805 ± 0.007 | 83.4% |
| text_bilstm | 0.805 ± 0.013 | 83.0% |
| image_mlp | 0.815 ± 0.008 | 84.0% |
| **fusion_cnn** | **0.872 ± 0.003** | **88.8%** |
| fusion_bilstm | 0.876 ± 0.010 | 89.0% |

- Fusion adds about +0.06 macro-F1 over either modality.
- Swapping TextCNN for BiLSTM inside fusion makes no reliable difference: +0.004 on test, −0.008 on validation, both within one seed std.

**Part B (five humanitarian classes)**

| model | macro-F1 | weighted-F1 | accuracy |
|---|---|---|---|
| text_cnn | 0.558 ± 0.029 | 0.734 | 73.8% |
| image_mlp | 0.626 ± 0.031 | 0.769 | 77.2% |
| fusion_cnn (CE) | 0.751 ± 0.033 | 0.844 | 84.4% |
| fusion_cnn_wce (class-weighted CE) | 0.746 ± 0.008 | 0.830 | 82.8% |

- Class weighting leaves macro-F1 unchanged but cuts its seed std from 0.033 to 0.008.
- It raises `affected_individuals` from 3.7/9 to 5.0/9 correct (per seed: CE 3, 6, 2; weighted 5, 4, 6).
- The cost lands on the common classes: `not_humanitarian` F1 −0.022 and accuracy −1.6 points.

**Part C (C1, missing modalities)**

| model | complete | images 50% missing | text 50% missing | mean over 4 missing conditions |
|---|---|---|---|---|
| concat (baseline) | 0.873 | 0.814 | 0.801 | 0.823 |
| concat + modality dropout (p = 0.5) | 0.874 | 0.833 | 0.841 | **0.848** |
| gated | 0.858 | 0.811 | 0.827 | 0.829 |
| gated + modality dropout (proposed, p = 0.5) | 0.866 | 0.819 | 0.838 | 0.838 |

- Modality dropout is the effective ingredient: +0.017 ± 0.001 on missing inputs in the factorial analysis, positive for every seed, with no cost on complete inputs.
- The GMU gate adds nothing on average (−0.002 ± 0.005) and costs about 0.011 on complete inputs.
- So the hypothesis holds for modality dropout but not for the gate. See `results/partC/factorial_effects.md`.

**Published baselines (accuracy):** ours vs Ofli et al. (2020).

| | Part A | Part B |
|---|---|---|
| text | 83.4 vs 80.8 | 73.8 vs 70.4 |
| image | 84.0 vs 83.3 | 77.2 vs 76.8 |
| fusion | 88.8 vs 84.4 | 84.4 vs 78.4 |

The architectures and preprocessing differ (see `results/tables/published_comparison.md`), so this is context, not a like-for-like comparison.

## 15. Environmental impact

`python -m crisismmd energy` builds everything the Environmental Impact Reporting Guidance asks for, from the existing run records. It does not retrain anything and takes a few seconds.

**Inputs**

| File | What it supplies |
|---|---|
| `results/runs.csv` | training-loop time per run |
| `results/partC/runs.csv` | the same for Part C runs |
| `results/compute_log.json` | wall-clock of each Modal job and stage |
| `configs/energy_manual_runs.csv` | runs that left no record in `results/`: debug runs, smoke tests, failed or repeated runs |
| `configs/energy.yaml` | every assumption: power per device, utilisation, PUE, carbon intensity, run classification, comparisons, scaling |

**Method.** Nothing was metered, so energy is estimated with the guidance's backup formula, E = t × (P_cpu·u_cpu + P_gpu·u_gpu + P_ram) × PUE / 1000, and C = E × I.
- Each uncertain input is a [low, central, high] triple. Results are reported as a central value with an outer low–high range, plus a one-at-a-time sensitivity table.
- A Modal job's wall time minus its runs' training time counts as evaluation overhead, split evenly across the job's seeds.

**Run labels**
- All Part A/B runs, and the selected Part C variants, are `final`.
- Part C modality-dropout rates that were tuned on validation but not selected are `exploratory`.
- Hand-entered rows carry their own label.

**Before submitting**
1. Add every debug, failed or repeated run you remember to `configs/energy_manual_runs.csv`: earlier Modal attempts, local quick-profile runs, smoke-test runs. Hiding failed runs is explicitly penalised.
2. Check the carbon-intensity assumption in `configs/energy.yaml`. The Modal region was not recorded; the central value assumes a US-grid average.
3. Re-run `python -m crisismmd energy`.

The report section's prose (7.1–7.6) uses the numbers in `results/energy/energy_report.md` and the figures in `results/energy/figures/`.

### Alternative implementation (`environment`)

A second, self-contained take on the same deliverable also lives in the repo, under a separate namespace so the two
do not collide. `python -m crisismmd environment` (about 1 s, no data needed) builds the environmental-impact analysis
required by `CrisisMMD_Environmental_Impact_Reporting_Guidance_(Description_2).docx` from the committed run logs:

- `results/environment/environmental_impact.md`: the report section "Environmental Impact of Model Development"
  (six subsections, about 790 words), plus Table 1 (by stage), Table 2 (by model) and Table 3 (10x / 100x scenarios).
- `results/environment/experiment_log.csv`: one row per run (debug, exploratory, final, failed) with every
  compulsory field, from the first development run to the final artefacts.
- `results/environment/figures/`: five Matplotlib figures.
- `configs/environment.yaml`: every assumption (power, utilisation, PUE, carbon intensity, with sources) and the
  development runs reconstructed from timestamped session logs. Energy is an engineering estimate (guidance §5.2),
  because no power tracker ran.

`python tests/test_environment.py` checks the accounting (C = E x I, stage totals equal run totals, boundary).
Headline: 0.019 kWh (bound 0.008-0.044) and 6.9 gCO2e for 67 runs. Feature extraction is the largest stage (31%).

The team should pick one of these two before submitting; see the commit history for context.
