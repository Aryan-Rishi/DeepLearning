# AGENTS.md: instructions for coding agents (and humans) working in this repo

This repo is a group's submission for the **CrisisMMD Deep Learning Coursework** (the brief is
`CrisisMMD_Coursework_Brief_(Description_1).docx`). It is a reproducible PyTorch pipeline for multimodal
(tweet text + image) disaster-tweet classification. `README.md` is the user-facing manual. This file
covers what an agent needs in order to change things without breaking the marking rules.

## 1. What the brief asks for (and where it lives)

| Part | Marks | What | Code / config | Results |
|---|---|---|---|---|
| A | 30 | Binary informative vs not_informative. Majority, text-only, image-only, fusion, then swap TextCNN↔BiLSTM inside fusion with the image branch and head kept fixed | `configs/tasks/taskA.yaml`, `configs/experiments/taskA_*.yaml` | `results/tables/taskA_*`, `results/error_analysis/taskA_errors.*` |
| B | 25 | Five humanitarian classes. Text, image and fusion models, plus CE vs one imbalance intervention (class-weighted CE, weights from train labels) at a fixed architecture and budget | `configs/tasks/taskB.yaml`, `configs/experiments/taskB_*.yaml` | `results/tables/taskB_*` (incl. `taskB_affected_individuals`, `taskB_tradeoff`) |
| C | 15 | Option **C1** missing modalities: hypothesis, baseline, improved model, controlled ablation, 25%/50% missing image/text with fixed masks | `configs/tasks/taskC.yaml`, `configs/experiments/taskC_*.yaml`, `crisismmd/partc/` | `results/partC/` |
| Eval + error analysis | 15 | Macro-F1 over all classes, seeds 0/1/2 mean ± std, confusion matrices from the median-validation seed, six fusion helps/fails examples (A), ≥ 4 errors and the common-vs-rare trade-off (B) | `crisismmd/eval/` | `results/` |
| Reproducibility | 10 | README with exact commands, configs, seeds, hardware; a selected checkpoint per compulsory task | `README.md`, `run_all.py`, `modal_app.py` | `results/checkpoints/`, `results/compute_log.json` |
| Environmental impact (Description 2) | in report | kWh / kgCO₂e run log, stage and model tables, 10×/100× scaling, Matplotlib figures, 500–800-word section | `configs/environment.yaml`, `crisismmd/eval/environment*.py` | `results/environment/` |
| Communication | 5 | 8–10 min group video and each member's contribution | not in repo | |
| Environmental impact | (report section) | Guidance doc (Description 2): per-run log, kWh/kgCO₂e by stage and model, performance-aware indicators, 10×/100× scaling, matplotlib graphs | `configs/energy.yaml`, `configs/energy_manual_runs.csv`, `crisismmd/energy/` | `results/energy/` |

## 2. Status (2026-12-01)

Done:
- **Code complete for A, B and C1.** Both smoke tests pass.
- **Data:** the official agreed-label splits were recovered and verified, and the images are available (see §6).
- **Experiments:** the full run was executed on Modal T4s on 2026-12-01 (15.9 min wall-clock), and its outputs are committed in `results/`. Part C per-example predictions are gzipped (`results/partC/predictions/*.csv.gz`; pandas reads them directly). The headline numbers are in README §14.

Still for the team (humans):
- Write the analysis prose: six fusion helps/fails discussions (from `results/error_analysis/taskA_errors.md`), at least four Part B errors and the common-vs-rare trade-off (`taskB_errors.md`, `taskB_tradeoff.md`), Part C conclusions, and the published-baseline differences (`published_comparison.md`).
- Record the 8–10 min video and the contribution statement.
- Optionally regenerate `results/error_analysis/*.html` locally after `scripts/download_data.py`. The committed HTML links images at the Modal path `/vol/data/...`.
- Environmental impact: add every past debug/failed/repeated run to `configs/energy_manual_runs.csv`, check the carbon-intensity assumption in `configs/energy.yaml`, re-run `python -m crisismmd energy`, then write the "Environmental Impact of Model Development" section (7.1–7.6) from `results/energy/energy_report.md`.
- Check the AI-use declaration wording in `CITATIONS_AND_LICENSES.md` against the module policy on Moodle.

## 3. Commands

```bash
# environment: `uv sync` (pyproject.toml + uv.lock, CPU torch), then prefix commands with `uv run`.
# Keep pyproject.toml and requirements.txt (used by modal_app.py) pinned to the same versions.
python tests/test_smoke.py           # Parts A/B pipeline on synthetic data, ~30 s, MUST pass
python tests/test_partc_smoke.py     # Part C on synthetic data, ~20 s, MUST pass
python tests/test_environment.py     # environmental-impact accounting on the committed logs, ~2 s

python scripts/download_data.py      # real data -> data/CrisisMMD_v2.0 (~1.9 GB)
python run_all.py                    # full local run: A + B + C (2-3 h on a laptop CPU)
python run_all.py --skip-partc       # A + B only
python run_all.py --profile configs/profiles/quick.yaml   # 1 seed, 3 epochs, separate output dirs

# cloud (Modal): detached, so the laptop can sleep. Use the team's Modal profile.
MODAL_PROFILE=<profile> modal run modal_app.py::smoke
MODAL_PROFILE=<profile> modal run --detach modal_app.py::pipeline
MODAL_PROFILE=<profile> modal volume get crisismmd-coursework /project/results ./results
```

Single stages: `python -m crisismmd {prepare, extract-features, train, run-matrix, aggregate, figures, export-errors, check-outputs, run-partc, report-partc, energy, environment}`.
Every command accepts `--profile <yaml>` and repeatable `--set key.sub=value`.

## 4. Rules the code enforces. Do not break them

These are marking criteria. Every change must keep them true, and the smoke tests check most of them.

1. **No test leakage.** Vocabulary, feature standardiser and class weights are fitted on **train** only.
   - Early stopping and checkpoint selection use **dev macro-F1** only (patience 3, strict improvement, ties keep the earlier epoch).
   - Test is predicted **once**, after the best state is restored (`run.json["eval_log"]` proves it).
   - `select_median_seeds` / `select_rates` raise if they see any `test_*` column.
2. **Macro-F1 over all classes**: always pass `labels=range(C)` and `zero_division=0` (`crisismmd/eval/metrics.py`).
3. **Identical examples across models**: one shared exclusion set and a `data_hash` per run. Aggregation fails if two runs of a task saw different rows. Part C reuses taskA's manifest (`task.data_task: taskA`).
4. **Seeds 0, 1, 2** for every learned model, reported as mean ± sample std.
   - Confusion matrices and error analyses use the **median-validation seed**, chosen before test metrics are loaded.
5. **Controlled comparisons**:
   - `fusion_cnn` vs `fusion_bilstm` share a byte-identical image branch and head. Both text encoders output 256-d, and each component has its own seeded RNG stream.
   - `fusion_cnn_wce` differs from `fusion_cnn` only in `loss.type`.
   - The Part C models differ only in `experiment.fusion` and `experiment.modality_dropout`.
   - Budgets are identical everywhere (Adam 1e-3, batch 64, ≤ 20 epochs, patience 3, grad clip 5).
6. **Frozen image encoder**: ResNet18 IMAGENET1K_V1 in eval mode with `requires_grad_(False)`, using the weights' own transforms. Training reads only the cached 512-d features.
7. **IDs are strings**: always read CSV/TSV with `dtype=str` (`crisismmd.io_utils.read_table` / `read_predictions`). 18–19-digit tweet IDs lose precision as floats.
8. **No hard-coded hyperparameters in Python**: everything lives in `configs/*.yaml`. Each run saves its resolved config. The same goes for energy assumptions (`configs/energy.yaml`).
9. **Never commit data**: no images, TSVs, `data/`, `features/` or `outputs/`. Only `results/` (small CSV/JSON/PNG/MD plus the two selected checkpoints) is committed. The smoke test asserts there are no images under `results/`.
10. **Never hide runs from the energy log**: failed and debug runs go in `configs/energy_manual_runs.csv` (the guidance penalises omitting them).

## 5. Repo map

```
run_all.py                 local end-to-end pipeline
modal_app.py               cloud pipeline (setup -> extract on T4 -> 19 parallel T4 jobs -> finalize)
scripts/download_data.py   data download with verified fallbacks (official -> Internet Archive -> Hugging Face)
crisismmd/cli.py           `python -m crisismmd <stage>`
crisismmd/config.py        YAML inheritance (`defaults:`), profiles, --set overrides, path resolution
crisismmd/data/            prepare.py (TSVs, exclusions, manifests), tokenizer.py, vocab.py, datasets.py (TaskData)
crisismmd/features/        extract.py (frozen ResNet18), cache.py (cache formats), standardize.py (train-only)
crisismmd/models/          text_encoders.py (TextCNN, BiLSTM), components.py, classifier.py (MultimodalClassifier)
crisismmd/training/        trainer.py (early stopping, test-once), losses.py (CE / weighted CE), baselines.py, matrix.py
crisismmd/eval/            metrics, aggregate (median seed, selected checkpoint), tables, figures, errors
crisismmd/energy/          environmental impact: estimate.py (per-run kWh/kgCO2e), report.py (tables, scaling), figures.py
crisismmd/partc/           C1: masks.py, model.py (concat / GMU + indicators), train.py, report.py, figures.py
configs/                   base.yaml, tasks/task{A,B,C}.yaml, experiments/<task>_<model>.yaml, profiles/
tests/                     synthetic.py, test_smoke.py (A/B), test_partc_smoke.py (C)
results/                   committed deliverables (see README §8)
```

## 6. Data facts

- **Splits:** official agreed-label TSVs. Counts: A 9,601/1,573/1,534 and B 6,126/998/955, exactly as in the brief.
  - Task A train classes: informative 6,345 / not_informative 3,256.
  - Task B train classes: affected_individuals 71, infrastructure 612, rescue/volunteering/donation 912, other_relevant 1,279, not_humanitarian 3,252. Only **9** affected_individuals examples are in test.
- **Hosting:** `crisisnlp.qcri.org` no longer resolves. The splits come from the Internet Archive copy of the official zip (SHA-256 verified), and the images from the archived official tarball or the authors' Hugging Face mirror `QCRI/CrisisMMD`. **Do not** use Hugging Face's `informative`/`humanitarian` JSON configs: those are the *all-label* splits (13,608/2,237/2,237), not the agreed-label ones.
- **TSV format:** read with `csv.QUOTE_NONE` (tweets contain quotes). Columns are `event_name, tweet_id, image_id, tweet_text, image, label, label_text, label_image, label_text_image`. The target is `label`. Some tweets have several images and therefore several rows. The image path is `data_root / image`.
- **Vocabulary and length:** vocab size is 6,587 (A) and 5,291 (B) at min_freq 2. Tweets average about 15 tokens (max 35), so the 64-token limit never truncates.
- **Licence:** CC BY-NC-SA 4.0.

## 7. Changing things safely

- **New experiment:** add `configs/experiments/<task>_<name>.yaml` (inherit the task file via `defaults:`), add the name to `task.experiments`, and give it a colour in `crisismmd/eval/figures.py:MODEL_COLOR`. Then run the smoke tests.
- **Re-make tables or figures without retraining:** `python -m crisismmd aggregate && python -m crisismmd figures && python -m crisismmd export-errors && python -m crisismmd report-partc`. This needs `outputs/runs/**/run.json`. After a Modal run those live in the Modal volume at `/project/outputs`; download them with `modal volume get crisismmd-coursework /project/outputs ./outputs`.
- **Error-analysis HTML** links images by local path. Regenerate it locally after `scripts/download_data.py` to see the pictures.
- **GPU vs CPU:** CPU runs are bit-identical on the same machine. CUDA runs differ in the last digits (the embedding backward pass is nondeterministic), so don't mix CPU and GPU runs inside one comparison.
- **`.gitignore`:** keep the patterns anchored (`/data/`, `/features/`). The original unanchored `data/` silently ignored the `crisismmd/data/` *code* package.

## 8. Before you commit

1. `python tests/test_smoke.py` and `python tests/test_partc_smoke.py` both pass.
2. If results changed, `python -m crisismmd check-outputs` and `python -m crisismmd report-partc` report nothing missing.
3. `git status` shows no data, features, outputs or images.
