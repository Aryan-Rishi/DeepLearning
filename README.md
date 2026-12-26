# Multimodal Disaster Tweet Classification

Text, image and fusion models that sort disaster tweets by humanitarian need, tested with the photo or the text missing. Built by a four-person team for UCL's COMP0220 *Deep Learning for Robotics and AI* module, November–December 2026.

[Project page](https://www.aryanrishi.com/projects/disaster-tweets) · [Report (PDF)](https://www.aryanrishi.com/reports/disaster-tweets.pdf) · [Pipeline manual](docs/MANUAL.md)

<p align="center">
  <img src="media/missing_modalities.webp" alt="Two line charts of test macro-F1 as photos or text go missing. Concatenation with modality dropout is highest whenever inputs are missing; the baseline falls furthest when text is missing" width="820">
  <br>
  <em>Macro-F1 as inputs go missing. Simple fusion trained with modality dropout (solid blue) matches the baseline on complete pairs and beats every other model once inputs go missing.</em>
</p>

| **0.872** | **+0.025** | **≈19 Wh** |
|:---:|:---:|:---:|
| macro-F1 for text and image fused, against 0.805 for text alone and 0.815 for images alone | macro-F1 recovered by modality dropout when an input is missing, at no cost on complete pairs | estimated energy for the whole study: 67 logged runs, failed ones included |

## Overview

During a disaster, social media fills up with first-hand reports, often a short text with a photo. Responders need to separate the informative posts from the noise, then route them by need. This project trains small, reproducible classifiers for both steps on [CrisisMMD v2.0](https://huggingface.co/datasets/QCRI/CrisisMMD), 12,708 tweet–image pairs from seven disasters in 2017, and asks three questions:

- **Part A: is the tweet informative?** Do text and images together beat either alone, and does the choice of text encoder matter?
- **Part B: which humanitarian need does it describe?** Five classes, the rarest with only 71 training examples. Does weighting the loss help?
- **Part C: what if the photo or the text is missing?** Can fusion be trained to cope?

## How it works

- **Text:** a rule-based tokeniser and 128-d embeddings learned from scratch, feeding a TextCNN or a one-layer BiLSTM (256-d either way).
- **Image:** a frozen ImageNet ResNet18 encodes each photo once into a cached 512-d vector.
- **Fusion:** the two vectors are concatenated and passed to the same small classifier head that the single-input models use.
- **Missing inputs:** a missing vector is zeroed, and every model is told which inputs are present. *Modality dropout* hides the text or the image from a share of the training pairs; a *gated* unit learns how to weigh the two. Testing both, together and separately, gives a 2 × 2 factorial.

Every model is trained with seeds 0, 1 and 2 under one protocol, enforced in code: the vocabulary, scaling and class weights are fitted on training data only, models are selected on validation macro-F1, and the test set is predicted exactly once.

## Results

All scores are on the test set, mean ± standard deviation over three seeds. Macro-F1 averages over the classes, so rare ones count as much as common ones.

<p align="center">
  <img src="media/scores_by_model.webp" alt="Bar charts of test macro-F1 by model for the two-class and five-class tasks; the fusion models lead both" width="820">
  <br>
  <em>Fusion clearly beats either input alone on both tasks.</em>
</p>

**Part A.** Fusion reaches **0.872 ± 0.002** macro-F1 (88.8% accuracy). Its main strength is settling disagreements between the two inputs; it rarely rescues a tweet that both get wrong (10 of 72). Swapping the TextCNN for a BiLSTM makes no difference beyond seed noise.

**Part B.** Fusion reaches **0.751 ± 0.033**, against 0.558 for text and 0.625 for images. Class-weighted loss leaves macro-F1 unchanged (0.746 ± 0.008), but finds 5.0 of the 9 `affected_individuals` test examples instead of 3.7 and makes results four times more stable across seeds, for 1.6 points of accuracy.

**Part C.** The hypothesis was half right. Modality dropout works; the gated unit the team proposed adds nothing on top of it, so the best model is one of the ablations.

| Model | Complete | Photo missing 50% | Text missing 50% | Mean, four missing conditions |
|---|:---:|:---:|:---:|:---:|
| Concatenation (baseline) | 0.873 | 0.814 | 0.801 | 0.823 |
| **Concatenation + modality dropout** | **0.874** | **0.833** | **0.841** | **0.848** |
| Gated | 0.858 | 0.811 | 0.827 | 0.829 |
| Gated + modality dropout (proposed) | 0.866 | 0.819 | 0.838 | 0.838 |

| | |
|:---:|:---:|
| <img src="media/per_class_f1.webp" alt="Test F1 per humanitarian class with plain and class-weighted loss" width="400"><br>Weighting steadies the rarest class more than it raises it | <img src="media/confusion_humanitarian.webp" alt="Confusion matrix of the five-class fusion model" width="400"><br>The most common mistake: other relevant information read as not humanitarian |

**Against published baselines.** Test accuracy is 0.4–6.0 points above the figures in [Ofli et al. (2020)](CITATIONS_AND_LICENSES.md) (fusion: 88.8% vs 84.4%, and 84.4% vs 78.4%). The architectures and preprocessing differ, so this is context, not a like-for-like ranking.

**Environmental impact.** The whole study used an estimated 0.019 kWh (0.008–0.044) and 6.9 g CO₂e. Nothing was metered: this comes from logged runtimes and stated power assumptions. Encoding every image once and caching the result avoided a footprint roughly 90 times larger.

<p align="center">
  <img src="media/energy_by_stage.webp" alt="Estimated energy by stage; image checking and feature extraction is the largest at 5.9 Wh" width="700">
</p>

**Limitations.** Rare-class conclusions rest on nine test examples, and three seeds give only rough standard deviations. Inputs were removed at random, whereas real missing photos or text may be linked to what the post says. Many of the remaining errors sit on labels that are themselves ambiguous.

The full tables are in [`results/tables/`](results/tables) and [`results/partC/`](results/partC), and in [section 14 of the manual](docs/MANUAL.md#14-results).

## Reproducing the results

Python 3.11; versions are pinned in `requirements.txt` and `uv.lock`.

```bash
uv sync                                   # or: pip install -r requirements.txt (torch: see the manual, section 1)
```

Prefix the commands below with `uv run` if you use uv.

| Step | Command |
|---|---|
| Smoke tests (synthetic data, about a minute each) | `python tests/test_smoke.py`<br>`python tests/test_partc_smoke.py` |
| Download the data (1.9 GB, splits verified by checksum) | `python scripts/download_data.py` |
| Full run, Parts A, B and C (estimated 2–3 h on a laptop CPU) | `python run_all.py` |
| Quick check (one seed, three epochs) | `python run_all.py --profile configs/profiles/quick.yaml` |
| Cloud run on [Modal](https://modal.com) (T4 GPUs, 15.9 min) | `modal run --detach modal_app.py::pipeline` |
| Environmental analysis (from the committed logs) | `python -m crisismmd environment`<br>`python tests/test_environment.py` |
| README figures (from the committed results) | `python scripts/make_readme_figures.py` |

The reported results come from the Modal run of 1 December 2026. The [manual](docs/MANUAL.md) covers data preparation, every configuration option, the output files, determinism and running single models.

## Repository layout

```
run_all.py            the whole pipeline in one command
modal_app.py          the same pipeline on Modal
crisismmd/            the package: data, features, models, training, evaluation, Part C (partc/)
configs/              every hyperparameter, as YAML
results/              committed results: tables, predictions, curves, checkpoints, energy logs
scripts/              data download, README figures
tests/                smoke tests and the energy-accounting checks
docs/MANUAL.md        full reference
media/                figures used in this README
```

## Team

Thomas Moody, Harrish Ayyanar, Xavier Parker, Aryan Rishi

## Data and citations

CrisisMMD v2.0 (Alam, Ofli and Imran, 2018) is licensed CC BY-NC-SA 4.0, for non-commercial use. Its images are not redistributed here; the download script fetches them. Sources, papers and library licences are listed in [`CITATIONS_AND_LICENSES.md`](CITATIONS_AND_LICENSES.md).
