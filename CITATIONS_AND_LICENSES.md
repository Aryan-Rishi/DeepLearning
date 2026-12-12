# Citations and licences

> Checked on 2026-12-01. The remaining **[verify]** item is the module's own AI-use declaration wording (see the end).

## Dataset

**CrisisMMD v2.0**
- Alam, F., Ofli, F., & Imran, M. (2018). *CrisisMMD: Multimodal Twitter Datasets from Natural Disasters.* Proceedings of the 12th International AAAI Conference on Web and Social Media (ICWSM 2018).
- Official page and downloads: CrisisNLP, https://crisisnlp.qcri.org/crisismmd. As of 2026-12-01 this host no longer resolves (DNS NXDOMAIN), so `scripts/download_data.py` uses these sources:
  - **Splits:** `crisismmd_datasplit_agreed_label.zip`, the official file, retrieved from its Internet Archive snapshot of 2025-07-15 (`https://web.archive.org/web/20250715040913/https://crisisnlp.qcri.org/data/crisismmd/crisismmd_datasplit_agreed_label.zip`). It is verified by SHA-256 `32f2203bbf0545057be2c6d5c95636cfb5032aef58d0f57e04c5dfac246843ff`, and its row counts equal the brief's.
  - **Images:** the official `CrisisMMD_v2.0.tar.gz`, via its Internet Archive snapshot of 2024-12-18. The fallback is the dataset authors' Hugging Face mirror, https://huggingface.co/datasets/QCRI/CrisisMMD (`data_image/`).
- Licence: **CC BY-NC-SA 4.0**, as stated on the authors' Hugging Face dataset card, which ships `licenses_by-nc-sa_4.0_legalcode.txt`. Non-commercial use only, with attribution, and derivatives under the same licence. The splits' Readme also points to the terms of use at https://dataverse.mpi-sws.org/dataset.xhtml?persistentId=doi%3A10.5072%2FFK2%2F0YU5RD. Tweets and images remain subject to the platform's (Twitter/X) content terms.
- This repository contains **no raw images or tweet data**. Users must download them with the script above. The per-example prediction CSVs contain only tweet/image IDs, labels and probabilities.

## Published baselines

- Ofli, F., Alam, F., & Imran, M. (2020). *Analysis of Social Media Data using Multimodal Deep Learning for Disaster Response.* Proceedings of the 17th ISCRAM Conference.

  The test accuracies quoted in `configs/published_baselines.yaml` come from this paper (as given in the coursework brief):
  - Text CNN: 80.8 / 70.4
  - VGG16: 83.3 / 76.8
  - Fusion: 84.4 / 78.4

- **Author baseline code:** the authors' public implementation (Python 2.7 / Keras) was used **only as a reference**. Everything here is reimplemented from scratch in modern PyTorch, and no code was copied. Repository: https://github.com/firojalam/multimodal_social_media. It has no licence file (checked 2026-12-01), which is another reason nothing was copied from it.

## Models and libraries

- **ResNet18**
  - He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition.* CVPR 2016.
  - Pretrained weights: `torchvision.models.ResNet18_Weights.IMAGENET1K_V1`, obtained through torchvision.
  - Licence: torchvision is BSD-3-Clause. The pretrained weights were trained on ImageNet (Russakovsky et al., 2015, IJCV), whose terms restrict use to non-commercial research and education.
  - Documentation: https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html
- **TextCNN:** Kim, Y. (2014). *Convolutional Neural Networks for Sentence Classification.* EMNLP 2014.
- **LSTM:** Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory.* Neural Computation 9(8). Bidirectional RNNs: Schuster & Paliwal (1997).
- **Adam:** Kingma, D. P., & Ba, J. (2015). *Adam: A Method for Stochastic Optimization.* ICLR 2015.
- **Software:**
  - PyTorch and torchvision (BSD-3-Clause)
  - NumPy (BSD-3-Clause)
  - pandas (BSD-3-Clause)
  - scikit-learn (BSD-3-Clause)
  - Matplotlib (Matplotlib licence, PSF-based)
  - PyYAML (MIT)
  - Pillow (MIT-CMU / HPND)
  - tqdm (MPL-2.0 / MIT)

## Part C (C1) methods

- **Gated Multimodal Unit:** Arevalo, J., Solorio, T., Montes-y-Gómez, M., & González, F. A. (2017). *Gated Multimodal Units for Information Fusion.* ICLR 2017 Workshop. arXiv:1702.01992. Reimplemented in `crisismmd/partc/model.py`.
- **Modality dropout:** Neverova, N., Wolf, C., Taylor, G., & Nebout, F. (2016). *ModDrop: Adaptive Multi-Modal Gesture Recognition.* IEEE TPAMI 38(8), 1692–1706. Our variant drops one whole modality per example (zeroed representation plus an availability indicator).

## Infrastructure

- **Modal** (https://modal.com) ran the reported experiments on NVIDIA T4 GPUs (`modal_app.py`). The pipeline runs identically on a local CPU.
- **huggingface_hub** (Apache-2.0) is used only for the image-download fallback.
- **Internet Archive Wayback Machine** hosted the archived copies of the official CrisisNLP files.

## Related work cited by the brief (different targets/splits; not compared directly)

- Abavisani, M., Wu, L., Hu, S., Tetreault, J., & Jaimes, A. (2020). *Multimodal Categorization of Crisis Events in Social Media.* CVPR 2020.
- Teng & Ohman (2025). *Informative Classification of Ambiguous Tweets.* NLP4DH 2025.

## AI assistance

Parts of this code were written with AI coding assistants. Specifically:
- `crisismmd/data/`, `crisismmd/features/`, `crisismmd/partc/`, `scripts/download_data.py`, `modal_app.py` and `tests/test_partc_smoke.py` were written with Claude Code (Anthropic).
- Code comments and docstrings across the repository were tidied for consistency with Claude Code; no code was changed in that pass.
- The team reviewed the code and ran the experiments.

Follow the module's AI-use policy when declaring this in the submission **[verify the declaration wording against the policy on Moodle]**.
