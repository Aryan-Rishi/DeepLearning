# Citations and licences

> Items marked **[verify]** should be checked against the official pages before submission.

## Dataset

**CrisisMMD v2.0**
- Alam, F., Ofli, F., & Imran, M. (2018). *CrisisMMD: Multimodal Twitter Datasets from Natural Disasters.* Proceedings of the 12th International AAAI Conference on Web and Social Media (ICWSM 2018).
- Official page and downloads: CrisisNLP, https://crisisnlp.qcri.org/crisismmd **[verify URL]**
- Licence: use the dataset under the terms stated on the official CrisisMMD/CrisisNLP page **[verify the exact licence string, e.g. a Creative Commons non-commercial licence]**. Tweets and images remain subject to the platform's (Twitter/X) content terms.
- This repository contains **no raw images or tweet data**. Users must download them from the official source.

## Published baselines

- Ofli, F., Alam, F., & Imran, M. (2020). *Analysis of Social Media Data using Multimodal Deep Learning for Disaster Response.* Proceedings of the 17th ISCRAM Conference.

  The test accuracies quoted in `configs/published_baselines.yaml` come from this paper (as given in the coursework brief):
  - Text CNN: 80.8 / 70.4
  - VGG16: 83.3 / 76.8
  - Fusion: 84.4 / 78.4

- **Author baseline code:** the authors' public implementation (Python 2.7 / Keras) was used **only as a reference**. Everything here is reimplemented from scratch in modern PyTorch. Repository: https://github.com/firojalam/multimodal_social_media **[verify URL and licence]**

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

## Related work cited by the brief (different targets/splits; not compared directly)

- Abavisani, M., Wu, L., Hu, S., Tetreault, J., & Jaimes, A. (2020). *Multimodal Categorization of Crisis Events in Social Media.* CVPR 2020.
- Teng & Ohman (2025). *Informative Classification of Ambiguous Tweets.* NLP4DH 2025.

## AI assistance

Parts of this code were written with an AI coding assistant. Follow the module's AI-use policy when declaring this in the submission.
