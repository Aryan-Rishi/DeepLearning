# Published baselines (Ofli et al. 2020) vs our runs — test ACCURACY only

Literature values are reported numbers, not re-runs; they are compared on accuracy only.

| task | modality | published_model | published_accuracy_pct | our_model | our_accuracy_pct | gap_pp | differences |
|---|---|---|---|---|---|---|---|
| taskA | text | Text CNN | 80.8 | text_cnn | 83.4 ± 0.8 | 2.6 | Published: CNN over pretrained word vectors. Ours: TextCNN (kernels 2-5 x 64 filters) over randomly initialised 128-d embeddings, train-only vocabulary (min_freq 2), our tokenizer (URL/@user/number placeholders, hashtag marker + word), max 64 tokens, no pretraining. Our taskA rows after exclusions (final/official): train: 9601/9601, dev: 1573/1573, test: 1534/1534. |
| taskA | image | VGG16 | 83.3 | image_mlp | 84.0 ± 0.8 | 0.7 | Published: ImageNet-pretrained VGG16 image classifier. Ours: frozen ImageNet ResNet18 (IMAGENET1K_V1, eval mode, no fine-tuning), cached 512-d pooled features with train-fit standardisation and a 2-layer MLP; preprocessing = weights.transforms() (resize 256, crop 224). Our taskA rows after exclusions (final/official): train: 9601/9601, dev: 1573/1573, test: 1534/1534. |
| taskA | text+image | Text and image fusion | 84.4 | fusion_cnn | 88.8 ± 0.2 | 4.4 | Published: fusion of their text CNN and VGG16 representations. Ours: concatenation of the 256-d TextCNN feature (random-init embeddings) and the 512-d frozen ResNet18 feature, then a one-hidden-layer MLP; encoders not fine-tuned end to end. Our taskA rows after exclusions (final/official): train: 9601/9601, dev: 1573/1573, test: 1534/1534. |
| taskB | text | Text CNN | 70.4 | text_cnn | 73.8 ± 0.6 | 3.4 | Published: CNN over pretrained word vectors. Ours: TextCNN (kernels 2-5 x 64 filters) over randomly initialised 128-d embeddings, train-only vocabulary (min_freq 2), our tokenizer (URL/@user/number placeholders, hashtag marker + word), max 64 tokens, no pretraining. Our taskB rows after exclusions (final/official): train: 6126/6126, dev: 998/998, test: 955/955. |
| taskB | image | VGG16 | 76.8 | image_mlp | 77.2 ± 0.5 | 0.4 | Published: ImageNet-pretrained VGG16 image classifier. Ours: frozen ImageNet ResNet18 (IMAGENET1K_V1, eval mode, no fine-tuning), cached 512-d pooled features with train-fit standardisation and a 2-layer MLP; preprocessing = weights.transforms() (resize 256, crop 224). Our taskB rows after exclusions (final/official): train: 6126/6126, dev: 998/998, test: 955/955. |
| taskB | text+image | Text and image fusion | 78.4 | fusion_cnn | 84.4 ± 0.1 | 6.0 | Published: fusion of their text CNN and VGG16 representations. Ours: concatenation of the 256-d TextCNN feature (random-init embeddings) and the 512-d frozen ResNet18 feature, then a one-hidden-layer MLP; encoders not fine-tuned end to end. Our taskB rows after exclusions (final/official): train: 6126/6126, dev: 998/998, test: 955/955. |

## Our test macro-F1 (reported separately)

| task | our_model | test_macro_f1 |
|---|---|---|
| taskA | text_cnn | 0.8054 ± 0.0074 |
| taskA | image_mlp | 0.8148 ± 0.0076 |
| taskA | fusion_cnn | 0.8715 ± 0.0025 |
| taskB | text_cnn | 0.5578 ± 0.0293 |
| taskB | image_mlp | 0.6255 ± 0.0307 |
| taskB | fusion_cnn | 0.7505 ± 0.0332 |
