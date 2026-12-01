# Part C (C1): test macro-F1 by condition

Test macro-F1 (mean ± std over seeds 0, 1, 2) under each condition with identical fixed masks. mean_missing = mean of the four missing-modality conditions; mean_all = mean of all five. Modality-dropout rate chosen on validation only (see tuning.md). Missing modalities are zeroed and every model receives availability indicators.

| model | role | fusion | modality_dropout_p | n_seeds | trainable_params | complete | image_missing_25 | image_missing_50 | text_missing_25 | text_missing_50 | mean_missing | mean_all | val_score | train_time_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c1_concat | baseline | concat | 0.0000 | 3 | 1155970 | 0.8729 ± 0.0016 | 0.8472 ± 0.0031 | 0.8135 ± 0.0077 | 0.8296 ± 0.0024 | 0.8009 ± 0.0036 | 0.8228 ± 0.0034 | 0.8328 ± 0.0024 | 0.8261 ± 0.0052 | 12.3650 ± 3.5102 |
| c1_concat_md | ablation (no gate) | concat | 0.5000 | 3 | 1155970 | 0.8735 ± 0.0024 | 0.8564 ± 0.0007 | 0.8329 ± 0.0043 | 0.8604 ± 0.0035 | 0.8410 ± 0.0044 | 0.8477 ± 0.0008 | 0.8528 ± 0.0010 | 0.8465 ± 0.0022 | 11.5000 ± 2.4147 |
| c1_gated | ablation (no modality dropout) | gated | 0.0000 | 3 | 1419394 | 0.8582 ± 0.0040 | 0.8396 ± 0.0070 | 0.8105 ± 0.0160 | 0.8389 ± 0.0008 | 0.8268 ± 0.0043 | 0.8290 ± 0.0047 | 0.8348 ± 0.0046 | 0.8350 ± 0.0104 | 13.5783 ± 4.6700 |
| c1_gated_md | proposed | gated | 0.5000 | 3 | 1419394 | 0.8655 ± 0.0025 | 0.8451 ± 0.0062 | 0.8192 ± 0.0099 | 0.8507 ± 0.0061 | 0.8377 ± 0.0075 | 0.8382 ± 0.0072 | 0.8436 ± 0.0062 | 0.8446 ± 0.0028 | 10.6843 ± 1.1305 |
