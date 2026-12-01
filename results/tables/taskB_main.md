# taskB: Humanitarian categories (five-class) (test, mean ± std over seeds)

Majority baseline is deterministic (no seed). Validation macro-F1 is the selection criterion.

| model | modalities | text_encoder | loss | n_seeds | val_macro_f1 | test_macro_f1 | test_accuracy | test_weighted_f1 | trainable_params | train_time_s | selected_epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|
| majority | none | none | none | 0 | 0.1372 ± 0.0000 | 0.1382 ± 0.0000 | 0.5277 ± 0.0000 | 0.3646 ± 0.0000 | 0 | 0.0 ± 0.0 | n/a |
| text_cnn | text | cnn | ce | 3 | 0.5778 ± 0.0233 | 0.5578 ± 0.0293 | 0.7382 ± 0.0063 | 0.7344 ± 0.0078 | 859269 | 10.1 ± 1.9 | 12.3 ± 4.0 |
| image_mlp | image | none | ce | 3 | 0.5908 ± 0.0042 | 0.6255 ± 0.0307 | 0.7721 ± 0.0048 | 0.7690 ± 0.0051 | 132613 | 1.8 ± 0.7 | 3.0 ± 2.6 |
| fusion_cnn | text+image | cnn | ce | 3 | 0.6963 ± 0.0299 | 0.7505 ± 0.0332 | 0.8443 ± 0.0006 | 0.8442 ± 0.0009 | 990341 | 8.4 ± 1.2 | 8.3 ± 2.5 |
| fusion_cnn_wce | text+image | cnn | weighted_ce | 3 | 0.6846 ± 0.0259 | 0.7460 ± 0.0076 | 0.8279 ± 0.0071 | 0.8303 ± 0.0078 | 990341 | 11.0 ± 2.4 | 12.7 ± 3.2 |
