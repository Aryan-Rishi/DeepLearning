# taskA: Informativeness (binary) (test, mean ± std over seeds)

Majority baseline is deterministic (no seed). Validation macro-F1 is the selection criterion.

| model | modalities | text_encoder | loss | n_seeds | val_macro_f1 | test_macro_f1 | test_accuracy | test_informative_precision | test_informative_recall | trainable_params | train_time_s | selected_epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| majority | none | none | none | 0 | 0.4017 ± 0.0000 | 0.4017 ± 0.0000 | 0.6714 ± 0.0000 | 0.6714 ± 0.0000 | 1.0000 ± 0.0000 | 0 | 0.0 ± 0.0 | n/a |
| text_cnn | text | cnn | ce | 3 | 0.7937 ± 0.0021 | 0.8054 ± 0.0074 | 0.8340 ± 0.0076 | 0.8550 ± 0.0050 | 0.9065 ± 0.0146 | 1024386 | 12.8 ± 3.6 | 8.3 ± 3.1 |
| text_bilstm | text | bilstm | ce | 3 | 0.7915 ± 0.0032 | 0.8045 ± 0.0128 | 0.8296 ± 0.0085 | 0.8654 ± 0.0162 | 0.8841 ± 0.0081 | 1173634 | 9.7 ± 1.3 | 5.3 ± 0.6 |
| image_mlp | image | none | ce | 3 | 0.8099 ± 0.0011 | 0.8148 ± 0.0076 | 0.8401 ± 0.0076 | 0.8664 ± 0.0021 | 0.9006 ± 0.0121 | 131842 | 4.0 ± 0.8 | 8.7 ± 2.3 |
| fusion_cnn | text+image | cnn | ce | 3 | 0.8657 ± 0.0040 | 0.8715 ± 0.0025 | 0.8879 ± 0.0024 | 0.9084 ± 0.0065 | 0.9265 ± 0.0097 | 1155458 | 11.6 ± 2.7 | 5.3 ± 2.3 |
| fusion_bilstm | text+image | bilstm | ce | 3 | 0.8580 ± 0.0114 | 0.8759 ± 0.0096 | 0.8903 ± 0.0090 | 0.9201 ± 0.0075 | 0.9162 ± 0.0141 | 1304706 | 7.3 ± 1.3 | 2.7 ± 1.2 |
