# Part C: test macro-F1 difference vs c1_concat (seed-paired)

Each cell: mean ± std over seeds of (model − baseline) for the same seed. '_wins' columns in the CSV count seeds where the model is better.

| model | role | complete | image_missing_25 | image_missing_50 | text_missing_25 | text_missing_50 | mean_missing | mean_all |
|---|---|---|---|---|---|---|---|---|
| c1_concat_md | ablation (no gate) | +0.0006 ± 0.0021 | +0.0092 ± 0.0027 | +0.0194 ± 0.0093 | +0.0308 ± 0.0057 | +0.0401 ± 0.0009 | +0.0249 ± 0.0037 | +0.0200 ± 0.0033 |
| c1_gated | ablation (no modality dropout) | -0.0146 ± 0.0043 | -0.0077 ± 0.0061 | -0.0030 ± 0.0104 | +0.0093 ± 0.0024 | +0.0260 ± 0.0034 | +0.0062 ± 0.0036 | +0.0020 ± 0.0034 |
| c1_gated_md | proposed | -0.0074 ± 0.0038 | -0.0021 ± 0.0032 | +0.0057 ± 0.0026 | +0.0211 ± 0.0037 | +0.0368 ± 0.0089 | +0.0154 ± 0.0043 | +0.0108 ± 0.0040 |
