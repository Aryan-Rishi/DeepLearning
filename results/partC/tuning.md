# Part C: modality-dropout rate tuning (validation only)

Score = mean dev macro-F1 over the five validation conditions, mean ± std over seeds. Highest mean wins; ties -> smaller p.

| model | variant | modality_dropout | val_score_mean | val_score_std | n_seeds |
|---|---|---|---|---|---|
| c1_concat | c1_concat | 0.0000 | 0.8261 | 0.0052 | 3 |
| c1_concat_md | c1_concat_md_p25 | 0.2500 | 0.8450 | 0.0026 | 3 |
| c1_concat_md | c1_concat_md_p50 | 0.5000 | 0.8465 | 0.0022 | 3 |
| c1_concat_md | c1_concat_md_p75 | 0.7500 | 0.8453 | 0.0031 | 3 |
| c1_gated | c1_gated | 0.0000 | 0.8350 | 0.0104 | 3 |
| c1_gated_md | c1_gated_md_p25 | 0.2500 | 0.8402 | 0.0027 | 3 |
| c1_gated_md | c1_gated_md_p50 | 0.5000 | 0.8446 | 0.0028 | 3 |
| c1_gated_md | c1_gated_md_p75 | 0.7500 | 0.8438 | 0.0011 | 3 |
