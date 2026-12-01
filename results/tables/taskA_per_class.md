# taskA: per-class test scores (mean ± std)

| model | class | precision | recall | f1 | support |
|---|---|---|---|---|---|
| majority | informative | 0.6714 ± 0.0000 | 1.0000 ± 0.0000 | 0.8034 ± 0.0000 | 1030 |
| majority | not_informative | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 504 |
| text_cnn | informative | 0.8550 ± 0.0050 | 0.9065 ± 0.0146 | 0.8800 ± 0.0064 | 1030 |
| text_cnn | not_informative | 0.7828 ± 0.0242 | 0.6858 ± 0.0154 | 0.7308 ± 0.0092 | 504 |
| text_bilstm | informative | 0.8654 ± 0.0162 | 0.8841 ± 0.0081 | 0.8746 ± 0.0045 | 1030 |
| text_bilstm | not_informative | 0.7522 ± 0.0033 | 0.7183 ± 0.0418 | 0.7344 ± 0.0211 | 504 |
| image_mlp | informative | 0.8664 ± 0.0021 | 0.9006 ± 0.0121 | 0.8832 ± 0.0063 | 1030 |
| image_mlp | not_informative | 0.7795 ± 0.0208 | 0.7163 ± 0.0052 | 0.7465 ± 0.0090 | 504 |
| fusion_cnn | informative | 0.9084 ± 0.0065 | 0.9265 ± 0.0097 | 0.9173 ± 0.0022 | 1030 |
| fusion_cnn | not_informative | 0.8438 ± 0.0147 | 0.8089 ± 0.0169 | 0.8258 ± 0.0037 | 504 |
| fusion_bilstm | informative | 0.9201 ± 0.0075 | 0.9162 ± 0.0141 | 0.9181 ± 0.0071 | 1030 |
| fusion_bilstm | not_informative | 0.8307 ± 0.0233 | 0.8373 ± 0.0173 | 0.8338 ± 0.0123 | 504 |
