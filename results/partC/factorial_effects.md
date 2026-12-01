# Part C: 2×2 factorial effects on test macro-F1 (seed-paired, mean ± std)

modality_dropout_effect = average over fusion types of (with MD − without MD); gated_fusion_effect = average over MD settings of (gated − concat); interaction = (gated − concat | MD) − (gated − concat | no MD).

| condition | modality_dropout_effect | gated_fusion_effect | interaction |
|---|---|---|---|
| complete | 0.0039 ± 0.0025 | -0.0113 ± 0.0045 | 0.0067 ± 0.0017 |
| image_missing_25 | 0.0074 ± 0.0024 | -0.0095 ± 0.0044 | -0.0036 ± 0.0080 |
| image_missing_50 | 0.0140 ± 0.0061 | -0.0083 ± 0.0085 | -0.0107 ± 0.0124 |
| text_missing_25 | 0.0213 ± 0.0014 | -0.0002 ± 0.0035 | -0.0190 ± 0.0115 |
| text_missing_50 | 0.0254 ± 0.0054 | 0.0113 ± 0.0040 | -0.0292 ± 0.0121 |
| mean_missing | 0.0170 ± 0.0007 | -0.0017 ± 0.0049 | -0.0156 ± 0.0071 |
| mean_all | 0.0144 ± 0.0011 | -0.0036 ± 0.0047 | -0.0112 ± 0.0059 |
