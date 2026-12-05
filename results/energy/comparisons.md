| Task | Model vs baseline | Question | ΔF1 (points) | Seed std (points) | ΔEnergy | ΔEmissions (gCO₂e) | Marginal cost (gCO₂e per F1 point) | Verdict |
|---|---|---|---|---|---|---|---|---|
| taskA | fusion_cnn vs text_cnn | Does adding the image branch pay off? | +6.62 | 0.74 | +4% | +0.0130 | 0.00197 | same cost within timing noise; gains F1 |
| taskA | fusion_cnn vs image_mlp | Does adding the text branch pay off? | +5.67 | 0.76 | +159% | +0.208 | 0.0366 | costs more, gains F1 |
| taskA | fusion_bilstm vs fusion_cnn | BiLSTM vs TextCNN inside fusion | +0.44 | 0.96 | -44% | −0.148 | n/a | better and no more costly; F1 difference is within one seed std |
| taskB | fusion_cnn vs image_mlp | Does fusion pay off on five classes? | +12.51 | 3.32 | +77% | +0.0921 | 0.00736 | costs more, gains F1 |
| taskB | fusion_cnn_wce vs fusion_cnn | Does class weighting pay off? | -0.46 | 3.32 | +19% | +0.0399 | n/a | same cost within timing noise; no F1 gain; F1 difference is within one seed std |
| taskC | c1_concat_md vs c1_concat | Does modality dropout pay off? | +2.00 | 0.24 | -4% | −0.0103 | n/a | same cost within timing noise; gains F1 |
| taskC | c1_gated_md vs c1_concat | Does the proposed model pay off? | +1.08 | 0.62 | -10% | −0.0275 | n/a | same cost within timing noise; gains F1 |
| taskC | c1_gated_md vs c1_concat_md | Does the gate add anything? | -0.92 | 0.62 | -6% | −0.0171 | n/a | same cost within timing noise; no F1 gain |
