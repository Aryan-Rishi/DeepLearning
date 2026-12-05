| Task | Model | Seeds | Macro-F1 | Energy (kWh) | Emissions (kgCO₂e) | F1/kWh | F1/kgCO₂e | Interpretation |
|---|---|---|---|---|---|---|---|---|
| taskA | majority | 1 | 0.4017 | 0.0000944 (0.0000448–0.000271) | 0.0000349 (0.00000448–0.000189) | 4,260 | 11,500 | no learning; near-zero cost, so F1/kWh is not meaningful |
| taskA | text_cnn | 3 | 0.8054 ± 0.0074 | 0.000880 (0.000395–0.00249) | 0.000326 (0.0000395–0.00175) | 915 | 2,470 | environmentally dominated by image_mlp, fusion_bilstm (over 25% cheaper and at least as accurate) |
| taskA | text_bilstm | 3 | 0.8045 ± 0.0128 | 0.000624 (0.000279–0.00177) | 0.000231 (0.0000279–0.00124) | 1,290 | 3,490 | environmentally dominated by image_mlp (over 25% cheaper and at least as accurate) |
| taskA | image_mlp | 3 | 0.8148 ± 0.0076 | 0.000354 (0.000161–0.00101) | 0.000131 (0.0000161–0.000704) | 2,300 | 6,220 | not dominated |
| taskA | fusion_cnn | 3 | 0.8715 ± 0.0025 | 0.000915 (0.000414–0.00260) | 0.000339 (0.0000414–0.00182) | 953 | 2,570 | environmentally dominated by fusion_bilstm (over 25% cheaper and at least as accurate) |
| taskA | fusion_bilstm | 3 | 0.8759 ± 0.0096 | 0.000516 (0.000232–0.00146) | 0.000191 (0.0000232–0.00102) | 1,700 | 4,590 | highest macro-F1 in task; not dominated |
| taskB | majority | 1 | 0.1382 | 0.0000674 (0.0000320–0.000193) | 0.0000250 (0.00000320–0.000135) | 2,050 | 5,540 | no learning; near-zero cost, so F1/kWh is not meaningful |
| taskB | text_cnn | 3 | 0.5578 ± 0.0293 | 0.000647 (0.000289–0.00183) | 0.000239 (0.0000289–0.00128) | 862 | 2,330 | environmentally dominated by image_mlp (over 25% cheaper and at least as accurate) |
| taskB | image_mlp | 3 | 0.6255 ± 0.0307 | 0.000323 (0.000150–0.000923) | 0.000120 (0.0000150–0.000646) | 1,930 | 5,230 | not dominated |
| taskB | fusion_cnn | 3 | 0.7505 ± 0.0332 | 0.000572 (0.000257–0.00162) | 0.000212 (0.0000257–0.00114) | 1,310 | 3,540 | highest macro-F1 in task; not dominated |
| taskB | fusion_cnn_wce | 3 | 0.7460 ± 0.0076 | 0.000680 (0.000303–0.00193) | 0.000252 (0.0000303–0.00135) | 1,100 | 2,960 | not dominated |
| taskC | c1_concat | 3 | 0.8328 ± 0.0024 | 0.000770 (0.000344–0.00218) | 0.000285 (0.0000344–0.00153) | 1,080 | 2,920 | not dominated |
| taskC | c1_concat_md | 3 | 0.8528 ± 0.0010 | 0.000742 (0.000332–0.00210) | 0.000275 (0.0000332–0.00147) | 1,150 | 3,100 | highest macro-F1 in task; not dominated; +6 rate-tuning runs (0.00190 kWh) to choose p |
| taskC | c1_gated | 3 | 0.8348 ± 0.0046 | 0.000841 (0.000375–0.00238) | 0.000311 (0.0000375–0.00167) | 992 | 2,680 | not dominated |
| taskC | c1_gated_md | 3 | 0.8436 ± 0.0062 | 0.000696 (0.000312–0.00197) | 0.000258 (0.0000312–0.00138) | 1,210 | 3,280 | not dominated; +6 rate-tuning runs (0.00134 kWh) to choose p |
