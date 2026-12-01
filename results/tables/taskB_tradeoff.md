# taskB: common vs rare classes, fusion_cnn (a) vs fusion_cnn_wce (b)

Group: common if train share >= 1/C else rare. Δ = b − a. Paired Δ matches seeds.

| class / metric | group | train n (share) | F1 fusion_cnn | F1 fusion_cnn_wce | Δ (b−a) of means | paired Δ ± std | Δ recall |
|---|---|---|---|---|---|---|---|
| not_humanitarian | common | 3252 (53.1%) | 0.8774 ± 0.0025 | 0.8558 ± 0.0083 | -0.0216 | -0.0216 ± 0.0098 | -0.0688 |
| other_relevant_information | common | 1279 (20.9%) | 0.8432 ± 0.0152 | 0.8344 ± 0.0127 | -0.0088 | -0.0088 ± 0.0192 | +0.0411 |
| rescue_volunteering_or_donation_effort | rare | 912 (14.9%) | 0.7620 ± 0.0144 | 0.7695 ± 0.0134 | +0.0075 | +0.0075 ± 0.0080 | +0.0344 |
| infrastructure_and_utility_damage | rare | 612 (10.0%) | 0.8103 ± 0.0200 | 0.7934 ± 0.0253 | -0.0169 | -0.0169 ± 0.0266 | +0.0453 |
| affected_individuals | rare | 71 (1.2%) | 0.4596 ± 0.1729 | 0.4767 ± 0.0584 | +0.0171 | +0.0171 ± 0.1558 | +0.1481 |
| macro_f1 |  |  | 0.7505 ± 0.0332 | 0.7460 ± 0.0076 | -0.0046 | -0.0046 ± 0.0361 |  |
| weighted_f1 |  |  | 0.8442 ± 0.0009 | 0.8303 ± 0.0078 | -0.0139 | -0.0139 ± 0.0084 |  |
| accuracy |  |  | 0.8443 ± 0.0006 | 0.8279 ± 0.0071 | -0.0164 | -0.0164 ± 0.0070 |  |
