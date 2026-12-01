# taskB: per-class test scores (mean ± std)

| model | class | precision | recall | f1 | support |
|---|---|---|---|---|---|
| majority | affected_individuals | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 9 |
| majority | infrastructure_and_utility_damage | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 81 |
| majority | rescue_volunteering_or_donation_effort | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 126 |
| majority | other_relevant_information | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 235 |
| majority | not_humanitarian | 0.5277 ± 0.0000 | 1.0000 ± 0.0000 | 0.6909 ± 0.0000 | 504 |
| text_cnn | affected_individuals | 0.1667 ± 0.2887 | 0.0370 ± 0.0642 | 0.0606 ± 0.1050 | 9 |
| text_cnn | infrastructure_and_utility_damage | 0.5533 ± 0.0192 | 0.5144 ± 0.1035 | 0.5293 ± 0.0611 | 81 |
| text_cnn | rescue_volunteering_or_donation_effort | 0.6483 ± 0.0348 | 0.7275 ± 0.0375 | 0.6850 ± 0.0245 | 126 |
| text_cnn | other_relevant_information | 0.7245 ± 0.0269 | 0.7021 ± 0.0474 | 0.7119 ± 0.0114 | 235 |
| text_cnn | not_humanitarian | 0.7986 ± 0.0145 | 0.8062 ± 0.0116 | 0.8023 ± 0.0029 | 504 |
| image_mlp | affected_individuals | 0.4667 ± 0.5033 | 0.1111 ± 0.1111 | 0.1619 ± 0.1466 | 9 |
| image_mlp | infrastructure_and_utility_damage | 0.6791 ± 0.0121 | 0.8436 ± 0.0189 | 0.7523 ± 0.0008 | 81 |
| image_mlp | rescue_volunteering_or_donation_effort | 0.6366 ± 0.0199 | 0.6005 ± 0.0165 | 0.6177 ± 0.0043 | 126 |
| image_mlp | other_relevant_information | 0.8280 ± 0.0255 | 0.7390 ± 0.0283 | 0.7804 ± 0.0101 | 235 |
| image_mlp | not_humanitarian | 0.8002 ± 0.0062 | 0.8307 ± 0.0245 | 0.8149 ± 0.0087 | 504 |
| fusion_cnn | affected_individuals | 0.5833 ± 0.1756 | 0.4074 ± 0.2313 | 0.4596 ± 0.1729 | 9 |
| fusion_cnn | infrastructure_and_utility_damage | 0.7807 ± 0.0317 | 0.8436 ± 0.0356 | 0.8103 ± 0.0200 | 81 |
| fusion_cnn | rescue_volunteering_or_donation_effort | 0.7437 ± 0.0375 | 0.7831 ± 0.0300 | 0.7620 ± 0.0144 | 126 |
| fusion_cnn | other_relevant_information | 0.8617 ± 0.0400 | 0.8270 ± 0.0274 | 0.8432 ± 0.0152 | 235 |
| fusion_cnn | not_humanitarian | 0.8795 ± 0.0161 | 0.8757 ± 0.0141 | 0.8774 ± 0.0025 | 504 |
| fusion_cnn_wce | affected_individuals | 0.4583 ± 0.1816 | 0.5556 ± 0.1111 | 0.4767 ± 0.0584 | 9 |
| fusion_cnn_wce | infrastructure_and_utility_damage | 0.7179 ± 0.0476 | 0.8889 ± 0.0214 | 0.7934 ± 0.0253 | 81 |
| fusion_cnn_wce | rescue_volunteering_or_donation_effort | 0.7270 ± 0.0074 | 0.8175 ± 0.0210 | 0.7695 ± 0.0134 | 126 |
| fusion_cnn_wce | other_relevant_information | 0.8040 ± 0.0258 | 0.8681 ± 0.0255 | 0.8344 ± 0.0127 | 235 |
| fusion_cnn_wce | not_humanitarian | 0.9116 ± 0.0199 | 0.8069 ± 0.0184 | 0.8558 ± 0.0083 | 504 |
