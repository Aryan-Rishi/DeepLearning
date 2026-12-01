# taskB: misclassification analysis

Split: **test**. Median-validation seed runs: text_cnn: seed 2, image_mlp: seed 0, fusion_cnn: seed 0, fusion_cnn_wce: seed 0.

Fixed by weighting (fusion_cnn wrong → fusion_cnn_wce right): 35; broken by weighting (fusion_cnn right → fusion_cnn_wce wrong): 45.

Top confusions (fusion_cnn, 149 errors / 955):

| gold | predicted | n |
|---|---|---|
| other_relevant_information | not_humanitarian | 41 |
| not_humanitarian | rescue_volunteering_or_donation_effort | 29 |
| rescue_volunteering_or_donation_effort | not_humanitarian | 22 |
| not_humanitarian | other_relevant_information | 19 |
| not_humanitarian | infrastructure_and_utility_damage | 7 |
| infrastructure_and_utility_damage | not_humanitarian | 6 |
| other_relevant_information | infrastructure_and_utility_damage | 5 |
| rescue_volunteering_or_donation_effort | infrastructure_and_utility_damage | 4 |
| affected_individuals | rescue_volunteering_or_donation_effort | 3 |
| infrastructure_and_utility_damage | rescue_volunteering_or_donation_effort | 3 |

Top confusions (fusion_cnn_wce, 159 errors / 955):

| gold | predicted | n |
|---|---|---|
| not_humanitarian | other_relevant_information | 35 |
| not_humanitarian | rescue_volunteering_or_donation_effort | 32 |
| other_relevant_information | not_humanitarian | 24 |
| rescue_volunteering_or_donation_effort | not_humanitarian | 15 |
| not_humanitarian | infrastructure_and_utility_damage | 13 |
| not_humanitarian | affected_individuals | 7 |
| infrastructure_and_utility_damage | not_humanitarian | 6 |
| other_relevant_information | infrastructure_and_utility_damage | 5 |
| rescue_volunteering_or_donation_effort | other_relevant_information | 4 |
| rescue_volunteering_or_donation_effort | infrastructure_and_utility_damage | 4 |


## Misclassified by fusion_cnn

Stratified by gold class (affected_individuals first), most confident error per class.

### Misclassified by fusion_cnn #1

- **tweet_id** `930293724990410752` · **image_id** `930293724990410752_0` · event `iraq_iran_earthquake`
- **image path**: `data_image/iraq_iran_earthquake/14_11_2017/930293724990410752_0.jpg`
- **tweet**: Iran-Iraq earthquake: 450 dead, 7,000 injured as Iranian rescue missions wind down https://t.co/IfAwYPwWeF https://t.co/EY1wzX6pa6
- **tokens**: `iran iraq earthquake <num> dead <num> injured as iranian rescue missions wind down <url> <url>`
- **gold**: **affected_individuals**

| model (seed) | prediction | correct | p(affected_individuals) | p(infrastructure_and_utility_damage) | p(rescue_volunteering_or_donation_effort) | p(other_relevant_information) | p(not_humanitarian) |
|---|---|---|---|---|---|---|---|
| text_cnn (2) | rescue_volunteering_or_donation_effort | ✗ | 0.223 | 0.025 | 0.554 | 0.014 | 0.183 |
| image_mlp (0) | rescue_volunteering_or_donation_effort | ✗ | 0.132 | 0.011 | 0.632 | 0.015 | 0.210 |
| fusion_cnn (0) | rescue_volunteering_or_donation_effort | ✗ | 0.194 | 0.001 | 0.740 | 0.011 | 0.054 |
| fusion_cnn_wce (0) | affected_individuals | ✓ | 0.998 | 0.000 | 0.002 | 0.000 | 0.000 |

### Misclassified by fusion_cnn #2

- **tweet_id** `921560430803382272` · **image_id** `921560430803382272_0` · event `hurricane_maria`
- **image path**: `data_image/hurricane_maria/21_10_2017/921560430803382272_0.jpg`
- **tweet**: â€˜Shrinking, shrinking, shrinkingâ€™: Puerto Rico faces a demographicÂ disaster https://t.co/2lDVxoymCV https://t.co/ClqsekF4XX
- **tokens**: `â shrinking shrinking shrinkingâ puerto rico faces a demographicâ disaster <url> <url>`
- **gold**: **infrastructure_and_utility_damage**

| model (seed) | prediction | correct | p(affected_individuals) | p(infrastructure_and_utility_damage) | p(rescue_volunteering_or_donation_effort) | p(other_relevant_information) | p(not_humanitarian) |
|---|---|---|---|---|---|---|---|
| text_cnn (2) | not_humanitarian | ✗ | 0.000 | 0.000 | 0.000 | 0.002 | 0.998 |
| image_mlp (0) | not_humanitarian | ✗ | 0.008 | 0.326 | 0.034 | 0.139 | 0.493 |
| fusion_cnn (0) | not_humanitarian | ✗ | 0.000 | 0.002 | 0.003 | 0.005 | 0.990 |
| fusion_cnn_wce (0) | not_humanitarian | ✗ | 0.001 | 0.020 | 0.001 | 0.006 | 0.972 |

### Misclassified by fusion_cnn #3

- **tweet_id** `906875861521006592` · **image_id** `906875861521006592_0` · event `hurricane_harvey`
- **image path**: `data_image/hurricane_harvey/10_9_2017/906875861521006592_0.jpg`
- **tweet**: Sat @newhopechurchtv fam 20+/- homes cleared &amp; 60k meals prep'd 4 #Harvey affected ppl! #texasstrong #JesusStrong https://t.co/RuRmZMzWzX
- **tokens**: `sat <user> fam <num> homes cleared 60k meals prep'd <num> <hashtag> harvey affected ppl ! <hashtag> texasstrong <hashtag> jesusstrong <url>`
- **gold**: **rescue_volunteering_or_donation_effort**

| model (seed) | prediction | correct | p(affected_individuals) | p(infrastructure_and_utility_damage) | p(rescue_volunteering_or_donation_effort) | p(other_relevant_information) | p(not_humanitarian) |
|---|---|---|---|---|---|---|---|
| text_cnn (2) | rescue_volunteering_or_donation_effort | ✓ | 0.008 | 0.030 | 0.727 | 0.015 | 0.221 |
| image_mlp (0) | not_humanitarian | ✗ | 0.004 | 0.019 | 0.013 | 0.019 | 0.945 |
| fusion_cnn (0) | not_humanitarian | ✗ | 0.000 | 0.002 | 0.006 | 0.006 | 0.986 |
| fusion_cnn_wce (0) | not_humanitarian | ✗ | 0.000 | 0.000 | 0.009 | 0.004 | 0.987 |

### Misclassified by fusion_cnn #4

- **tweet_id** `910771942067785728` · **image_id** `910771942067785728_0` · event `mexico_earthquake`
- **image path**: `data_image/mexico_earthquake/21_9_2017/910771942067785728_0.jpg`
- **tweet**: Denver7 journalist recounts Mexico earthquake first-hand; fund set up for Denver's ... - https://t.co/ii6fNGYKAe https://t.co/26FNS4b8Dd
- **tokens**: `denver7 journalist recounts mexico earthquake first hand fund set up for denver's <url> <url>`
- **gold**: **other_relevant_information**

| model (seed) | prediction | correct | p(affected_individuals) | p(infrastructure_and_utility_damage) | p(rescue_volunteering_or_donation_effort) | p(other_relevant_information) | p(not_humanitarian) |
|---|---|---|---|---|---|---|---|
| text_cnn (2) | rescue_volunteering_or_donation_effort | ✗ | 0.054 | 0.021 | 0.892 | 0.009 | 0.024 |
| image_mlp (0) | not_humanitarian | ✗ | 0.001 | 0.001 | 0.026 | 0.010 | 0.961 |
| fusion_cnn (0) | not_humanitarian | ✗ | 0.000 | 0.000 | 0.021 | 0.001 | 0.977 |
| fusion_cnn_wce (0) | not_humanitarian | ✗ | 0.000 | 0.000 | 0.093 | 0.001 | 0.905 |

### Misclassified by fusion_cnn #5

- **tweet_id** `906551249121812485` · **image_id** `906551249121812485_0` · event `hurricane_harvey`
- **image path**: `data_image/hurricane_harvey/9_9_2017/906551249121812485_0.jpg`
- **tweet**: Tornado Watch for most of south Florida until 12AM Sept 10th https://t.co/jsC3W71b1h
- **tokens**: `tornado watch for most of south florida until 12am sept 10th <url>`
- **gold**: **not_humanitarian**

| model (seed) | prediction | correct | p(affected_individuals) | p(infrastructure_and_utility_damage) | p(rescue_volunteering_or_donation_effort) | p(other_relevant_information) | p(not_humanitarian) |
|---|---|---|---|---|---|---|---|
| text_cnn (2) | other_relevant_information | ✗ | 0.000 | 0.000 | 0.000 | 0.997 | 0.002 |
| image_mlp (0) | other_relevant_information | ✗ | 0.002 | 0.022 | 0.013 | 0.683 | 0.280 |
| fusion_cnn (0) | other_relevant_information | ✗ | 0.000 | 0.002 | 0.000 | 0.959 | 0.039 |
| fusion_cnn_wce (0) | other_relevant_information | ✗ | 0.000 | 0.000 | 0.000 | 0.988 | 0.012 |

### Misclassified by fusion_cnn #6

- **tweet_id** `904568770982764545` · **image_id** `904568770982764545_0` · event `hurricane_harvey`
- **image path**: `data_image/hurricane_harvey/4_9_2017/904568770982764545_0.jpg`
- **tweet**: Storm Harvey flood victims face displaced alligators https://t.co/DvIeB2Jf3v https://t.co/JBTbHjmXIk
- **tokens**: `storm harvey flood victims face displaced alligators <url> <url>`
- **gold**: **affected_individuals**

| model (seed) | prediction | correct | p(affected_individuals) | p(infrastructure_and_utility_damage) | p(rescue_volunteering_or_donation_effort) | p(other_relevant_information) | p(not_humanitarian) |
|---|---|---|---|---|---|---|---|
| text_cnn (2) | rescue_volunteering_or_donation_effort | ✗ | 0.008 | 0.001 | 0.985 | 0.002 | 0.003 |
| image_mlp (0) | rescue_volunteering_or_donation_effort | ✗ | 0.175 | 0.185 | 0.424 | 0.040 | 0.176 |
| fusion_cnn (0) | rescue_volunteering_or_donation_effort | ✗ | 0.242 | 0.113 | 0.611 | 0.010 | 0.024 |
| fusion_cnn_wce (0) | rescue_volunteering_or_donation_effort | ✗ | 0.282 | 0.075 | 0.628 | 0.002 | 0.012 |

### Misclassified by fusion_cnn #7

- **tweet_id** `920407758603735040` · **image_id** `920407758603735040_0` · event `california_wildfires`
- **image path**: `data_image/california_wildfires/17_10_2017/920407758603735040_0.jpg`
- **tweet**: Amazing photo of neighborhood post-wildfire, from https://t.co/QpbhYIgSDk https://t.co/0eY6Xri4RK
- **tokens**: `amazing photo of neighborhood post wildfire from <url> <url>`
- **gold**: **infrastructure_and_utility_damage**

| model (seed) | prediction | correct | p(affected_individuals) | p(infrastructure_and_utility_damage) | p(rescue_volunteering_or_donation_effort) | p(other_relevant_information) | p(not_humanitarian) |
|---|---|---|---|---|---|---|---|
| text_cnn (2) | infrastructure_and_utility_damage | ✓ | 0.024 | 0.533 | 0.010 | 0.370 | 0.063 |
| image_mlp (0) | other_relevant_information | ✗ | 0.003 | 0.091 | 0.019 | 0.603 | 0.284 |
| fusion_cnn (0) | other_relevant_information | ✗ | 0.002 | 0.020 | 0.002 | 0.889 | 0.087 |
| fusion_cnn_wce (0) | other_relevant_information | ✗ | 0.000 | 0.000 | 0.000 | 0.971 | 0.029 |

### Misclassified by fusion_cnn #8

- **tweet_id** `921821681018200064` · **image_id** `921821681018200064_0` · event `hurricane_maria`
- **image path**: `data_image/hurricane_maria/21_10_2017/921821681018200064_0.jpg`
- **tweet**: RT @Stands: We are #Indivisible. 100% of profits benefit aid for Puerto Rico. https://t.co/PjMJwIzYLO https://t.co/akquHOES6Q
- **tokens**: `<user> we are <hashtag> indivisible <num> of profits benefit aid for puerto rico <url> <url>`
- **gold**: **rescue_volunteering_or_donation_effort**

| model (seed) | prediction | correct | p(affected_individuals) | p(infrastructure_and_utility_damage) | p(rescue_volunteering_or_donation_effort) | p(other_relevant_information) | p(not_humanitarian) |
|---|---|---|---|---|---|---|---|
| text_cnn (2) | rescue_volunteering_or_donation_effort | ✓ | 0.000 | 0.000 | 0.984 | 0.000 | 0.015 |
| image_mlp (0) | not_humanitarian | ✗ | 0.006 | 0.002 | 0.093 | 0.027 | 0.872 |
| fusion_cnn (0) | not_humanitarian | ✗ | 0.000 | 0.000 | 0.034 | 0.001 | 0.965 |
| fusion_cnn_wce (0) | not_humanitarian | ✗ | 0.000 | 0.000 | 0.183 | 0.001 | 0.816 |

## Misclassified by fusion_cnn_wce

Same selection rule for the class-weighted model.

### Misclassified by fusion_cnn_wce #1

- **tweet_id** `905221184819781632` · **image_id** `905221184819781632_1` · event `hurricane_harvey`
- **image path**: `data_image/hurricane_harvey/6_9_2017/905221184819781632_1.jpg`
- **tweet**: Hope was just 10 days old when her family was rescued following #Harvey. (Photo by Noelle Mills) https://t.co/PTU3hHEWl2
- **tokens**: `hope was just <num> days old when her family was rescued following <hashtag> harvey photo by noelle mills <url>`
- **gold**: **affected_individuals**

| model (seed) | prediction | correct | p(affected_individuals) | p(infrastructure_and_utility_damage) | p(rescue_volunteering_or_donation_effort) | p(other_relevant_information) | p(not_humanitarian) |
|---|---|---|---|---|---|---|---|
| text_cnn (2) | not_humanitarian | ✗ | 0.040 | 0.032 | 0.334 | 0.020 | 0.574 |
| image_mlp (0) | infrastructure_and_utility_damage | ✗ | 0.129 | 0.328 | 0.280 | 0.013 | 0.250 |
| fusion_cnn (0) | infrastructure_and_utility_damage | ✗ | 0.237 | 0.352 | 0.107 | 0.006 | 0.299 |
| fusion_cnn_wce (0) | infrastructure_and_utility_damage | ✗ | 0.022 | 0.639 | 0.086 | 0.004 | 0.248 |

### Misclassified by fusion_cnn_wce #2

- **tweet_id** `921560430803382272` · **image_id** `921560430803382272_0` · event `hurricane_maria`
- **image path**: `data_image/hurricane_maria/21_10_2017/921560430803382272_0.jpg`
- **tweet**: â€˜Shrinking, shrinking, shrinkingâ€™: Puerto Rico faces a demographicÂ disaster https://t.co/2lDVxoymCV https://t.co/ClqsekF4XX
- **tokens**: `â shrinking shrinking shrinkingâ puerto rico faces a demographicâ disaster <url> <url>`
- **gold**: **infrastructure_and_utility_damage**

| model (seed) | prediction | correct | p(affected_individuals) | p(infrastructure_and_utility_damage) | p(rescue_volunteering_or_donation_effort) | p(other_relevant_information) | p(not_humanitarian) |
|---|---|---|---|---|---|---|---|
| text_cnn (2) | not_humanitarian | ✗ | 0.000 | 0.000 | 0.000 | 0.002 | 0.998 |
| image_mlp (0) | not_humanitarian | ✗ | 0.008 | 0.326 | 0.034 | 0.139 | 0.493 |
| fusion_cnn (0) | not_humanitarian | ✗ | 0.000 | 0.002 | 0.003 | 0.005 | 0.990 |
| fusion_cnn_wce (0) | not_humanitarian | ✗ | 0.001 | 0.020 | 0.001 | 0.006 | 0.972 |

### Misclassified by fusion_cnn_wce #3

- **tweet_id** `906875861521006592` · **image_id** `906875861521006592_0` · event `hurricane_harvey`
- **image path**: `data_image/hurricane_harvey/10_9_2017/906875861521006592_0.jpg`
- **tweet**: Sat @newhopechurchtv fam 20+/- homes cleared &amp; 60k meals prep'd 4 #Harvey affected ppl! #texasstrong #JesusStrong https://t.co/RuRmZMzWzX
- **tokens**: `sat <user> fam <num> homes cleared 60k meals prep'd <num> <hashtag> harvey affected ppl ! <hashtag> texasstrong <hashtag> jesusstrong <url>`
- **gold**: **rescue_volunteering_or_donation_effort**

| model (seed) | prediction | correct | p(affected_individuals) | p(infrastructure_and_utility_damage) | p(rescue_volunteering_or_donation_effort) | p(other_relevant_information) | p(not_humanitarian) |
|---|---|---|---|---|---|---|---|
| text_cnn (2) | rescue_volunteering_or_donation_effort | ✓ | 0.008 | 0.030 | 0.727 | 0.015 | 0.221 |
| image_mlp (0) | not_humanitarian | ✗ | 0.004 | 0.019 | 0.013 | 0.019 | 0.945 |
| fusion_cnn (0) | not_humanitarian | ✗ | 0.000 | 0.002 | 0.006 | 0.006 | 0.986 |
| fusion_cnn_wce (0) | not_humanitarian | ✗ | 0.000 | 0.000 | 0.009 | 0.004 | 0.987 |

### Misclassified by fusion_cnn_wce #4

- **tweet_id** `908271399545925633` · **image_id** `908271399545925633_0` · event `hurricane_harvey`
- **image path**: `data_image/hurricane_harvey/14_9_2017/908271399545925633_0.jpg`
- **tweet**: Satellite images show Harvey's impact on Texas towns @CNNI https://t.co/gWeA0hE8mj https://t.co/JHNv4zAt8s
- **tokens**: `satellite images show harvey's impact on texas towns <user> <url> <url>`
- **gold**: **other_relevant_information**

| model (seed) | prediction | correct | p(affected_individuals) | p(infrastructure_and_utility_damage) | p(rescue_volunteering_or_donation_effort) | p(other_relevant_information) | p(not_humanitarian) |
|---|---|---|---|---|---|---|---|
| text_cnn (2) | other_relevant_information | ✓ | 0.000 | 0.004 | 0.000 | 0.985 | 0.011 |
| image_mlp (0) | infrastructure_and_utility_damage | ✗ | 0.013 | 0.806 | 0.042 | 0.030 | 0.108 |
| fusion_cnn (0) | infrastructure_and_utility_damage | ✗ | 0.010 | 0.894 | 0.014 | 0.018 | 0.063 |
| fusion_cnn_wce (0) | infrastructure_and_utility_damage | ✗ | 0.000 | 0.985 | 0.000 | 0.005 | 0.010 |

## Fixed by weighting

fusion_cnn wrong, fusion_cnn_wce right (first 2 by row order).

### Fixed by weighting #1

- **tweet_id** `904545370549694464` · **image_id** `904545370549694464_0` · event `hurricane_harvey`
- **image path**: `data_image/hurricane_harvey/4_9_2017/904545370549694464_0.png`
- **tweet**: Harvey forces National Weather Service to add new color to its rainfall map https://t.co/pr7qt2whkq https://t.co/SUa4e0KmK8
- **tokens**: `harvey forces national weather service to add new color to its rainfall map <url> <url>`
- **gold**: **other_relevant_information**

| model (seed) | prediction | correct | p(affected_individuals) | p(infrastructure_and_utility_damage) | p(rescue_volunteering_or_donation_effort) | p(other_relevant_information) | p(not_humanitarian) |
|---|---|---|---|---|---|---|---|
| text_cnn (2) | other_relevant_information | ✓ | 0.000 | 0.000 | 0.000 | 0.996 | 0.004 |
| image_mlp (0) | other_relevant_information | ✓ | 0.003 | 0.008 | 0.013 | 0.542 | 0.433 |
| fusion_cnn (0) | not_humanitarian | ✗ | 0.002 | 0.000 | 0.040 | 0.198 | 0.759 |
| fusion_cnn_wce (0) | other_relevant_information | ✓ | 0.000 | 0.000 | 0.019 | 0.565 | 0.416 |

### Fixed by weighting #2

- **tweet_id** `911697447822462978` · **image_id** `911697447822462978_0` · event `mexico_earthquake`
- **image path**: `data_image/mexico_earthquake/23_9_2017/911697447822462978_0.jpg`
- **tweet**: Breaking News: Second Earthquake Rattles Central Mexico in 4 Days. #Breakingâ€¦ https://t.co/1MxS2s7l8P https://t.co/6kGnyFcTJB
- **tokens**: `breaking news second earthquake rattles central mexico in <num> days <hashtag> breakingâ <url> <url>`
- **gold**: **other_relevant_information**

| model (seed) | prediction | correct | p(affected_individuals) | p(infrastructure_and_utility_damage) | p(rescue_volunteering_or_donation_effort) | p(other_relevant_information) | p(not_humanitarian) |
|---|---|---|---|---|---|---|---|
| text_cnn (2) | other_relevant_information | ✓ | 0.062 | 0.073 | 0.055 | 0.515 | 0.294 |
| image_mlp (0) | rescue_volunteering_or_donation_effort | ✗ | 0.016 | 0.017 | 0.385 | 0.309 | 0.272 |
| fusion_cnn (0) | not_humanitarian | ✗ | 0.008 | 0.007 | 0.272 | 0.316 | 0.396 |
| fusion_cnn_wce (0) | other_relevant_information | ✓ | 0.000 | 0.001 | 0.279 | 0.430 | 0.290 |

## Broken by weighting

fusion_cnn right, fusion_cnn_wce wrong (first 2 by row order).

### Broken by weighting #1

- **tweet_id** `919611571583713280` · **image_id** `919611571583713280_0` · event `california_wildfires`
- **image path**: `data_image/california_wildfires/15_10_2017/919611571583713280_0.jpg`
- **tweet**: Are California forest fire memes worth investing in? https://t.co/zUex5lVuJU
- **tokens**: `are california forest fire memes worth investing in ? <url>`
- **gold**: **not_humanitarian**

| model (seed) | prediction | correct | p(affected_individuals) | p(infrastructure_and_utility_damage) | p(rescue_volunteering_or_donation_effort) | p(other_relevant_information) | p(not_humanitarian) |
|---|---|---|---|---|---|---|---|
| text_cnn (2) | other_relevant_information | ✗ | 0.150 | 0.288 | 0.096 | 0.304 | 0.161 |
| image_mlp (0) | not_humanitarian | ✓ | 0.005 | 0.004 | 0.053 | 0.085 | 0.855 |
| fusion_cnn (0) | not_humanitarian | ✓ | 0.006 | 0.005 | 0.126 | 0.077 | 0.787 |
| fusion_cnn_wce (0) | other_relevant_information | ✗ | 0.001 | 0.001 | 0.202 | 0.464 | 0.331 |

### Broken by weighting #2

- **tweet_id** `907794445063598081` · **image_id** `907794445063598081_0` · event `hurricane_harvey`
- **image path**: `data_image/hurricane_harvey/13_9_2017/907794445063598081_0.jpg`
- **tweet**: @realDonaldTrump grabbing Hurricane Harvey by the pussy. #FakeNews CAN'T keep ignoring this heroism! https://t.co/dSHiEK4cLs
- **tokens**: `<user> grabbing hurricane harvey by the pussy <hashtag> fakenews can't keep ignoring this heroism ! <url>`
- **gold**: **not_humanitarian**

| model (seed) | prediction | correct | p(affected_individuals) | p(infrastructure_and_utility_damage) | p(rescue_volunteering_or_donation_effort) | p(other_relevant_information) | p(not_humanitarian) |
|---|---|---|---|---|---|---|---|
| text_cnn (2) | other_relevant_information | ✗ | 0.023 | 0.169 | 0.016 | 0.532 | 0.261 |
| image_mlp (0) | rescue_volunteering_or_donation_effort | ✗ | 0.044 | 0.064 | 0.557 | 0.011 | 0.324 |
| fusion_cnn (0) | not_humanitarian | ✓ | 0.064 | 0.042 | 0.310 | 0.029 | 0.555 |
| fusion_cnn_wce (0) | rescue_volunteering_or_donation_effort | ✗ | 0.024 | 0.013 | 0.699 | 0.015 | 0.249 |
