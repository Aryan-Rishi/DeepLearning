# taskA: where fusion helps and fails

Split: **test**. Runs: median-validation seed of each model (text_cnn: seed 1, image_mlp: seed 0, fusion_cnn: seed 0, fusion_bilstm: seed 1).

Category counts: {'fusion_cnn': {'fusion_helps': 10, 'fusion_fails': 111}, 'fusion_bilstm': {'fusion_helps': 18, 'fusion_fails': 109}}

Correctness contingency for fusion_cnn:

| text correct | image correct | fusion correct | n |
|---|---|---|---|
| False | False | False | 62 |
| False | False | True | 10 |
| False | True | False | 41 |
| False | True | True | 134 |
| True | False | False | 49 |
| True | False | True | 111 |
| True | True | False | 21 |
| True | True | True | 1106 |


## fusion_helps (fusion_cnn)

fusion correct, text-only and image-only both wrong — 10 cases; showing up to 6, most confident first.

### fusion_helps (fusion_cnn) #1

- **tweet_id** `930033039878606848` · **image_id** `930033039878606848_0` · event `iraq_iran_earthquake`
- **image path**: `data_image/iraq_iran_earthquake/13_11_2017/930033039878606848_0.jpg`
- **tweet**: Some of the disgusting top comments on Fox News' post about the Iran earthquake that has killed over 200 people https://t.co/1WGzyUXzu2
- **tokens**: `some of the disgusting top comments on fox news post about the iran earthquake that has killed over <num> people <url>`
- **gold**: **informative**

| model (seed) | prediction | correct | p(informative) | p(not_informative) |
|---|---|---|---|---|
| text_cnn (1) | not_informative | ✗ | 0.225 | 0.775 |
| image_mlp (0) | not_informative | ✗ | 0.476 | 0.524 |
| fusion_cnn (0) | informative | ✓ | 0.681 | 0.319 |
| fusion_bilstm (1) | informative | ✓ | 0.541 | 0.459 |

### fusion_helps (fusion_cnn) #2

- **tweet_id** `909725772142784513` · **image_id** `909725772142784513_0` · event `hurricane_irma`
- **image path**: `data_image/hurricane_irma/18_9_2017/909725772142784513_0.jpg`
- **tweet**: Student asks to bring dog to class before Hurricane Irma, professor has the best response via /r/UpliftingNews… https://t.co/FWkcSFxr7i
- **tokens**: `student asks to bring dog to class before hurricane irma professor has the best response via r upliftingnews <url>`
- **gold**: **informative**

| model (seed) | prediction | correct | p(informative) | p(not_informative) |
|---|---|---|---|---|
| text_cnn (1) | not_informative | ✗ | 0.144 | 0.856 |
| image_mlp (0) | not_informative | ✗ | 0.280 | 0.720 |
| fusion_cnn (0) | informative | ✓ | 0.679 | 0.321 |
| fusion_bilstm (1) | not_informative | ✗ | 0.260 | 0.740 |

### fusion_helps (fusion_cnn) #3

- **tweet_id** `909760195240308737` · **image_id** `909760195240308737_0` · event `hurricane_irma`
- **image path**: `data_image/hurricane_irma/18_9_2017/909760195240308737_0.jpg`
- **tweet**: Insurance claims have you confused after #Irma? Start here #TampaBay #StPete #SunShinesHere https://t.co/cIabQjarV8 https://t.co/cXGC3lHQTC
- **tokens**: `insurance claims have you confused after <hashtag> irma ? start here <hashtag> tampabay <hashtag> stpete <hashtag> sunshineshere <url> <url>`
- **gold**: **not_informative**

| model (seed) | prediction | correct | p(informative) | p(not_informative) |
|---|---|---|---|---|
| text_cnn (1) | informative | ✗ | 0.606 | 0.394 |
| image_mlp (0) | informative | ✗ | 0.596 | 0.404 |
| fusion_cnn (0) | not_informative | ✓ | 0.330 | 0.670 |
| fusion_bilstm (1) | not_informative | ✓ | 0.279 | 0.721 |

### fusion_helps (fusion_cnn) #4

- **tweet_id** `916249442956832769` · **image_id** `916249442956832769_0` · event `hurricane_maria`
- **image path**: `data_image/hurricane_maria/6_10_2017/916249442956832769_0.jpg`
- **tweet**: What Many Puerto Ricans Most Want Is a Physical Object Writing https://t.co/E7bBBaoXql https://t.co/NUNzSLhU6I
- **tokens**: `what many puerto ricans most want is a physical object writing <url> <url>`
- **gold**: **not_informative**

| model (seed) | prediction | correct | p(informative) | p(not_informative) |
|---|---|---|---|---|
| text_cnn (1) | informative | ✗ | 0.877 | 0.123 |
| image_mlp (0) | informative | ✗ | 0.786 | 0.214 |
| fusion_cnn (0) | not_informative | ✓ | 0.344 | 0.656 |
| fusion_bilstm (1) | not_informative | ✓ | 0.394 | 0.606 |

### fusion_helps (fusion_cnn) #5

- **tweet_id** `921044821082607616` · **image_id** `921044821082607616_0` · event `california_wildfires`
- **image path**: `data_image/california_wildfires/19_10_2017/921044821082607616_0.jpg`
- **tweet**: The world is on fire, as Trump pours fossil fuels onto the blaze #California #Washington https://t.co/aIX1CZCDHr https://t.co/Ph2NgGypLx
- **tokens**: `the world is on fire as trump pours fossil fuels onto the blaze <hashtag> california <hashtag> washington <url> <url>`
- **gold**: **not_informative**

| model (seed) | prediction | correct | p(informative) | p(not_informative) |
|---|---|---|---|---|
| text_cnn (1) | informative | ✗ | 0.729 | 0.271 |
| image_mlp (0) | informative | ✗ | 0.619 | 0.381 |
| fusion_cnn (0) | not_informative | ✓ | 0.399 | 0.601 |
| fusion_bilstm (1) | not_informative | ✓ | 0.448 | 0.552 |

### fusion_helps (fusion_cnn) #6

- **tweet_id** `911757231602925575` · **image_id** `911757231602925575_0` · event `mexico_earthquake`
- **image path**: `data_image/mexico_earthquake/24_9_2017/911757231602925575_0.jpg`
- **tweet**: Groves woman reconnects with brother after Mexico City's deadly earthquake https://t.co/7gBph9sjRO https://t.co/7kT16h6EBj
- **tokens**: `groves woman reconnects with brother after mexico city's deadly earthquake <url> <url>`
- **gold**: **not_informative**

| model (seed) | prediction | correct | p(informative) | p(not_informative) |
|---|---|---|---|---|
| text_cnn (1) | informative | ✗ | 0.722 | 0.278 |
| image_mlp (0) | informative | ✗ | 0.541 | 0.459 |
| fusion_cnn (0) | not_informative | ✓ | 0.423 | 0.577 |
| fusion_bilstm (1) | informative | ✗ | 0.590 | 0.410 |

## fusion_fails (fusion_cnn)

fusion wrong, at least one unimodal model correct — 111 cases; showing up to 6, most confident first.

### fusion_fails (fusion_cnn) #1

- **tweet_id** `901730024750858241` · **image_id** `901730024750858241_0` · event `hurricane_harvey`
- **image path**: `data_image/hurricane_harvey/27_8_2017/901730024750858241_0.jpg`
- **tweet**: Harvey claims second fatality as floodwaters rise https://t.co/ltiq0xXx6k #topNews https://t.co/PfyMal8dKn
- **tokens**: `harvey claims second fatality as floodwaters rise <url> <hashtag> topnews <url>`
- **gold**: **informative**

| model (seed) | prediction | correct | p(informative) | p(not_informative) |
|---|---|---|---|---|
| text_cnn (1) | informative | ✓ | 0.999 | 0.001 |
| image_mlp (0) | informative | ✓ | 0.820 | 0.180 |
| fusion_cnn (0) | not_informative | ✗ | 0.416 | 0.584 |
| fusion_bilstm (1) | informative | ✓ | 0.667 | 0.333 |

### fusion_fails (fusion_cnn) #2

- **tweet_id** `905570858294329344` · **image_id** `905570858294329344_0` · event `hurricane_harvey`
- **image path**: `data_image/hurricane_harvey/6_9_2017/905570858294329344_0.jpg`
- **tweet**: Eagle Ford shale production slowly comes back online post-Harvey https://t.co/JTO647mjlX https://t.co/ZrgVzHmcLT
- **tokens**: `eagle ford shale production slowly comes back online post harvey <url> <url>`
- **gold**: **not_informative**

| model (seed) | prediction | correct | p(informative) | p(not_informative) |
|---|---|---|---|---|
| text_cnn (1) | not_informative | ✓ | 0.003 | 0.997 |
| image_mlp (0) | informative | ✗ | 0.785 | 0.215 |
| fusion_cnn (0) | informative | ✗ | 0.540 | 0.460 |
| fusion_bilstm (1) | not_informative | ✓ | 0.408 | 0.592 |

### fusion_fails (fusion_cnn) #3

- **tweet_id** `930008792410001408` · **image_id** `930008792410001408_0` · event `iraq_iran_earthquake`
- **image path**: `data_image/iraq_iran_earthquake/13_11_2017/930008792410001408_0.jpg`
- **tweet**: Iran-Iraq earthquake: Deadly tremor hits border region - BBC News - https://t.co/XZRdpYwC2a playback is unsupport... https://t.co/x4fU5zJB1l
- **tokens**: `iran iraq earthquake deadly tremor hits border region bbc news <url> playback is unsupport <url>`
- **gold**: **informative**

| model (seed) | prediction | correct | p(informative) | p(not_informative) |
|---|---|---|---|---|
| text_cnn (1) | informative | ✓ | 0.997 | 0.003 |
| image_mlp (0) | not_informative | ✗ | 0.002 | 0.998 |
| fusion_cnn (0) | not_informative | ✗ | 0.000 | 1.000 |
| fusion_bilstm (1) | not_informative | ✗ | 0.006 | 0.994 |

### fusion_fails (fusion_cnn) #4

- **tweet_id** `916159521034301440` · **image_id** `916159521034301440_0` · event `hurricane_maria`
- **image path**: `data_image/hurricane_maria/6_10_2017/916159521034301440_0.jpg`
- **tweet**: So many people in Puerto Rico have lost everything. Entire towns and communities have lost everything. https://t.co/9dfP4HcDjq
- **tokens**: `so many people in puerto rico have lost everything entire towns and communities have lost everything <url>`
- **gold**: **informative**

| model (seed) | prediction | correct | p(informative) | p(not_informative) |
|---|---|---|---|---|
| text_cnn (1) | informative | ✓ | 0.994 | 0.006 |
| image_mlp (0) | not_informative | ✗ | 0.382 | 0.618 |
| fusion_cnn (0) | not_informative | ✗ | 0.276 | 0.724 |
| fusion_bilstm (1) | not_informative | ✗ | 0.476 | 0.524 |

### fusion_fails (fusion_cnn) #5

- **tweet_id** `910785476830875648` · **image_id** `910785476830875648_0` · event `mexico_earthquake`
- **image path**: `data_image/mexico_earthquake/21_9_2017/910785476830875648_0.jpg`
- **tweet**: Good Morning Britain, ITV - "Tuesday's earthquake in Mexico is said to have killed at least 230 people"... https://t.co/eUxBaOswgr
- **tokens**: `good morning britain itv tuesday's earthquake in mexico is said to have killed at least <num> people <url>`
- **gold**: **informative**

| model (seed) | prediction | correct | p(informative) | p(not_informative) |
|---|---|---|---|---|
| text_cnn (1) | informative | ✓ | 0.983 | 0.017 |
| image_mlp (0) | not_informative | ✗ | 0.131 | 0.869 |
| fusion_cnn (0) | not_informative | ✗ | 0.328 | 0.672 |
| fusion_bilstm (1) | not_informative | ✗ | 0.073 | 0.927 |

### fusion_fails (fusion_cnn) #6

- **tweet_id** `915287630723665932` · **image_id** `915287630723665932_0` · event `hurricane_maria`
- **image path**: `data_image/hurricane_maria/3_10_2017/915287630723665932_0.jpg`
- **tweet**: RT @GideonResnick: Reuters pic of Trump shooting paper towels into the crowd in Puerto Rico https://t.co/3nX1sQA9ZE
- **tokens**: `<user> reuters pic of trump shooting paper towels into the crowd in puerto rico <url>`
- **gold**: **not_informative**

| model (seed) | prediction | correct | p(informative) | p(not_informative) |
|---|---|---|---|---|
| text_cnn (1) | not_informative | ✓ | 0.020 | 0.980 |
| image_mlp (0) | informative | ✗ | 0.846 | 0.154 |
| fusion_cnn (0) | informative | ✗ | 0.604 | 0.396 |
| fusion_bilstm (1) | not_informative | ✓ | 0.079 | 0.921 |
