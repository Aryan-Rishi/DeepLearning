| Scenario | Dataset | Runs | Energy (kWh) | Emissions (kgCO₂e) | of which fixed / data / data×runs / runs (kWh) | Compute h (GPU h) | Storage (GB) | Assumptions |
|---|---|---|---|---|---|---|---|---|
| Measured | 1× | 59 | 0.0263 (0.0116–0.0650) | 0.00965 (0.00116–0.0452) | 0.000641 / 0.0137 / 0.0107 / 0.00128 | 0.50 (0.31) | 0.0597 | actual runs |
| 10x dataset | 10× | 59 | 0.246 (0.107–0.604) | 0.0909 (0.0107–0.423) | 0.000641 / 0.137 / 0.107 / 0.00128 | 4.60 (2.84) | 0.517 | same 59 runs, same epochs (H ratio 1), same hardware |
| 100x dataset | 100× | 59 | 2.44 (1.07–6.00) | 0.903 (0.107–4.20) | 0.000641 / 1.37 / 1.07 / 0.00128 | 45.60 (28.17) | 5.09 | same 59 runs, same epochs (H ratio 1), same hardware |
| 100x + search (10 configs x 3 seeds) | 100× | 590 | 12.1 (5.35–33.2) | 4.46 (0.535–23.3) | 0.000641 / 1.37 / 10.7 / 0.0128 | 209.56 (192.13) | 5.09 | runs x10 configs x3/3 seeds on top of the data growth |
