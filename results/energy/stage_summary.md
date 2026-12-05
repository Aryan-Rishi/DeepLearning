| Stage | Runs | Runtime (min) | Energy (kWh) | Emissions (kgCO₂e) | Share |
|---|---|---|---|---|---|
| Development (debug, smoke tests, exploratory, failed) | 2 | 0.5 | 0.000371 (0.000207–0.000627) | 0.0000556 (0.0000207–0.000157) | 1.4% |
| Data preparation & feature extraction | 2 | 6.2 | 0.0135 (0.00578–0.0288) | 0.00500 (0.000578–0.0201) | 51.4% |
| Final training (Parts A and B) | 27 | 3.8 | 0.00390 (0.00172–0.0110) | 0.00144 (0.000172–0.00772) | 14.8% |
| Evaluation (Parts A and B: prediction, metrics, saving) | 29 | 2.2 | 0.00177 (0.000840–0.00507) | 0.000655 (0.0000840–0.00355) | 6.7% |
| Part C extension (training, tuning and evaluation) | 24 | 6.5 | 0.00629 (0.00281–0.0178) | 0.00233 (0.000281–0.0125) | 23.9% |
| Artefact production (aggregation, tables, figures, reports) | 1 | 0.5 | 0.000271 (0.000116–0.000794) | 0.000100 (0.0000116–0.000556) | 1.0% |
| Pipeline orchestration (idle waiting) | 1 | 10.2 | 0.000198 (0.0000993–0.000915) | 0.0000732 (0.00000993–0.000640) | 0.8% |
| Total | 59 | 29.9 | 0.0263 (0.0116–0.0650) | 0.00965 (0.00116–0.0452) | 100.0% |
