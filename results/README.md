# Results

`tables/` holds the result tables of the report as CSV files; `docs/RESULTS.md` renders them.
All values were computed from the window-level result files of the evaluation runs.

| File | Content |
|---|---|
| `main_ubfc.csv`, `main_mcd.csv` | window-level MAE of every system on every test |
| `clinical_agreement.csv` | MAE, RMSE, MAPE, Pearson r, Bland-Altman statistics and EC13 agreement per test |
| `paired_bootstrap.csv` | paired bootstrap over subjects against every model |
| `ablation.csv` | ablation of ChromaPulse, one component at a time |
| `two_faces.csv` | two-face composites (C3) |
| `online_decoding.csv` | fixed-lag decoder and forward filter |
| `realtime_cpu.csv` | end-to-end processing time on a CPU |
| `compute.csv` | parameters, operations and latency of every network |
| `configuration_choice_validation.csv` | validation results behind the choice of the ensemble size |
| `validation_vs_test_networks.csv`, `validation_vs_test_rank_correlation.csv` | validation error against test error of the trained networks |
| `error_vs_coverage.csv` | error when the windows of lowest signal quality are withheld |
| `failure_analysis.csv` | error by band of the true HR on the three hardest tests |
| `mcd_age_sex.csv` | MCD-rPPG test subjects by age band and sex |
| `video_level_mae.csv` | video-level protocol of the rPPG-Toolbox |
