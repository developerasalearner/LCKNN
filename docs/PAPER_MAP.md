# Where each table and figure of the paper comes from

`make_paper_results.py` writes every item below into `<results folder>/paper/`.
The stored copies are in `results/LCKNN_results_final/paper/`. The source
column names the workbook sheet or record file each item is computed from;
all of them are written by `lcknn_experiments.py`.

## Main text

| Item | File in `paper/` | Source in the results folder |
|---|---|---|
| Table 1, cost of each method | (analytical, no data) | |
| Table 2, the sixteen datasets | (from the sheet directly) | `Dataset_Metadata` |
| Table 3, methods and settings | (settings, no data) | `run_manifest.json` |
| Table 4, mean accuracy by protocol | `tables/Table04_protocols.tex` | `Foldwise_Raw`, `Tuned_Foldwise_Raw` |
| Table 5, accuracy per dataset, clean, P3 | `tables/Table05_accuracy_clean.tex` | `Tuned_Foldwise_Raw` |
| Table 6, accuracy per dataset, noisy, P3 | `tables/Table06_accuracy_noisy.tex` | `Tuned_Foldwise_Raw` |
| Table 7, paired comparisons, P3 | `tables/Table07_pairwise.tex` | `Tuned_Foldwise_Raw` |
| Table 8, component ablation | `tables/Table08_ablation.tex` | `Component_Ablation` |
| Table 9, label corruption, means | `tables/Table09_labelnoise.tex` | `LabelNoise_Raw` |
| Table 10, label corruption, tests | `tables/Table10_labelnoise_tests.tex` | `LabelNoise_Raw` |
| Table 11, three predictions in detail | `tables/Table11_cases.tex` | `prediction_records/` |
| Table 12, the excluded dataset | `tables/Table12_statlog.tex` | `Statlog_Diagnostics` |
| Table 13, where each method applies | (summary of the results above) | `key_numbers.json` |
| Figure 1, flow of LCKNN | (drawn by hand) | |
| Figure 2, protocol comparison | `figures/Fig2_Protocol_Comparison.pdf` | `Foldwise_Raw`, `Tuned_Foldwise_Raw` |
| Figure 3, effect sizes | `figures/Fig3_EffectSizes_Forest.pdf` | `Tuned_Foldwise_Raw` |
| Figure 4, critical-difference diagram | `figures/Fig4_CD_P3.pdf` | `Tuned_Foldwise_Raw` |
| Figure 5, runtime | `figures/Fig5_Runtime.pdf` | `Runtime_Raw` |
| Figure 6, sensitivity to k | `figures/Fig6_Sensitivity_k.pdf` | `Sensitivity_k_Raw` |
| Figure 7, feature-noise sweep | `figures/Fig7_Noise_Sweep.pdf` | `Noise_Sweep_Raw` |
| Figure 8, the credibility signal | `figures/Fig8_Credibility_Signal.pdf` | `prediction_records/` |
| Figure 9, component ablation | `figures/Fig9_Ablation.pdf` | `Component_Ablation_Raw` |
| Figure 10, label corruption | `figures/Fig10_Label_Noise.pdf` | `LabelNoise_Raw` |
| Figure 11, adaptive exponents | `figures/Fig11_Exponents.pdf` | `Component_Contribution` |
| Figure 12, weight cap | `figures/Fig12_Weight_Cap.pdf` | `WeightCap_Raw` |

## Supplementary material

| Item | File in `paper/` | Source |
|---|---|---|
| Table S1, macro-F1 by protocol | `tables/TableS1_macroF1_means.tex` | `Foldwise_Raw`, `Tuned_Foldwise_Raw` |
| Table S2, balanced accuracy by protocol | `tables/TableS2_balanced_means.tex` | `Foldwise_Raw`, `Tuned_Foldwise_Raw` |
| Table S3, tests for all three measures | `tables/TableS3_tests_all_measures.tex` | `Tuned_Foldwise_Raw` |
| Table S4, macro-F1 per dataset, clean | `tables/TableS4_macroF1_clean.tex` | `Tuned_Foldwise_Raw` |
| Table S5, macro-F1 per dataset, noisy | `tables/TableS5_macroF1_noisy.tex` | `Tuned_Foldwise_Raw` |
| Table S6, label corruption per dataset | `tables/TableS6_labelnoise_by_dataset.tex` | `LabelNoise_Raw` |
| Table S7, signal quality per dataset | `tables/TableS7_signal_by_dataset.tex` | `prediction_records/` |
| Table S8, stability across seeds | `tables/TableS8_seed_stability.tex` | `Tuned_Foldwise_Raw` |
| Table S9, selected k | `tables/TableS9_selected_k.tex` | `Selected_k` |
| Table S10, weight cap per dataset | `tables/TableS10_weight_cap.tex` | `WeightCap_ByDataset` |
| Figure S1, scalability | `figures/FigS1_Scalability.pdf` | `Scalability` |

## Numbers quoted in the text

`paper/key_numbers.json` holds every number the text quotes: protocol means,
Friedman tests and mean ranks, every paired comparison under P1, P2 and P3
at the fold and dataset level, the credibility AUC and vote shares, the
decisions the weighting changed, label-corruption tests, runtimes, ablation
and weight-cap means, how often the cap binds, and the results on the
excluded dataset. `verify_results.py` compares 52 of them with the paper.

## Analyses beyond the paper

The workbook also holds results the paper does not tabulate: fold-level
comparisons under P1 and P2 (`Cmp_*`), dataset-level tests under P1 and P2
(`DS_*`), comparisons with the Disease dataset removed (`Excl_*`,
`ExclDS_*`), per-seed summaries, the selected gamma under P3
(`GammaTuning_*`), and per-rate label-corruption comparisons
(`LabelNoise_Cmp_*`). `figures/` and `latex_tables/` in the results folder
hold the pipeline's own diagnostic figures and P2 tables.
