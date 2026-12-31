# Firma Silica — replication materials

The paper compares forecasts of corporate tax liabilities in Romania over 2018–2026. Amounts in Table 7 are absolute errors in million lei. All ten forecasts use information from accounts through year t−2 to predict registration. The tax bills use the accounts of year t−1.

## Reproduce the reported comparisons

Run the following commands in an extracted working copy with Python 3.11 or later. They read aggregate files only and write the corresponding CSV, LaTeX and plot files inside this copy. The first command uses only the Python standard library. The second uses the packages in requirements.txt.

    python3 verify.py --annual-only
    python3 verify.py --figures

1. FS_ErrorsByYear computes nine annual errors and a mean for each of ten forecasts. errors_by_year.csv retains six decimals. table_7.csv uses the rounding in the paper. We order methods by their unrounded mean. The error of the average uses the mean of the two registration probabilities for each firm. The comparator is the matched historical forecast. In the mechanical rule an unknown prior regime counts as microenterprise. From 2023 a firm stays in its regime when the accounts give no employee count.
2. The check compares all 100 displayed cells to Table 7. It also checks the 30 error entries for regression, boosting and the mechanical rule in Tables C.1 and H.2 (last specification).
3. The second command checks the numerical content of Tables 8–10, 12, 14, G.1–G.3, H.5, H.13 and J.2 against the outputs of FS_Inference, FS_Decomposition and FS_Reforms. In G.1, the last two percentile confidence intervals use the paired limits for the equal weights in I.4 divided by nine. For 2024 the note to J.2 gives the two-step confidence intervals from FS_Inference/two_step_all.csv. The brackets in the table give percentile confidence intervals. Figure J.1 reports percentile confidence intervals.
4. FS_Figures redraws Figures 2, F.1 and J.1. The two diagrams are in the LaTeX sources. Figure 4 consists of screenshots of the simulator.

## Sensitivity and the choice of models

Both commands reproduce Table I.5 from annual signed errors and stored simulation results in [FS_Selection](quantlets/FS_Selection/README.md). To repeat the million joint draws, run python3 quantlets/FS_Selection/rerun.py from the package root. For the separate simultaneous confidence interval comparing the fixed pair with the single model, run python3 quantlets/FS_Selection/contrast.py. The selection display in the simulator continues to illustrate the comparisons in Table I.4.

Both commands also reproduce Table H.16 from 54 annual aggregates in [FS_Reassignment](quantlets/FS_Reassignment/README.md). The six forecasts use the same random permutations. The linked note explains the two earlier series and why the omission ranges and permutation percentiles do not give confidence intervals.

Both commands run [FS_Sensitivity](quantlets/FS_Sensitivity/README.md). They check the additional rows of B.2, H.1, H.14, H.15, I.4 and J.1 and the two-step confidence intervals added to H.9. The final columns of Table 10 give the ranges for each component and the absolute error across all nine single-year omissions. FS_Decomposition writes the corresponding eight-year means to decomposition_omissions.csv. The source files include the reported model cut-offs and the publication dates of the register files. Selecting models on earlier forecast errors is still a retrospective exercise. The full comparison in Table 9 covers five individual models and ten equal averages. Its joint confidence intervals do not apply to the model selection rules.

## Scope of the files

The index.csv file maps all 47 numbered tables and six figures to their source extracts in FS_Results and related Quantlets. Extracts preserve the displayed numbers and notes. Other Quantlets include additional comparisons and other specifications. Every forecast of registration in the package uses accounts through year t−2. For Table 7 use FS_ErrorsByYear. Period totals in input files must be divided by the number of years where the paper reports annual means.

The simulator folder contains a static application and aggregate inputs. Serve this folder locally with python3 -m http.server 8000 --bind 127.0.0.1 and open http://127.0.0.1:8000/. The accuracy view starts with the ten comparable forecasts. The broader comparisons follow separately.

FS_FirmPanel, FS_DirectPipeline, FS_LegalParameters and FS_Simulator document the underlying research workflow. These scripts need separate local inputs or model access. The verification commands above do not execute them. We include neither credentials nor individual records, completed prompts or individual model responses. Combining the accounts with registration histories could identify firms. The annual public files are described in Section 4. The prompts and model settings are in Appendices D and G. Fresh model responses can differ.

## Tables and figures

| Item | Caption | Related Quantlet |
|---|---|---|
| [Table 1](quantlets/FS_Results/Table_1.tex) | Changes in the microenterprise regime, 2017–2026 | [FS_LegalParameters](quantlets/FS_LegalParameters/) |
| [Figure 1](quantlets/FS_Results/Figure_1.tex) | The choices of a microenterprise from 2023 | [FS_LegalParameters](quantlets/FS_LegalParameters/) |
| [Table 2](quantlets/FS_Results/Table_2.tex) | Data sources | [FS_FirmPanel](quantlets/FS_FirmPanel/) |
| [Table 3](quantlets/FS_Results/Table_3.tex) | Firms and tax status in selected reform years | [FS_Descriptives](quantlets/FS_Descriptives/) |
| [Table 4](quantlets/FS_Results/Table_4.tex) | Annual sampling frames and coverage of the tax liability forecasts | [FS_Descriptives](quantlets/FS_Descriptives/) |
| [Table 5](quantlets/FS_Results/Table_5.tex) | Information used to forecast tax registration in year t | [FS_DirectPipeline](quantlets/FS_DirectPipeline/) |
| [Table 6](quantlets/FS_Results/Table_6.tex) | Mean annual error in combined tax liability, 2018–2026 | [FS_LanguageModels](quantlets/FS_LanguageModels/) |
| [Table 7](quantlets/FS_Results/Table_7.tex) | Absolute error in combined tax liability by year and forecast | [FS_ErrorsByYear](quantlets/FS_ErrorsByYear/) |
| [Table 8](quantlets/FS_Results/Table_8.tex) | Gain of each language model over the matched historical forecast by kind of year | [FS_Inference](quantlets/FS_Inference/) |
| [Table 9](quantlets/FS_Results/Table_9.tex) | The five language models and their ten averages of two in the years with a change of rules | [FS_Inference](quantlets/FS_Inference/) |
| [Figure 2](quantlets/FS_Results/Figure_2.tex) | Mean annual errors and the years in which Claude Haiku 5.5 gains | [FS_Figures](quantlets/FS_Figures/) |
| [Table 10](quantlets/FS_Results/Table_10.tex) | Number and allocation components of the error in combined tax liability | [FS_Decomposition](quantlets/FS_Decomposition/) |
| [Table 11](quantlets/FS_Results/Table_11.tex) | How group errors contribute to the gain in combined tax liability | [FS_Offsetting](quantlets/FS_Offsetting/) |
| [Table 12](quantlets/FS_Results/Table_12.tex) | Mean annual error by quantity forecast, 2018–2026 | [FS_Inference](quantlets/FS_Inference/) |
| [Figure 3](quantlets/FS_Results/Figure_3.tex) | How Firma Silica compares two sets of rules and checks the enacted forecast | [FS_Simulator](quantlets/FS_Simulator/) |
| [Table 13](quantlets/FS_Results/Table_13.tex) | The 2024 rate change on the accounts of 946,303 firms | [FS_TwoSchedules2024](quantlets/FS_TwoSchedules2024/) |
| [Figure 4](quantlets/FS_Results/Figure_4.tex) | Checking the 2024 forecast in Firma Silica | [FS_Simulator](quantlets/FS_Simulator/) |
| [Table 14](quantlets/FS_Results/Table_14.tex) | Simulated changes in combined tax liability on the panel | [FS_Reforms](quantlets/FS_Reforms/) |
| [Table A.1](quantlets/FS_Results/Table_A.1.tex) | Microenterprise tax on the panel, cash receipts and the original budget | [FS_Collections](quantlets/FS_Collections/) |
| [Table B.1](quantlets/FS_Results/Table_B.1.tex) | Offsetting across five groups of firms and the sum of absolute group errors | [FS_Offsetting](quantlets/FS_Offsetting/) |
| [Table B.2](quantlets/FS_Results/Table_B.2.tex) | Sensitivity of the gains in combined liability to the years included | [FS_Sensitivity](quantlets/FS_Sensitivity/) |
| [Table B.3](quantlets/FS_Results/Table_B.3.tex) | Microenterprise tax alone | [FS_MicroLine](quantlets/FS_MicroLine/) |
| [Table C.1](quantlets/FS_Results/Table_C.1.tex) | Logistic regression and gradient boosting by year | [FS_AccountsVintage](quantlets/FS_AccountsVintage/) |
| [Table E.1](quantlets/FS_Results/Table_E.1.tex) | Microenterprise regime by year of revenue, 2014–2026 | [FS_LegalParameters](quantlets/FS_LegalParameters/) |
| [Figure F.1](quantlets/FS_Results/Figure_F.1.tex) | Reported revenue around the microenterprise eligibility ceiling, 2014–2025 | [FS_Figures](quantlets/FS_Figures/) |
| [Table G.1](quantlets/FS_Results/Table_G.1.tex) | Percentile and two-step confidence intervals for gains in combined tax liability | [FS_Inference](quantlets/FS_Inference/) |
| [Table G.2](quantlets/FS_Results/Table_G.2.tex) | Gain in the years with a change of rules less gain in the years without | [FS_Inference](quantlets/FS_Inference/) |
| [Table G.3](quantlets/FS_Results/Table_G.3.tex) | Lowest simulated coverage of the 95% confidence intervals for a gain | [FS_Inference](quantlets/FS_Inference/) |
| [Table H.1](quantlets/FS_Results/Table_H.1.tex) | When the rules and the tax registrations became public | [FS_Sensitivity](quantlets/FS_Sensitivity/) |
| [Table H.2](quantlets/FS_Results/Table_H.2.tex) | The mechanical rule in the nine panel years | [FS_MechanicalLaw](quantlets/FS_MechanicalLaw/) |
| [Table H.3](quantlets/FS_Results/Table_H.3.tex) | Exposure to a change of rules and the exposure rule | [FS_ExposureRule](quantlets/FS_ExposureRule/) |
| [Table H.4](quantlets/FS_Results/Table_H.4.tex) | Exits from the microenterprise regime and absolute forecast errors | [FS_DirectAllYears](quantlets/FS_DirectAllYears/) |
| [Table H.5](quantlets/FS_Results/Table_H.5.tex) | Simulated changes in each tax | [FS_Reforms](quantlets/FS_Reforms/) |
| [Table H.6](quantlets/FS_Results/Table_H.6.tex) | Combined tax liability forecasts for GPT-6 Sol and Claude Haiku 5.5 | [FS_LanguageModels](quantlets/FS_LanguageModels/) |
| [Table H.7](quantlets/FS_Results/Table_H.7.tex) | Microenterprise tax alone and Brier scores for GPT-6 Sol, Claude Haiku 5.5 and the matched historical forecast | [FS_LanguageModels](quantlets/FS_LanguageModels/) |
| [Table H.8](quantlets/FS_Results/Table_H.8.tex) | Combined tax liability forecasts for Qwen 4 and Claude Haiku 5.5 | [FS_LanguageModels](quantlets/FS_LanguageModels/) |
| [Table H.9](quantlets/FS_Results/Table_H.9.tex) | Combined tax liability forecasts for gpt-oss-120b and Claude Haiku 5.5 | [FS_LanguageModels](quantlets/FS_LanguageModels/) |
| [Table H.10](quantlets/FS_Results/Table_H.10.tex) | Qwen 4 with and without reasoning on a subsample of 1,280 firms a year | [FS_LanguageModels](quantlets/FS_LanguageModels/) |
| [Table H.11](quantlets/FS_Results/Table_H.11.tex) | gpt-oss-120b with high and low reasoning on a subsample of 1,280 firms a year | [FS_LanguageModels](quantlets/FS_LanguageModels/) |
| [Table H.12](quantlets/FS_Results/Table_H.12.tex) | Combined tax liability forecasts for Nemotron 3.5 and Claude Haiku 5.5 | [FS_LanguageModels](quantlets/FS_LanguageModels/) |
| [Table H.13](quantlets/FS_Results/Table_H.13.tex) | Number and allocation components by year | [FS_Decomposition](quantlets/FS_Decomposition/) |
| [Table H.14](quantlets/FS_Results/Table_H.14.tex) | Absolute error in combined tax after reassigning Claude Haiku 5.5's probabilities | [FS_Sensitivity](quantlets/FS_Sensitivity/) |
| [Table H.15](quantlets/FS_Results/Table_H.15.tex) | Absolute error in combined tax after reassigning GPT-6 Sol's probabilities | [FS_Sensitivity](quantlets/FS_Sensitivity/) |
| [Table H.16](quantlets/FS_Results/Table_H.16.tex) | Reassigning the probabilities of the five models and the matched historical forecast | [FS_Reassignment](quantlets/FS_Reassignment/) |
| [Table I.1](quantlets/FS_Results/Table_I.1.tex) | Absolute errors of the four historical forecasts and of Claude Haiku 5.5 | [FS_LawVersions](quantlets/FS_LawVersions/) |
| [Table I.2](quantlets/FS_Results/Table_I.2.tex) | Gain of Claude Haiku 5.5 over each historical forecast, by period | [FS_LawVersions](quantlets/FS_LawVersions/) |
| [Table I.3](quantlets/FS_Results/Table_I.3.tex) | Minimum mean annual errors with weights chosen in hindsight | [FS_HindsightWeights](quantlets/FS_HindsightWeights/) |
| [Table I.4](quantlets/FS_Results/Table_I.4.tex) | Choosing the models and the weights for the forecast of combined liability | [FS_Sensitivity](quantlets/FS_Sensitivity/) |
| [Table I.5](quantlets/FS_Results/Table_I.5.tex) | Choosing a forecast on earlier errors and evaluating it in 2023--2026 | [FS_Selection](quantlets/FS_Selection/)
| [Table J.1](quantlets/FS_Results/Table_J.1.tex) | Exposure to a change of rules and gains in combined tax liability | [FS_Sensitivity](quantlets/FS_Sensitivity/) |
| [Table J.2](quantlets/FS_Results/Table_J.2.tex) | Annual gain of each language model over the matched historical forecast | [FS_Reforms](quantlets/FS_Reforms/) |
| [Figure J.1](quantlets/FS_Results/Figure_J.1.tex) | Gain of each language model over the matched historical forecast | [FS_Figures](quantlets/FS_Figures/) |
| [Table J.3](quantlets/FS_Results/Table_J.3.tex) | Signed errors by tax in 2024 and 2025 | [FS_Direct2024_2025](quantlets/FS_Direct2024_2025/) |
