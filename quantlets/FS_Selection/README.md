# FS_Selection

Table I.5 compares four ways to select a forecast of combined tax liability. The historical comparator is tm2m_pooled throughout. All errors are in million lei. The evaluation uses the four years from 2023 to 2026. Selection starts in 2018 and ends in 2022 (fixed) or in the year before each evaluation (updated). These are retrospective rankings under an assumption of available earlier errors. They cannot establish how a model chosen before a new reform will perform.

## Reproduce the table

Run the following commands in this folder after extracting the whole package.

    python3 FS_Selection.py
    python3 rerun.py
    python3 contrast.py

The first command requires only the Python standard library. It rebuilds the rankings, choices, errors and gains, checks the two-step limits against the stored critical values and reproduces Table I.5 using the saved simulation summaries. The second requires NumPy and repeats the million draws in a temporary directory, reporting deviations from the stored results. It reads five files already in FS_Inference and FS_Sensitivity. The third uses the same inputs and random draws to repeat the paired comparison. No individual data or model calls are needed.

For a comparison of the five original CSV files at a tolerance of 1e-7 on the original numerical platform use python3 rerun.py --strict. The reference run used Python 3.13.9, NumPy 2.3.5, the default generator with seed 20261231, 1,000,000 draws and batches of 10,000. Different eigenvector signs, numerical libraries or generator versions may change the draws. Use the first command for the exact published table.

## Choices

We rank by the mean annual absolute error over the available earlier years. The five individual forecasts are gptoss, haiku, nemotron, qwen and sol. For a pair we take the absolute value after averaging the two signed errors. A positive gain is a reduction in mean absolute error relative to matched history. Ties follow alphabetical model codes, with singles before pairs.

- single selects the first individual forecast.
- top_two averages the first two individual forecasts.
- best_pair ranks all ten averages directly.
- best_of_15 ranks all five singles and all ten averages together.

## Selection and uncertainty

The 54 signed totals are for six forecasts and nine years. We use the estimated covariance of these totals from FS_Inference/covariance_exact.npz, allowing dependence across forecasts and years. Each pair is a linear combination of the individual signed errors. For each family, a 99% simultaneous band for the signed errors of all eligible forecasts and matched history in the four evaluation years uses the 99th percentile of the maximum absolute standardised deviation. We standardise by the square root of the covariance diagonal.

The construction extends FS_Inference/PROOF.md. For any deviation z, the change |a+z| minus |a| is monotone in a. The two endpoints of the band give the extremes. For a fixed forecast average the extremes over the four years, then take the smallest and largest across eligible forecasts. For annual updating take the extremes across forecasts in each year first and then average. For the gain, subtract the smallest deviation of the candidate error from the largest historical deviation for the upper extreme, and conversely for the lower. Subtract the 98th percentile of the upper extremes and the 2nd percentile of the lower extremes from the estimate. Truncate the lower bound for an absolute error at zero.

When the true signed errors belong to the band, these extremes bound the deviations for all eligible choices in each draw. The nominal error probability comprises 1% for the band and 2% in each tail. Coverage is approximate with estimated covariance, a normal approximation and simulated quantiles. The confidence intervals apply to the performance of the forecasts actually selected on the observed years. Within-rule coverage allows 5, 10, 10 and 15 fixed choices respectively or their fourth powers under updating. All-rules coverage allows all 15^4 sequences, including fixed sequences. This is conservative because some sequences may be unattainable. Coverage is separate for mean absolute error and gain. This differs from the correction in Table 9.

For the sensitivity columns we perturb all nine years jointly, rank again within each draw and evaluate the resulting choices in that draw. The middle 95% of gains describes this distribution. It has no claimed confidence coverage at ties or near zero error. Frequencies measure how often all four observed forecasts recur, not success probabilities for future reforms. Model answers and the years are held fixed.

## Comparing a fixed pair with one model

The direct difference in Table I.5 is the 2023–2026 mean annual absolute error of the best pair through 2022 less that of the best single model through 2022. A positive value favours the single model. Compute each pair's signed error before taking its absolute value. The comparison uses the unrounded errors. Its 95% confidence interval protects all 50 fixed contrasts separately from the comparisons with matched history.

Using the same joint normal draws, construct a 99% band for the 15 forecasts over four evaluation years, excluding the historical forecast. Apply the two endpoint calculations above to each forecast. Average the deviations over years for a fixed choice. For the upper extreme subtract the smallest lower deviation among the five single models from the largest upper deviation among the ten pairs. For the lower extreme subtract the largest upper deviation among the five models from the smallest lower deviation among the pairs. The original covariance preserves the dependence where a pair contains the single model. Subtract the 98th and 2nd percentiles as above. The confidence interval is conditional on the years and model answers. It does not cover future reforms. Use python3 contrast.py --strict to compare all fields on the reference platform.

## Data

- contrast.csv gives the chosen pair and single, simulation settings, critical values and direct confidence interval in million lei per year.

- summary.csv contains the eight mean errors and gains. ci_* and joint_* are the two-step limits within each rule and over all sequences. reselect_* are empirical percentiles under reselection. same_path is a fraction.
- annual.csv gives the choices and signed errors by evaluation year. through is the last year used to rank forecasts.
- ranking.csv reports the 60 earlier errors and ranks, including the ten equal averages.
- stability.csv gives frequencies for choices made at least once in a simulated year.
- critical_values.csv gives the first-step critical values and second-step corrections for the two measures separately.
