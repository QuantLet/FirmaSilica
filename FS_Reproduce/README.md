<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of Quantlet: FS_Reproduce

Published in: Firma Silica: Using AI to Forecast Corporate Tax Liabilities in Romania

Description: One program that redoes the aggregate results of the paper from firm-level data and compares them with the published files: the four historical forecasts on the sampling frame, the valuation of the two tax liabilities, the mechanical rule, logistic regression and gradient boosting, the errors, gains and intervals of every forecast, the averages of models, the reassignment, the five groups and the firms affected by the change of rules. Its first lines give the layout of the firm-level tables it reads. Run on the firm-level data of the paper it reproduces the thirteen aggregate files kept in the folder. The firm-level data are not distributed; the program of the folder runs the same code from end to end on invented tables drawn from a random number generator. The program needs scikit-learn.

Keywords: 
- large language models
- tax microsimulation
- corporate tax
- fiscal forecasting
- microenterprise regime
- Romania

Author: Daniel Traian Pele, Miruna Mazurencu-Marinescu-Pele, Antoaneta Amza, Andrew Bulata

Submitted: 26 December 2026, Daniel Traian Pele

Datafile: 
- t2_gains_20261225.csv
- t2_years_20261225.csv
- law_variants_20261214.csv
- haiku_allyears_20261212.csv
- mechanical_t2_20261215.csv
- info_t2_20261214.csv
- combine_20261219.csv
- sol_exposure_rule_20261221.csv
- offsetting_law_versions_20261214.csv
- sol_groups_20261221.csv
- sol_groups_20261221_annual.csv
- exposure_admitted_20261219.csv
- reassign_haiku_sol_20261219.csv
- consts.json

Output: 
- example_affected.csv
- example_gains.csv
- example_groups.csv
- example_reassignment.csv
- example_years.csv

```
