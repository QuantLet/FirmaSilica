<div style="margin: 0; padding: 0; text-align: center; border: none;">
<a href="https://quantlet.com" target="_blank" style="text-decoration: none; border: none;">
<img src="https://github.com/StefanGam/test-repo/blob/main/quantlet_design.png?raw=true" alt="Header Image" width="100%" style="margin: 0; padding: 0; display: block; border: none;" />
</a>
</div>

```
Name of Quantlet: FS_FirmPanel

Published in: Firma Silica: Using AI to Forecast Corporate Tax Liabilities in Romania

Description: Code that builds the firm-level tables of the paper from public files. public_sources.py reads the financial statements and the register of taxpayers published on data.gov.ro, the exchange rate of the National Bank of Romania and the statements filed late, and writes one table of statements and one of the register. assemble.py builds from them the sampling frame of each year, the registration of the years without a complete register, the difference in tax between the two regimes, the coordinated draw of 12,800 firms a year, the accounts shown to the AI owner and the history of each firm, in the layout that reproduce.py of FS_Reproduce reads. The csv files of the folder list the public files used and the correspondence of activity codes. Run on the public files held for the paper, the two programs give the firm-level tables of the paper, identical in every column. The firm-level tables are not distributed; the program of the folder runs assemble.py from end to end on invented tables drawn from a random number generator.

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
- consts.json
- statement_files.csv
- register_files.csv
- first_release_files.csv
- activity_codes.csv
- activity_classes.csv

Output: 
- example_frame_and_sample.csv

```
