# Legal parameters — Romanian microenterprise income-tax regime, 2014–2026

*Last revised 26 Sep 2026.* This file supersedes `docs/archive_ro/parametri_legali_ro.md`. The canonical, more detailed timeline is Siminiuc (2026), `external/romania-micro-enterprise-bunching/paper/legal_timeline.md` (commit 7ebce54).

The points marked **[verified by us]** were checked against primary texts. The PDFs are in `date_firmsim/meta/legal_sources/` and the consolidated Fiscal Code is on static.anaf.ro.

## Ceilings and rates by year of revenue

| Revenue year | Ceiling (EUR) | Rates | Key conditions | Act |
|---|---|---|---|---|
| 2014–2015 | 65,000 | 3% | mandatory; ≤20% consulting/management | Law 571/2003 art. 112^1–112^6; OUG 102/2013 |
| 2016 | 100,000 | 1% / 2% / 3% (≥2 / 1 / 0 employees) | mandatory | Law 227/2015 as amended by OUG 50/2015 |
| 2017 | 500,000 (from 1 Feb 2017) | 1% (≥1 employee) / 3% | mandatory | OUG 3/2017 |
| 2018–2022 | 1,000,000 | 1% / 3% | mandatory; consulting cap abolished; opt-out (capital ≥45,000 lei and ≥2 employees) from Apr 2018 | OUG 79/2017; OUG 25/2018 |
| 2023 | 500,000 | 1% | optional; ≥1 employee; a >25% holder may be in at most 3 micros; consulting ≤20% | OG 16/2022 (Official Gazette 716, 15.07.2022) as amended by Law 370/2022 (Official Gazette 1228, 20.12.2022) |
| 2024 | 500,000, cumulated with linked enterprises | 1% ≤ EUR 60k and not in the CAEN list; 3% otherwise | one micro per >25% holder; financial statements filed on time | Law 296/2023 (rates); **OUG 115/2023** (linked firms, one-micro rule, filing condition) **[verified by us]**; OUG 31/2024 (own definition of linked enterprises) |
| 2025 | 250,000 | 1% / 3% as in 2024 | consulting cap abolished | OUG 156/2024 (Official Gazette 1334, 31.12.2024) |
| 2026 | 100,000 on **turnover** incl. linked enterprises | 1% flat | ≥1 employee (new firms: 90 days to hire) | OUG 156/2024; OUG 89/2025; OUG 8/2026 **[verified by us]** |

## Timing and conversion

- **Two tests.** Status for year *t+1* is tested on revenue of year *t* at 31 December, converted at the BNR rate of 31 Dec *t* (art. 47(1)(c)). Within year *t*, cumulated revenue is compared with the ceiling at the rate of 31 Dec *t−1* (art. 52). A firm that exceeds the ceiling during the year pays profit tax from that quarter; in 2014–2015 it was re-taxed for the whole year.
- **2022 → 2023** **[verified by us]**: Law 370/2022, art. I pt. 19, deferred OG 16/2022 pt. 4 (the EUR 500k ceiling) to "veniturile aferente anului 2023". So 2022 revenue was tested against EUR 1M for 2023 status. The ≥1-employee condition (pt. 5) was **not** deferred and was tested at 31 Dec 2022. The EUR 500k limit applied in-year during 2023.
- **2024 revenue** was tested against EUR 250k for 2025 status, and **2025 revenue** against EUR 100k for 2026 status (OUG 156/2024).

## VAT small-business exemption threshold (turnover)

| Period | Threshold | Act |
|---|---|---|
| until 31 Mar 2018 | 220,000 lei | — |
| from 1 Apr 2018 | 300,000 lei | Law 72/2018, art. III **[verified by us]** |
| from 1 Sep 2025 | 395,000 lei | OG 22/2025 |

- **2018 is a hybrid year.** Firms that passed 220,000 lei in Jan–Mar 2018 had to register for VAT; the others were tested against 300,000 lei for the whole year.
- **Correction.** Our earlier date of 1 Jan 2018, taken from secondary sources, was wrong.

## Financial statements

The micro tax has its own row in the full profit-and-loss account ("Alte impozite neprezentate la elementele de mai sus (ct. 698)", filled in "numai de către microîntreprinderi" per OMF 763/2021). **That row is not in the MoF open data**, so regime membership comes from the MoF fiscal vector (`date_firmsim/anaf/`).
