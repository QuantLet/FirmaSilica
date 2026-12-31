"""Legal parameters of the Romanian microenterprise income-tax regime, 2014–2026.

Verified against the consolidated Fiscal Code and the amending acts on static.anaf.ro
(see date_firmsim/meta/legal_parameters.md for sources and caveats).

CEILING[t]: revenue ceiling (EUR) in force during fiscal year t. It binds revenue of year t twice:
  - within-year test (art. 52 / 112^6): exceeding it moves the firm to profit tax from that quarter;
  - eligibility for t+1 (art. 47(1)(c)): revenue of t is compared with CEILING[t+1].
"""

CEILING = {  # fiscal year -> revenue ceiling, EUR
    2014: 65_000, 2015: 65_000,
    2016: 100_000,
    2017: 500_000,          # OUG 3/2017; mandatory from 1 Feb 2017
    2018: 1_000_000, 2019: 1_000_000, 2020: 1_000_000, 2021: 1_000_000, 2022: 1_000_000,  # OUG 79/2017
    2023: 500_000,          # OG 16/2022 (Official Gazette 716, 15 Jul 2022)
    2024: 500_000,          # tested cumulated with linked enterprises (OUG 115/2023, art. LIII pt. 30)
    2025: 250_000,          # OUG 156/2024 (Official Gazette 1334, 31 Dec 2024)
    2026: 100_000,          # OUG 156/2024; single 1% rate (OUG 89/2025)
}

ACT = {
    2014: "Law 571/2003 art. 112^1–112^6", 2015: "Law 571/2003 art. 112^1–112^6",
    2016: "Law 227/2015 as amended by OUG 50/2015", 2017: "OUG 3/2017",
    2018: "OUG 79/2017", 2019: "OUG 79/2017", 2020: "OUG 79/2017", 2021: "OUG 79/2017", 2022: "OUG 79/2017",
    2023: "OG 16/2022 as amended by Law 370/2022", 2024: "Law 296/2023 (rates); OUG 115/2023 (linked firms, one micro per shareholder)", 2025: "OUG 156/2024", 2026: "OUG 156/2024; OUG 89/2025 (1% flat); OUG 8/2026 (turnover base)",
}

# 1%/3% rate threshold: EUR 60,000, only in 2024 and 2025 (Law 296/2023; OUG 156/2024); repealed from 2026 (OUG 89/2025)
RATE_THRESHOLD = {2024: 60_000, 2025: 60_000}

THRESHOLDS = [60_000, 65_000, 100_000, 250_000, 500_000, 1_000_000]

# VAT small-business exemption threshold (lei, on turnover): 220,000 until 31 Mar 2018; 300,000 from 1 Apr 2018
# (Law 72/2018, Official Gazette 260/23.03.2018, art. III — verified in the primary text; 2018 is a hybrid year:
# firms passing 220,000 lei in Jan–Mar 2018 had to register, the others were tested against 300,000 for the full year);
# 395,000 from 1 Sep 2025 (OG 22/2025, Official Gazette 806/29.08.2025).
VAT_THRESHOLD_LEI = {**{y: [220_000] for y in range(2014, 2018)}, 2018: [220_000, 300_000],
                     **{y: [300_000] for y in range(2019, 2025)}, 2025: [300_000, 395_000]}

# The 31 Dec test of year-t revenue for year-(t+1) status. Differs from CEILING[t+1] once: Law 370/2022
# (Official Gazette 1228/20.12.2022, art. I pt. 19) deferred the EUR 500k ceiling to 2023 revenue, so 2022 revenue
# was tested against EUR 1M for 2023 status (the EUR 500k test announced in July 2022 by OG 16/2022 was withdrawn).
ELIGIBILITY_TEST = {**{y: CEILING[y + 1] for y in range(2014, 2026)}, 2022: 1_000_000}
ANNOUNCED_THEN_DEFERRED = {2022: 500_000}

# Future ceiling CUTS that were law or announced during revenue year y, so firms could respond to them in y
# (raises — 2015→2016, 2017→2018 — create no incentive to bunch; OUG 3/2017 and OUG 156/2024's 250k were enacted
# only at or after the end of the revenue year concerned). Values: (EUR ceiling, year of the BNR rate firms could see).
KNOWN_FUTURE_CUTS = {2022: [(500_000, 2022)],                       # OG 16/2022, Jul 2022; deferred 20 Dec 2022
                     2025: [(100_000, 2024), (100_000, 2025)]}      # OUG 156/2024 for 2026 status; legal rate = 2025


def threshold_role(threshold, year):
    """Label of a threshold for revenue of fiscal year `year`."""
    tags = []
    if CEILING.get(year) == threshold:
        tags.append("ceiling in force")
    if ELIGIBILITY_TEST.get(year) == threshold and CEILING.get(year) != threshold:
        tags.append("next-year ceiling (eligibility)")
    if ANNOUNCED_THEN_DEFERRED.get(year) == threshold:
        tags.append("announced Jul 2022, deferred Dec 2022")
    if RATE_THRESHOLD.get(year) == threshold:
        tags.append("1%/3% rate threshold")
    return "; ".join(tags) if tags else "placebo / not in force"
