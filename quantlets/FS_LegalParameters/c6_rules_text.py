"""Rule texts given to the C6 agents (PROTOCOL_clones.md §8.1).

For fiscal year t the agent reads the rules IN FORCE in t and the changes for t+1 that were law or officially
announced DURING t — the same information set as firmsim.clones.tasks (KNOWN_TP1): e.g. in 2022 the agent reads the
July 2022 announcement of a EUR 500k ceiling for 2023, not the December deferral; in 2024 it does not see the 250k
ceiling enacted on 31 Dec 2024. Sources: date_firmsim/meta/legal_parameters.md (verified acts).

Money is written through `money(eur)`, so the anonymised arm rescales every amount by one factor and renames the
currency; the real arm writes EUR. Rates and the structure of the rules are identical in both arms.
"""
from firmsim.clones import rules
from firmsim.clones.tasks import KNOWN_TP1
from firmsim.clones.common import FX
from firmsim.legal import CEILING

ANON_FACTOR = 2.7          # anonymised amount = EUR amount × 2.7
ANON_CURRENCY = "kora"
ANON_YEAR_OFFSET = 2008    # anonymised "Year n" = t − 2008


class Arm:
    def __init__(self, name):
        assert name in ("real", "anon")
        self.name = name

    def money(self, eur):
        if eur is None:
            return "n/a"
        if self.name == "real":
            return f"EUR {eur:,.0f}"
        return f"{eur * ANON_FACTOR:,.0f} {ANON_CURRENCY}"

    def to_eur(self, amount):
        return amount if self.name == "real" else amount / ANON_FACTOR

    def year(self, t):
        return str(t) if self.name == "real" else f"Year {t - ANON_YEAR_OFFSET}"

    @property
    def country(self):
        return "Romania" if self.name == "real" else "the country"

    @property
    def currency(self):
        return "EUR" if self.name == "real" else ANON_CURRENCY


def _rates_text(t, arm):
    if t == 2016:
        return "1% of revenue with 2 or more employees, 2% with 1 employee, 3% with no employees"
    if t <= 2022:
        return "1% of revenue with at least 1 employee, 3% with no employees"
    if t in (2024, 2025):
        return (f"1% of revenue if revenue does not exceed {arm.money(60_000)} and the firm does not carry out one of the "
                "listed activities (software, IT services, hotels and accommodation, restaurants and bars, legal "
                "services, medical and dental practices); 3% otherwise — the 3% applies to all revenue once "
                f"{arm.money(60_000)} is exceeded")
    return "1% of revenue"


def rules_in_force(t, arm):
    c = CEILING[t]
    d = rules.DIVIDEND_TAX[t]
    L = [f"TAX RULES — fiscal year {arm.year(t)}, {arm.country}.",
         f"- Standard regime: profit tax of 16% of taxable profit.",
         f"- Dividends paid to the owner are taxed at {d:.0%}.",
         f"- Microenterprise regime: tax on revenue instead of profit tax, at {_rates_text(t, arm)}."]
    if t <= 2022:
        L.append(f"- The micro regime is MANDATORY for firms whose previous-year revenue was below {arm.money(c)}"
                 + (f" (firms with at least 2 employees and share capital of at least {arm.money(9_650)} may opt out)" if t >= 2018 else "")
                 + ". Firms above it pay profit tax.")
    else:
        L.append("- The micro regime is OPTIONAL: an eligible firm may choose it or the standard profit tax.")
        L.append("- Eligibility requires at least 1 employee with an employment contract (a firm without one must hire to use the regime).")
    L.append(f"- Revenue ceiling: {arm.money(c)} per year"
             + (", counted together with linked enterprises (shareholders holding more than 25%)" if t >= 2024 else "")
             + (" — measured on turnover" if t >= 2026 else "") + ".")
    if t == 2023:
        L.append(f"- For access to the regime in {arm.year(2023)}, revenue of {arm.year(2022)} is tested against "
                 f"{arm.money(1_000_000)}; the {arm.money(500_000)} ceiling applies to revenue earned during {arm.year(2023)}.")
    if t >= 2024:
        L.append("- A shareholder holding more than 25% may own only one micro firm; financial statements must be filed on time.")
    mw_eur = rules.MIN_WAGE_LEI[t] / FX[t - 1]
    L.append(f"- Minimum gross wage: {arm.money(mw_eur)} per month; a full-time minimum-wage employee costs the firm "
             f"about {arm.money(12 * mw_eur * rules.EMPLOYER_COST)} per year (gross wage plus employer contribution).")
    L.append(f"- If revenue during the year exceeds the ceiling, the firm pays profit tax from that quarter on.")
    L.append(f"- Status for the next year depends on this year's revenue compared with next year's ceiling.")
    return "\n".join(L)


def announcements(t, arm):
    """Changes for t+1 that were law or announced during t."""
    nxt = KNOWN_TP1[t]
    A = []
    if t == 2017:
        A.append(f"Announced in November {arm.year(2017)}: from {arm.year(2018)} the ceiling rises to {arm.money(1_000_000)}; "
                 "rates 1% (with at least 1 employee) / 3%.")
    if t == 2022:
        A.append(f"Announced in July {arm.year(2022)}: from {arm.year(2023)} the ceiling falls to {arm.money(500_000)}; the micro "
                 "regime becomes optional and requires at least 1 employee; single rate 1%; dividend tax rises to 8%.")
    if t == 2023:
        A.append(f"Enacted in October–December {arm.year(2023)}: from {arm.year(2024)} the rate is 1% up to "
                 f"{arm.money(60_000)} of revenue and 3% above it or for listed activities; the ceiling of "
                 f"{arm.money(500_000)} is counted together with linked enterprises; one micro firm per shareholder "
                 "holding more than 25%.")
    if t == 2025:
        A.append(f"Enacted (end of {arm.year(2024)} and during {arm.year(2025)}): from {arm.year(2026)} the ceiling falls to "
                 f"{arm.money(100_000)}, counted with linked enterprises; single rate 1%; dividend tax rises to 16%.")
    if not A and nxt == CEILING[t]:
        A.append("No change to these rules has been announced for next year.")
    return "\n".join("- " + a for a in A)
