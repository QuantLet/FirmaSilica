"""Run the whole pipeline in order. Usage: python -m firmsim.run_all [--skip-download]

1. download   — data.gov.ro (MoF financial statements, ONRC firms + nomenclatures), resumable
2. bnr        — NBR year-end EUR/RON rates
3. anaf       — MoF taxpayer identification snapshots (fiscal vector: micro / profit tax, VAT, wage tax)
4. inventory  — file inventory: encoding, separator, rows, CUI uniqueness, specifications
5. panel      — firm × year panel (RON + EUR at the NBR year-end rate)
6. onrc       — county / legal form in the panel; linked start-ups
7. moments    — bunching, 0→1 hiring, exit proxy, VAT diagnostic
8. anaf_moments — micro-regime stock and retention by revenue band from the 2018–2026 fiscal vector

Replication of Siminiuc (2026) — needs the cloned repo in external/:
  git clone https://github.com/simdenis/romania-micro-enterprise-bunching external/romania-micro-enterprise-bunching
  python -m firmsim.replication.siminiuc && python -m firmsim.replication.siminiuc_estimates
Macro and parallel-policy variables: python -m firmsim.macro

The CAEN crosswalk is rebuilt separately (needs pdfplumber): see firmsim/caen_crosswalk.py.
Diagnostics behind methodological choices: python -m firmsim.diagnostics
"""
import sys

from firmsim import anaf, anaf_moments, bnr, download, inventory, moments, onrc, panel


def main():
    if "--skip-download" not in sys.argv:
        download.main()
        bnr.main()
        anaf.download()
    anaf.build_panel()
    inventory.main()
    panel.main()
    onrc.main()
    moments.main()
    anaf_moments.main()


if __name__ == "__main__":
    main()
