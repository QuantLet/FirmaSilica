"""Aggregate evidence for the evaluation page of Firma Silica, version R3.2 (27 Dec 2026): number and allocation (Table 10 and H.13 of the paper),
random reassignment of the probabilities (H.14, H.15), selection of models and weights on earlier years (I.4), the fifteen candidate forecasts in
the reform years (Table 9), the gains by kind of year (Table 8) and exposure (H.3). Reads the aggregate files of the Quantlet package of the paper
and writes one json beside the other tables of the panel. Aggregates only; nothing at the level of a firm is read.
usage: python simulator/build_evidence_r32.py <unpacked Quantlet package> <out.json>"""
import csv, json, sys
from pathlib import Path
Q = Path(sys.argv[1]) / "quantlets"; OUT = Path(sys.argv[2])
rows = lambda p: list(csv.DictReader(open(Q / p, newline="")))
YEARS = [str(y) for y in range(2018, 2027)]; F = ["tm2m_pooled", "haiku", "sol", "pair", "qwen", "gptoss", "nemotron"]
# number and allocation: signed components of each year over the three groups of prior regime; they add up to the signed error
ann = {(r["forecast"], r["year"]): r for r in rows("FS_Decomposition/decomposition_annual.csv") if r["group"] == "all"}
omit = {}
for r in rows("FS_Decomposition/decomposition_omissions.csv"): omit.setdefault(r["forecast"], []).append(r)
decomp = {}
for f in F:
    ys = [dict(year=y, number=float(ann[f, y]["number"]), allocation=float(ann[f, y]["allocation"]), error=float(ann[f, y]["direct"])) for y in YEARS]
    for r in ys: assert abs(r["number"] + r["allocation"] - r["error"]) < 1e-6, (f, r)
    m = lambda k: sum(abs(r[k]) for r in ys) / 9
    decomp[f] = dict(years=ys, number=m("number"), allocation=m("allocation"), error=m("error"),
                     offsetting=1 - sum(abs(r["error"]) for r in ys) / sum(abs(r["number"]) + abs(r["allocation"]) for r in ys),
                     omit={k: [min(float(o[k]) for o in omit[f]), max(float(o[k]) for o in omit[f])] for k in ("number", "allocation", "error")})
# random reassignment within cells of stratum, prior regime and weight, 10,000 per year
re_h = [dict(year=r["year"], firms=int(r["valued"]), original=abs(float(ann["haiku", r["year"]]["direct"])), mean=float(r["mean_abs"]), lo=float(r["lo_abs"]), hi=float(r["hi_abs"]), closer=int(r["at_least_as_close"]))
        for r in rows("FS_Reassignment/reassign_haiku_direct_table.csv")]
re_s = [dict(year=r["year"], firms=int(r["firms"]), original=abs(float(ann["sol", r["year"]]["direct"])), mean=float(r["mean"]), lo=float(r["lo"]), hi=float(r["hi"]), closer=int(r["closer"]))
        for r in rows("FS_Reassignment/reassign_haiku_sol_table.csv") if r["model"] == "sol"]
ro = {}
for r in rows("FS_Sensitivity/reassignment.csv"): ro.setdefault(r["model"], {})[r["period"]] = (float(r["original"]), float(r["reassigned"]))
reassign = {m: dict(years=v, original=ro[m]["All"][0], mean=ro[m]["All"][1], omit=[min(x[1] for p, x in ro[m].items() if p != "All"), max(x[1] for p, x in ro[m].items() if p != "All")])
            for m, v in (("haiku", re_h), ("sol", re_s))}
# selection on earlier years against the pair chosen with all years known
sel = [dict(year=r["year"], partner=r["updated_2"], weight=float(r["haiku_weight"]), **{k: float(r[k]) for k in ("historical", "fixed_pair", "updated_pair", "prior_weight", "equal_weight", "sol")}) for r in rows("FS_Sensitivity/selection.csv")]
selm = {k: float(v) for k, v in rows("FS_Sensitivity/selection_means.csv")[0].items() if k != "period"}
# fifteen candidates in the reform years: two-step confidence interval for one comparison and for the fifteen jointly
ts = {(r["model"], r["period"]): r for r in rows("FS_Inference/two_step_all.csv") if r["quantity"] == "combined" and r["against"] == "tm2m_pooled"}
key = lambda m: "pair" if m == "haiku+sol" and ("haiku+sol", "change of rules") not in ts else m
fifteen = []
for r in rows("FS_Inference/fifteen_alternatives.csv"):
    if r["period"] == "change of rules" and r["comparisons"] == "15":
        one = ts[key(r["model"]), "change of rules"]
        fifteen.append(dict(model=r["model"], gain=float(r["estimate"]), lo=float(one["two_step_lo"]), hi=float(one["two_step_hi"]), lo15=float(r["two_step_lo"]), hi15=float(r["two_step_hi"]),
                            plo=float(one["percentile_lo"]), phi=float(one["percentile_hi"])))
ref5 = sum(abs(float(ann["tm2m_pooled", y]["direct"])) for y in ("2018", "2023", "2024", "2025", "2026")) / 5
for r in fifteen: r["err"] = ref5 - r["gain"]
# gains by kind of year, percentile and two-step
kinds = {m: {p: dict(gain=float(ts[m, p]["estimate"]), lo=float(ts[m, p]["two_step_lo"]), hi=float(ts[m, p]["two_step_hi"]), plo=float(ts[m, p]["percentile_lo"]), phi=float(ts[m, p]["percentile_hi"]))
             for p in ("no change of rules", "change of rules", "2018-2026")} for m in ("haiku", "sol", "pair", "qwen", "gptoss", "nemotron")}
# exposure: share of firms affected by the change of rules, with the weights of the panel
adm = {r["year"]: r for r in rows("FS_ExposureRule/exposure_admitted.csv")}
exposure = [dict(year=r["year"], share=float(adm[r["year"]]["share_affected"]), admitted=float(adm[r["year"]]["share_affected"]) - float(adm[r["year"]]["points_excluded_under_both"]),
                 dividend=float(r["exposed firms, with dividend tax (%)"]), firms=int(adm[r["year"]]["firms_with_revenue_and_activity"])) for r in rows("FS_ExposureRule/exposure_table.csv")]
OUT.write_text(json.dumps(dict(decomp=decomp, reassign=reassign, selection=dict(years=sel, mean=selm), fifteen=fifteen, ref_reform=ref5, kinds=kinds, exposure=exposure), indent=1))
# checks against the tables of the paper
c = lambda a, b, t=0.051: abs(a - b) < t or sys.exit(f"differs from the paper: {a} {b}")
d = decomp; c(d["haiku"]["number"], 318.7); c(d["haiku"]["allocation"], 301.0); c(d["haiku"]["error"], 97.0); c(d["haiku"]["offsetting"], 0.84, 0.006); c(d["pair"]["offsetting"], 0.91, 0.006)
c(d["tm2m_pooled"]["number"], 138.6); c(d["tm2m_pooled"]["error"], 164.3); c(d["nemotron"]["allocation"], 441.4); c(d["sol"]["omit"]["number"][0], 100.9); c(d["qwen"]["omit"]["error"][1], 324.5)
c(reassign["haiku"]["mean"], 249.62, 0.006); c(reassign["sol"]["mean"], 178.27, 0.006); c(reassign["haiku"]["years"][6]["mean"], 583.14, 0.06); c(reassign["sol"]["years"][0]["hi"], 166.99, 0.06); c(reassign["haiku"]["omit"][0], 207.6)
c(selm["equal_weight"], 41.9); c(selm["fixed_pair"], 276.9); c(selm["updated_pair"], 344.6); c(selm["prior_weight"], 81.4); c(ref5, 257.2)
f = {r["model"]: r for r in fifteen}; assert len(fifteen) == 15; c(f["haiku+sol"]["lo15"], 22.5); c(f["haiku+sol"]["lo"], 68.3); c(f["sol"]["hi15"], 349.7); c(f["gptoss"]["err"], 518.3); c(f["haiku"]["lo15"], -11.8)
c(kinds["haiku"]["no change of rules"]["lo"], -132.1); c(kinds["pair"]["change of rules"]["hi"], 325.3); c(kinds["nemotron"]["2018-2026"]["lo"], -217.6)
e = {r["year"]: r for r in exposure}; c(e["2018"]["share"], 3.1); c(e["2023"]["admitted"], 46.0); c(e["2024"]["admitted"], 26.2); c(e["2025"]["dividend"], 56.4); c(e["2026"]["admitted"], 21.0); c(e["2026"]["share"], 42.2)
print("written", OUT, "all checks against the paper passed")
