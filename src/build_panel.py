"""Module 1 output: build the flagged county panel from the diagnostics (input for later modeling).
Writes out/county_panel_flagged.csv
  - Keeps only the core variables used in the project, plus county type
  - *_raw holds original values; columns with the same name hold cleaned values (cells with severity=error are blanked)
  - rev_break: median GDP growth in the province-year < -10% (statistical revision / removal of inflated figures), or year 2019 (Fourth Economic Census)
  - n_err / n_def / n_break / n_shift: number of issues of each type in the county-year
  - shift_<var>: the variable has a persistent level shift in the county-year
  - Manual corrections in data/manual_corrections.csv are applied (verified against official statistical bulletins)
"""
import json
from common import *

raw = load_county("raw")
F = pd.read_csv("out/flags_county.csv")
S = json.load(open("out/summary_county.json"))
keep = ["gdp", "gdp1", "gdp2", "gdp3", "pgdp", "pop", "pop_hukou", "rev", "tax", "exp", "dep", "loan",
        "firms", "ind_out", "fai", "retail", "inc_urban", "inc_rural", "wage", "students", "beds", "grain"]
P = raw[["code", "prov", "city", "county", "region", "year"] + keep].copy()
P["ctype"] = P.county.map(lambda n: "市辖区" if n.endswith("区") else ("县级市" if n.endswith("市") else "县/旗"))

err = F[F.severity == "error"][["code", "year", "var"]].drop_duplicates()
for v in keep:
    P[v + "_raw"] = P[v]
    bad = err[err["var"] == v].set_index(["code", "year"]).index
    idx = P.set_index(["code", "year"]).index.isin(bad)
    P.loc[idx, v] = np.nan

cnt = F.groupby(["code", "year", "severity"]).size().unstack(fill_value=0)
for s, col in [("error", "n_err"), ("definition", "n_def"), ("break", "n_break"), ("shift", "n_shift")]:
    P[col] = P.set_index(["code", "year"]).index.map(cnt[s] if s in cnt else {}).fillna(0).astype(int)
# Whether each variable has a persistent level shift in the county-year (used to exclude affected windows when building labels)
sh = F[F.check == "level_shift"][["code", "year", "var"]]
for v in ["loan", "dep", "rev", "exp", "gdp"]:
    idx = sh[sh["var"] == v].set_index(["code", "year"]).index
    P[f"shift_{v}"] = P.set_index(["code", "year"]).index.isin(idx).astype(int)
br = {(b["prov"], b["year"]) for b in S["prov_year_breaks"]}
P["rev_break"] = [int((p, y) in br or y == 2019) for p, y in zip(P.prov, P.year)]
P.to_csv("out/county_panel_flagged.csv", index=False, encoding="utf-8-sig")
nd = P[P.ctype != "市辖区"]
print(P.shape, "非市辖区县数", nd.code.nunique(),
      "清洗后核心五项完整率(非市辖区)", round(nd[["gdp", "rev", "exp", "loan", "dep"]].notna().all(axis=1).mean(), 3),
      "置空单元格", int(sum((P[v].isna() & P[v + "_raw"].notna()).sum() for v in keep)))
