# Research script (2026-09-30 study): idea 1 paired test (all new data, then each group) against the shipped model
# Run from anywhere; outputs go to scripts/research/_work/ (git-ignored).
import pandas as pd
import exp_common as E
from _common import WORK

D = E.dataset(str(WORK / "idea1_panel.csv"))
new = [c for c in pd.read_csv(WORK / "idea1_panel.csv", nrows=2, index_col=0).columns]
groups = {
    "credit(BAA10Y)": [c for c in new if c.startswith("baa10y")],
    "liquidity(Fed/TGA/RRP)": [c for c in new if c.startswith(("netliq", "walcl", "tga", "rrp"))],
    "claims/stress/EPU/vol": [c for c in new if c.startswith(("claims", "stlfsi", "epu", "vxn", "rvx"))],
    "COT positioning": [c for c in new if c.startswith("cot_")],
}
base = E.walk(D, E.CTX)
print("baseline AUC", round(__import__("sklearn.metrics", fromlist=["x"]).roc_auc_score(base.y, base.p), 4), flush=True)
res = [E.compare(base, E.walk(D, E.CTX + new), "PRIMARY: ctx + ALL new (idea 1)")]
for g, cols in groups.items():
    res.append(E.compare(base, E.walk(D, E.CTX + cols), f"group: {g} (+{len(cols)})"))
pd.DataFrame(res).to_csv(WORK / "idea1_results.csv", index=False)
