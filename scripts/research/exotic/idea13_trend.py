# Lane A round 3, idea 13: trendiness gating (variance ratio, Hurst exponent, Kaufman efficiency ratio of each asset's own returns).
# Frozen design: RESULTS.md "Idea 13 ... PREREGISTERED". Usage: --check (causality proof) | --dev (bug check) | --confirm (ONE frozen run)
import argparse
from r3_gating import *
from r3_own import trend_features

NAMES = ["lvr5", "lvr10", "lvr21", "hurst504", "er21", "er63"]
GATE = ["lvr21", "hurst504", "er63"]
SPEC = Spec("trend13", "own", NAMES, GATE, trend_features)


def check():
    panels = build_panels()
    p = panels["SP500"]
    F = trend_features(p)
    print(F.describe().T[["count", "mean", "std", "min", "max"]].round(3))
    from r3_own import trend_from_lr
    cut = 3500
    G = trend_from_lr(p.lr[:cut])
    diff = np.nanmax(np.abs(F.iloc[:cut].to_numpy() - G.to_numpy())); nm = int((np.isnan(F.iloc[:cut].to_numpy()) != np.isnan(G.to_numpy())).sum())
    print(f"truncation test (SP500, all returns after bar {cut} deleted): max |difference| {diff:.2e}, NaN mismatches {nm}")
    assert diff < 1e-12 and nm == 0
    tab = SPEC.table()
    got = tab.attach(["SP500"], np.array([p.dates[1000]], dtype="datetime64[D]"))[0, :6]
    assert np.allclose(got, F.iloc[1000][NAMES].to_numpy(float), equal_nan=True)
    print("alignment ok (own features: the query bar's own value)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true"); ap.add_argument("--dev", action="store_true"); ap.add_argument("--confirm", action="store_true")
    a = ap.parse_args()
    if a.check:
        check()
    elif a.dev:
        run_idea_gating(SPEC, "idea13", "dev")
    elif a.confirm:
        run_idea_gating(SPEC, "idea13", "confirm")
