# Lane A round 3, idea 14: entropy regimes (permutation, sample and approximate entropy of each asset's own returns).
# Frozen design: RESULTS.md "Idea 14 ... PREREGISTERED". Usage: --check (causality proof) | --dev (bug check) | --confirm (ONE frozen run)
import argparse
from r3_gating import *
from r3_own import entropy_features

NAMES = ["pe3_63", "pe4_126", "pe4_252", "se126", "se252", "ae126"]
GATE = ["pe4_126", "se126", "pe3_63"]
SPEC = Spec("entropy14", "own", NAMES, GATE, entropy_features)


def check():
    panels = build_panels()
    p = panels["SP500"]
    F = entropy_features(p)
    print(F.describe().T[["count", "mean", "std", "min", "max"]].round(3))
    from r3_own import entropy_from_lr
    cut = 3500
    G = entropy_from_lr(p.lr[:cut])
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
        run_idea_gating(SPEC, "idea14", "dev")
    elif a.confirm:
        run_idea_gating(SPEC, "idea14", "confirm")
