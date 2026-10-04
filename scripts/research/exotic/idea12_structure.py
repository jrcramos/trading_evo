# Lane A round 3, idea 12: absorption ratio / breadth / dispersion / average correlation of the 49 French industries as inputs.
# Frozen design: RESULTS.md "Idea 12 ... PREREGISTERED". Usage: python idea12_structure.py --check   (features + causality proof, no scoring)
#                                                         python idea12_structure.py --dev     (bug check on development years, no nulls)
#                                                         python idea12_structure.py --confirm (ONE frozen run, 30 rolled nulls per test)
import sys, argparse
from r3_lib import *

NAMES = ["ar10_252", "ar_delta", "ar1_63", "ac63", "ac_diff", "b200", "b200_d21", "hi52", "disp21", "disp_d"]
GATE = ["ar10_252", "ar_delta", "b200", "disp21"]
SPEC = Spec("structure12", "common", NAMES, GATE, french_structure)


def check():
    F = french_structure()
    print(F[NAMES].describe().T[["count", "mean", "std", "min", "max"]].round(3))
    print("first valid row:", F[NAMES].dropna().index.min().date(), " last row:", F.index.max().date())
    R = french_returns()
    cut = pd.Timestamp("2008-03-14")
    G = structure_features(R, upto=cut)
    A, B = F.loc[:cut, NAMES], G.loc[:cut, NAMES]
    diff = np.nanmax(np.abs(A.to_numpy() - B.to_numpy()))
    nanmis = int((np.isnan(A.to_numpy()) != np.isnan(B.to_numpy())).sum())
    print(f"truncation test: max |feature difference| when all French data after {cut.date()} is deleted = {diff:.2e}; NaN-pattern mismatches {nanmis}")
    assert diff < 1e-12 and nanmis == 0
    # alignment: a query on date t may only see French rows dated < t
    tab = SPEC.table()
    for qd in ["2020-03-16", "2020-03-14", "2008-09-15"]:
        got = tab.attach(["SP500"], np.array([qd], dtype="datetime64[D]"))[0, :3]
        idx = F.index[F.index < pd.Timestamp(qd)][-1]
        print(f"query {qd}: uses French row {idx.date()} ->", np.round(got, 4), "==", np.round(F.loc[idx, NAMES[:3]].to_numpy(float), 4))
        assert np.allclose(got, F.loc[idx, NAMES[:3]].to_numpy(float), equal_nan=True)
    print("alignment ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true"); ap.add_argument("--dev", action="store_true"); ap.add_argument("--confirm", action="store_true")
    a = ap.parse_args()
    if a.check:
        check()
    elif a.dev:
        run_idea(SPEC, "idea12", ["DA", "G1", "G2", "R2", "R3"], "dev")
    elif a.confirm:
        run_idea(SPEC, "idea12", ["DA", "G1", "G2", "R2", "R3"], "confirm")
