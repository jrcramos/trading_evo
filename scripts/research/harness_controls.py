# 2026-10-02: two controls that show the test harness is not what makes models "fail".
#  A) PURE NOISE (a random walk, no signal by construction): a flexible model beats a coin flip IN-SAMPLE by memorising, and is exactly 50% out of sample.
#     So "it beats a coin flip on its training data" is what a model does with or without a real signal: it cannot be used as evidence.
#  B) PLANTED EDGE (the next 21-day direction depends weakly on the trailing 21-day return, true AUC ~0.56): the SAME out-of-time AUC / accuracy-vs-
#     always-long / block-bootstrap code must find it. If it does, a failure on real data is a finding, not a broken test.
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(7)
N, L, H = 60_000, 30, 21
def make(plant):
    r = rng.normal(0, 0.01, N + L + H)
    if plant:                                   # nudge each day in the direction of the trailing 21-bar move (weak persistence)
        trail = np.convolve(r, np.ones(21), "full")[:len(r)]
        r[1:] += 0.0006 * np.sign(trail[:-1])
    X = np.lib.stride_tricks.sliding_window_view(r, L)[: N]
    fwd = np.array([r[i + L: i + L + H].sum() for i in range(N)])
    return X, (fwd > 0).astype(int), fwd
for name, plant in (("A) pure noise", False), ("B) planted weak edge", True)):
    X, y, fwd = make(plant)
    cut = int(N * 0.7)
    Xtr, ytr, Xte, yte = X[:cut], y[:cut], X[cut:], y[cut:]
    print(f"\n{name}: base up-rate {y.mean()*100:.1f}%")
    for mname, m in (("random forest (flexible, memorises)", RandomForestClassifier(300, min_samples_leaf=1, n_jobs=-1, random_state=0)),
                     ("logistic regression (rigid)", LogisticRegression(max_iter=300))):
        m.fit(Xtr, ytr)
        a_in, a_out = roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1]), roc_auc_score(yte, m.predict_proba(Xte)[:, 1])
        acc_out = np.mean(m.predict(Xte) == yte)
        print(f"  {mname:38s} IN-SAMPLE AUC {a_in:.3f}   OUT-OF-SAMPLE AUC {a_out:.3f}   out-of-sample accuracy {acc_out*100:.1f}% (always long {max(yte.mean(),1-yte.mean())*100:.1f}%)")
