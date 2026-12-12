"""
Report of the Adam-trained networks that trade by the evolved strategy's own rule (nn_adam.py, round of 2026-12-11), against holding
the asset and against the evolved strategies the app trades now.

    python -m scripts.research.nn.report_nn
Reads scripts/research/_work/nn/scores_v4.csv and scores_v4_seed7.csv (the same run with another seed) and pos_scores_v4/*.npz.
Writes report.md, by_form_v4.csv, by_asset_v4.csv, long_test_v4.csv and test_years_v4.png there.

User 2026-12-11: "A score that translate to hold/long/short and beats holding ... if something works for such long many year great".
So every table asks one thing: does the strategy beat holding the asset, on the test years (never seen in training) and year by
year. "Beats hold" = more growth than holding the asset at 1x over the same days. The fair bar is stricter: it must also beat a
constant position of its own average size, by 3% a year, without a deeper fall than hold's, on train, validation AND test years.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.research.nn import nn_adam as M  # noqa: E402

OUT = M.OUT
RUNS = {"seed1": "scores_v4.csv", "seed2": "scores_v4_seed7.csv"}
CANDS = ("best_tv", "avg_pass_train_val", "avg_all")
CAND_NAME = {"best_tv": "best single network", "avg_pass_train_val": "average of the train+val passers", "avg_all": "average of all 12"}


def _p(x: float) -> str:
    return "" if pd.isna(x) else f"{x:+.1f}"


def read_run(tag: str) -> pd.DataFrame:
    f = OUT / RUNS[tag]
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def by_form(s: pd.DataFrame) -> pd.DataFrame:
    """Per form, over every asset: networks passing the fair bar, and the average of all 12 against 1x hold on the test years."""
    nets = s[s["network"].str.startswith("net")]
    avg = s[s["network"] == "avg_all"].copy()
    avg["excess_test"] = avg["growth_test"] - avg["hold_test"]
    g, a = nets.groupby("form"), avg.groupby("form")
    t = pd.DataFrame({
        "networks": g.size(), "networks_pass": g["passes"].sum(),
        "networks_beat_hold_test": g.apply(lambda x: int((x["growth_test"] > x["hold_test"]).sum()), include_groups=False),
        "assets": a.size(), "avg12_beats_hold_test": a.apply(lambda x: int((x["excess_test"] > 0).sum()), include_groups=False),
        "avg12_passes": a["passes"].sum(), "avg12_median_excess_test": a["excess_test"].median(),
        "avg12_test_years_beating_hold": a["test_years_beating_hold"].sum(), "test_years": a["test_years"].sum(),
        "avg12_median_flat_pct": a["test_flat_pct"].median(),
    })
    return t.reset_index()


def evo_pick(s: pd.DataFrame, asset: str) -> pd.Series | None:
    """evo_choose.m's rule over every form: among each form's best single network, average of the train+val passers and average
    of all 12, the one with the best WORST score of the three year sets (test included, as the evolution's chooser does)."""
    c = s[(s["asset"] == asset) & s["network"].isin(CANDS)]
    return None if c.empty else c.loc[c["worst_score"].idxmax()]


def by_asset(s1: pd.DataFrame, s2: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a in sorted(s1["asset"].unique()):
        live = s1[(s1["asset"] == a) & (s1["form"] == "evo_live")]
        lv = live.iloc[0] if len(live) else None
        p = evo_pick(s1, a)
        if p is None:
            continue
        q = s2[(s2["asset"] == a) & (s2["form"] == p["form"]) & (s2["network"] == p["network"])] if not s2.empty else s2
        q = q.iloc[0] if len(q) else None
        p2 = evo_pick(s2, a) if not s2.empty else None
        row = {"asset": a, "test_years": p["test_years"], "hold_test": p["hold_test"], "hold_all": p["hold_all"],
               "pick": f"{p['form']} {p['network']}", "pick_passes": bool(p["passes"]), "pick_test": p["growth_test"],
               "pick_years_beating_hold": p["test_years_beating_hold"], "pick_all": p["growth_all"],
               "pick_flat_pct": p["test_flat_pct"], "pick_long_pct": p["test_long_pct"], "pick_short_pct": p["test_short_pct"],
               "pick_worst_score": p["worst_score"],
               "same_pick_seed2_test": np.nan if q is None else q["growth_test"],
               "same_pick_seed2_passes": None if q is None else bool(q["passes"]),
               "seed2_pick": None if p2 is None else f"{p2['form']} {p2['network']}",
               "seed2_pick_test": np.nan if p2 is None else p2["growth_test"],
               "seed2_pick_passes": None if p2 is None else bool(p2["passes"])}
        if lv is not None:
            row.update({"live_passes": bool(lv["passes"]), "live_test": lv["growth_test"], "live_years_beating_hold": lv["test_years_beating_hold"],
                        "live_all": lv["growth_all"], "live_worst_score": lv["worst_score"]})
        rows.append(row)
    return pd.DataFrame(rows)


def long_test(s: pd.DataFrame, min_years: int = 4) -> pd.DataFrame:
    """Assets with at least `min_years` test calendar years: every form's average of 12 on the test years, against hold."""
    avg = s[(s["network"] == "avg_all") & (s["test_years"] >= min_years)]
    t = avg.pivot_table(index="form", columns="asset", values="growth_test")
    hold = avg.groupby("asset")["hold_test"].first()
    live = s[(s["form"] == "evo_live") & s["asset"].isin(hold.index)].set_index("asset")["growth_test"]
    t.loc["(evolved strategy, live)"] = live
    t.loc["(hold 1x)"] = hold
    return t


def both_seeds(s1: pd.DataFrame, s2: pd.DataFrame) -> pd.DataFrame:
    """No picking at all: per asset, the forms whose average of 12 beats 1x hold on the test years in BOTH seeds."""
    if s2.empty:
        return pd.DataFrame()
    k = ["asset", "form"]
    a = s1[s1["network"] == "avg_all"].set_index(k)
    b = s2[s2["network"] == "avg_all"].set_index(k)
    j = a[["growth_test", "hold_test", "passes", "test_years", "test_years_beating_hold"]].join(
        b[["growth_test", "passes", "test_years_beating_hold"]], rsuffix="_seed2", how="inner")
    j = j[(j["growth_test"] > j["hold_test"]) & (j["growth_test_seed2"] > j["hold_test"])].reset_index()
    return j.sort_values(["asset", "growth_test"], ascending=[True, False])


def chart(s: pd.DataFrame, path: Path) -> None:
    """Growth of 1 on the test years: hold, the live evolved strategy, and the network strategy evo_choose.m's rule picks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    assets = sorted(s["asset"].unique())
    D = M.prepare({a: M.load_dataset(a) for a in sorted(set(assets) | {"BTC"})})
    ncol = 4
    nrow = -(-len(assets) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(16, 2.9 * nrow), dpi=100, squeeze=False)
    for ax in axes.ravel()[len(assets):]:
        ax.axis("off")
    for ax, a in zip(axes.ravel(), assets):
        f = OUT / f"pos_{Path(RUNS['seed1']).stem}" / f"{a}.npz"
        p = evo_pick(s, a)
        if not f.exists() or p is None:
            ax.axis("off")
            continue
        z = np.load(f)
        d = D[a]
        m = d["role"] == 3
        H = np.log(np.maximum(1 + d["r"], 0.01))
        ax.plot(np.exp(np.cumsum(H[m])), color="#8a8f98", lw=1.5, label="Hold 1x")
        if "evo_live" in z:
            ax.plot(np.exp(np.cumsum(M.returns_pos(d, z["evo_live"].astype(float))[m, 0])), color="#2563eb", lw=1.6, label="Evolved (live)")
        key = f"{p['form']}__{p['network']}"
        if key in z:
            ax.plot(np.exp(np.cumsum(M.returns_pos(d, z[key].astype(float))[m, 0])), color="#d97706", lw=1.8, label="Network pick")
        ax.set_yscale("log")
        ax.set_title(f"{a}: {int(p['test_years'])} test yrs", fontsize=10, loc="left")
        ax.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=7)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Test years only (never seen in training): growth of 1, log scale. Network pick = evo_choose.m's rule over every "
                 "form (seed 1)", fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    s1, s2 = read_run("seed1"), read_run("seed2")
    if s1.empty:
        raise SystemExit(f"no {RUNS['seed1']} in {OUT}")
    f1 = by_form(s1[s1["form"] != "evo_live"])
    f2 = by_form(s2[s2["form"] != "evo_live"]) if not s2.empty else pd.DataFrame()
    ft = f1.merge(f2, on="form", how="left", suffixes=("", "_seed2")) if not f2.empty else f1
    ba = by_asset(s1, s2)
    lt = long_test(s1)
    ft.to_csv(OUT / "by_form_v4.csv", index=False)
    ba.to_csv(OUT / "by_asset_v4.csv", index=False)
    lt.to_csv(OUT / "long_test_v4.csv")
    chart(s1, OUT / "test_years_v4.png")

    live = s1[s1["form"] == "evo_live"]
    n_assets = s1["asset"].nunique()
    L = ["# Networks that trade by the evolved strategy's rule, against holding", "",
         "Every network outputs a score; the score becomes FLAT (inside the dead-band), LONG or SHORT, sized exactly as the evolved "
         "strategies are (`core/evo_strategy.positions`), and Adam trains it on the evolution's own goal: beat holding, on the worse "
         "of the train and validation years. Nothing predicts returns. The test years are never seen in training. "
         f"{n_assets} assets, 15 forms, 12 networks each, two seeds. Growth in % a year.", "",
         "**Beats hold** = more growth than holding the asset at 1x over the same days. **Passes** = the fair bar: also beats a "
         "constant position of its own average size by 3% a year, with no deeper fall than hold's, on train, validation and test.", "",
         "## 1. Per form (all assets; seed 1 / seed 2)", "",
         "| form | networks passing | networks beating hold on test | avg of 12: assets beating hold on test | avg of 12: assets passing | avg of 12: median test growth − hold | avg of 12: test years beating hold | flat days (median) |",
         "|---|---|---|---|---|---|---|---|"]
    for _, r in ft.iterrows():
        two = lambda k, fmt="{:.0f}": fmt.format(r[k]) + ("" if f"{k}_seed2" not in r or pd.isna(r[f"{k}_seed2"]) else " / " + fmt.format(r[f"{k}_seed2"]))
        L.append(f"| {r['form']} | {two('networks_pass')} of {r['networks']:.0f} | {two('networks_beat_hold_test')} | "
                 f"{two('avg12_beats_hold_test')} of {r['assets']:.0f} | {two('avg12_passes')} | "
                 f"{two('avg12_median_excess_test', '{:+.1f}')} | {two('avg12_test_years_beating_hold')} of {r['test_years']:.0f} | "
                 f"{r['avg12_median_flat_pct']:.0f}% |")
    ex = live["growth_test"] - live["hold_test"]
    L.append(f"| **evolved strategies (live)** | {int(live['passes'].sum())} of {len(live)} | {int((ex > 0).sum())} | "
             f"{int((ex > 0).sum())} of {len(live)} | {int(live['passes'].sum())} | {ex.median():+.1f} | "
             f"{int(live['test_years_beating_hold'].sum())} of {int(live['test_years'].sum())} | {live['test_flat_pct'].median():.0f}% |")
    L += ["", "Which test years each number had seen: the networks on all inputs, random inputs or a PCA layer never saw the test years "
          "in any way. The `*_set` forms use the input set the evolution's group test chose for the asset, and that test counted "
          "passes on test years; the live evolved strategies were also picked by evo_choose.m, which looks at the test years. Their "
          "test numbers flatter them.", "",
          "## 2. Per asset: the evolution's way of choosing, against the live evolved strategy", "",
          "The network pick is evo_choose.m's rule over every form: the best worst score of the three year sets among each form's best "
          "single network, average of the train+val passers and average of all 12. Like the evolution's chooser it looks at the test "
          "years, so its test number flatters it; the seed-2 columns show whether the same choice holds up when retrained.", "",
          "| asset | test yrs | hold | live: test | live: yrs > hold | live passes | network pick | pick: test | pick: yrs > hold | pick passes | flat / long / short % | same pick, seed 2: test | passes |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    yn = lambda v: "" if v is None or (isinstance(v, float) and pd.isna(v)) else ("yes" if v else "no")
    for _, r in ba.iterrows():
        L.append(f"| {r['asset']} | {r['test_years']:.0f} | {_p(r['hold_test'])} | {_p(r.get('live_test'))} | "
                 f"{'' if pd.isna(r.get('live_years_beating_hold')) else int(r['live_years_beating_hold'])} | {yn(r.get('live_passes'))} | "
                 f"{r['pick']} | {_p(r['pick_test'])} | {int(r['pick_years_beating_hold'])} | {yn(r['pick_passes'])} | "
                 f"{r['pick_flat_pct']:.0f} / {r['pick_long_pct']:.0f} / {r['pick_short_pct']:.0f} | {_p(r['same_pick_seed2_test'])} | "
                 f"{yn(r['same_pick_seed2_passes'])} |")
    if not lt.empty:
        L += ["", "## 3. Assets with 4 or more test years: every form's average of 12, test growth", "",
              "| form | " + " | ".join(lt.columns) + " |", "|---|" + "---|" * len(lt.columns)]
        for form, r in lt.iterrows():
            L.append(f"| {form} | " + " | ".join(_p(v) for v in r.values) + " |")
    bs = both_seeds(s1, s2)
    if not bs.empty:
        bs.to_csv(OUT / "both_seeds_v4.csv", index=False)
        L += ["", "## 4. No picking: the average of 12 beats hold on the test years in both seeds", "",
              "| asset | test yrs | hold | form | test, seed 1 / seed 2 | years > hold, seed 1 / seed 2 | passes, seed 1 / seed 2 |",
              "|---|---|---|---|---|---|---|"]
        for _, r in bs.iterrows():
            L.append(f"| {r['asset']} | {r['test_years']:.0f} | {_p(r['hold_test'])} | {r['form']} | {_p(r['growth_test'])} / "
                     f"{_p(r['growth_test_seed2'])} | {int(r['test_years_beating_hold'])} / {int(r['test_years_beating_hold_seed2'])} | "
                     f"{'yes' if r['passes'] else 'no'} / {'yes' if r['passes_seed2'] else 'no'} |")
    L += ["", "Chart: `test_years_v4.png` (test years only, growth of 1: hold, the live evolved strategy, the network pick).", ""]
    (OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(ft.round(2).to_string(index=False))
    print(ba.round(1).to_string(index=False))
    print(lt.round(1).to_string())
    print(f"written: {OUT / 'report.md'}")


if __name__ == "__main__":
    main()
