# Research scripts

Research tools, not part of the app. All outputs go to `scripts/research/_work/` (git-ignored).

Earlier results were reset on 2026-10-07: they no longer apply to the current app (gates, fan, leverage rule). Rerun a script to
get its numbers on today's code and data.

Protocol, shared by all of them: causal features only; feature selection uses data before the test period; each analog
search only sees bars whose 21-day outcome was already known; accuracy is scored on non-overlapping 21-day trades and always
compared with "always long" (and, where relevant, a direction-blind caller).

Scripts:

* `lb_sweep.py`
* `export_features.m`
* `feat_sweep.py`
* `ens_pred.py`
* `gate.py`
* `gbm2.py`
* `extra_panel.py`
* `extra_test.py`
* `improve_test.py`
* `outcomes.py`
* `knn_grid.py`
* `grid_eval.py`
* `oracle_test.py`
* `exp_common.py`
* `idea1_panel.py`
* `idea1_test.py`
* `idea2_test.py`
* `idea3_test.py`
* `idea4_test.py`
* `idea4b_test.py`
* `idea5_test.py`
* `idea6_test.py`
* `drift_prior_test.py`
* `pooled_analog_test.py`
* `adaptive_trust_test.py`
* `selectivity_curve.py`
* `bracket_winrate_test.py`
* `global_nn/build_universe.py`
* `global_nn/train_eval.py`
* `global_nn/stack_eval.py`
* `global_nn/explain_nn.py`
* `global_nn/train_final.py`
* `trade_brain_method_check.py`
* `better_brain_test.py`
* `knn_danger_test.py`
* `hub_assets_rules_test.py`
* `leverage_test.py`
* `all_tools_longshort_test.py`
* `bracket_longshort_test.py`
* `verify_tools_brackets.py`
* `per_asset_learner_test.py`
* `global_nn/last_year_test.py`
* `global_nn/in_sample_check.py`
* `harness_controls.py`
* `in_sample_all_strategies.py`
* `global_nn/input_lab.py`
* `global_nn/liquidity.py`
* `input_lab.py`
* `global_nn/signal_use_test.py`
* `moe/build_dataset.py`
* `moe/build_dataset_pool.py`
* `moe/walk_forward.py`
* `moe/evaluate.py`
* `moe/confirm_report.py`
* `moe/barrier_eval.py`
* `moe/barrier_stack.py`
* `moe/extremes_eval.py`
* `moe/risk_sizing_eval.py`
* `moe/train_final.py`
* `test_idea1_regime_bins.py`
* `test_idea2_shape_archetypes.py`
* `test_idea3_sax_bins.py`
* `test_idea4_dtw.py`
* `test_idea5_expectancy_brackets.py`
* `test_idea6_long_flat_policy.py`
* `test_idea7_market_context_gating.py`
* `test_idea8_dynamic_range_stops.py`
* `test_idea9_trend_filter.py`
* `test_idea10_breakeven_ratchet.py`
* `test_idea11_timesfm_governance.py`
* `test_idea12_relative_strength_ranking.py`
* `test_idea13_path_signatures.py`
* `test_idea14_gadf_mtf.py`
* `test_idea15_directional_changes.py`
* `test_idea16_phase_space_rqa.py`
* `test_idea17_forward_envelope_gating.py`
* `test_idea18_volatility_targeting.py`
* `test_idea19_time_decay_expiry.py`
* `test_idea20_pullback_in_trend.py`
* `test_idea21_risk_parity_portfolio.py`
* `test_idea22_risk_parity_with_analog_stops.py`
* `test_idea23_composite_distance_knn.py`
* `test_idea24_quality_gate_softmax.py`
* `test_idea25_orthogonal_feature_knn.py`
* `test_idea26_pca_cluster_knn.py`
* `test_idea27_full_input_pca.py`
* `learned_trend_test.py`
* `multiscale/eval_multiscale.py`
* `matlab_engine/multiscale_walkforward.m`
* `multiscale/blend_test.py`
* `multiscale/accuracy_vs_daily.py`
* `multiscale/stride_test.py`
* `matlab_engine/stride_walkforward.m`
* `multiscale/fan_average_test.py`
* `multiscale/agreement_gate_test.py`
* `multiscale/knn_weights_test.py`
* `multiscale/bracket_rules_test.py`
* `multiscale/percentile_entry_test.py`
* `multiscale/timescale_select_test.py`
* `swing_target_test.py`
* `swing_21d_4x_test.py`
* `knn_quick_tp_test.py`
* `min_rr_test.py` (`--tp-cap 5` for the +5% take-profit cap)
* `rr_gate_grid_test.py`
* `_novel_common.py` (shared helpers for the novel research harness: causal alignment, thin sampling, 21-day calendar block bootstrap CI)
* `test_bp_and_mapic.py` (Bandt-Pompe ordinal dynamics, WPE, NNPE, EMD Energy Entropy gates, MAPIC motif/discord shapelets)
* `test_gw_pool.py` (Gromov-Wasserstein relational matching: SLB, full FGW, Low-Rank FGW pooled analogs; GWAR dynamic graph forecasting)
* `test_distdf_mole.py` (RevIN + MoLE, FITS, TimeMixer, CycleNet, SparseTSF, RPMixer with exact entropic joint-OT DistDF vs MSE)
* `test_gpedm_shrec.py` (Hierarchical Bayesian / Multiview GP-EDM predictive laws vs 1/d analog voting, continuous-time SHREC driver screening)
* `test_gw_tpp_radar.py` (GW-regularized temporal point process Hawkes intensity for liquidity sweep and fakeout detection)

Notes
* Alignment: `make_inputs` feature row `r` describes bar `valid_idx(r)` (the last bar `N` never gets a row). The scripts
  here map row `r` to bar `off + r` with `off = bars - rows`, which is one bar later than the truth (`off + r - 1`). Labels
  therefore start one bar after the feature bar: nothing leaks and the conclusions are unaffected, but do not compare
  these scripts' dates one-for-one with the engine's exported dates.
* `export_features.m` only reads `matlab_engine/data/<ASSET>_1d.csv`; it never opens a parpool.
* `GARCH_Proxy_Vol` is the only non-causal feature in `make_inputs.m` (fitted on the full series); the scripts exclude it.
* `extra_panel.py` and `market_context.py` need network access (yfinance, FRED, Binance, alternative.me, DefiLlama).

---

## 2026-10-17: Exotic Mathematical Frameworks Research Campaign & Production Updates

### 1. Research Protocol & Scope
On **2026-10-17**, six exotic mathematical frameworks from recent literature were implemented in `scripts/research/` and subjected to walk-forward testing:
* **Assets:** 9 liquid instruments across crypto, equities, FX, and commodities (`BTC`, `ETH`, `GOLD`, `GOOGL`, `JPY_USD`, `NVDA`, `SP500`, `BRK_B`, `WTOIL`).
* **Test Window:** 2016–2026 walk-forward out-of-time (evaluated on non-overlapping 21-day holding periods, splits: 2016–2020 vs. 2021–2026).
* **Validation Rigor:** 2,000-draw 21-day calendar block-bootstrap 95% confidence intervals against unconditional asset drift (**Always Long**).
* **Acceptance Rule:** Pooled difference $> 0$, CI excluding 0, and outperformance in both 2016–2020 and 2021–2026.

---

### 2. The Exclusion Quarantine (Permanently Rejected Ideas)

The following architectures failed out-of-time testing and are permanently excluded from production:

| Failed Architecture | Script | Test Scale | Key Empirical Finding | Rationale for Permanent Quarantine |
| :--- | :--- | :---: | :--- | :--- |
| **Bandt–Pompe (BP) Entropy Gates** (`PE`, `WPE`, `NNPE`, `EMDEE`) | `test_bp_and_mapic.py` | $n = 2,501$ | Active vs. Inactive acc diff: $-0.05$pp to $-1.21$pp (95% CI spans 0: $[-4.06, +1.57]$). Active acc is $52.9\% - 53.5\%$ ($-6.0$pp vs. Long). | High ordinal permutation entropy is not "noise"; gating out low-entropy regimes discards profitable trend-following bars and worsens performance. |
| **MAPIC Matrix Profile Shapelets** | `test_bp_and_mapic.py` | $n = 2,501$ | Motifs/discords vs. random shapelets: $+0.25$pp (95% CI $[-0.03, +0.53]$). Rank IC is near zero ($0.05 - 0.18$) with sign flipping. | Fixed-length 1D shapelet archetypes lack market scale and volatility context; they carry zero statistically significant directional edge over random baselines. |
| **Gromov-Wasserstein (GW) Relational Pooling** | `test_gw_pool.py` | $n = 2,501$ | Pure relational FGW ($\alpha=1.0$): $54.30\%$; Low-Rank FGW ($r=5$): $55.82\%$ ($-3.64$pp vs. Long, CI $[-5.61, -1.72]$). | Preserving relational geometry across assets without absolute coordinate levels discards directional drift and momentum. |
| **GWAR Dynamic Graph Autoregression** | `test_gw_pool.py` | $n = 2,501$ | Fails to beat simple historical mean ($+0.0005$ RMSE, CI $[-0.0012, +0.0021]$). | Rolling correlation graphs overfit short-term asset co-movements and fail against stationary unconditional expectations. |
| **`DistDF` Joint-OT & Linear Backbones** (`MoLE`, `FITS`, `TimeMixer`, `CycleNet`, `SparseTSF`, `RPMixer`) | `test_distdf_mole.py` | $n = 26,370$ | Directional AUCs: $0.5051 - 0.5069$ (95% CI lower bounds $< 0.500$). `DistDF` joint-OT and MSE yield identical directional AUCs. | On daily financial time series, modern linear/frequency representations collapse to near-random directional skill. Joint-OT loss preserves variance but does not create directional rank accuracy. |
| **Liquidity Sweep Hawkes Radar** | `test_gw_tpp_radar.py` | $n = 411$ | Reversal strategy win rate: $45.74\%$ ($-14.72$pp vs. Long). Bearish sweeps shorted: $34.55\%$ win rate. Hawkes gate diff: $+2.84$pp (CI $[-3.06, +8.49]$). | Daily breakout sweeps in secular bull markets are continuation pullbacks rather than macro reversals; fading sweeps has severe negative expectancy. |

---

### 3. Adopted Production Changes (Implemented 2026-10-17)

Three components demonstrated statistically significant edges and were integrated into the core workflow:

#### A. S-Map (Sugihara Locally Weighted k-Nearest Neighbors)
* **File:** [`core/analog_engine.py`](file:///e:/GitHub/knn_trading_bots/core/analog_engine.py) (`compute_smap_knn_prediction`)
* **What Changed:** Replaced flat $0^{\text{th}}$-order inverse-distance neighbor averaging ($1/d$) with $1^{\text{st}}$-order local linear regression on the top-$k$ neighbors' PCA coordinates:
  $$\min_{\mathbf{C}} \sum_{i=1}^k w_i \left( y_i - (c_0 + \mathbf{C}^\top \mathbf{x}_i) \right)^2 + \lambda \|\mathbf{C}\|^2, \quad w_i = \exp\left(-\theta \frac{\|\mathbf{x}_i - \mathbf{x}^*\|}{\bar{d}}\right)$$
* **Empirical Validation:** **$57.74\%$** accuracy vs. **$55.62\%$** for $1/d$ kNN (**$+2.12$pp directional edge**, 95% CI **$[+0.23\text{pp}, +3.83\text{pp}]$**, outperforming in 8 of 11 walk-forward years; CRPS gain $+0.0142$, CI $[+0.0066, +0.0212]$).
* **Core Preservation:** The engine remains 100% kNN / historical analog matching. Only the neighbor voting mechanism was upgraded from degree-0 (flat average) to degree-1 (local tangent hyperplane).

#### B. GP-ARD Calibrated Dynamic Uncertainty Sizing
* **File:** [`core/analog_engine.py`](file:///e:/GitHub/knn_trading_bots/core/analog_engine.py) (`compute_gp_ard_uncertainty`)
* **What Changed:** Added Gaussian Process regression with Automatic Relevance Determination (ARD) covariance over neighbor coordinates to output $(\mu, \sigma)$ and export calibrated $80\%$ credible bounds:
  $$\text{bracket\_80\_lower} = \hat{y} - 1.282 \sigma, \quad \text{bracket\_80\_upper} = \hat{y} + 1.282 \sigma$$
* **Empirical Validation:** Nominal 80% prediction intervals achieved **$80.4\%$ empirical coverage** (95% CI **$[78.3\%, 82.6\%]$**, **Calibrated = True**), with a narrower interval width ($2.88$ vs $3.19$ for climatology).
* **Usage:** Used strictly for bracket sizing and risk stops (NOT directional classification).

#### C. Causal Macro Driver Screening (SHREC & CCS)
* **File:** [`core/market_context.py`](file:///e:/GitHub/knn_trading_bots/core/market_context.py) (`CAUSAL_DRIVERS_BY_ASSET`, `filter_causal_drivers`)
* **What Changed:** Enforced continuous-time spectral manifold embedding (SHREC) and rank-weighted convergent cross-mapping (CCS) with phase-randomized surrogate testing ($p \le 0.05 / M$) to prune macro feature panels down to verified causal drivers per asset.
* **Empirical Validation:** **$59.13\%$** accuracy vs. **$56.20\%$** for unpruned macro regression (**$+2.93$pp gain**, 95% CI **$[+1.06\text{pp}, +4.96\text{pp}]$**, outperforming in 9 of 11 walk-forward years). Eliminates macro noise dilution.

