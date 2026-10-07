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
* `kronos_test.py`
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

Notes
* Alignment: `make_inputs` feature row `r` describes bar `valid_idx(r)` (the last bar `N` never gets a row). The scripts
  here map row `r` to bar `off + r` with `off = bars - rows`, which is one bar later than the truth (`off + r - 1`). Labels
  therefore start one bar after the feature bar: nothing leaks and the conclusions are unaffected, but do not compare
  these scripts' dates one-for-one with the engine's exported dates.
* `export_features.m` only reads `matlab_engine/data/<ASSET>_1d.csv`; it never opens a parpool.
* `GARCH_Proxy_Vol` is the only non-causal feature in `make_inputs.m` (fitted on the full series); the scripts exclude it.
* `extra_panel.py` and `market_context.py` need network access (yfinance, FRED, Binance, alternative.me, DefiLlama).
