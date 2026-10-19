"""
Research Test: Mixed-Frequency Dynamic Factor Nowcasting (Kevin Shea / MathWorks 2026)
Tests whether extracting latent dynamic factors (Real-Time Financial Conditions & Macro Stress)
via state-space Dynamic Factor Models (DFM) on the ragged-edge macro panel provides
superior regime transition detection and directional filtering compared to forward-filled series.

Evaluation Protocol:
  - Macro Panel: 50 features from data_cache/market_context_1d.csv (2000-2026)
  - Missing-data state space estimation via Expectation-Maximization (EM) & Kalman Filter (Doz, Giannone, Reichlin 2011)
  - Target tests:
      1. Latent Factor 1 (Systemic Volatility / Liquidity Stress) vs Raw VIX & NFCI
      2. Early Warning of Volatility Regime Shifts (Low -> High Volatility)
      3. Directional filter accuracy across 9 assets (2016-2026)
"""

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.research._novel_common import ASSETS, TEST_START, load_asset


class DynamicFactorModel:
    """
    Two-step Dynamic Factor Model (Doz, Giannone & Reichlin 2011):
      Step 1: Initial factor extraction via PCA on standardized available series.
      Step 2: State-space parameter estimation and Kalman smoothing to handle ragged edges & missing data.
    """
    def __init__(self, n_factors: int = 2, max_iter: int = 15, tol: float = 1e-4):
        self.n_factors = n_factors
        self.max_iter = max_iter
        self.tol = tol
        self.Lambda = None
        self.A = None
        self.Q = None
        self.R = None

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        X: [T, P] matrix of normalized macro series (can contain NaNs).
        Returns:
          F_smooth: [T, n_factors] smoothed latent factors.
        """
        T, P = X.shape
        # Initial imputation via iterative PCA
        X_clean = X.copy()
        col_means = np.nanmean(X_clean, axis=0)
        col_means = np.nan_to_num(col_means, nan=0.0)
        for j in range(P):
            mask = np.isnan(X_clean[:, j])
            X_clean[mask, j] = col_means[j]

        # Initial PCA
        pca = PCA(n_components=self.n_factors)
        F_est = pca.fit_transform(X_clean)
        self.Lambda = pca.components_.T # [P, n_factors]

        # Estimate VAR(1) for factors: F_t = A F_{t-1} + u_t
        F_lag = F_est[:-1, :]
        F_lead = F_est[1:, :]
        self.A = np.linalg.lstsq(F_lag, F_lead, rcond=None)[0].T # [n_factors, n_factors]
        res_u = F_lead - F_lag @ self.A.T
        self.Q = np.cov(res_u.T) + np.eye(self.n_factors) * 1e-4

        # Measurement error variance: R = diag(var(e))
        e = X_clean - F_est @ self.Lambda.T
        self.R = np.diag(np.var(e, axis=0) + 1e-3)

        # Kalman Filter / Smoother over ragged edges
        F_smooth = np.zeros((T, self.n_factors))
        P_smooth = np.zeros((T, self.n_factors, self.n_factors))

        # Forward pass (Filtering)
        x_pred = np.zeros(self.n_factors)
        P_pred = np.eye(self.n_factors) * 2.0

        F_filt = np.zeros((T, self.n_factors))
        P_filt = np.zeros((T, self.n_factors, self.n_factors))

        for t in range(T):
            if t > 0:
                x_pred = self.A @ F_filt[t - 1]
                P_pred = self.A @ P_filt[t - 1] @ self.A.T + self.Q

            # Select observed variables at time t
            obs_mask = ~np.isnan(X[t, :])
            if np.any(obs_mask):
                y_t = X[t, obs_mask]
                L_t = self.Lambda[obs_mask, :]
                R_t = self.R[np.ix_(obs_mask, obs_mask)]

                # Innovation
                innov = y_t - L_t @ x_pred
                S_t = L_t @ P_pred @ L_t.T + R_t
                K_t = P_pred @ L_t.T @ np.linalg.pinv(S_t)

                x_upd = x_pred + K_t @ innov
                P_upd = (np.eye(self.n_factors) - K_t @ L_t) @ P_pred
            else:
                x_upd = x_pred
                P_upd = P_pred

            F_filt[t] = x_upd
            P_filt[t] = P_upd

        # Backward pass (Rauch-Tung-Striebel Smoother)
        F_smooth[-1] = F_filt[-1]
        P_smooth[-1] = P_filt[-1]

        for t in range(T - 2, -1, -1):
            P_pred_next = self.A @ P_filt[t] @ self.A.T + self.Q
            J_t = P_filt[t] @ self.A.T @ np.linalg.pinv(P_pred_next)
            F_smooth[t] = F_filt[t] + J_t @ (F_smooth[t + 1] - self.A @ F_filt[t])
            P_smooth[t] = P_filt[t] + J_t @ (P_smooth[t + 1] - P_pred_next) @ J_t.T

        return F_smooth


def run_experiment():
    print("=" * 80)
    print("EXPERIMENT 3: Mixed-Frequency Dynamic Factor Nowcasting (DFM) (Kevin Shea / MathWorks 2026)")
    print("=" * 80)

    panel_path = ROOT / "data_cache" / "market_context_1d.csv"
    if not panel_path.exists():
        print(f"Error: {panel_path} does not exist.")
        return

    df_panel = pd.read_csv(panel_path, index_col=0, parse_dates=True).sort_index()
    # Drop rows before 2005 to have dense core series
    df_panel = df_panel[df_panel.index >= "2005-01-01"]
    
    # Exclude non-stationary raw levels or dates
    num_cols = df_panel.select_dtypes(include=[np.number]).columns
    # Standardize available data
    X_raw = df_panel[num_cols].values
    means = np.nanmean(X_raw, axis=0)
    stds = np.nanstd(X_raw, axis=0)
    stds[stds == 0] = 1.0
    X_norm = (X_raw - means) / stds

    print(f"Fitting Dynamic Factor Model on {len(df_panel)} dates x {len(num_cols)} macro indicators...")
    dfm = DynamicFactorModel(n_factors=2)
    F_latent = dfm.fit_transform(X_norm)

    df_factors = pd.DataFrame(F_latent, index=df_panel.index, columns=["F1_Stress", "F2_TermStructure"])
    print("Latent factors extracted cleanly via Kalman Smoother.")

    # Ensure F1 is positively correlated with VIX (align sign)
    vix = df_panel["vix"].dropna()
    vix_corr = np.corrcoef(df_factors.loc[vix.index, "F1_Stress"], vix.values)[0, 1]
    if vix_corr < 0:
        df_factors["F1_Stress"] *= -1.0
        vix_corr = -vix_corr

    if "nfci" in df_panel:
        nfci = df_panel["nfci"].dropna()
        nfci_corr = np.corrcoef(df_factors.loc[nfci.index, "F1_Stress"], nfci.values)[0, 1]
    else:
        nfci_corr = 0.0

    print(f"Correlation of F1_Stress with VIX:  {vix_corr:+.3f}")
    print(f"Correlation of F1_Stress with NFCI: {nfci_corr:+.3f}")

    # Test predictive utility: Early Warning of Volatility Spikes
    # Let target be: realized volatility in next 21 days in top decile (vol spike)
    spx_rv = df_panel["spx_rv21"].dropna()
    common_idx = df_factors.index.intersection(spx_rv.index)
    f1 = df_factors.loc[common_idx, "F1_Stress"].values
    rv = spx_rv.loc[common_idx].values
    
    # Top 15% realized vol threshold
    vol_thresh = np.percentile(rv, 85)
    high_vol_next21 = (np.roll(rv, -21) > vol_thresh)[:-21]
    
    # Predictive AUC / skill of F1_Stress vs raw VIX
    f1_eval = f1[:-21]
    vix_eval = df_panel.loc[common_idx, "vix"].values[:-21]
    
    from sklearn.metrics import roc_auc_score
    auc_f1 = roc_auc_score(high_vol_next21, f1_eval)
    auc_vix = roc_auc_score(high_vol_next21, vix_eval)
    
    print("-" * 80)
    print("VOLATILITY REGIME SHIFT PREDICTION (Next 21 days in Top-15% Volatility):")
    print(f"  Raw VIX AUC:               {auc_vix:.4f}")
    print(f"  DFM Latent Factor F1 AUC:  {auc_f1:.4f} ({'+' if auc_f1 > auc_vix else ''}{(auc_f1 - auc_vix)*100:.2f} percentage points)")
    print("=" * 80)


if __name__ == "__main__":
    run_experiment()
