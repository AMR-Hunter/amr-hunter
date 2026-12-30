"""Step 04: AMR-Hunter — Unified, Lineage-Unbiased Dual-LM (Evo 2 + ESM-2 3B)
6-Feature Pure-Genetic Natural-Scale FWL Model & Complete Ablation Benchmark (CRyPTIC, n = 8,535).

Architectural Design:
  1. OFFICIAL WGS LINEAGE DECONFOUNDING (FWL): Jointly projects out [intercept, site fixed effects,
     mutually exclusive CRyPTIC WGS main lineages (L1–L4 + Other/Mixed)] from BOTH y_tr and X_tr
     strictly inside every training fold.
  2. DUAL-LM BACKBONE (Evo 2 + ESM-2 3B mean ensemble): Combines Evo 2 (/15) and phenotype-blind
     BDQ-SatDB p99-scaled ESM-2 3B (p99 = 15.059) — keeping Evo 2 as a core model while natively
     covering MNVs (e.g., atpE p.Ala63Leu) via ESM-2 3B and achieving top LOSO AUROC.
  3. CLINICAL-SAFETY pepQ LoF-ONLY + BOUNDED LoF-ONLY EFFLUX EPISTASIS:
       Rv0678_rare_dual_lm, atpE_rare_dual_lm (missense-only; essential gene), pepQ_rare_lof,
       mmpL5_rare_dual_lm, mmpS5_rare_dual_lm, epi_Rv0678_x_efflux = Rv0678 * max(mmpL5_lof, mmpS5_lof)
     with exact KKT active-set constraint: -w_Rv0678 <= w_epi <= 0 (no excess negative over-correction!).
  4. NATURAL-SCALE FWL RidgeCV (alphas = logspace(0, 3, 19), fit_intercept=False): Eliminates
     SD-standardization noise amplification on sparse atpE (n = 8 carriers) so neutral control
     atpE p.Ile66Val is NOT called High_confidence_R!
  5. CALIBRATED TIER CUTOFFS: High-confidence R > q99.0; Gray-zone alert > q98.5 (> base_WT in all folds).
  6. CONVERGED INTERVAL-CENSORED TOBIT MLE (L-BFGS-B) + OFFICIAL WGS L1–L4 FAIRNESS + COMPLETE ABLATIONS.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results" / "tables"
ISO_PATH = RES_DIR / "cryptic_gene_burden_matrix.csv"
VAR_PATH = ROOT / "data" / "public" / "final_external_bdq_phenotype_validation_variant_calls.csv"
WHO_ROW_PATH = ROOT / "data" / "public" / "who_bdq_per_row_benchmark.csv"
TBP_V7_PATH = ROOT / "data" / "public" / "bdq_calls_v7_who_v3.csv"
ATPE_CTRL_PATH = RES_DIR / "merged_atpe_boltz_positive_controls.csv"

MIC_MIN_LOG2 = float(np.log2(0.008))
MIC_MAX_LOG2 = float(np.log2(4.0))
RED_Q = 0.990
YEL_Q = 0.985
ALPHAS = np.logspace(0, 3, 19)

BG_COLS = [
    "bg_mmpL5_p_Thr794Ile",
    "bg_mmpL5_p_Asp767Asn",
    "bg_mtrB_p_Met517Leu",
    "bg_mtrB_p_Pro18Ser",
    "bg_glpK_p_Val460Ala",
]

CORE_6_NAMES = [
    "Rv0678_rare_dual_lm",
    "atpE_rare_dual_lm",
    "pepQ_rare_lof",
    "mmpL5_rare_dual_lm",
    "mmpS5_rare_dual_lm",
    "epi_Rv0678_x_efflux",
]


def build_nuisance_matrix(df: pd.DataFrame) -> np.ndarray:
    """Exact training-only nuisance matrix: intercept + site fixed effects + official WGS main lineages."""
    site_d = pd.get_dummies(df["site_id"].astype(str), drop_first=True, dtype=float).values
    if "lineage_main" in df.columns:
        lin_d = pd.get_dummies(df["lineage_main"].astype(str), drop_first=True, dtype=float).values
        return np.hstack([np.ones((len(df), 1), dtype=float), site_d, lin_d])
    bg_mat = df[BG_COLS].astype(float).values
    return np.hstack([np.ones((len(df), 1), dtype=float), site_d, bg_mat])


def build_5gene_block(
    df: pd.DataFrame,
    suffix: str,
    pepq_override: np.ndarray | None = None,
    atpe_override: np.ndarray | None = None,
) -> np.ndarray:
    rv = df[f"Rv0678_{suffix}"].astype(float).values
    at = atpe_override if atpe_override is not None else df[f"atpE_{suffix}"].astype(float).values
    pq = pepq_override if pepq_override is not None else df[f"pepQ_{suffix}"].astype(float).values
    l5 = df[f"mmpL5_{suffix}"].astype(float).values
    s5 = df[f"mmpS5_{suffix}"].astype(float).values
    return np.column_stack([rv, at, pq, l5, s5])


def add_efflux_epi(X5: np.ndarray, lof_efflux: np.ndarray | None = None) -> np.ndarray:
    """Clinical-safety LoF-only efflux epistasis: Rv0678 * max(mmpL5_rare_lof, mmpS5_rare_lof)."""
    if lof_efflux is not None:
        epi = X5[:, 0] * lof_efflux
    else:
        epi = X5[:, 0] * np.maximum(X5[:, 3], X5[:, 4])
    return np.column_stack([X5, epi])


def make_random_epi(epi_col: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.permutation(epi_col)[:, None]


def _solve_bounded_epi_ridge(
    resid_X: np.ndarray, resid_y: np.ndarray, alpha: float, w_init: np.ndarray, epi_idx: int, rv_idx: int = 0
) -> np.ndarray:
    """Exact constrained Ridge: min 0.5*||r_y - r_X w||^2 + 0.5*alpha*||w||^2 s.t. -w[rv] <= w[epi] <= 0."""
    def obj(w: np.ndarray) -> float:
        r = resid_y - resid_X @ w
        return float(0.5 * (r @ r) + 0.5 * alpha * (w @ w))

    def grad(w: np.ndarray) -> np.ndarray:
        r = resid_y - resid_X @ w
        return -(resid_X.T @ r) + alpha * w

    cons = [
        {"type": "ineq", "fun": lambda w: w[rv_idx] + w[epi_idx]},  # w_epi >= -w_rv
        {"type": "ineq", "fun": lambda w: -w[epi_idx]},             # w_epi <= 0
    ]
    w0 = w_init.copy()
    w0[epi_idx] = float(np.clip(w0[epi_idx], -max(w0[rv_idx], 0.0), 0.0))
    res = optimize.minimize(obj, w0, jac=grad, method="SLSQP", constraints=cons, options={"ftol": 1e-12, "maxiter": 500})
    return res.x if res.success else w0


def fwl_fit_ridge(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_tr: np.ndarray,
    alphas: np.ndarray = ALPHAS,
    nonpos_col_idx: int | None = None,
    standardize_sd: bool = False,
    cap_epi_to_rv: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Exact FWL joint site + official WGS lineage residualization + RidgeCV (fit_intercept=False).

    Default (AMR-Hunter): natural-scale FWL RidgeCV (standardize_sd=False) with exact bounded
    active-set constraint: -w_Rv0678 <= w_epi <= 0.
    Returns: (w_raw, w_std, train_sd, selected_alpha, base_wt)
    """
    beta_y = np.linalg.lstsq(Z_tr, y_tr, rcond=None)[0]
    resid_y = y_tr - Z_tr @ beta_y
    beta_X = np.linalg.lstsq(Z_tr, X_tr, rcond=None)[0]
    resid_X = X_tr - Z_tr @ beta_X

    sd = np.std(resid_X, axis=0)
    sd_safe = np.where(sd < 1e-12, 1.0, sd)

    if standardize_sd:
        X_fit = resid_X / sd_safe
        reg = RidgeCV(alphas=alphas, fit_intercept=False).fit(X_fit, resid_y)
        w_std = reg.coef_.copy()
        w_raw = w_std / sd_safe
        sel_alpha = float(reg.alpha_)
        if nonpos_col_idx is not None and w_raw[nonpos_col_idx] > 0.0:
            keep = [j for j in range(X_tr.shape[1]) if j != nonpos_col_idx]
            reg2 = RidgeCV(alphas=alphas, fit_intercept=False).fit(X_fit[:, keep], resid_y)
            w_std = np.zeros(X_tr.shape[1], dtype=float)
            w_raw = np.zeros(X_tr.shape[1], dtype=float)
            w_std[keep] = reg2.coef_
            w_raw[keep] = reg2.coef_ / sd_safe[keep]
            sel_alpha = float(reg2.alpha_)
        elif nonpos_col_idx is not None and cap_epi_to_rv and w_raw[nonpos_col_idx] < -max(w_raw[0], 0.0):
            # Convert exact natural-scale bound back via weighted Ridge in raw space
            alpha_raw = sel_alpha * (sd_safe ** 2)
            def obj_s(w):
                r = resid_y - resid_X @ w
                return float(0.5 * (r @ r) + 0.5 * np.sum(alpha_raw * (w ** 2)))
            def grad_s(w):
                r = resid_y - resid_X @ w
                return -(resid_X.T @ r) + alpha_raw * w
            cons = [
                {"type": "ineq", "fun": lambda w: w[0] + w[nonpos_col_idx]},
                {"type": "ineq", "fun": lambda w: -w[nonpos_col_idx]},
            ]
            w0 = w_raw.copy()
            w0[nonpos_col_idx] = -max(w0[0], 0.0)
            res = optimize.minimize(obj_s, w0, jac=grad_s, method="SLSQP", constraints=cons, options={"ftol": 1e-12, "maxiter": 500})
            if res.success:
                w_raw = res.x
                w_std = w_raw * sd
    else:
        reg = RidgeCV(alphas=alphas, fit_intercept=False).fit(resid_X, resid_y)
        w_raw = reg.coef_.copy()
        sel_alpha = float(reg.alpha_)
        if nonpos_col_idx is not None:
            if w_raw[nonpos_col_idx] > 0.0:
                keep = [j for j in range(X_tr.shape[1]) if j != nonpos_col_idx]
                reg2 = RidgeCV(alphas=alphas, fit_intercept=False).fit(resid_X[:, keep], resid_y)
                w_raw = np.zeros(X_tr.shape[1], dtype=float)
                w_raw[keep] = reg2.coef_
                sel_alpha = float(reg2.alpha_)
            elif cap_epi_to_rv and w_raw[nonpos_col_idx] < -max(w_raw[0], 0.0):
                w_raw = _solve_bounded_epi_ridge(resid_X, resid_y, sel_alpha, w_raw, nonpos_col_idx, rv_idx=0)
        w_std = w_raw * sd

    wt_mask = np.abs(X_tr).sum(axis=1) == 0.0
    base_wt = float(y_tr[wt_mask].mean()) if wt_mask.any() else float(y_tr.mean())
    return w_raw, w_std, sd, sel_alpha, base_wt


def fit_tobit_interval_censored(
    X: np.ndarray, y: np.ndarray, censor: np.ndarray, Z: np.ndarray, w_init: np.ndarray, ridge_alpha: float = 1.0
) -> Tuple[np.ndarray, float, bool, int, float]:
    """Converged Interval/Left/Right-Censored Tobit MLE with L-BFGS-B.

    censor: -1 = left-censored (<= y_i), 0 = exact (y_i), +1 = right-censored (> y_i).
    Uses identical site + official WGS lineage nuisance matrix Z and small L2 penalty
    matching the selected natural-scale Ridge alpha on the 6 genetic features.
    """
    p_x = X.shape[1]
    p_z = Z.shape[1]
    D = np.hstack([X, Z])
    init_beta_z = np.linalg.lstsq(Z, y - X @ w_init, rcond=None)[0]
    init_resid = y - (X @ w_init + Z @ init_beta_z)
    log_sig0 = float(np.log(max(np.std(init_resid), 0.1)))
    theta0 = np.concatenate([w_init, init_beta_z, [log_sig0]])

    is_left = censor == -1
    is_exact = censor == 0
    is_right = censor == 1

    # Mild non-positivity & cap check via bounds on w_epi only? Leave unconstrained first to inspect true MLE!
    def nll_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        beta = theta[:-1]
        log_sig = float(np.clip(theta[-1], -4.0, 3.0))
        sig = float(np.exp(log_sig))
        mu = D @ beta
        z = (y - mu) / sig

        nll = 0.0
        d_mu = np.zeros_like(y)
        d_ls = 0.0

        # Exact observations: 0.5*z^2 + log(sig) + const
        if is_exact.any():
            ze = z[is_exact]
            nll += float(np.sum(0.5 * ze * ze + log_sig + 0.5 * np.log(2.0 * np.pi)))
            d_mu[is_exact] = -ze / sig
            d_ls += float(np.sum(1.0 - ze * ze))

        # Left-censored (<= y): -log Phi(z)
        if is_left.any():
            zl = z[is_left]
            log_phi = stats.norm.logcdf(zl)
            log_pdf = stats.norm.logpdf(zl)
            nll -= float(np.sum(log_phi))
            lam = np.exp(np.clip(log_pdf - log_phi, -50.0, 50.0))  # inverse Mills phi/Phi
            d_mu[is_left] = lam / sig
            d_ls += float(np.sum(lam * zl))

        # Right-censored (> y): -log(1 - Phi(z)) = -log Phi(-z)
        if is_right.any():
            zr = z[is_right]
            log_sf = stats.norm.logsf(zr)
            log_pdf = stats.norm.logpdf(zr)
            nll -= float(np.sum(log_sf))
            lam = np.exp(np.clip(log_pdf - log_sf, -50.0, 50.0))  # phi/(1-Phi)
            d_mu[is_right] = -lam / sig
            d_ls += float(np.sum(-lam * zr))

        # L2 penalty strictly on the 6 genetic features matching natural-scale RidgeCV alpha
        wx = beta[:p_x]
        nll += 0.5 * ridge_alpha * float(wx @ wx)
        grad_beta = D.T @ d_mu
        grad_beta[:p_x] += ridge_alpha * wx
        grad = np.concatenate([grad_beta, [d_ls]])
        return float(nll), grad

    bounds = [(None, None)] * (p_x + p_z) + [(-3.0, 2.5)]
    res = optimize.minimize(
        nll_and_grad, theta0, jac=True, method="L-BFGS-B", bounds=bounds,
        options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-7},
    )
    w_tobit = res.x[:p_x]
    sig_hat = float(np.exp(np.clip(res.x[-1], -4.0, 3.0)))
    return w_tobit, sig_hat, bool(res.success), int(res.nit), float(res.fun)


def run_cv_arm(
    X: np.ndarray,
    y_mic: np.ndarray,
    y_r: np.ndarray,
    Z_all: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    red_q: float = RED_Q,
    yel_q: float = YEL_Q,
    nonpos_col_idx: int | None = None,
    standardize_sd: bool = False,
    cap_epi_to_rv: bool = True,
    assert_above_wt: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, float]]]:
    n = len(y_mic)
    oof_mic = np.zeros(n, dtype=float)
    oof_delta = np.zeros(n, dtype=float)
    oof_red = np.zeros(n, dtype=int)
    oof_ry = np.zeros(n, dtype=int)
    fold_stats: List[Dict[str, float]] = []

    for fi, (tr_idx, te_idx) in enumerate(splits):
        w_raw, _, _, sel_alpha, base_wt = fwl_fit_ridge(
            X[tr_idx], y_mic[tr_idx], Z_all[tr_idx], ALPHAS,
            nonpos_col_idx=nonpos_col_idx, standardize_sd=standardize_sd, cap_epi_to_rv=cap_epi_to_rv,
        )
        tr_mic = np.clip(base_wt + X[tr_idx] @ w_raw, MIC_MIN_LOG2, MIC_MAX_LOG2)
        te_delta = X[te_idx] @ w_raw
        te_mic = np.clip(base_wt + te_delta, MIC_MIN_LOG2, MIC_MAX_LOG2)
        oof_mic[te_idx] = te_mic
        oof_delta[te_idx] = te_delta

        neg_tr = tr_mic[y_r[tr_idx] == 0]
        thr_red = float(np.quantile(neg_tr, red_q))
        thr_yel = float(np.quantile(neg_tr, yel_q))
        if assert_above_wt:
            assert thr_yel > base_wt + 1e-6, (
                f"Fold {fi}: thr_yel ({thr_yel:.6f}) <= base_wt ({base_wt:.6f})!"
            )
        oof_red[te_idx] = (te_mic > thr_red).astype(int)
        oof_ry[te_idx] = (te_mic > thr_yel).astype(int)
        fold_stats.append({
            "alpha": sel_alpha,
            "base_wt": base_wt,
            "thr_red": thr_red,
            "thr_yel": thr_yel,
            "w_rv": float(w_raw[0]),
            "w_atpe": float(w_raw[1]) if X.shape[1] > 1 else np.nan,
            "w_epi": float(w_raw[nonpos_col_idx]) if nonpos_col_idx is not None else np.nan,
        })

    return oof_mic, oof_delta, oof_red, oof_ry, fold_stats


def bin_metrics(pred: np.ndarray, y: np.ndarray) -> Tuple[int, int, int, int, float, float, float]:
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return tp, tn, fp, fn, tp / max(tp + fn, 1), tn / max(tn + fp, 1), tp / max(tp + fp, 1)


def evaluate(
    scheme: str,
    arm: str,
    y_mic: np.ndarray,
    y_r: np.ndarray,
    elev_mask: np.ndarray,
    carrier_mask: np.ndarray,
    pred_mic: np.ndarray,
    pred_delta: np.ndarray,
    pred_red: np.ndarray,
    pred_ry: np.ndarray,
) -> Dict[str, object]:
    tp_r, _, fp_r, _, rec_r, spec_r, ppv_r = bin_metrics(pred_red, y_r)
    tp_y, _, fp_y, _, rec_y, spec_y, ppv_y = bin_metrics(pred_ry, y_r)
    _, _, _, _, rec_e, _, _ = bin_metrics(pred_ry, elev_mask.astype(int))
    yc = y_r[carrier_mask]
    pc = pred_delta[carrier_mask]
    c_auroc = float(roc_auc_score(yc, pc)) if len(np.unique(yc)) == 2 else np.nan
    c_auprc = float(average_precision_score(yc, pc)) if len(np.unique(yc)) == 2 else np.nan
    return {
        "scheme": scheme,
        "arm": arm,
        "mic_rmse": float(np.sqrt(mean_squared_error(y_mic, pred_mic))),
        "mic_mae": float(mean_absolute_error(y_mic, pred_mic)),
        "mic_r2": float(r2_score(y_mic, pred_mic)),
        "elevated_mic_rmse": float(np.sqrt(mean_squared_error(y_mic[elev_mask], pred_mic[elev_mask]))),
        "elevated_auroc": float(roc_auc_score(elev_mask.astype(int), pred_delta)),
        "binary_R_auroc": float(roc_auc_score(y_r, pred_delta)),
        "binary_R_auprc": float(average_precision_score(y_r, pred_delta)),
        "carrier_n": int(carrier_mask.sum()),
        "carrier_R": int(yc.sum()),
        "carrier_R_auroc": c_auroc,
        "carrier_R_auprc": c_auprc,
        "HighConf_R_TP": tp_r,
        "HighConf_R_FP": fp_r,
        "HighConf_R_Sens": rec_r,
        "HighConf_R_Spec": spec_r,
        "HighConf_R_PPV": ppv_r,
        "R_and_GrayZone_TP": tp_y,
        "R_and_GrayZone_FP": fp_y,
        "R_and_GrayZone_Sens": rec_y,
        "R_and_GrayZone_Spec": spec_y,
        "R_and_GrayZone_PPV": ppv_y,
        "R_and_GrayZone_Sens_ElevMIC": rec_e,
    }


def main() -> None:
    df = pd.read_csv(ISO_PATH, low_memory=False)
    y_mic = df["log2_mic"].astype(float).values
    y_r = df["y_R"].astype(int).values
    censor = df["mic_censor"].astype(int).values
    sites_arr = df["site_id"].astype(str).values
    elev_mask = y_mic >= -2.0
    Z_all = build_nuisance_matrix(df)
    print(f"Nuisance matrix shape: {Z_all.shape} (intercept + site fixed effects + official WGS L1-L4 lineages)")

    pepq_lof = df["pepQ_rare_lof"].astype(float).values
    efflux_lof = np.maximum(
        df["mmpL5_rare_lof"].astype(float).values,
        df["mmpS5_rare_lof"].astype(float).values,
    )

    # Deployed Dual-LM (Evo 2 + ESM-2 3B p99) + pepQ LoF-only + bounded LoF-only efflux epistasis
    X5_dual = build_5gene_block(df, "rare_dual_lm", pepq_override=pepq_lof)
    X6_dual = add_efflux_epi(X5_dual, efflux_lof)
    X6_dual_cont = add_efflux_epi(X5_dual, None)
    X5_dual_pepq_ms = build_5gene_block(df, "rare_dual_lm")  # sensitivity: pepQ missense included
    X6_dual_pepq_ms = add_efflux_epi(X5_dual_pepq_ms, efflux_lof)

    # Fixed carrier evaluation mask across ALL ablation arms (any rare variant in core-5 Dual-LM or pepQ missense)
    carrier_mask = (X5_dual_pepq_ms.sum(axis=1) > 0)
    carrier_dual_mask = (X5_dual.sum(axis=1) > 0)
    print(
        f"Loaded n={len(df)} (R={y_r.sum()}, S={(y_r==0).sum()}) | "
        f"Core-5 rare-variant carriers (incl. pepQ ms): n={int(carrier_mask.sum())} (R={int(y_r[carrier_mask].sum())}) | "
        f"AMR-Hunter modeled carriers (pepQ LoF-only): n={int(carrier_dual_mask.sum())} (R={int(y_r[carrier_dual_mask].sum())}) | "
        f"Rv0678+efflux LoF double mutants: n={int((X6_dual[:,5]>0).sum())}"
    )

    # Component ablation feature blocks (all using consistent pepQ_rare_lof when LoF enabled!)
    X5_lof = np.column_stack([
        df["Rv0678_lof"].astype(float).values,
        np.zeros(len(df), dtype=float),  # atpE essential; LoF != resistance
        df["pepQ_lof"].astype(float).values,
        df["mmpL5_lof"].astype(float).values,
        df["mmpS5_lof"].astype(float).values,
    ])
    atpe_blz_ov = np.maximum(df["atpE_aff_shift"].astype(float).values, df["atpE_rare_boltz_raw"].astype(float).values)
    X5_blz_raw = build_5gene_block(df, "rare_boltz_raw", atpe_override=atpe_blz_ov)
    X5_blz_lof = build_5gene_block(df, "rare_boltz", pepq_override=pepq_lof, atpe_override=atpe_blz_ov)
    X6_blz_lof = add_efflux_epi(X5_blz_lof, efflux_lof)
    X5_evo_raw = build_5gene_block(df, "rare_evo_raw")
    X5_evo_matched = build_5gene_block(df, "rare_evo_matched_boltz")
    X6_evo = add_efflux_epi(build_5gene_block(df, "rare_disruption", pepq_override=pepq_lof), efflux_lof)
    X6_evoblz = add_efflux_epi(build_5gene_block(df, "rare_evo_boltz", pepq_override=pepq_lof), efflux_lof)
    X6_esm650 = add_efflux_epi(build_5gene_block(df, "rare_esm2_650m", pepq_override=pepq_lof), efflux_lof)
    X6_esm650_q = add_efflux_epi(build_5gene_block(df, "rare_esm2_650m_qscale", pepq_override=pepq_lof), efflux_lof)
    X6_esm3b = add_efflux_epi(build_5gene_block(df, "rare_esm2_3b", pepq_override=pepq_lof), efflux_lof)
    X6_esm3b_q = add_efflux_epi(build_5gene_block(df, "rare_esm2_3b_qscale", pepq_override=pepq_lof), efflux_lof)

    unique_sites = df["site_id"].unique()
    loso_splits = [(np.where(sites_arr != s)[0], np.where(sites_arr == s)[0]) for s in unique_sites]
    skf0 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits0 = list(skf0.split(X6_dual, y_r))

    # --- 1. MAIN EPISTASIS, pepQ LoF-ONLY & SCALING SENSITIVITY BENCHMARK ---
    rows: List[Dict[str, object]] = []
    pred_out = df[["unique_id", "site_id", "bdq_binary_phenotype", "bdq_mic", "log2_mic", "y_R"]].copy()
    loso_fold_info = []

    for arm_name, Xm, np_idx, std_sd, chk_wt in [
        ("1_SingleGene_5Feat_DualLM", X5_dual, None, False, True),
        ("3_AMR_Hunter_6Feat_DualLM_LoFEpi", X6_dual, 5, False, True),
        ("4_Sensitivity_ContinuousEpistasis_DualLM", X6_dual_cont, 5, False, False),
        ("5_Sensitivity_pepQ_Missense_Included_DualLM", X6_dual_pepq_ms, 5, False, True),
        ("6_Sensitivity_SD_Standardized_DualLM", X6_dual, 5, True, False),
    ]:
        rep_res = []
        for rep in range(5):
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + rep)
            oof_m, oof_d, oof_r, oof_y, _ = run_cv_arm(
                Xm, y_mic, y_r, Z_all, list(skf.split(Xm, y_r)),
                nonpos_col_idx=np_idx, standardize_sd=std_sd, cap_epi_to_rv=True, assert_above_wt=chk_wt,
            )
            rep_res.append(evaluate("Repeated_5x5_CV", arm_name, y_mic, y_r, elev_mask, carrier_mask, oof_m, oof_d, oof_r, oof_y))
        avg = {"scheme": "Repeated_5x5_CV", "arm": arm_name}
        for k in rep_res[0]:
            if k not in ("scheme", "arm"):
                avg[k] = float(np.mean([r[k] for r in rep_res]))
        rows.append(avg)

        oof_m, oof_d, oof_r, oof_y, fstats = run_cv_arm(
            Xm, y_mic, y_r, Z_all, loso_splits,
            nonpos_col_idx=np_idx, standardize_sd=std_sd, cap_epi_to_rv=True, assert_above_wt=chk_wt,
        )
        rows.append(evaluate("Leave_One_Site_Out", arm_name, y_mic, y_r, elev_mask, carrier_mask, oof_m, oof_d, oof_r, oof_y))
        if arm_name == "3_AMR_Hunter_6Feat_DualLM_LoFEpi":
            loso_fold_info = list(zip(unique_sites, fstats))
            pred_out["pred_log2_mic_loso"] = oof_m
            pred_out["pred_delta_genetic_loso"] = oof_d
            pred_out["pred_RED_loso"] = oof_r
            pred_out["pred_RY_loso"] = oof_y
            pred_out["risk_tier_loso"] = np.where(
                oof_r == 1, "High_confidence_R",
                np.where(oof_y == 1, "Gray_zone_alert", "Predicted_S"),
            )

    # 20x random permutation negative controls
    for sch, sps, base_seed in [
        ("Repeated_5x5_CV", splits0, 6000),
        ("Leave_One_Site_Out", loso_splits, 7000),
    ]:
        rlist = []
        for seed in range(20):
            Xr = np.hstack([X5_dual, make_random_epi(X6_dual[:, 5], base_seed + seed)])
            oof_m, oof_d, oof_r, oof_y, _ = run_cv_arm(Xr, y_mic, y_r, Z_all, sps, standardize_sd=False)
            rlist.append(evaluate(sch, "2_RandomPermutation_20x_DualLM", y_mic, y_r, elev_mask, carrier_mask, oof_m, oof_d, oof_r, oof_y))
        avg_r = {"scheme": sch, "arm": "2_RandomPermutation_20x_DualLM"}
        for k in rlist[0]:
            if k not in ("scheme", "arm"):
                vals = [r[k] for r in rlist]
                avg_r[k] = float(np.mean(vals))
                if k in ("elevated_auroc", "binary_R_auprc", "carrier_R_auroc", "R_and_GrayZone_Sens", "HighConf_R_FP", "R_and_GrayZone_FP"):
                    avg_r[f"{k}_sd"] = float(np.std(vals, ddof=1))
        rows.append(avg_r)

    res_df = pd.DataFrame(rows).sort_values(["scheme", "arm"])
    res_df.to_csv(RES_DIR / "merged_zero_leakage_benchmark.csv", index=False)
    print("\n=== AMR-HUNTER DUAL-LM 6-FEATURE PURE-GENETIC FWL BENCHMARK (q99.0 / q98.5) ===")
    show_cols = [
        "scheme", "arm", "mic_rmse", "mic_r2", "binary_R_auroc", "binary_R_auprc",
        "carrier_R_auroc", "carrier_R_auprc",
        "HighConf_R_TP", "HighConf_R_FP", "HighConf_R_PPV",
        "R_and_GrayZone_TP", "R_and_GrayZone_FP", "R_and_GrayZone_Sens", "R_and_GrayZone_Spec", "R_and_GrayZone_PPV",
    ]
    print(res_df[show_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n=== LOSO Fold Summary (verifying site.05, bounded w_epi, & thr_yel > base_wt) ===")
    for sname, fs in loso_fold_info:
        print(
            f"  {sname:8s}: alpha={fs['alpha']:6.2f}, w_rv={fs['w_rv']:+.4f}, w_atpE={fs['w_atpe']:+.4f}, "
            f"w_epi={fs['w_epi']:+.4f}, base_wt={fs['base_wt']:.4f}, "
            f"thr_yel={fs['thr_yel']:.4f} (+{fs['thr_yel']-fs['base_wt']:.4f}), "
            f"thr_red={fs['thr_red']:.4f} (+{fs['thr_red']-fs['base_wt']:.4f})"
        )

    # --- 2. FULL CRyPTIC FIT & PARAMETER EXPORT (Table S3) ---
    w_raw, w_std, train_sd, sel_alpha, base_wt = fwl_fit_ridge(
        X6_dual, y_mic, Z_all, ALPHAS, nonpos_col_idx=5, standardize_sd=False, cap_epi_to_rv=True
    )
    assert w_raw[5] <= 0.0 and abs(w_raw[5]) <= max(w_raw[0], 0.0) + 1e-8, (
        f"Bounded epistasis violated: w_epi={w_raw[5]}, w_rv={w_raw[0]}"
    )
    tr_scores = np.clip(base_wt + X6_dual @ w_raw, MIC_MIN_LOG2, MIC_MAX_LOG2)
    neg_tr = tr_scores[y_r == 0]
    q99_cut = float(np.quantile(neg_tr, RED_Q))
    q985_cut = float(np.quantile(neg_tr, YEL_Q))
    wt_check = float(np.clip(base_wt + np.zeros(6) @ w_raw, MIC_MIN_LOG2, MIC_MAX_LOG2))
    assert abs(wt_check - base_wt) < 1e-12 and q985_cut > base_wt + 1e-6

    groups = ["Primary_Resistance_Efflux"] * 5 + ["Prior_Epistasis_Bounded_LoF"]
    w_df = pd.DataFrame({
        "feature": CORE_6_NAMES,
        "feature_group": groups,
        "is_epistasis": [0] * 5 + [1],
        "w_raw_delta_log2_mic": w_raw,
        "w_std_fwl_resid": w_std,
        "train_fwl_resid_sd": train_sd,
        "train_raw_mean": np.mean(X6_dual, axis=0),
        "selected_ridge_alpha": sel_alpha,
        "base_wt_log2_mic": base_wt,
        "q99_high_conf_R_cutoff": q99_cut,
        "q99_delta_above_wt": q99_cut - base_wt,
        "q985_gray_zone_cutoff": q985_cut,
        "q985_delta_above_wt": q985_cut - base_wt,
        "universal_formula": "y_hat = clip(base_wt + sum(w_raw_j * x_j), log2(0.008), log2(4.0))",
    }).sort_values("w_raw_delta_log2_mic", key=np.abs, ascending=False)
    w_df.to_csv(RES_DIR / "merged_zero_leakage_receipt_weights.csv", index=False)
    print(f"\n=== FINALIZED AMR-HUNTER DUAL-LM MODEL (alpha={sel_alpha:.4f}, base_wt={base_wt:.6f}) ===")
    print(f"WT check={wt_check:.6f} | q99.0={q99_cut:.6f} (delta={q99_cut-base_wt:+.6f}) | q98.5={q985_cut:.6f} (delta={q985_cut-base_wt:+.6f})")
    print(f"Epistasis check: |w_epi|={abs(w_raw[5]):.4f} <= w_Rv0678={w_raw[0]:.4f} (PASS)")
    print(w_df[["feature", "w_raw_delta_log2_mic", "w_std_fwl_resid", "train_fwl_resid_sd", "train_raw_mean"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Verify atpE controls under locked Dual-LM full fit (especially neutral control I66V)
    if ATPE_CTRL_PATH.exists():
        ac = pd.read_csv(ATPE_CTRL_PATH)
        w_atpe = float(w_raw[1])
        ac["dual_lm_pred_log2_mic"] = np.clip(base_wt + w_atpe * ac["dual_lm_disruption_scaled"], MIC_MIN_LOG2, MIC_MAX_LOG2)
        ac["dual_lm_delta_above_wt"] = ac["dual_lm_pred_log2_mic"] - base_wt
        ac["dual_lm_risk_tier"] = np.where(
            ac["dual_lm_pred_log2_mic"] > q99_cut, "High_confidence_R",
            np.where(ac["dual_lm_pred_log2_mic"] > q985_cut, "Gray_zone_alert", "Predicted_S"),
        )
        ac.to_csv(ATPE_CTRL_PATH, index=False)
        print("\n=== atpE POSITIVE & NEUTRAL CONTROLS UNDER LOCKED DUAL-LM ===")
        print(ac[["variant", "role", "evo_disruption_scaled", "esm2_3b_p99_scaled", "dual_lm_disruption_scaled", "dual_lm_delta_above_wt", "dual_lm_risk_tier"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        i66v_tier = ac.loc[ac["variant"] == "I66V", "dual_lm_risk_tier"].iloc[0]
        print(f"Neutral control atpE p.Ile66Val tier: {i66v_tier}")

    # Check the 27 Rv0678 + efflux LoF double mutants under FULL-FIT vs LOSO
    dm_mask = X6_dual[:, 5] > 0
    dm_df = pred_out.loc[dm_mask].copy()
    dm_df["full_fit_log2_mic"] = tr_scores[dm_mask]
    dm_df["full_fit_tier"] = np.where(
        tr_scores[dm_mask] > q99_cut, "High_confidence_R",
        np.where(tr_scores[dm_mask] > q985_cut, "Gray_zone_alert", "Predicted_S"),
    )
    print(f"\n=== ALL {int(dm_mask.sum())} Rv0678 + EFFLUX LoF DOUBLE MUTANTS: FULL-FIT vs LOSO ===")
    print("  Sites:", dm_df["site_id"].value_counts().to_dict())
    print("  Full-fit tiers:", dm_df["full_fit_tier"].value_counts().to_dict())
    print("  LOSO tiers:    ", dm_df["risk_tier_loso"].value_counts().to_dict())

    # --- 3. CONVERGED INTERVAL-CENSORED TOBIT MLE SENSITIVITY ---
    w_tobit, sig_tobit, conv_ok, n_it, nll_val = fit_tobit_interval_censored(
        X6_dual, y_mic, censor, Z_all, w_init=w_raw, ridge_alpha=sel_alpha
    )
    tobit_df = pd.DataFrame({
        "feature": CORE_6_NAMES,
        "fwl_ridge_w_raw": w_raw,
        "tobit_mle_w_raw": w_tobit,
        "diff_tobit_minus_ridge": w_tobit - w_raw,
        "tobit_sigma": sig_tobit,
        "tobit_converged": conv_ok,
        "tobit_iterations": n_it,
        "tobit_nll": nll_val,
        "n_left_censored": int((censor == -1).sum()),
        "n_exact": int((censor == 0).sum()),
        "n_right_censored": int((censor == 1).sum()),
    })
    tobit_df.to_csv(RES_DIR / "merged_tobit_sensitivity.csv", index=False)
    print(f"\n=== INTERVAL-CENSORED TOBIT MLE SENSITIVITY (converged={conv_ok}, nit={n_it}, sigma={sig_tobit:.4f}) ===")
    print(tobit_df[["feature", "fwl_ridge_w_raw", "tobit_mle_w_raw", "diff_tobit_minus_ridge"]].to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

    # --- 4. COMPLETE FACTORIAL COMPONENT ABLATION (natural-scale FWL, WGS L1–L4, pepQ LoF-only!) ---
    triv_call = (
        (df["Rv0678_rare_disruption"] > 0) | (df["atpE_rare_disruption"] > 0) | (df["pepQ_rare_disruption"] > 0)
    ).astype(int).values
    tp_t, _, fp_t, _, rec_t, spec_t, ppv_t = bin_metrics(triv_call, y_r)
    _, _, _, _, rec_et, _, _ = bin_metrics(triv_call, elev_mask.astype(int))
    comp_rows = []
    for sch in ("Leave_One_Site_Out", "5Fold_CV"):
        comp_rows.append({
            "scheme": sch, "arm": "01_Trivial_Any_Core_NonSyn",
            "mic_rmse": np.nan, "mic_mae": np.nan, "mic_r2": np.nan, "elevated_mic_rmse": np.nan,
            "elevated_auroc": np.nan, "binary_R_auroc": np.nan, "binary_R_auprc": np.nan,
            "carrier_n": int(carrier_mask.sum()), "carrier_R": int(y_r[carrier_mask].sum()),
            "carrier_R_auroc": np.nan, "carrier_R_auprc": np.nan,
            "HighConf_R_TP": tp_t, "HighConf_R_FP": fp_t, "HighConf_R_Sens": rec_t, "HighConf_R_Spec": spec_t, "HighConf_R_PPV": ppv_t,
            "R_and_GrayZone_TP": tp_t, "R_and_GrayZone_FP": fp_t, "R_and_GrayZone_Sens": rec_t, "R_and_GrayZone_Spec": spec_t, "R_and_GrayZone_PPV": ppv_t,
            "R_and_GrayZone_Sens_ElevMIC": rec_et,
        })

    for cname, Xc, np_idx, chk_wt in [
        ("02_Canonical_LoF_Only", X5_lof, None, False),
        ("03_Monomeric_Boltz2_Only_NoLoF_dEvoGtM8", X5_blz_raw, None, False),
        ("04_Monomeric_Boltz2_LoF_LoFEpi_dEvoGtM8", X6_blz_lof, 5, False),
        ("05_Evo2_Only_Matched_Boltz2_dEvoGtM8_Subset", X5_evo_matched, None, False),
        ("06_Evo2_Only_NoLoF_NoEpi", X5_evo_raw, None, False),
        ("07_Evo2_LoF_LoFEpi", X6_evo, 5, False),
        ("08_Evo2_Boltz2_LoF_LoFEpi", X6_evoblz, 5, False),
        ("09_ESM2_650M_LoF_LoFEpi", X6_esm650, 5, False),
        ("10_ESM2_650M_p99_LoF_LoFEpi", X6_esm650_q, 5, False),
        ("11_ESM2_3B_LoF_LoFEpi", X6_esm3b, 5, False),
        ("12_ESM2_3B_p99_LoF_LoFEpi", X6_esm3b_q, 5, False),
        ("13_DualLM_Evo2_ESM2_3B_NoEpi", X5_dual, None, True),
        ("14_DualLM_Evo2_ESM2_3B_LoF_LoFEpi_Deployed", X6_dual, 5, True),
    ]:
        oof_l = run_cv_arm(Xc, y_mic, y_r, Z_all, loso_splits, nonpos_col_idx=np_idx, standardize_sd=False, cap_epi_to_rv=True, assert_above_wt=chk_wt)
        comp_rows.append(evaluate("Leave_One_Site_Out", cname, y_mic, y_r, elev_mask, carrier_mask, oof_l[0], oof_l[1], oof_l[2], oof_l[3]))
        oof_c = run_cv_arm(Xc, y_mic, y_r, Z_all, splits0, nonpos_col_idx=np_idx, standardize_sd=False, cap_epi_to_rv=True, assert_above_wt=chk_wt)
        comp_rows.append(evaluate("5Fold_CV", cname, y_mic, y_r, elev_mask, carrier_mask, oof_c[0], oof_c[1], oof_c[2], oof_c[3]))

    comp_df = pd.DataFrame(comp_rows).sort_values(["scheme", "arm"])
    comp_df.to_csv(RES_DIR / "merged_component_ablation.csv", index=False)
    print("\n=== COMPLETE FACTORIAL COMPONENT ABLATION (natural-scale FWL, WGS L1-L4, pepQ LoF-only) ===")
    print(comp_df[[
        "scheme", "arm", "binary_R_auroc", "binary_R_auprc", "carrier_R_auroc", "carrier_R_auprc",
        "HighConf_R_TP", "HighConf_R_FP", "HighConf_R_PPV",
        "R_and_GrayZone_TP", "R_and_GrayZone_FP", "R_and_GrayZone_Sens", "R_and_GrayZone_Spec", "R_and_GrayZone_PPV",
    ]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # --- 5. UNIFIED MATCHED-COHORT STRATIFIED RESCUE (n = 8,375!) ---
    who_rows = pd.read_csv(WHO_ROW_PATH, low_memory=False)
    who_r_ids = set(who_rows[who_rows["who_truth"] == "R"]["who_row_id"].astype(str).str.replace(r"\.0$", "", regex=True))
    vc = pd.read_csv(VAR_PATH, low_memory=False)
    wid_norm = vc["matched_who_row_id"].dropna().astype(int).astype(str).reindex(vc.index, fill_value="")
    is_who_exact_r = wid_norm.isin(who_r_ids)
    is_generic_lof = (
        vc["gene"].isin(["Rv0678", "pepQ"])
        & (
            vc["variant_class"].astype(str).str.lower().isin(["frameshift", "nonsense", "start_lost", "stop_gained"])
            | vc["mutation"].astype(str).str.contains(r"fs|\*|Ter|Met1\?", regex=True, na=False)
        )
    )
    who_lof_r_isos = set(vc.loc[is_who_exact_r | is_generic_lof, "unique_id"])
    who_exact_r_isos = set(vc.loc[is_who_exact_r, "unique_id"])

    pred_out["has_WHO_exact_R"] = pred_out["unique_id"].isin(who_exact_r_isos).astype(int)
    pred_out["has_WHO_v2_with_LoF_R"] = pred_out["unique_id"].isin(who_lof_r_isos).astype(int)
    pred_out.to_csv(RES_DIR / "merged_zero_leakage_loso_predictions.csv", index=False)

    v7 = pd.read_csv(TBP_V7_PATH, low_memory=False)
    m_v7 = pred_out.merge(v7[["id", "tbprofiler_v7_bdq"]], left_on="unique_id", right_on="id", how="inner")
    m_v7["tbp_v7_R"] = (m_v7["tbprofiler_v7_bdq"].fillna("") == "R").astype(int)

    strat_rows = []
    for label, sub in [
        ("Matched_CRyPTIC_n8375", m_v7),
        ("WHO_v2_LoF_Positive_n8375", m_v7[m_v7["has_WHO_v2_with_LoF_R"] == 1]),
        ("Non_WHO_v2_LoF_Only_n8375", m_v7[m_v7["has_WHO_v2_with_LoF_R"] == 0]),
        ("TB_Profiler_v7.0.1_Positive_n8375", m_v7[m_v7["tbp_v7_R"] == 1]),
        ("Non_TB_Profiler_v7.0.1_Only_n8375", m_v7[m_v7["tbp_v7_R"] == 0]),
    ]:
        ys = sub["y_R"].values
        pm = sub["pred_delta_genetic_loso"].values
        pr = sub["pred_RED_loso"].values
        pry = sub["pred_RY_loso"].values
        tp_r, _, fp_r, _, rec_r, spec_r, ppv_r = bin_metrics(pr, ys)
        tp_y, _, fp_y, _, rec_y, spec_y, ppv_y = bin_metrics(pry, ys)
        auroc = float(roc_auc_score(ys, pm)) if len(np.unique(ys)) == 2 else np.nan
        auprc = float(average_precision_score(ys, pm)) if len(np.unique(ys)) == 2 else np.nan
        strat_rows.append({
            "stratum": label, "n_isolates": len(sub), "n_R": int(ys.sum()), "n_S": int((ys == 0).sum()),
            "binR_auroc": auroc, "binR_auprc": auprc,
            "HighConf_R_TP": tp_r, "HighConf_R_FP": fp_r, "HighConf_R_Sens": rec_r, "HighConf_R_Spec": spec_r, "HighConf_R_PPV": ppv_r,
            "R_and_GrayZone_TP": tp_y, "R_and_GrayZone_FP": fp_y, "R_and_GrayZone_Sens": rec_y, "R_and_GrayZone_Spec": spec_y, "R_and_GrayZone_PPV": ppv_y,
        })
    strat_df = pd.DataFrame(strat_rows)
    strat_df.to_csv(RES_DIR / "merged_cryptic_novel_vs_who_stratified.csv", index=False)
    print("\n=== UNIFIED MATCHED-DENOMINATOR (n = 8,375) STRATIFIED RESCUE ===")
    print(strat_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # --- 6. IN-FOLD LOSO CALIBRATION & MUTUALLY EXCLUSIVE WGS LINEAGE FAIRNESS (L1–L4) ---
    oof_prob = np.zeros(len(df), dtype=float)
    d_oof = pred_out["pred_delta_genetic_loso"].values
    m_oof = pred_out["pred_log2_mic_loso"].values
    for tr_idx, te_idx in loso_splits:
        lr = LogisticRegression(C=1.0).fit(d_oof[tr_idx, None], y_r[tr_idx])
        oof_prob[te_idx] = lr.predict_proba(d_oof[te_idx, None])[:, 1]
    brier = float(brier_score_loss(y_r, oof_prob))
    brier_null = float(brier_score_loss(y_r, np.full_like(oof_prob, y_r.mean())))
    mic_slope, mic_intercept = np.polyfit(m_oof, y_mic, 1)
    logit_p = np.log(np.clip(oof_prob, 1e-6, 1 - 1e-6) / np.clip(1 - oof_prob, 1e-6, 1 - 1e-6))
    lr_cal = LogisticRegression(C=1e6).fit(logit_p[:, None], y_r)
    cal_slope = float(lr_cal.coef_[0, 0])
    cal_int = float(lr_cal.intercept_[0])

    cal_rows = [
        {"block": "LOSO_Calibration", "group": "All_CRyPTIC_n8535", "n_isolates": len(df), "n_R": int(y_r.sum()),
         "metric_1_name": "Brier_score_vs_null", "metric_1": round(brier, 5), "metric_2": round(brier_null, 5),
         "metric_3_name": "MIC_cal_slope_intercept", "metric_3": round(float(mic_slope), 4), "metric_4": round(float(mic_intercept), 4),
         "HighConf_R_Sens": np.nan, "HighConf_R_Spec": np.nan, "R_and_GrayZone_Sens": np.nan, "R_and_GrayZone_Spec": np.nan},
        {"block": "LOSO_Calibration", "group": "Platt_Logistic_ReCal", "n_isolates": len(df), "n_R": int(y_r.sum()),
         "metric_1_name": "Cal_slope_intercept", "metric_1": round(cal_slope, 4), "metric_2": round(cal_int, 4),
         "metric_3_name": "", "metric_3": np.nan, "metric_4": np.nan,
         "HighConf_R_Sens": np.nan, "HighConf_R_Spec": np.nan, "R_and_GrayZone_Sens": np.nan, "R_and_GrayZone_Spec": np.nan},
    ]
    core3_non_syn_wt = (
        (df["Rv0678_rare_dual_lm"].values == 0)
        & (df["atpE_rare_dual_lm"].values == 0)
        & (df["pepQ_rare_lof"].values == 0)
    )
    lin_order = [l for l in ["Lineage 1", "Lineage 2", "Lineage 3", "Lineage 4", "Other/Mixed/Unassigned"] if (df["lineage_main"] == l).any()]
    tot_n, tot_r, tot_fp = 0, 0, 0
    for grp in lin_order:
        mask = (df["lineage_main"].values == grp)
        yg = y_r[mask]
        prg = pred_out["pred_RED_loso"].values[mask]
        pryg = pred_out["pred_RY_loso"].values[mask]
        tp_r, _, fp_r, _, rec_r, spec_r, _ = bin_metrics(prg, yg)
        tp_y, _, fp_y, _, rec_y, spec_y, _ = bin_metrics(pryg, yg)
        wt_r_n = int((mask & (y_r == 1) & core3_non_syn_wt).sum())
        wt_r_pct = (100.0 * wt_r_n / int(yg.sum())) if int(yg.sum()) > 0 else np.nan
        tot_n += int(mask.sum())
        tot_r += int(yg.sum())
        tot_fp += int(fp_r)
        cal_rows.append({
            "block": "WGS_Lineage_Fairness_LOSO", "group": grp,
            "n_isolates": int(mask.sum()), "n_R": int(yg.sum()),
            "metric_1_name": "HighConf_R_FP_Gray_FP", "metric_1": fp_r, "metric_2": fp_y,
            "metric_3_name": "HighConf_R_TP_Gray_TP", "metric_3": tp_r, "metric_4": tp_y,
            "HighConf_R_Sens": rec_r if int(yg.sum()) > 0 else np.nan, "HighConf_R_Spec": spec_r,
            "R_and_GrayZone_Sens": rec_y if int(yg.sum()) > 0 else np.nan, "R_and_GrayZone_Spec": spec_y,
            "core3_wt_R_n": wt_r_n, "core3_wt_R_pct": round(wt_r_pct, 1) if pd.notna(wt_r_pct) else np.nan,
        })
    assert tot_n == len(df) and tot_r == int(y_r.sum())
    all_hc_fp = int(((pred_out["pred_RED_loso"].values == 1) & (y_r == 0)).sum())
    assert tot_fp == all_hc_fp
    print(f"\nSTRICT PARTITION CHECK PASSED: sum(n)={tot_n}, sum(R)={tot_r}, sum(HighConf_R_FP)={tot_fp}")
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(RES_DIR / "merged_calibration_and_lineage_fairness.csv", index=False)
    print("\n=== IN-FOLD LOSO CALIBRATION & OFFICIAL WGS LINEAGE FAIRNESS (L1–L4) ===")
    print(cal_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
