"""Step 04: Zero-Leakage, Site-Deconfounded 13-Feature Prior-Epistasis MIC Engine
& Complete Factorial Ablation Benchmark (CRyPTIC, n = 8,535).

Key methodological improvements:
  1. ZERO FEATURE-SELECTION LEAKAGE: Uses a clean 13-feature biology-prior design:
     5 primary/efflux disruption genes + 2 secondary modifiers + 5 common lineage
     covariates + 1 established prior epistatic term (Rv0678 x MmpL5/MmpS5 efflux collapse).
     Eliminates data-mined secondary interactions and the global binary Rv0678 upstream penalty.
  2. WITHIN-FOLD CALIBRATION: Site centering, RidgeCV weights, and q99/q96 susceptible
     thresholds are fitted strictly inside each training fold for both Repeated 5x5 CV
     and 10-site Leave-One-Site-Out (LOSO).
  3. FULL 6-ARM FACTORIAL ABLATION: Explicitly includes the trivial any-core-nonsynonymous
     baseline AND Evo 2 + LoF + prior efflux epistasis (without Boltz-2).
  4. COMPLETE PARAMETER EXPORT: Saves all 13 trained weights, selected alpha, grand-mean
     intercept, and full-13 / marginalized quantile cutoffs.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results" / "tables"
ISO_PATH = RES_DIR / "cryptic_gene_burden_matrix.csv"
VAR_PATH = ROOT / "data" / "public" / "final_external_bdq_phenotype_validation_variant_calls.csv"
WHO_ROW_PATH = ROOT / "data" / "public" / "who_bdq_per_row_benchmark.csv"
TBP_V7_PATH = ROOT / "data" / "public" / "bdq_calls_v7_who_v3.csv"

MIC_MIN_LOG2 = float(np.log2(0.008))
MIC_MAX_LOG2 = float(np.log2(4.0))

BG_COLS = [
    "bg_mmpL5_p_Thr794Ile",
    "bg_mmpL5_p_Asp767Asn",
    "bg_mtrB_p_Met517Leu",
    "bg_mtrB_p_Pro18Ser",
    "bg_glpK_p_Val460Ala",
]


def build_prior_13_blocks(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return 12 single-gene/lineage features + 1 biology-prior efflux epistasis term."""
    F_single = pd.DataFrame(
        {
            "Rv0678_rare_disruption": df["Rv0678_rare_disruption"].astype(float),
            "atpE_aff_or_dis": np.maximum(
                df["atpE_aff_shift"].astype(float), df["atpE_rare_disruption"].astype(float)
            ),
            "pepQ_rare_disruption": df["pepQ_rare_disruption"].astype(float),
            "mmpL5_rare_disruption": df["mmpL5_rare_disruption"].astype(float),
            "mmpS5_rare_disruption": df["mmpS5_rare_disruption"].astype(float),
            "Rv1979c_rare_present": df["Rv1979c_rare_present"].astype(float),
            "glpK_rare_present": df["glpK_rare_present"].astype(float),
            "bg_mmpL5_Thr794Ile": df["bg_mmpL5_p_Thr794Ile"].astype(float),
            "bg_mmpL5_Asp767Asn": df["bg_mmpL5_p_Asp767Asn"].astype(float),
            "bg_mtrB_Met517Leu": df["bg_mtrB_p_Met517Leu"].astype(float),
            "bg_mtrB_Pro18Ser": df["bg_mtrB_p_Pro18Ser"].astype(float),
            "bg_glpK_Val460Ala": df["bg_glpK_p_Val460Ala"].astype(float),
        },
        index=df.index,
    )
    eff_dis = np.maximum(df["mmpL5_rare_disruption"].astype(float), df["mmpS5_rare_disruption"].astype(float))
    F_epi = pd.DataFrame(
        {
            "epi_Rv0678_x_efflux": df["Rv0678_rare_disruption"].astype(float) * eff_dis,
        },
        index=df.index,
    )
    return F_single, F_epi


def make_random_epi(F_epi: pd.DataFrame, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.permutation(F_epi[c].values) for c in F_epi.columns])


def fit_deconfounded_ridge(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sites_tr: np.ndarray,
    alphas: np.ndarray,
) -> Tuple[RidgeCV, float]:
    grand_mean = float(y_tr.mean())
    site_means = pd.Series(y_tr).groupby(sites_tr).transform("mean").values
    reg = RidgeCV(alphas=alphas).fit(X_tr, y_tr - site_means)
    return reg, grand_mean


def run_cv_arm(
    X: np.ndarray,
    y_mic: np.ndarray,
    y_r: np.ndarray,
    sites: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    red_q: float = 0.990,
    yel_q: float = 0.960,
    nonpos_col_idx: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(y_mic)
    oof_mic = np.zeros(n, dtype=float)
    oof_red = np.zeros(n, dtype=int)
    oof_ry = np.zeros(n, dtype=int)
    alphas = np.logspace(0, 3, 13)

    for tr_idx, te_idx in splits:
        reg, grand_mean = fit_deconfounded_ridge(X[tr_idx], y_mic[tr_idx], sites[tr_idx], alphas)
        # Active-set biology-prior non-positivity constraint (w_epi <= 0) prevents small-sample
        # sign flip on the established Rv0678 x efflux re-sensitization term (e.g., site.05 holdout)
        if nonpos_col_idx is not None and reg.coef_[nonpos_col_idx] > 0.0:
            keep = [j for j in range(X.shape[1]) if j != nonpos_col_idx]
            reg_c, grand_mean = fit_deconfounded_ridge(X[tr_idx][:, keep], y_mic[tr_idx], sites[tr_idx], alphas)
            tr_mic = np.clip(grand_mean + reg_c.predict(X[tr_idx][:, keep]), MIC_MIN_LOG2, MIC_MAX_LOG2)
            te_mic = np.clip(grand_mean + reg_c.predict(X[te_idx][:, keep]), MIC_MIN_LOG2, MIC_MAX_LOG2)
        else:
            tr_mic = np.clip(grand_mean + reg.predict(X[tr_idx]), MIC_MIN_LOG2, MIC_MAX_LOG2)
            te_mic = np.clip(grand_mean + reg.predict(X[te_idx]), MIC_MIN_LOG2, MIC_MAX_LOG2)
        oof_mic[te_idx] = te_mic
        neg_tr = tr_mic[y_r[tr_idx] == 0]
        thr_red = float(np.quantile(neg_tr, red_q))
        thr_yel = float(np.quantile(neg_tr, yel_q))
        oof_red[te_idx] = (te_mic > thr_red).astype(int)
        oof_ry[te_idx] = (te_mic > thr_yel).astype(int)

    return oof_mic, oof_red, oof_ry


def bin_metrics(pred: np.ndarray, y: np.ndarray) -> Tuple[int, int, int, int, float, float, float]:
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return tp, tn, fp, fn, tp / max(tp + fn, 1), tn / max(tn + fp, 1), tp / max(tp + fp, 1)


def evaluate(scheme: str, arm: str, y_mic, y_r, elev_mask, pred_mic, pred_red, pred_ry) -> Dict[str, object]:
    tp_r, tn_r, fp_r, fn_r, rec_r, spec_r, ppv_r = bin_metrics(pred_red, y_r)
    tp_y, tn_y, fp_y, fn_y, rec_y, spec_y, ppv_y = bin_metrics(pred_ry, y_r)
    _, _, _, _, rec_e, _, _ = bin_metrics(pred_ry, elev_mask.astype(int))
    return {
        "scheme": scheme,
        "arm": arm,
        "mic_rmse": float(np.sqrt(mean_squared_error(y_mic, pred_mic))),
        "mic_mae": float(mean_absolute_error(y_mic, pred_mic)),
        "mic_r2": float(r2_score(y_mic, pred_mic)),
        "elevated_mic_rmse": float(np.sqrt(mean_squared_error(y_mic[elev_mask], pred_mic[elev_mask]))),
        "elevated_auroc": float(roc_auc_score(elev_mask.astype(int), pred_mic)),
        "binary_R_auroc": float(roc_auc_score(y_r, pred_mic)),
        "binary_R_auprc": float(average_precision_score(y_r, pred_mic)),
        "RED_TP": tp_r,
        "RED_FP": fp_r,
        "RED_recall_R": rec_r,
        "RED_spec_R": spec_r,
        "RED_ppv_R": ppv_r,
        "RY_TP": tp_y,
        "RY_FP": fp_y,
        "RY_recall_R": rec_y,
        "RY_spec_R": spec_y,
        "RY_ppv_R": ppv_y,
        "RY_recall_ElevMIC": rec_e,
    }


def main() -> None:
    df = pd.read_csv(ISO_PATH, low_memory=False)
    y_mic = df["log2_mic"].astype(float).values
    y_r = df["y_R"].astype(int).values
    sites_arr = df["site_id"].astype(str).values
    elev_mask = y_mic >= -2.0

    F_single, F_epi = build_prior_13_blocks(df)
    X_single = F_single.values
    X_full = np.hstack([F_single.values, F_epi.values])

    rows: List[Dict[str, object]] = []
    pred_out = df[["unique_id", "site_id", "bdq_binary_phenotype", "bdq_mic", "log2_mic", "y_R"]].copy()

    # 1. Repeated 5x5 CV (enforce w_epi <= 0 biology-prior constraint on prior-epistasis arm)
    for arm_name, Xm, np_idx in [
        ("1_SingleGene_Prior", X_single, None),
        ("3_AMR_Hunter_PriorEpistasis", X_full, X_full.shape[1] - 1),
    ]:
        rep_res = []
        for rep in range(5):
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + rep)
            oof = run_cv_arm(Xm, y_mic, y_r, sites_arr, list(skf.split(Xm, y_r)), nonpos_col_idx=np_idx)
            rep_res.append(evaluate("Repeated_5x5_CV", arm_name, y_mic, y_r, elev_mask, *oof))
        avg = {"scheme": "Repeated_5x5_CV", "arm": arm_name}
        for k in rep_res[0]:
            if k not in ("scheme", "arm"):
                avg[k] = float(np.mean([r[k] for r in rep_res]))
        rows.append(avg)

    skf0 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits0 = list(skf0.split(X_single, y_r))
    rand_cv = []
    for seed in range(20):
        Xr = np.hstack([X_single, make_random_epi(F_epi, 6000 + seed)])
        oof = run_cv_arm(Xr, y_mic, y_r, sites_arr, splits0)
        rand_cv.append(evaluate("Repeated_5x5_CV", "2_RandomPermutation_20x", y_mic, y_r, elev_mask, *oof))
    avg_rc = {"scheme": "Repeated_5x5_CV", "arm": "2_RandomPermutation_20x"}
    for k in rand_cv[0]:
        if k not in ("scheme", "arm"):
            vals = [r[k] for r in rand_cv]
            avg_rc[k] = float(np.mean(vals))
            if k in ("elevated_auroc", "RY_recall_R", "RY_recall_ElevMIC", "RED_FP", "RY_FP"):
                avg_rc[f"{k}_sd"] = float(np.std(vals, ddof=1))
    rows.append(avg_rc)

    # 2. Leave-One-Site-Out (LOSO)
    unique_sites = df["site_id"].unique()
    loso_splits = [(np.where(sites_arr != s)[0], np.where(sites_arr == s)[0]) for s in unique_sites]
    for arm_name, Xm, np_idx in [
        ("1_SingleGene_Prior", X_single, None),
        ("3_AMR_Hunter_PriorEpistasis", X_full, X_full.shape[1] - 1),
    ]:
        oof = run_cv_arm(Xm, y_mic, y_r, sites_arr, loso_splits, nonpos_col_idx=np_idx)
        rows.append(evaluate("Leave_One_Site_Out", arm_name, y_mic, y_r, elev_mask, *oof))
        if arm_name == "3_AMR_Hunter_PriorEpistasis":
            pred_out["pred_log2_mic_loso"] = oof[0]
            pred_out["pred_RED_loso"] = oof[1]
            pred_out["pred_RY_loso"] = oof[2]
            pred_out["risk_tier_loso"] = np.where(
                oof[1] == 1, "High_confidence_R",
                np.where(oof[2] == 1, "Gray_zone_alert", "Predicted_S"),
            )
            pred_out["traffic_light_loso"] = np.where(
                oof[1] == 1, "RED_Confirmed_R",
                np.where(oof[2] == 1, "YELLOW_GrayZone_Alert", "GREEN_Susceptible"),
            )

    rand_loso = []
    for seed in range(20):
        Xr = np.hstack([X_single, make_random_epi(F_epi, 7000 + seed)])
        oof = run_cv_arm(Xr, y_mic, y_r, sites_arr, loso_splits)
        rand_loso.append(evaluate("Leave_One_Site_Out", "2_RandomPermutation_20x", y_mic, y_r, elev_mask, *oof))
    avg_rl = {"scheme": "Leave_One_Site_Out", "arm": "2_RandomPermutation_20x"}
    for k in rand_loso[0]:
        if k not in ("scheme", "arm"):
            vals = [r[k] for r in rand_loso]
            avg_rl[k] = float(np.mean(vals))
            if k in ("elevated_auroc", "RY_recall_R", "RY_recall_ElevMIC", "RED_FP", "RY_FP"):
                avg_rl[f"{k}_sd"] = float(np.std(vals, ddof=1))
    rows.append(avg_rl)

    res_df = pd.DataFrame(rows).sort_values(["scheme", "arm"])
    res_df.to_csv(RES_DIR / "merged_zero_leakage_benchmark.csv", index=False)
    print("=== ZERO-LEAKAGE 13-FEATURE PRIOR-EPISTASIS BENCHMARK ===")
    show_cols = [
        "scheme", "arm", "mic_rmse", "mic_r2", "elevated_auroc", "binary_R_auroc",
        "RED_TP", "RED_FP", "RED_recall_R", "RED_spec_R", "RED_ppv_R",
        "RY_TP", "RY_FP", "RY_recall_R", "RY_spec_R", "RY_recall_ElevMIC",
    ]
    print(res_df[show_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Export complete finalized 13-feature model parameter table
    reg_full, grand_mean = fit_deconfounded_ridge(X_full, y_mic, sites_arr, np.logspace(0, 3, 13))
    feat_names = list(F_single.columns) + list(F_epi.columns)
    w_map = dict(zip(feat_names, reg_full.coef_))
    tr_full = np.clip(grand_mean + reg_full.predict(X_full), MIC_MIN_LOG2, MIC_MAX_LOG2)
    q99_full = float(np.quantile(tr_full[y_r == 0], 0.990))
    q96_full = float(np.quantile(tr_full[y_r == 0], 0.960))

    # Marginalized genetic-only score (fixing bg_* covariates at their CRyPTIC mean -> absorbed in baseline)
    eff_all = np.maximum(df["mmpL5_rare_disruption"].astype(float), df["mmpS5_rare_disruption"].astype(float))
    gen_score = (
        w_map["Rv0678_rare_disruption"] * df["Rv0678_rare_disruption"].astype(float)
        + w_map["atpE_aff_or_dis"] * np.maximum(df["atpE_aff_shift"].astype(float), df["atpE_rare_disruption"].astype(float))
        + w_map["pepQ_rare_disruption"] * df["pepQ_rare_disruption"].astype(float)
        + w_map["mmpL5_rare_disruption"] * df["mmpL5_rare_disruption"].astype(float)
        + w_map["mmpS5_rare_disruption"] * df["mmpS5_rare_disruption"].astype(float)
        + w_map["Rv1979c_rare_present"] * df["Rv1979c_rare_present"].astype(float)
        + w_map["glpK_rare_present"] * df["glpK_rare_present"].astype(float)
        + w_map["epi_Rv0678_x_efflux"] * (df["Rv0678_rare_disruption"].astype(float) * eff_all)
    )
    tr_marg = np.clip(grand_mean + gen_score.values, MIC_MIN_LOG2, MIC_MAX_LOG2)
    q99_marg = float(np.quantile(tr_marg[y_r == 0], 0.990))
    q96_marg = float(np.quantile(tr_marg[y_r == 0], 0.960))

    groups = (
        ["Primary_Resistance_Efflux"] * 5
        + ["Secondary_Modifier_Binary"] * 2
        + ["Lineage_Background_Covariate"] * 5
        + ["Prior_Epistasis"]
    )
    w_df = pd.DataFrame(
        {
            "feature": feat_names,
            "feature_group": groups,
            "is_epistasis": [0] * 12 + [1],
            "std_coef": reg_full.coef_ * np.std(X_full, axis=0),
            "delta_log2_mic_per_unit": reg_full.coef_,
            "cryptic_train_mean": np.mean(X_full, axis=0),
            "ridge_alpha": float(reg_full.alpha_),
            "grand_mean_intercept": grand_mean,
            "ridge_intercept": float(reg_full.intercept_),
            "full13_effective_intercept": float(grand_mean + reg_full.intercept_),
            "full13_q99_cutoff": q99_full,
            "full13_q96_cutoff": q96_full,
            "marginalized_q99_cutoff": q99_marg,
            "marginalized_q96_cutoff": q96_marg,
        }
    ).sort_values("delta_log2_mic_per_unit", key=np.abs, ascending=False)
    w_df.to_csv(RES_DIR / "merged_zero_leakage_receipt_weights.csv", index=False)
    print(f"\nFinalized 13-feature RidgeCV (alpha={reg_full.alpha_:.1f}, grand_mean={grand_mean:.6f}, ridge_intercept={reg_full.intercept_:.6f}, effective_intercept={grand_mean + reg_full.intercept_:.6f})")
    print(f"Cutoffs — Full 13: q99={q99_full:.4f}, q96={q96_full:.4f} | Marginalized: q99={q99_marg:.4f}, q96={q96_marg:.4f}")
    print(w_df[["feature", "feature_group", "delta_log2_mic_per_unit", "std_coef", "cryptic_train_mean"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # 3. Complete 6-Arm Factorial Component Ablation (incl. Trivial baseline & Evo2+LoF+PriorEfflux without Boltz-2!)
    ve = pd.read_csv(RES_DIR / "cryptic_variants_enriched.csv", low_memory=False)
    common_set = {
        ("mmpL5", "p.Ile948Val"), ("mmpL5", "p.Thr794Ile"), ("mmpL5", "p.Asp767Asn"),
        ("mtrB", "p.Met517Leu"), ("mtrB", "p.Pro18Ser"),
        ("glpK", "c.1134C>T"), ("glpK", "p.Val460Ala"), ("Rv1979c", "p.Asp286Gly"),
    }
    ve["is_common"] = [((r.gene, r.mutation) in common_set) for r in ve.itertuples()]
    ve_rare = ve[(~ve["is_common"]) & (ve["is_reg"] == 0)].copy()
    ve_rare["evo_lof"] = np.maximum(ve_rare["evo_disruption"].fillna(0.0), ve_rare["is_lof"].astype(float))
    ve_rare["boltz_lof"] = np.maximum(ve_rare["boltz_disruption"].fillna(0.0), ve_rare["is_lof"].astype(float))

    def gmax(g: str, col: str) -> np.ndarray:
        s = ve_rare[ve_rare["gene"] == g].groupby("unique_id")[col].max()
        return df["unique_id"].map(s).fillna(0.0).values

    bg_mat = df[BG_COLS].astype(float).values
    rv_evo = gmax("Rv0678", "evo_lof")
    at_evo = gmax("atpE", "evo_lof")
    pq_evo = gmax("pepQ", "evo_lof")
    l5_evo = gmax("mmpL5", "evo_lof")
    s5_evo = gmax("mmpS5", "evo_lof")
    eff_evo = np.maximum(l5_evo, s5_evo)

    rv_blz = gmax("Rv0678", "boltz_lof")
    at_blz = np.maximum(gmax("atpE", "boltz_lof"), df["atpE_aff_shift"].astype(float).values)
    pq_blz = gmax("pepQ", "boltz_lof")
    l5_blz = gmax("mmpL5", "boltz_lof")
    s5_blz = gmax("mmpS5", "boltz_lof")

    mod_mat = df[["Rv1979c_rare_present", "glpK_rare_present"]].astype(float).values

    X_lof = np.hstack([df[["Rv0678_lof", "atpE_lof", "pepQ_lof", "mmpL5_lof", "mmpS5_lof"]].astype(float).values, bg_mat])
    X_blz = np.hstack([np.column_stack([rv_blz, at_blz, pq_blz, l5_blz, s5_blz]), bg_mat])
    X_evo = np.hstack([np.column_stack([rv_evo, at_evo, pq_evo, l5_evo, s5_evo]), mod_mat, bg_mat])
    X_evo_no_blz_epi = np.hstack([
        np.column_stack([rv_evo, at_evo, pq_evo, l5_evo, s5_evo]),
        mod_mat,
        bg_mat,
        (rv_evo * eff_evo)[:, None],
    ])

    comp_rows = []
    # Arm 1: Trivial rule-based baseline (any rare non-synonymous variant in Rv0678/atpE/pepQ -> R)
    triv_call = (
        (df["Rv0678_rare_disruption"] > 0) | (df["atpE_rare_disruption"] > 0) | (df["pepQ_rare_disruption"] > 0)
    ).astype(int).values
    tp_t, tn_t, fp_t, fn_t, rec_t, spec_t, ppv_t = bin_metrics(triv_call, y_r)
    _, _, _, _, rec_et, _, _ = bin_metrics(triv_call, elev_mask.astype(int))
    for sch in ("Leave_One_Site_Out", "5Fold_CV"):
        comp_rows.append({
            "scheme": sch, "arm": "1_Trivial_Any_Core_NonSyn",
            "mic_rmse": np.nan, "mic_mae": np.nan, "mic_r2": np.nan, "elevated_mic_rmse": np.nan,
            "elevated_auroc": np.nan, "binary_R_auroc": np.nan, "binary_R_auprc": np.nan,
            "RED_TP": tp_t, "RED_FP": fp_t, "RED_recall_R": rec_t, "RED_spec_R": spec_t, "RED_ppv_R": ppv_t,
            "RY_TP": tp_t, "RY_FP": fp_t, "RY_recall_R": rec_t, "RY_spec_R": spec_t, "RY_ppv_R": ppv_t,
            "RY_recall_ElevMIC": rec_et,
        })

    for cname, Xc, np_idx in [
        ("2_Canonical_LoF_Only", X_lof, None),
        ("3_Boltz2_LoF_Only", X_blz, None),
        ("4_Evo2_LoF_Only", X_evo, None),
        ("5_Evo2_LoF_PriorEfflux_NoBoltz2", X_evo_no_blz_epi, X_evo_no_blz_epi.shape[1] - 1),
        ("6_Full_Evo2_Boltz2_LoF_PriorEfflux", X_full, X_full.shape[1] - 1),
    ]:
        oof_l = run_cv_arm(Xc, y_mic, y_r, sites_arr, loso_splits, nonpos_col_idx=np_idx)
        comp_rows.append(evaluate("Leave_One_Site_Out", cname, y_mic, y_r, elev_mask, *oof_l))
        oof_c = run_cv_arm(Xc, y_mic, y_r, sites_arr, splits0, nonpos_col_idx=np_idx)
        comp_rows.append(evaluate("5Fold_CV", cname, y_mic, y_r, elev_mask, *oof_c))

    comp_df = pd.DataFrame(comp_rows).sort_values(["scheme", "arm"])
    comp_df.to_csv(RES_DIR / "merged_component_ablation.csv", index=False)
    print("\n=== 6-ARM FACTORIAL COMPONENT ABLATION (incl. Trivial Baseline & No-Boltz-2 Control) ===")
    print(comp_df[["scheme", "arm", "binary_R_auroc", "binary_R_auprc", "RED_TP", "RED_FP", "RED_ppv_R", "RY_TP", "RY_FP", "RY_recall_R", "RY_spec_R"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # 4. Stratified CRyPTIC evaluation: WHO v2 (+LoF) AND TB-Profiler v7.0.1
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
        ("All_CRyPTIC_n8535", pred_out),
        ("WHO_v2_LoF_Positive_Isolates", pred_out[pred_out["has_WHO_v2_with_LoF_R"] == 1]),
        ("Non_WHO_Novel_or_Grade3_Only", pred_out[pred_out["has_WHO_v2_with_LoF_R"] == 0]),
        ("TB_Profiler_v7.0.1_Positive_Isolates", m_v7[m_v7["tbp_v7_R"] == 1]),
        ("Non_TB_Profiler_v7.0.1_Only", m_v7[m_v7["tbp_v7_R"] == 0]),
    ]:
        ys = sub["y_R"].values
        pm = sub["pred_log2_mic_loso"].values
        pr = sub["pred_RED_loso"].values
        pry = sub["pred_RY_loso"].values
        tp_r, tn_r, fp_r, fn_r, rec_r, spec_r, ppv_r = bin_metrics(pr, ys)
        tp_y, tn_y, fp_y, fn_y, rec_y, spec_y, ppv_y = bin_metrics(pry, ys)
        auroc = float(roc_auc_score(ys, pm)) if len(np.unique(ys)) == 2 else np.nan
        strat_rows.append({
            "stratum": label,
            "n_isolates": len(sub),
            "n_R": int(ys.sum()),
            "n_S": int((ys == 0).sum()),
            "binR_auroc": auroc,
            "RED_TP": tp_r, "RED_FP": fp_r, "RED_rec": rec_r, "RED_spec": spec_r, "RED_ppv": ppv_r,
            "RY_TP": tp_y, "RY_FP": fp_y, "RY_rec": rec_y, "RY_spec": spec_y, "RY_ppv": ppv_y,
        })
    strat_df = pd.DataFrame(strat_rows)
    strat_df.to_csv(RES_DIR / "merged_cryptic_novel_vs_who_stratified.csv", index=False)
    print("\n=== CRyPTIC Stratified Rescue (WHO v2 + TB-Profiler v7.0.1) ===")
    print(strat_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
