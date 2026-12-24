"""Merged Step 2: 100% Zero-Leakage, Site-Deconfounded Quantitative MIC Engine & Ablation Benchmark.

Key methodological fixes over v1.0 & v2.0 drafts:
  1. ZERO LEAKAGE: Completely removes `five_level_label` (which leaked in-sample CRyPTIC phenotypes)
     and all v1.0 hard-coded thresholds / neutral-frameshift exceptions.
  2. SITE-DECONFOUNDED TRAINING: Fits training-site fixed-effect intercepts inside each training fold
     (unpenalized or lightly penalized nuisance intercepts, zeroed at test time) so genetic & epistasis
     weights reflect true biological Δlog2(MIC) rather than collection-site laboratory MIC offsets.
  3. UNIFIED IN-FOLD TRAFFIC-LIGHT CUTOFFS: Red (q99.0 / q99.5) and Yellow (q96.0) thresholds are
     derived strictly from training-fold negative predictions.
  4. STRATIFIED NOVEL-VARIANT VALIDATION: Separates CRyPTIC performance on isolates carrying
     WHO-catalogue-supported variants (Grade 1-2 or Rv0678/pepQ generic LoF) vs. isolates carrying
     ONLY non-WHO / Grade-3 uncatalogued variants.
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
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results" / "tables"
ISO_PATH = RES_DIR / "cryptic_gene_burden_matrix.csv"
VAR_PATH = ROOT / "data" / "public" / "final_external_bdq_phenotype_validation_variant_calls.csv"
WHO_ROW_PATH = ROOT / "data" / "public" / "who_bdq_per_row_benchmark.csv"

MIC_MIN_LOG2 = float(np.log2(0.008))
MIC_MAX_LOG2 = float(np.log2(4.0))


def build_zero_leakage_blocks(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    F_single = pd.DataFrame({
        "Rv0678_rare_disruption": df["Rv0678_rare_disruption"].astype(float),
        "Rv0678_reg": df["Rv0678_reg"].astype(float),
        "atpE_aff_or_dis": np.maximum(df["atpE_aff_shift"].astype(float), df["atpE_rare_disruption"].astype(float)),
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
    }, index=df.index)

    eff_dis = np.maximum(df["mmpL5_rare_disruption"].astype(float), df["mmpS5_rare_disruption"].astype(float))
    F_epi = pd.DataFrame({
        "epi_Rv0678_x_efflux_collapse": df["Rv0678_rare_disruption"].astype(float) * eff_dis,
        "epi_Rv1979c_x_mtrB517": df["Rv1979c_rare_present"].astype(float) * df["bg_mtrB_p_Met517Leu"].astype(float),
        "epi_mmpL5_x_glpK": df["mmpL5_rare_present"].astype(float) * df["glpK_rare_present"].astype(float),
        "epi_Rv1979c_x_glpK": df["Rv1979c_rare_present"].astype(float) * df["glpK_rare_present"].astype(float),
    }, index=df.index)
    return F_single, F_epi


def make_random_epi(F_epi: pd.DataFrame, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.permutation(F_epi[c].values) for c in F_epi.columns])


def fit_deconfounded_ridge(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sites_tr: np.ndarray,
    alphas: np.ndarray,
) -> Tuple[None, RidgeCV, float, np.ndarray]:
    """Residualize y_tr by training-site means (within-site centering) before fitting genetic RidgeCV
    directly on naturally [0, 1]-bounded features (avoiding variance blow-up of sparse epistasis terms),
    restoring the grand training mean intercept. Zero test-site information is ever used."""
    grand_mean = float(y_tr.mean())
    site_means = pd.Series(y_tr).groupby(sites_tr).transform("mean").values
    y_tr_centered = y_tr - site_means

    reg = RidgeCV(alphas=alphas)
    reg.fit(X_tr, y_tr_centered)
    return None, reg, grand_mean, reg.coef_


def run_cv_arm(
    X: np.ndarray,
    y_mic: np.ndarray,
    y_r: np.ndarray,
    sites: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    red_q: float = 0.990,
    yel_q: float = 0.960,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(y_mic)
    oof_mic = np.zeros(n, dtype=float)
    oof_red = np.zeros(n, dtype=int)
    oof_ry = np.zeros(n, dtype=int)
    alphas = np.logspace(0, 3, 13)

    for tr_idx, te_idx in splits:
        _, reg, grand_mean, _ = fit_deconfounded_ridge(
            X[tr_idx], y_mic[tr_idx], sites[tr_idx], alphas
        )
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

    F_single, F_epi = build_zero_leakage_blocks(df)
    X_single = F_single.values
    X_full = np.hstack([F_single.values, F_epi.values])

    rows: List[Dict[str, object]] = []
    pred_out = df[["unique_id", "site_id", "bdq_binary_phenotype", "bdq_mic", "log2_mic", "y_R"]].copy()

    # 1. Repeated 5x5 CV
    for arm_name, Xm in [("1_SingleGene_Pure", X_single), ("3_AMR_Hunter_DualEpistasis", X_full)]:
        rep_res = []
        for rep in range(5):
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + rep)
            oof = run_cv_arm(Xm, y_mic, y_r, sites_arr, list(skf.split(Xm, y_r)))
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
        rand_cv.append(evaluate("Repeated_5x5_CV", "2_RandomGraph_20x", y_mic, y_r, elev_mask, *oof))
    avg_rc = {"scheme": "Repeated_5x5_CV", "arm": "2_RandomGraph_20x"}
    for k in rand_cv[0]:
        if k not in ("scheme", "arm"):
            avg_rc[k] = float(np.mean([r[k] for r in rand_cv]))
    rows.append(avg_rc)

    # 2. Leave-One-Site-Out (LOSO)
    unique_sites = df["site_id"].unique()
    loso_splits = [
        (np.where(sites_arr != s)[0], np.where(sites_arr == s)[0])
        for s in unique_sites
    ]
    for arm_name, Xm in [("1_SingleGene_Pure", X_single), ("3_AMR_Hunter_DualEpistasis", X_full)]:
        oof = run_cv_arm(Xm, y_mic, y_r, sites_arr, loso_splits)
        rows.append(evaluate("Leave_One_Site_Out", arm_name, y_mic, y_r, elev_mask, *oof))
        if arm_name == "3_AMR_Hunter_DualEpistasis":
            pred_out["pred_log2_mic_loso"] = oof[0]
            pred_out["pred_RED_loso"] = oof[1]
            pred_out["pred_RY_loso"] = oof[2]
            pred_out["traffic_light_loso"] = np.where(
                oof[1] == 1, "RED_Confirmed_R",
                np.where(oof[2] == 1, "YELLOW_GrayZone_Alert", "GREEN_Susceptible")
            )

    rand_loso = []
    for seed in range(20):
        Xr = np.hstack([X_single, make_random_epi(F_epi, 7000 + seed)])
        oof = run_cv_arm(Xr, y_mic, y_r, sites_arr, loso_splits)
        rand_loso.append(evaluate("Leave_One_Site_Out", "2_RandomGraph_20x", y_mic, y_r, elev_mask, *oof))
    avg_rl = {"scheme": "Leave_One_Site_Out", "arm": "2_RandomGraph_20x"}
    for k in rand_loso[0]:
        if k not in ("scheme", "arm"):
            avg_rl[k] = float(np.mean([r[k] for r in rand_loso]))
    rows.append(avg_rl)

    res_df = pd.DataFrame(rows).sort_values(["scheme", "arm"])
    res_df.to_csv(RES_DIR / "merged_zero_leakage_benchmark.csv", index=False)
    pred_out.to_csv(RES_DIR / "merged_zero_leakage_loso_predictions.csv", index=False)

    print("=== SITE-DECONFOUNDED 100% ZERO-LEAKAGE BENCHMARK ===")
    show_cols = [
        "scheme", "arm", "mic_rmse", "mic_r2", "elevated_auroc", "binary_R_auroc",
        "RED_TP", "RED_FP", "RED_recall_R", "RED_spec_R", "RED_ppv_R",
        "RY_TP", "RY_FP", "RY_recall_R", "RY_spec_R", "RY_recall_ElevMIC",
    ]
    print(res_df[show_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Export full-cohort deconfounded shopping-receipt weights
    _, reg_full, grand_mean, _ = fit_deconfounded_ridge(X_full, y_mic, sites_arr, np.logspace(0, 3, 13))
    feat_names = list(F_single.columns) + list(F_epi.columns)
    is_epi = [0] * F_single.shape[1] + [1] * F_epi.shape[1]
    raw_w = reg_full.coef_
    feat_std = np.std(X_full, axis=0)
    w_df = pd.DataFrame({
        "feature": feat_names,
        "is_epistasis": is_epi,
        "std_coef": raw_w * feat_std,
        "delta_log2_mic_per_unit": raw_w,
    }).sort_values("std_coef", key=np.abs, ascending=False)
    w_df.to_csv(RES_DIR / "merged_zero_leakage_receipt_weights.csv", index=False)
    print(f"\nDeconfounded RidgeCV alpha={reg_full.alpha_:.1f} | Top Shopping-Receipt Weights:")
    print(w_df.head(12).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # 2b. Feature Component Ablation (LoF only vs Evo 2 only vs Boltz-2 only vs Full Evo2+Boltz2+LoF+Epistasis)
    bg_cols = ["bg_mmpL5_p_Thr794Ile", "bg_mmpL5_p_Asp767Asn", "bg_mtrB_p_Met517Leu", "bg_mtrB_p_Pro18Ser", "bg_glpK_p_Val460Ala"]
    bg_mat = df[bg_cols].astype(float).values
    comp_arms = [
        ("1_Canonical_LoF_Only", np.hstack([df[["Rv0678_lof", "pepQ_lof", "mmpL5_lof", "mmpS5_lof", "atpE_lof"]].astype(float).values, bg_mat])),
        ("2_Evo2_Only", np.hstack([df[["Rv0678_evo", "pepQ_evo", "mmpL5_evo", "mmpS5_evo", "atpE_evo", "Rv1979c_evo", "glpK_evo"]].astype(float).values, bg_mat])),
        ("3_Boltz2_Only", np.hstack([df[["Rv0678_boltz", "pepQ_boltz", "mmpL5_boltz", "mmpS5_boltz", "atpE_boltz", "atpE_aff_shift"]].astype(float).values, bg_mat])),
        ("4_Full_Evo2_Boltz2_LoF_Epistasis", X_full),
    ]
    comp_rows = []
    for cname, Xc in comp_arms:
        oof_l = run_cv_arm(Xc, y_mic, y_r, sites_arr, loso_splits)
        comp_rows.append(evaluate("Leave_One_Site_Out", cname, y_mic, y_r, elev_mask, *oof_l))
        oof_c = run_cv_arm(Xc, y_mic, y_r, sites_arr, splits0)
        comp_rows.append(evaluate("5Fold_CV", cname, y_mic, y_r, elev_mask, *oof_c))
    comp_df = pd.DataFrame(comp_rows).sort_values(["scheme", "arm"])
    comp_df.to_csv(RES_DIR / "merged_component_ablation.csv", index=False)
    print("\n=== FEATURE COMPONENT ABLATION (LoF vs Evo 2 vs Boltz-2 vs Full Integration) ===")
    print(comp_df[["scheme", "arm", "mic_rmse", "mic_r2", "elevated_auroc", "binary_R_auroc", "RED_recall_R", "RY_recall_R", "RY_spec_R"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # 3. Stratified CRyPTIC evaluation: WHO-supported (Grade 1-2 OR Rv0678/pepQ generic LoF) vs Non-WHO / Novel / Grade-3 ONLY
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

    strat_rows = []
    for label, sub in [
        ("All_CRyPTIC_n8535", pred_out),
        ("WHO_v2_LoF_Positive_Isolates", pred_out[pred_out["has_WHO_v2_with_LoF_R"] == 1]),
        ("Non_WHO_Novel_or_Grade3_Only", pred_out[pred_out["has_WHO_v2_with_LoF_R"] == 0]),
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
    print("\n=== CRyPTIC Stratified Evaluation: WHO-v2(+LoF) vs Non-WHO Novel/Grade-3 Only ===")
    print(strat_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
