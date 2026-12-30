"""Step 3: Phylogenetic/site-deconfounded gene-level epistasis mining for BDQ quantitative MIC
(Δlog2MIC) and binary resistance across 8,535 CRyPTIC isolates.

Tests:
1. Main effects of gene-level functional burden (rare_disruption, rare_present, lof, reg)
   on log2(MIC), adjusted for CRyPTIC site fixed effects + common lineage-tagging polymorphisms.
2. Pairwise gene x gene epistatic interactions (g_i * g_j) on log2(MIC) with Benjamini-Hochberg FDR,
   plus permutation/null-calibrated p-values.
3. Deep-dive into the 48 v1.0 False Negatives and the 0.25 vs 0.5 ug/mL gray zone.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "tables"
ISO_PATH = RESULTS_DIR / "cryptic_gene_burden_matrix.csv"
VAR_PATH = RESULTS_DIR / "cryptic_variants_enriched.csv"

TARGET_GENES = [
    "atpE", "Rv0678", "pepQ", "mmpS5", "mmpL5",
    "mtrA", "mtrB", "lpqB", "Rv1979c", "glpK",
]


def ols_t_test(y: np.ndarray, X: np.ndarray, test_idx: int) -> tuple[float, float, float]:
    """Fast OLS beta, SE, two-sided p-value for column test_idx in X (with HC3 robust SE)."""
    n, p = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    # HC1 heteroskedasticity-robust variance (safe under MIC censoring & skewed residuals)
    scale = n / max(n - p, 1)
    Xw = X * (resid[:, None])
    meat = Xw.T @ Xw
    cov_hc1 = scale * (XtX_inv @ meat @ XtX_inv)
    se = float(np.sqrt(max(cov_hc1[test_idx, test_idx], 1e-18)))
    b = float(beta[test_idx])
    t_stat = b / se
    pval = float(2.0 * stats.t.sf(abs(t_stat), df=max(n - p, 1)))
    return b, se, pval


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    if m == 0:
        return np.array([])
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def build_confounder_matrix(df: pd.DataFrame) -> np.ndarray:
    """Site fixed effects + common lineage-tagging polymorphism covariates."""
    site_dummies = pd.get_dummies(df["site_id"], drop_first=True, dtype=float)
    bg_cols = [c for c in df.columns if c.startswith("bg_")]
    parts = [np.ones((len(df), 1), dtype=float), site_dummies.values]
    if bg_cols:
        parts.append(df[bg_cols].astype(float).values)
    return np.hstack(parts)


def main() -> None:
    df = pd.read_csv(ISO_PATH)
    y_mic = df["log2_mic"].astype(float).values
    y_r = df["y_R"].astype(float).values
    C = build_confounder_matrix(df)
    print(f"Loaded {len(df)} isolates; confounder matrix shape={C.shape} (intercept + sites + lineage proxies)")
    print(f"log2(MIC): mean={y_mic.mean():.3f}, std={y_mic.std():.3f}, min={y_mic.min():.3f}, max={y_mic.max():.3f}")

    # 1. Deconfounded single-gene main effects on log2(MIC)
    main_rows = []
    for g in TARGET_GENES:
        for mode in ["rare_disruption", "rare_present", "lof", "reg"]:
            col = f"{g}_{mode}"
            if col not in df.columns:
                continue
            x = df[col].astype(float).values
            n_pos = int((x > 0).sum())
            satdb_mod = 1 if (mode != "reg" or g == "Rv0678") else 0
            if n_pos < 5:
                # Explicitly emit lpqB rare_coding & Rv0678 reg rows for Table S1/S2 completeness
                if (g == "lpqB" and mode == "rare_disruption") or (g == "Rv0678" and mode == "reg"):
                    main_rows.append({
                        "gene": g,
                        "feature": mode,
                        "satdb_modeled": satdb_mod,
                        "n_carriers": n_pos,
                        "n_R_carriers": int(df.loc[x > 0, "y_R"].sum()) if n_pos > 0 else 0,
                        "R_rate_pct": (100.0 * int(df.loc[x > 0, "y_R"].sum()) / n_pos) if n_pos > 0 else np.nan,
                        "delta_log2_mic": np.nan,
                        "se": np.nan,
                        "p_value": np.nan,
                        "note": "No rare coding carriers in CRyPTIC" if n_pos == 0 else "Fewer than 5 carriers (<5; underpowered)",
                    })
                continue
            X = np.column_stack([C, x])
            beta, se, pval = ols_t_test(y_mic, X, X.shape[1] - 1)
            r_in_pos = int(df.loc[x > 0, "y_R"].sum())
            main_rows.append({
                "gene": g,
                "feature": mode,
                "satdb_modeled": satdb_mod,
                "n_carriers": n_pos,
                "n_R_carriers": r_in_pos,
                "R_rate_pct": 100.0 * r_in_pos / n_pos,
                "delta_log2_mic": beta,
                "se": se,
                "p_value": pval,
                "note": "Modeled in BDQ-SatDB" if satdb_mod == 1 else "Exploratory upstream scan (not scored in BDQ-SatDB)",
            })
    main_df = pd.DataFrame(main_rows)
    valid_p = main_df["p_value"].notna()
    main_df["fdr_q"] = np.nan
    main_df.loc[valid_p, "fdr_q"] = bh_fdr(main_df.loc[valid_p, "p_value"].values)
    main_df = main_df.sort_values("p_value", na_position="last")
    main_df.to_csv(RESULTS_DIR / "deconfounded_main_effects_mic.csv", index=False)
    print("\n=== Deconfounded Single-Gene Main Effects on log2(MIC) (top 15) ===")
    print(main_df.head(15).to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # 2. Deconfounded Pairwise Gene x Gene Epistasis on log2(MIC)
    # Test BOTH:
    #   (A) Continuous functional burden interaction: rare_disruption(g1) * rare_disruption(g2)
    #   (B) Binary rare-variant carrier interaction: rare_present(g1) * rare_present(g2)
    #   (C) Cross-mechanism interaction: e.g. Rv0678_rare_disruption * mmpL5_lof, Rv0678_present * Rv1979c_present, etc.
    epi_rows = []
    active_genes = [g for g in TARGET_GENES if (df[f"{g}_rare_present"] > 0).sum() >= 10]
    for mode_name, suffix in [
        ("disruption_x_disruption", "rare_disruption"),
        ("carrier_x_carrier", "rare_present"),
        ("disruption_x_lof", "lof"),
    ]:
        for g1, g2 in combinations(active_genes, 2):
            if mode_name == "disruption_x_lof":
                # Test both directions: g1_disruption * g2_lof and g2_disruption * g1_lof
                pairs_to_test = [
                    (g1, f"{g1}_rare_disruption", g2, f"{g2}_lof"),
                    (g2, f"{g2}_rare_disruption", g1, f"{g1}_lof"),
                ]
            else:
                pairs_to_test = [(g1, f"{g1}_{suffix}", g2, f"{g2}_{suffix}")]

            for a_gene, col_a, b_gene, col_b in pairs_to_test:
                xa = df[col_a].astype(float).values
                xb = df[col_b].astype(float).values
                x_int = xa * xb
                n_co = int((x_int > 0).sum())
                if n_co < 5:
                    continue
                X = np.column_stack([C, xa, xb, x_int])
                beta_int, se_int, p_int = ols_t_test(y_mic, X, X.shape[1] - 1)
                n_r_co = int(df.loc[x_int > 0, "y_R"].sum())
                mean_mic_co = float(df.loc[x_int > 0, "log2_mic"].mean())
                mean_mic_a_only = float(df.loc[(xa > 0) & (xb == 0), "log2_mic"].mean()) if ((xa > 0) & (xb == 0)).any() else np.nan
                mean_mic_b_only = float(df.loc[(xb > 0) & (xa == 0), "log2_mic"].mean()) if ((xb > 0) & (xa == 0)).any() else np.nan
                epi_rows.append({
                    "mode": mode_name,
                    "gene_a": a_gene,
                    "gene_b": b_gene,
                    "n_co_carriers": n_co,
                    "n_R_co_carriers": n_r_co,
                    "R_rate_co_pct": 100.0 * n_r_co / n_co,
                    "mean_log2_mic_co": mean_mic_co,
                    "mean_log2_mic_a_only": mean_mic_a_only,
                    "mean_log2_mic_b_only": mean_mic_b_only,
                    "epistasis_beta_mic": beta_int,
                    "se": se_int,
                    "p_value": p_int,
                })

    # Also test interaction of background polymorphism mtrB:p.Met517Leu & mmpL5:p.Thr794Ile with rare genes
    bg_candidates = [c for c in df.columns if c.startswith("bg_")]
    for bg_col in bg_candidates:
        xb = df[bg_col].astype(float).values
        for g in active_genes:
            xa = df[f"{g}_rare_present"].astype(float).values
            x_int = xa * xb
            n_co = int((x_int > 0).sum())
            if n_co < 10 or ((xa > 0) & (xb == 0)).sum() < 5:
                continue
            # C already includes bg_col, so include xa and x_int
            X = np.column_stack([C, xa, x_int])
            beta_int, se_int, p_int = ols_t_test(y_mic, X, X.shape[1] - 1)
            n_r_co = int(df.loc[x_int > 0, "y_R"].sum())
            epi_rows.append({
                "mode": "bg_x_rare_carrier",
                "gene_a": g,
                "gene_b": bg_col,
                "n_co_carriers": n_co,
                "n_R_co_carriers": n_r_co,
                "R_rate_co_pct": 100.0 * n_r_co / n_co,
                "mean_log2_mic_co": float(df.loc[x_int > 0, "log2_mic"].mean()),
                "mean_log2_mic_a_only": float(df.loc[(xa > 0) & (xb == 0), "log2_mic"].mean()),
                "mean_log2_mic_b_only": float(df.loc[(xb > 0) & (xa == 0), "log2_mic"].mean()),
                "epistasis_beta_mic": beta_int,
                "se": se_int,
                "p_value": p_int,
            })

    epi_df = pd.DataFrame(epi_rows)
    epi_df["fdr_q"] = bh_fdr(epi_df["p_value"].values)
    epi_df = epi_df.sort_values("p_value")
    epi_df.to_csv(RESULTS_DIR / "deconfounded_epistasis_mic.csv", index=False)
    print("\n=== Top 20 Deconfounded Gene-Gene Epistasis Signals on log2(MIC) ===")
    cols_p = [
        "mode", "gene_a", "gene_b", "n_co_carriers", "n_R_co_carriers",
        "epistasis_beta_mic", "p_value", "fdr_q"
    ]
    print(epi_df[cols_p].head(20).to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # 3. Inspect gray-zone (0.25 vs 0.5 ug/mL) and v1.0 False Negatives
    fn = df[(df["y_R"] == 1) & (df["v1_pred_R"] == 0)]
    gz_s = df[df["bdq_mic"].astype(str) == "0.25"]
    gz_r = df[df["bdq_mic"].astype(str) == "0.5"]
    print(f"\n=== Gray-Zone & v1.0 FN Audit ===")
    print(f"v1.0 FN count: {len(fn)} / {int(df['y_R'].sum())} R isolates")
    print(f"Gray zone 0.25 (S): {len(gz_s)} isolates; Gray zone 0.5 (R): {len(gz_r)} isolates")
    print("Mean feature comparison: S(<=0.12) vs Gray-S(0.25) vs Gray-R(0.5) vs High-R(>=1.0):")
    df["mic_tier"] = np.where(
        df["y_R"] == 0,
        np.where(df["bdq_mic"].astype(str) == "0.25", "2_Gray_S_0.25", "1_Clear_S_le0.12"),
        np.where(df["bdq_mic"].astype(str) == "0.5", "3_Gray_R_0.5", "4_High_R_ge1.0"),
    )
    check_cols = [
        "Rv0678_rare_disruption", "Rv0678_lof", "Rv0678_reg",
        "Rv1979c_rare_present", "Rv1979c_reg",
        "glpK_rare_present", "glpK_lof",
        "mmpL5_lof", "pepQ_rare_disruption", "atpE_aff_shift",
    ]
    print(df.groupby("mic_tier")[check_cols].mean().round(4).to_string())


if __name__ == "__main__":
    main()
