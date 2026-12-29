"""Step 06: Unified 13-Feature Prior-Epistasis Model — Dual-Continent External Validation
plus Comprehensive Sensitivity Analyses (Trivial Baseline, Shenzhen >=0.5 ug/mL,
Shenzhen CFZ Cross-Resistance, and South Africa Unique-Genotype Recall).
"""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "public" / "amr_hunter_db_final.db"
CRYP_PATH = ROOT / "results" / "tables" / "cryptic_gene_burden_matrix.csv"
SZ_PATH = ROOT / "data" / "external" / "shenzhen_table_s2_99.csv"
SA_PATH = ROOT / "data" / "external" / "ngema2026_table2_428.csv"
WHO_V3_JSON = ROOT / "data" / "public" / "who_v3_tbprofiler_mutations.json"
RES_DIR = ROOT / "results" / "tables"

AA1_TO_AA3 = {
    "A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys",
    "Q": "Gln", "E": "Glu", "G": "Gly", "H": "His", "I": "Ile",
    "L": "Leu", "K": "Lys", "M": "Met", "F": "Phe", "P": "Pro",
    "S": "Ser", "T": "Thr", "W": "Trp", "Y": "Tyr", "V": "Val",
    "*": "Ter",
}
AA3_TO_AA1 = {v: k for k, v in AA1_TO_AA3.items()}

MIC_MIN_LOG2 = float(np.log2(0.008))
MIC_MAX_LOG2 = float(np.log2(4.0))


def load_tbprofiler_v7_bdq_r_set() -> set[tuple[str, str]]:
    with open(WHO_V3_JSON, encoding="utf-8") as fh:
        db = json.load(fh)
    gene_map = {"Rv0678": "Rv0678", "Rv1305": "atpE", "Rv2535c": "pepQ"}
    r_set: set[tuple[str, str]] = set()
    for rv, gname in gene_map.items():
        for mut_key, mut_obj in db.get(rv, {}).items():
            for ann in mut_obj.get("annotations", []):
                if ann.get("type") == "drug_resistance" and ann.get("drug") == "bedaquiline":
                    r_set.add((gname, mut_key))
    return r_set


def to_hgvs_p3(aa: str) -> str:
    s = aa.strip()
    m1 = re.fullmatch(r"([A-Z*])(\d+)([A-Z*])", s)
    if m1 and m1.group(1) in AA1_TO_AA3 and m1.group(3) in AA1_TO_AA3:
        return f"p.{AA1_TO_AA3[m1.group(1)]}{m1.group(2)}{AA1_TO_AA3[m1.group(3)]}"
    m3 = re.fullmatch(r"([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|\*)", s)
    if m3:
        end = "Ter" if m3.group(3) == "*" else m3.group(3)
        return f"p.{m3.group(1)}{m3.group(2)}{end}"
    return s


def to_aa1(aa: str) -> str:
    s = aa.strip()
    m3 = re.fullmatch(r"([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|\*)", s)
    if m3 and m3.group(1) in AA3_TO_AA1:
        end = "*" if m3.group(3) == "*" else AA3_TO_AA1.get(m3.group(3), m3.group(3))
        return f"{AA3_TO_AA1[m3.group(1)]}{m3.group(2)}{end}"
    return s


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def build_prior_13_X(d: pd.DataFrame) -> pd.DataFrame:
    eff_dis = np.maximum(d["mmpL5_rare_disruption"].astype(float), d["mmpS5_rare_disruption"].astype(float))
    return pd.DataFrame(
        {
            "Rv0678_rare_disruption": d["Rv0678_rare_disruption"].astype(float),
            "atpE_aff_or_dis": np.maximum(d["atpE_aff_shift"].astype(float), d["atpE_rare_disruption"].astype(float)),
            "pepQ_rare_disruption": d["pepQ_rare_disruption"].astype(float),
            "mmpL5_rare_disruption": d["mmpL5_rare_disruption"].astype(float),
            "mmpS5_rare_disruption": d["mmpS5_rare_disruption"].astype(float),
            "Rv1979c_rare_present": d["Rv1979c_rare_present"].astype(float),
            "glpK_rare_present": d["glpK_rare_present"].astype(float),
            "bg_mmpL5_Thr794Ile": d["bg_mmpL5_p_Thr794Ile"].astype(float),
            "bg_mmpL5_Asp767Asn": d["bg_mmpL5_p_Asp767Asn"].astype(float),
            "bg_mtrB_Met517Leu": d["bg_mtrB_p_Met517Leu"].astype(float),
            "bg_mtrB_Pro18Ser": d["bg_mtrB_p_Pro18Ser"].astype(float),
            "bg_glpK_Val460Ala": d["bg_glpK_p_Val460Ala"].astype(float),
            "epi_Rv0678_x_efflux": d["Rv0678_rare_disruption"].astype(float) * eff_dis,
        },
        index=d.index,
    )


def score_marginalized(df_in: pd.DataFrame, w13: pd.Series, grand_mean: float, is_cryp: bool) -> np.ndarray:
    rv0678 = df_in["Rv0678_rare_disruption"].astype(float)
    atpe = (
        np.maximum(df_in["atpE_aff_shift"].astype(float), df_in["atpE_rare_disruption"].astype(float))
        if is_cryp
        else df_in["atpE_aff_or_dis"].astype(float)
    )
    pepq = df_in["pepQ_rare_disruption"].astype(float)
    mmpl5 = df_in["mmpL5_rare_disruption"].astype(float)
    rv1979c = df_in["Rv1979c_rare_present"].astype(float)
    if is_cryp:
        mmps5 = df_in["mmpS5_rare_disruption"].astype(float)
        glpk = df_in["glpK_rare_present"].astype(float)
        eff = np.maximum(mmpl5, mmps5)
    else:
        mmps5 = 0.0
        glpk = 0.0
        eff = mmpl5
    score = (
        float(w13["Rv0678_rare_disruption"]) * rv0678
        + float(w13["atpE_aff_or_dis"]) * atpe
        + float(w13["pepQ_rare_disruption"]) * pepq
        + float(w13["mmpL5_rare_disruption"]) * mmpl5
        + float(w13["mmpS5_rare_disruption"]) * mmps5
        + float(w13["Rv1979c_rare_present"]) * rv1979c
        + float(w13["glpK_rare_present"]) * glpk
        + float(w13["epi_Rv0678_x_efflux"]) * (rv0678 * eff)
    )
    return np.clip(grand_mean + score.values, MIC_MIN_LOG2, MIC_MAX_LOG2)


def score_variant_tokens(
    muts_raw: str,
    db_lookup: dict,
    wt_plddt: dict,
    wt_aff: float,
    who_v3_r_set: set[tuple[str, str]],
) -> dict:
    f = {
        "Rv0678_rare_disruption": 0.0,
        "atpE_aff_or_dis": 0.0,
        "pepQ_rare_disruption": 0.0,
        "mmpL5_rare_disruption": 0.0,
        "Rv1979c_rare_present": 0.0,
        "any_core_nonsyn": 0,
        "who_v3_R": 0,
    }
    if muts_raw != "WT":
        for tok in muts_raw.split("+"):
            parts = tok.strip().split()
            if len(parts) != 2:
                continue
            g_raw, aa = parts[0], parts[1]
            gene = "Rv0678" if g_raw == "mmpR" else g_raw
            is_noncoding = aa.startswith(("c.", "Upstream"))
            if gene in ("Rv0678", "atpE", "pepQ") and not is_noncoding:
                f["any_core_nonsyn"] = 1
            is_start_loss = bool(re.fullmatch(r"(?:Met|Val|M|V)1[A-Za-z]+", aa))
            is_lof = 1 if ("fs" in aa or "Stop" in aa or "*" in aa or is_start_loss) else 0
            if (gene in ("Rv0678", "pepQ") and is_lof == 1) or ((gene, to_hgvs_p3(aa)) in who_v3_r_set):
                f["who_v3_R"] = 1
            aa1 = to_aa1(aa)
            rec = db_lookup.get((gene, aa1))
            if is_lof:
                dis = 1.0
            elif is_noncoding:
                dis = 0.0
            elif rec is not None:
                evo_val = float(rec["evo_delta"]) if pd.notna(rec["evo_delta"]) else 0.0
                evo_dis = float(np.clip(-evo_val, 0.0, 15.0) / 15.0)
                b_plddt = float(rec["boltz_plddt"]) if pd.notna(rec["boltz_plddt"]) else np.nan
                b_dis = (
                    float(np.clip(wt_plddt.get(gene, 0.90) - b_plddt, 0.0, 0.25) / 0.25)
                    if not np.isnan(b_plddt)
                    else 0.0
                )
                aff_sh = (
                    float(np.clip((wt_aff - float(rec["boltz_aff"])) / 0.25, 0.0, 1.0))
                    if (gene == "atpE" and pd.notna(rec["boltz_aff"]))
                    else 0.0
                )
                dis = float(np.clip(max(evo_dis, b_dis, aff_sh), 0.0, 1.0))
            else:
                dis = 0.0
            if gene == "Rv0678":
                f["Rv0678_rare_disruption"] = max(f["Rv0678_rare_disruption"], dis)
            elif gene == "atpE":
                f["atpE_aff_or_dis"] = max(f["atpE_aff_or_dis"], dis)
            elif gene == "pepQ":
                f["pepQ_rare_disruption"] = max(f["pepQ_rare_disruption"], dis)
            elif gene == "mmpL5":
                f["mmpL5_rare_disruption"] = max(f["mmpL5_rare_disruption"], dis)
            elif gene == "Rv1979c":
                f["Rv1979c_rare_present"] = 1.0
    return f


def eval_binary(analysis: str, method: str, pred: np.ndarray, y: np.ndarray, auroc: float = np.nan) -> dict:
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    r_lo, r_hi = clopper_pearson(tp, tp + fn)
    s_lo, s_hi = clopper_pearson(tn, tn + fp)
    p_lo, p_hi = clopper_pearson(tp, tp + fp) if (tp + fp) > 0 else (0.0, 0.0)
    return {
        "analysis": analysis, "method": method, "N": len(y),
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Sensitivity": tp / max(tp + fn, 1), "Sens_CI95": f"{r_lo:.3f}-{r_hi:.3f}",
        "Specificity": tn / max(tn + fp, 1), "Spec_CI95": f"{s_lo:.3f}-{s_hi:.3f}",
        "PPV": tp / max(tp + fp, 1), "PPV_CI95": f"{p_lo:.3f}-{p_hi:.3f}",
        "AUROC": auroc,
    }


def summarize_cohort(df_out: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    who_v2 = df_out["who_v2_R"].values
    who_v3 = df_out["who_v3_R"].values
    rows = []
    for name, col in [
        ("WHO_Catalogue_v2", "who_v2_R"),
        ("TB_Profiler_v7_tbdb_WHOv3", "who_v3_R"),
        ("AMR_Hunter_Locked_RED_q99", "pred_RED"),
        ("AMR_Hunter_Locked_RY_q96", "pred_RY"),
    ]:
        p = df_out[col].values
        d = eval_binary("Primary", name, p, y)
        if col == "who_v2_R":
            p_mcn_v2 = np.nan
        else:
            b = int(((p == y) & (who_v2 != y)).sum())
            c = int(((p != y) & (who_v2 == y)).sum())
            p_mcn_v2 = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
        if col == "who_v3_R":
            p_mcn_v3 = np.nan
        else:
            b3 = int(((p == y) & (who_v3 != y)).sum())
            c3 = int(((p != y) & (who_v3 == y)).sum())
            p_mcn_v3 = float(stats.binomtest(min(b3, c3), b3 + c3, 0.5).pvalue) if (b3 + c3) > 0 else 1.0
        rows.append({
            "Method": name, "TP": d["TP"], "TN": d["TN"], "FP": d["FP"], "FN": d["FN"],
            "Sensitivity": d["Sensitivity"], "Sens_CI95": d["Sens_CI95"],
            "Specificity": d["Specificity"], "Spec_CI95": d["Spec_CI95"],
            "PPV": d["PPV"], "PPV_CI95": d["PPV_CI95"],
            "McNemar_vs_WHOv2_p": p_mcn_v2,
            "McNemar_vs_TBProf_v7_p": p_mcn_v3,
        })
    return pd.DataFrame(rows)


def main() -> None:
    cryp = pd.read_csv(CRYP_PATH, low_memory=False)
    sz = pd.read_csv(SZ_PATH, low_memory=False)
    sa = pd.read_csv(SA_PATH, low_memory=False)

    conn = sqlite3.connect(DB_PATH)
    db_mut = pd.read_sql(
        """
        SELECT g.name AS gene, m.aa_change, m.evo_delta, m.boltz_plddt, m.boltz_affinity_pred_value
        FROM mutations m JOIN genes g ON m.gene_id = g.id
        WHERE m.aa_change IS NOT NULL AND m.aa_change != ''
        """,
        conn,
    )
    conn.close()

    wt_plddt = (
        db_mut[(db_mut["evo_delta"].abs() <= 0.5) & db_mut["boltz_plddt"].notna()]
        .groupby("gene")["boltz_plddt"].median().to_dict()
    )
    wt_aff = float(
        db_mut[(db_mut["gene"] == "atpE") & (db_mut["evo_delta"].abs() <= 0.5)]["boltz_affinity_pred_value"].median()
    )
    db_aa = db_mut.groupby(["gene", "aa_change"], as_index=False).agg(
        evo_delta=("evo_delta", "min"),
        boltz_plddt=("boltz_plddt", "min"),
        boltz_aff=("boltz_affinity_pred_value", "min"),
    )
    db_lookup = {(r["gene"], r["aa_change"]): r for _, r in db_aa.iterrows()}
    who_v3_r_set = load_tbprofiler_v7_bdq_r_set()

    # Fit ONE unified 13-feature prior-epistasis model strictly on CRyPTIC (n = 8,535)
    X_tr = build_prior_13_X(cryp)
    y_tr = cryp["log2_mic"].astype(float).values
    y_tr_r = cryp["y_R"].astype(int).values
    grand_mean = float(y_tr.mean())
    site_means = pd.Series(y_tr).groupby(cryp["site_id"].astype(str).values).transform("mean").values
    reg = RidgeCV(alphas=np.logspace(0, 3, 13)).fit(X_tr.values, y_tr - site_means)
    w13 = pd.Series(reg.coef_, index=X_tr.columns)

    tr_pred_marg = score_marginalized(cryp, w13, grand_mean, True)
    neg_tr = tr_pred_marg[y_tr_r == 0]
    thr_red = float(np.quantile(neg_tr, 0.990))
    thr_yel = float(np.quantile(neg_tr, 0.960))

    print(f"Unified 13-feature model (alpha={reg.alpha_:.4f}, grand_mean={grand_mean:.4f})")
    print(f"Marginalized CRyPTIC cutoffs: thr_RED(q99)={thr_red:.4f}, thr_YEL(q96)={thr_yel:.4f}")

    # --- EXTERNAL COHORT 1: SHENZHEN, CHINA (n = 99) ---
    sz_rows = []
    for _, row in sz.iterrows():
        f = score_variant_tokens(str(row["bdq_cfz_mut"]).strip(), db_lookup, wt_plddt, wt_aff, who_v3_r_set)
        f["who_v2_R"] = 1 if ("1) Assoc w R" in str(row["who_cat"]) or "2) Assoc w R" in str(row["who_cat"])) else 0
        sz_rows.append(f)
    sz_f = pd.DataFrame(sz_rows)
    sz_pred = score_marginalized(sz_f, w13, grand_mean, False)
    sz_out = pd.concat([sz, sz_f], axis=1)
    sz_out["pred_log2_mic"] = sz_pred
    sz_out["pred_RED"] = (sz_pred >= thr_red - 1e-9).astype(int)
    sz_out["pred_RY"] = (sz_pred > thr_yel).astype(int)
    sz_out["traffic_light"] = np.where(
        sz_out["pred_RED"] == 1, "RED_Confirmed_R",
        np.where(sz_out["pred_RY"] == 1, "YELLOW_GrayZone_Alert", "GREEN_Susceptible"),
    )
    sz_out.to_csv(RES_DIR / "merged_shenzhen_locked_predictions.csv", index=False)

    y_sz = sz_out["y_R"].astype(int).values
    mic_sz = sz_out["log2_mic"].astype(float).values
    r_p, p_p = stats.pearsonr(sz_pred, mic_sz)
    r_s, p_s = stats.spearmanr(sz_pred, mic_sz)
    sz_sum = summarize_cohort(sz_out, y_sz)
    sz_sum.to_csv(RES_DIR / "merged_shenzhen_locked_summary.csv", index=False)
    print("\n=== EXTERNAL COHORT 1: SHENZHEN, CHINA (n = 99; 24 R / 75 S at >=0.25) ===")
    print(f"Pearson r={r_p:.4f} (p={p_p:.2e}), Spearman rho={r_s:.4f} (p={p_s:.2e}), AUROC={roc_auc_score(y_sz, sz_pred):.4f}, AUPRC={average_precision_score(y_sz, sz_pred):.4f}")
    print(sz_sum.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # --- EXTERNAL COHORT 2: KWAZULU-NATAL, SOUTH AFRICA (n = 428) ---
    sa_rows = [
        score_variant_tokens(str(row["bdq_mut"]).strip(), db_lookup, wt_plddt, wt_aff, who_v3_r_set)
        for _, row in sa.iterrows()
    ]
    sa_f = pd.DataFrame(sa_rows)
    sa_pred = score_marginalized(sa_f, w13, grand_mean, False)
    sa_out = pd.concat([sa, sa_f], axis=1)
    sa_out["pred_log2_mic"] = sa_pred
    sa_out["pred_RED"] = (sa_pred >= thr_red - 1e-9).astype(int)
    sa_out["pred_RY"] = (sa_pred > thr_yel).astype(int)
    sa_out["traffic_light"] = np.where(
        sa_out["pred_RED"] == 1, "RED_Confirmed_R",
        np.where(sa_out["pred_RY"] == 1, "YELLOW_GrayZone_Alert", "GREEN_Susceptible"),
    )
    sa_out.to_csv(RES_DIR / "merged_south_africa_locked_predictions.csv", index=False)

    y_sa = sa_out["y_R"].astype(int).values
    sa_sum = summarize_cohort(sa_out, y_sa)
    sa_sum.to_csv(RES_DIR / "merged_south_africa_locked_summary.csv", index=False)
    print("\n=== EXTERNAL COHORT 2: KWAZULU-NATAL, SOUTH AFRICA (n = 428; 88 R / 340 S) ===")
    print(f"AUROC={roc_auc_score(y_sa, sa_pred):.4f}, AUPRC={average_precision_score(y_sa, sa_pred):.4f}")
    print(sa_sum.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # --- SENSITIVITY ANALYSES (Trivial baseline, SZ >=0.5, SZ CFZ, SA variant-level) ---
    sens_rows = []
    # 1. Trivial any-core-nonsyn baseline
    sens_rows.append(eval_binary("SZ_n99_BDQ_ge0.25", "Trivial_Any_Core_NonSyn", sz_out["any_core_nonsyn"].values, y_sz))
    sens_rows.append(eval_binary("SA_n428_BDQ", "Trivial_Any_Core_NonSyn", sa_out["any_core_nonsyn"].values, y_sa))
    # 2. Shenzhen unified BDQ >= 0.5 ug/mL (15 R / 84 S)
    y_sz_05 = (sz_out["bdq_mic"].astype(float) >= 0.5).astype(int).values
    auc_sz_05 = float(roc_auc_score(y_sz_05, sz_pred))
    for lbl, col in [
        ("WHO_v2", "who_v2_R"), ("TB_Profiler_v7.0.1", "who_v3_R"),
        ("AMR_Hunter_HighConf_R", "pred_RED"), ("AMR_Hunter_R_and_GrayZone", "pred_RY"),
    ]:
        sens_rows.append(eval_binary("SZ_n99_BDQ_ge0.5", lbl, sz_out[col].values, y_sz_05, auc_sz_05 if "AMR" in lbl else np.nan))
    # 3. Shenzhen Clofazimine (CFZ) cross-resistance (20 R / 79 S)
    y_sz_cfz = (sz_out["cfz_dst"].astype(str) == "R").astype(int).values
    auc_sz_cfz = float(roc_auc_score(y_sz_cfz, sz_pred))
    for lbl, col in [
        ("WHO_v2", "who_v2_R"), ("TB_Profiler_v7.0.1", "who_v3_R"),
        ("AMR_Hunter_HighConf_R", "pred_RED"), ("AMR_Hunter_R_and_GrayZone", "pred_RY"),
    ]:
        sens_rows.append(eval_binary("SZ_n99_CFZ_CrossResistance", lbl, sz_out[col].values, y_sz_cfz, auc_sz_cfz if "AMR" in lbl else np.nan))
    # 4. South Africa unique resistant genotype recall (n = 35 genotypes)
    sa_r = sa_out[sa_out["y_R"] == 1]
    uv = sa_r.groupby("bdq_mut", as_index=False)[["who_v2_R", "who_v3_R", "pred_RED", "pred_RY"]].max()
    y_uv = np.ones(len(uv), dtype=int)
    for lbl, col in [
        ("WHO_v2", "who_v2_R"), ("TB_Profiler_v7.0.1", "who_v3_R"),
        ("AMR_Hunter_HighConf_R", "pred_RED"), ("AMR_Hunter_R_and_GrayZone", "pred_RY"),
    ]:
        tp = int(uv[col].sum())
        lo, hi = clopper_pearson(tp, len(uv))
        sens_rows.append({
            "analysis": "SA_Unique_Genotypes_n35_R", "method": lbl, "N": len(uv),
            "TP": tp, "TN": 0, "FP": 0, "FN": len(uv) - tp,
            "Sensitivity": tp / len(uv), "Sens_CI95": f"{lo:.3f}-{hi:.3f}",
            "Specificity": np.nan, "Spec_CI95": "", "PPV": np.nan, "PPV_CI95": "", "AUROC": np.nan,
        })

    # 5. Core-mutant subset MIC correlation (honest quantitative MIC assessment)
    sz_mut_sub = sz_out[sz_out["any_core_nonsyn"] == 1]
    rc_sz, pc_sz = stats.pearsonr(sz_mut_sub["pred_log2_mic"], sz_mut_sub["log2_mic"])
    sc_sz, psc_sz = stats.spearmanr(sz_mut_sub["pred_log2_mic"], sz_mut_sub["log2_mic"])
    print(f"\nWithin-mutant MIC correlation — Shenzhen core-mutant (n={len(sz_mut_sub)}): Pearson r={rc_sz:.3f} (p={pc_sz:.3f}), Spearman rho={sc_sz:.3f} (p={psc_sz:.3f})")

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(RES_DIR / "merged_external_sensitivity_analyses.csv", index=False)
    print("\n=== EXTERNAL SENSITIVITY ANALYSES ===")
    print(sens_df[["analysis", "method", "N", "TP", "FP", "Sensitivity", "Sens_CI95", "Specificity", "AUROC"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
