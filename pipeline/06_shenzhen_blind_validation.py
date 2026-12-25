"""Step 06: Unified 17-Feature Main Model — Dual-Continent Blind External Validation:
  1. Shenzhen, China MDR/RR-TB cohort (Li et al., 2026; n = 99; 24 BDQ-R / 75 BDQ-S)
  2. KwaZulu-Natal, South Africa prospective MDR/pre-XDR-TB cohort (Ngema et al., Antibiotics 2026;
     DOI: 10.3390/antibiotics15111044; BioProject PRJNA1257273; n = 428; 88 BDQ-R / 340 BDQ-S)

Single unified model protocol (zero separate 6-feature model):
  - Fits ONE site-deconfounded 17-feature RidgeCV model strictly on CRyPTIC (n = 8,535;
    alphas = np.logspace(0, 3, 13)), identical to Step 04.
  - Because published mutation tables lack common lineage-background SNPs and minor loci,
    external scoring applies the EXACT same trained 17-feature genetic and epistatic weights
    with zero retraining, marginalizing unobserved lineage-background covariates at their
    CRyPTIC training-set means (so Rv1979c uses w[Rv1979c] + mean(bg_mtrB_Met517Leu) *
    w[epi_Rv1979c_x_mtrB517], and unobserved rare loci default to 0).
  - Three-tier cutoffs are anchored to the matching CRyPTIC training-negative marginalized
    genetic-component quantiles (q99.0 and q96.0).
  - Compares head-to-head against WHO Catalogue v2 and TB-Profiler v7.0.1 (tbdb / WHO v3 rules + generic LoF).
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

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "2_输入数据" / "2.1_CRyPTIC与饱和突变库" / "amr_hunter_db_final.db"
CRYP_PATH = ROOT / "3_分析结果与论文图表" / "3.2_最终数据表" / "cryptic_gene_burden_matrix.csv"
SZ_PATH = ROOT / "2_输入数据" / "2.2_深圳独立盲测队列" / "shenzhen_table_s2_99.csv"
SA_PATH = ROOT / "2_输入数据" / "2.5_南非独立盲测队列_Ngema2026" / "ngema2026_table2_428.csv"
WHO_V3_JSON = ROOT / "2_输入数据" / "2.1_CRyPTIC与饱和突变库" / "who_v3_tbprofiler_mutations.json"
RES_DIR = ROOT / "3_分析结果与论文图表" / "3.2_最终数据表"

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
    """Extract all (gene, p.Xxx123Yyy) entries with bedaquiline drug_resistance in TB-Profiler v7.0.1 tbdb (WHO v3)."""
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


def build_full_17_X(d: pd.DataFrame) -> pd.DataFrame:
    eff_dis = np.maximum(d["mmpL5_rare_disruption"].astype(float), d["mmpS5_rare_disruption"].astype(float))
    return pd.DataFrame(
        {
            "Rv0678_rare_disruption": d["Rv0678_rare_disruption"].astype(float),
            "Rv0678_reg": d["Rv0678_reg"].astype(float),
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
            "epi_Rv0678_x_efflux_collapse": d["Rv0678_rare_disruption"].astype(float) * eff_dis,
            "epi_Rv1979c_x_mtrB517": d["Rv1979c_rare_present"].astype(float) * d["bg_mtrB_p_Met517Leu"].astype(float),
            "epi_mmpL5_x_glpK": d["mmpL5_rare_present"].astype(float) * d["glpK_rare_present"].astype(float),
            "epi_Rv1979c_x_glpK": d["Rv1979c_rare_present"].astype(float) * d["glpK_rare_present"].astype(float),
        },
        index=d.index,
    )


def score_marginalized_genetic(
    df_in: pd.DataFrame,
    w17: pd.Series,
    mtrb517_mean: float,
    grand_mean: float,
    is_cryp: bool,
) -> np.ndarray:
    """Apply the EXACT trained 17-feature RidgeCV weights, marginalizing unobserved lineage covariates
    at their CRyPTIC training-set means (absorbing bg_* main effects into baseline and using
    w[Rv1979c] + mean(bg_mtrB_Met517Leu) * w[epi_Rv1979c_x_mtrB517] for Rv1979c)."""
    rv0678 = df_in["Rv0678_rare_disruption"].astype(float)
    atpe = (
        np.maximum(df_in["atpE_aff_shift"].astype(float), df_in["atpE_rare_disruption"].astype(float))
        if is_cryp
        else df_in["atpE_aff_or_dis"].astype(float)
    )
    pepq = df_in["pepQ_rare_disruption"].astype(float)
    mmpl5 = df_in["mmpL5_rare_disruption"].astype(float)
    rv1979c = df_in["Rv1979c_rare_present"].astype(float)
    w_rv1979c_net = float(w17["Rv1979c_rare_present"]) + mtrb517_mean * float(w17["epi_Rv1979c_x_mtrB517"])

    if is_cryp:
        mmps5 = df_in["mmpS5_rare_disruption"].astype(float)
        glpk = df_in["glpK_rare_present"].astype(float)
        rv0678_reg = df_in["Rv0678_reg"].astype(float)
        eff_dis = np.maximum(mmpl5, mmps5)
        score = (
            float(w17["Rv0678_rare_disruption"]) * rv0678
            + float(w17["Rv0678_reg"]) * rv0678_reg
            + float(w17["atpE_aff_or_dis"]) * atpe
            + float(w17["pepQ_rare_disruption"]) * pepq
            + float(w17["mmpL5_rare_disruption"]) * mmpl5
            + float(w17["mmpS5_rare_disruption"]) * mmps5
            + w_rv1979c_net * rv1979c
            + float(w17["glpK_rare_present"]) * glpk
            + float(w17["epi_Rv0678_x_efflux_collapse"]) * (rv0678 * eff_dis)
            + float(w17["epi_mmpL5_x_glpK"]) * (df_in["mmpL5_rare_present"].astype(float) * glpk)
            + float(w17["epi_Rv1979c_x_glpK"]) * (rv1979c * glpk)
        )
    else:
        score = (
            float(w17["Rv0678_rare_disruption"]) * rv0678
            + float(w17["atpE_aff_or_dis"]) * atpe
            + float(w17["pepQ_rare_disruption"]) * pepq
            + float(w17["mmpL5_rare_disruption"]) * mmpl5
            + w_rv1979c_net * rv1979c
            + float(w17["epi_Rv0678_x_efflux_collapse"]) * (rv0678 * mmpl5)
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
        "who_v3_R": 0,
    }
    if muts_raw != "WT":
        for tok in muts_raw.split("+"):
            parts = tok.strip().split()
            if len(parts) != 2:
                continue
            g_raw, aa = parts[0], parts[1]
            gene = "Rv0678" if g_raw == "mmpR" else g_raw
            is_start_loss = bool(re.fullmatch(r"(?:Met|Val|M|V)1[A-Za-z]+", aa))
            is_lof = 1 if ("fs" in aa or "Stop" in aa or "*" in aa or is_start_loss) else 0
            if (gene in ("Rv0678", "pepQ") and is_lof == 1) or ((gene, to_hgvs_p3(aa)) in who_v3_r_set):
                f["who_v3_R"] = 1
            aa1 = to_aa1(aa)
            rec = db_lookup.get((gene, aa1))
            if is_lof:
                dis = 1.0
            elif aa.startswith(("c.", "Upstream")):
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
                    float(np.clip(float(rec["boltz_aff"]) - wt_aff, 0.0, 1.0))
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
        tp = int(((p == 1) & (y == 1)).sum())
        fn = int(((p == 0) & (y == 1)).sum())
        tn = int(((p == 0) & (y == 0)).sum())
        fp = int(((p == 1) & (y == 0)).sum())
        r_lo, r_hi = clopper_pearson(tp, tp + fn)
        s_lo, s_hi = clopper_pearson(tn, tn + fp)
        p_lo, p_hi = clopper_pearson(tp, tp + fp) if (tp + fp) > 0 else (0.0, 0.0)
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
            "Method": name, "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "Sensitivity": tp / (tp + fn), "Sens_CI95": f"{r_lo:.3f}-{r_hi:.3f}",
            "Specificity": tn / (tn + fp), "Spec_CI95": f"{s_lo:.3f}-{s_hi:.3f}",
            "PPV": tp / max(tp + fp, 1), "PPV_CI95": f"{p_lo:.3f}-{p_hi:.3f}",
            "McNemar_vs_WHOv2_p": p_mcn_v2,
            "McNemar_vs_TBProf_v7_p": p_mcn_v3,
        })
    return pd.DataFrame(rows)


def main() -> None:
    cryp = pd.read_csv(CRYP_PATH, low_memory=False)
    sz = pd.read_csv(SZ_PATH, low_memory=False)
    sa = pd.read_csv(SA_PATH, low_memory=False)

    # Deduplicated BDQ-SatDB lookup (pure Evo 2 + Boltz-2, zero v1 hard-coded labels)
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
        boltz_aff=("boltz_affinity_pred_value", "max"),
    )
    db_lookup = {(r["gene"], r["aa_change"]): r for _, r in db_aa.iterrows()}
    who_v3_r_set = load_tbprofiler_v7_bdq_r_set()

    # Fit ONE unified 17-feature main model strictly on CRyPTIC (n = 8,535), identical to Step 04
    X_tr = build_full_17_X(cryp)
    y_tr = cryp["log2_mic"].astype(float).values
    y_tr_r = cryp["y_R"].astype(int).values
    grand_mean = float(y_tr.mean())
    site_means = pd.Series(y_tr).groupby(cryp["site_id"].astype(str).values).transform("mean").values
    y_tr_centered = y_tr - site_means

    reg = RidgeCV(alphas=np.logspace(0, 3, 13)).fit(X_tr.values, y_tr_centered)
    w17 = pd.Series(reg.coef_, index=X_tr.columns)
    mtrb517_mean = float(cryp["bg_mtrB_p_Met517Leu"].astype(float).mean())

    tr_pred_marg = score_marginalized_genetic(cryp, w17, mtrb517_mean, grand_mean, True)
    neg_tr = tr_pred_marg[y_tr_r == 0]
    thr_red = float(np.quantile(neg_tr, 0.990))
    thr_yel = float(np.quantile(neg_tr, 0.960))

    print(
        f"Unified 17-feature main model (alpha={reg.alpha_:.4f}, grand_mean={grand_mean:.4f}, "
        f"mtrB517_mean={mtrb517_mean:.4f})"
    )
    print(f"Marginalized CRyPTIC genetic thresholds: thr_RED(q99)={thr_red:.4f}, thr_YEL(q96)={thr_yel:.4f}")

    # --- EXTERNAL COHORT 1: SHENZHEN, CHINA (n = 99) ---
    sz_rows = []
    for _, row in sz.iterrows():
        f = score_variant_tokens(str(row["bdq_cfz_mut"]).strip(), db_lookup, wt_plddt, wt_aff, who_v3_r_set)
        f["who_v2_R"] = 1 if ("1) Assoc w R" in str(row["who_cat"]) or "2) Assoc w R" in str(row["who_cat"])) else 0
        sz_rows.append(f)
    sz_f = pd.DataFrame(sz_rows)
    sz_pred = score_marginalized_genetic(sz_f, w17, mtrb517_mean, grand_mean, False)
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

    print("\n=== EXTERNAL COHORT 1: SHENZHEN, CHINA (n = 99; 24 R / 75 S) ===")
    print(f"Continuous MIC: Pearson r={r_p:.4f} (p={p_p:.2e}), Spearman rho={r_s:.4f} (p={p_s:.2e}), AUROC={roc_auc_score(y_sz, sz_pred):.4f}, AUPRC={average_precision_score(y_sz, sz_pred):.4f}")
    print(sz_sum.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # --- EXTERNAL COHORT 2: KWAZULU-NATAL, SOUTH AFRICA (Ngema et al., 2026; n = 428) ---
    sa_rows = [
        score_variant_tokens(str(row["bdq_mut"]).strip(), db_lookup, wt_plddt, wt_aff, who_v3_r_set)
        for _, row in sa.iterrows()
    ]
    sa_f = pd.DataFrame(sa_rows)
    sa_pred = score_marginalized_genetic(sa_f, w17, mtrb517_mean, grand_mean, False)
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

    print("\n=== EXTERNAL COHORT 2: KWAZULU-NATAL, SOUTH AFRICA (Ngema 2026; n = 428; 88 R / 340 S) ===")
    print(f"AUROC={roc_auc_score(y_sa, sa_pred):.4f}, AUPRC={average_precision_score(y_sa, sa_pred):.4f}")
    print(sa_sum.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    c11 = sa_out[sa_out["bdq_mut"].astype(str).str.contains("c.-11", na=False)]
    print(f"\nSouth Africa c.-11C>A carriers (n={len(c11)}):")
    if len(c11) > 0:
        print(c11[["isolate_id", "bdq_phenotype", "bdq_mut", "pred_log2_mic", "traffic_light"]].to_string(index=False))


if __name__ == "__main__":
    main()
