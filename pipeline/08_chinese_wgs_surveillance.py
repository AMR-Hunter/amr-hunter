"""Step 08: Clean 13-Feature Shenzhen Routine Clinical WGS Surveillance (n = 1,170).

Key methodological fixes:
  - Uses the EXACT unified 13-feature CRyPTIC prior-epistasis RidgeCV model (zero retraining).
  - Restricts rare coding variant screening strictly to the 10 BDQ-associated loci,
    explicitly excluding ALL 7 CRyPTIC common lineage polymorphisms AND intergenic records.
  - Removes the confounded 20-subclade CMH co-mutation screen and mislabeled fbiC control.
  - Exports a clean de-identified table of ALL flagged isolates (High_confidence_R &
    Gray_zone_alert) with exact driving genes and rare coding mutations.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

ROOT = Path(__file__).resolve().parents[1]
INT_DIR = ROOT / "data" / "internal_restricted"
RES_DIR = ROOT / "results" / "tables"
DB_PATH = ROOT / "data" / "public" / "amr_hunter_db_final.db"
CRYP_PATH = RES_DIR / "cryptic_gene_burden_matrix.csv"

MIC_MIN_LOG2 = float(np.log2(0.008))
MIC_MAX_LOG2 = float(np.log2(4.0))

BDQ_10_LOCI = {
    "Rv1305": "atpE",
    "Rv0678": "Rv0678",
    "Rv2535c": "pepQ",
    "Rv0677c": "mmpS5",
    "Rv0676c": "mmpL5",
    "Rv3246c": "mtrA",
    "Rv3245c": "mtrB",
    "Rv3244c": "lpqB",
    "Rv1979c": "Rv1979c",
    "Rv3696c": "glpK",
}

BG_SET = {
    ("mmpL5", "I948V"),
    ("mmpL5", "T794I"),
    ("mmpL5", "D767N"),
    ("mtrB", "M517L"),
    ("mtrB", "P18S"),
    ("glpK", "V460A"),
    ("Rv1979c", "D286G"),
}


def parse_peptide_to_aa1(loc_gene: object, peptide: object) -> str:
    if pd.isna(loc_gene) or pd.isna(peptide):
        return ""
    p = str(peptide).strip()
    if "-" not in p:
        return ""
    a1, a2 = p.split("-", 1)
    try:
        codon_num = (int(float(loc_gene)) - 1) // 3 + 1
        return f"{a1}{codon_num}{a2}"
    except (ValueError, TypeError):
        return ""


def main() -> None:
    qc = pd.read_csv(INT_DIR / "internal_wgs_qc_deidentified.csv")
    n_iso = len(qc)
    clean_ids = set(qc["anon_id"])
    l2_ids = set(qc.loc[qc["lineage"].astype(str).str.startswith("L2"), "anon_id"])
    l4_ids = set(qc.loc[qc["lineage"].astype(str).str.startswith("L4"), "anon_id"])

    df_all = pd.read_csv(INT_DIR / "internal_wgs_functional_variants_deidentified.csv.gz", low_memory=False)
    df = df_all[(df_all["anon_id"].isin(clean_ids)) & (df_all["symbol"].isin(BDQ_10_LOCI.keys()))].copy()
    df["gene"] = df["symbol"].map(BDQ_10_LOCI)

    # Strictly exclude Intergenic records so CDS prevalence is 100% coding-only
    is_intergenic = df["var_type"].astype(str).str.lower().str.contains("intergenic", na=False)
    df = df[~is_intergenic].copy()

    sc = df.groupby(["symbol", "pos", "ref", "alt"])["anon_id"].nunique().reset_index(name="n_carriers")
    sc["af"] = sc["n_carriers"] / n_iso
    df = df.merge(sc, on=["symbol", "pos", "ref", "alt"], how="left")
    df["is_lof"] = df["var_type"].astype(str).str.lower().str.contains(
        "frame|stop|nonsense|start_lost|deletion|insertion"
    ).astype(int)
    df["aa1"] = [parse_peptide_to_aa1(c, p) for c, p in zip(df["loc_gene"], df["peptide"])]
    df["is_bg"] = [1 if (g, a) in BG_SET else 0 for g, a in zip(df["gene"], df["aa1"])]
    df["is_rare"] = ((df["af"] < 0.05) & (df["is_bg"] == 0)).astype(int)

    # Clean 10-locus rare coding variant prevalence summary (NO lineage SNPs, NO intergenic, NO fbiC)
    panel_rows = []
    for rv, gname in BDQ_10_LOCI.items():
        sub = df[df["symbol"] == rv]
        sub_r = sub[sub["is_rare"] == 1]
        sub_l = sub_r[sub_r["is_lof"] == 1]
        rare_ids = set(sub_r["anon_id"])
        panel_rows.append({
            "rv_locus": rv,
            "gene": gname,
            "rare_coding_carriers": len(rare_ids),
            "rare_coding_pct": 100.0 * len(rare_ids) / n_iso,
            "rare_lof_carriers": int(sub_l["anon_id"].nunique()),
            "rare_missense_other_carriers": len(rare_ids) - int(sub_l["anon_id"].nunique()),
            "rare_in_L2": len(rare_ids & l2_ids),
            "rare_in_nonL2": len(rare_ids - l2_ids),
        })
    panel_df = pd.DataFrame(panel_rows).sort_values("rare_coding_pct", ascending=False)
    panel_df.to_csv(RES_DIR / "internal_expanded_panel_screen.csv", index=False)
    print("=== CLEAN 10-LOCUS RARE CODING PREVALENCE (n=1,170; lineage SNPs & intergenic excluded) ===")
    print(panel_df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # Load deduplicated BDQ-SatDB scores (with corrected atpE affinity sign)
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

    # Score rare coding variants
    dis_vals = []
    for r in df.itertuples():
        if r.is_rare == 0:
            dis_vals.append(0.0)
            continue
        if r.is_lof == 1:
            dis_vals.append(1.0)
            continue
        rec = db_lookup.get((r.gene, r.aa1))
        if rec is None:
            dis_vals.append(0.0)
            continue
        evo_v = float(rec["evo_delta"]) if pd.notna(rec["evo_delta"]) else 0.0
        evo_d = float(np.clip(-evo_v, 0.0, 15.0) / 15.0)
        b_p = float(rec["boltz_plddt"]) if pd.notna(rec["boltz_plddt"]) else np.nan
        b_d = float(np.clip(wt_plddt.get(r.gene, 0.90) - b_p, 0.0, 0.25) / 0.25) if not np.isnan(b_p) else 0.0
        aff_s = (
            float(np.clip((wt_aff - float(rec["boltz_aff"])) / 0.25, 0.0, 1.0))
            if (r.gene == "atpE" and pd.notna(rec["boltz_aff"]))
            else 0.0
        )
        dis_vals.append(float(np.clip(max(evo_d, b_d, aff_s), 0.0, 1.0)))
    df["disruption"] = dis_vals

    # Aggregate per isolate for exact unified 13-feature model
    iso = qc[["anon_id", "lineage"]].copy()
    for g in ["Rv0678", "atpE", "pepQ", "mmpL5", "mmpS5", "Rv1979c", "glpK"]:
        sub = df[(df["gene"] == g) & (df["is_rare"] == 1)]
        dmax = sub.groupby("anon_id")["disruption"].max()
        pres = sub.groupby("anon_id").size().gt(0).astype(float)
        if g == "atpE":
            iso["atpE_aff_or_dis"] = iso["anon_id"].map(dmax).fillna(0.0)
        elif g in ("Rv1979c", "glpK"):
            iso[f"{g}_rare_present"] = iso["anon_id"].map(pres).fillna(0.0)
        else:
            iso[f"{g}_rare_disruption"] = iso["anon_id"].map(dmax).fillna(0.0)

    for col, g, aa in [
        ("bg_mmpL5_Thr794Ile", "mmpL5", "T794I"),
        ("bg_mmpL5_Asp767Asn", "mmpL5", "D767N"),
        ("bg_mtrB_Met517Leu", "mtrB", "M517L"),
        ("bg_mtrB_Pro18Ser", "mtrB", "P18S"),
        ("bg_glpK_Val460Ala", "glpK", "V460A"),
    ]:
        s_ids = set(df[(df["gene"] == g) & (df["aa1"] == aa)]["anon_id"])
        iso[col] = iso["anon_id"].isin(s_ids).astype(float)

    eff_loc = np.maximum(iso["mmpL5_rare_disruption"].astype(float), iso["mmpS5_rare_disruption"].astype(float))
    iso["epi_Rv0678_x_efflux"] = iso["Rv0678_rare_disruption"].astype(float) * eff_loc

    feat_cols = [
        "Rv0678_rare_disruption", "atpE_aff_or_dis", "pepQ_rare_disruption",
        "mmpL5_rare_disruption", "mmpS5_rare_disruption", "Rv1979c_rare_present", "glpK_rare_present",
        "bg_mmpL5_Thr794Ile", "bg_mmpL5_Asp767Asn", "bg_mtrB_Met517Leu", "bg_mtrB_Pro18Ser", "bg_glpK_Val460Ala",
        "epi_Rv0678_x_efflux",
    ]

    # Fit EXACT unified 13-feature CRyPTIC RidgeCV model
    cryp = pd.read_csv(CRYP_PATH, low_memory=False)
    eff_cryp = np.maximum(cryp["mmpL5_rare_disruption"].astype(float), cryp["mmpS5_rare_disruption"].astype(float))
    X_tr = pd.DataFrame(
        {
            "Rv0678_rare_disruption": cryp["Rv0678_rare_disruption"].astype(float),
            "atpE_aff_or_dis": np.maximum(cryp["atpE_aff_shift"].astype(float), cryp["atpE_rare_disruption"].astype(float)),
            "pepQ_rare_disruption": cryp["pepQ_rare_disruption"].astype(float),
            "mmpL5_rare_disruption": cryp["mmpL5_rare_disruption"].astype(float),
            "mmpS5_rare_disruption": cryp["mmpS5_rare_disruption"].astype(float),
            "Rv1979c_rare_present": cryp["Rv1979c_rare_present"].astype(float),
            "glpK_rare_present": cryp["glpK_rare_present"].astype(float),
            "bg_mmpL5_Thr794Ile": cryp["bg_mmpL5_p_Thr794Ile"].astype(float),
            "bg_mmpL5_Asp767Asn": cryp["bg_mmpL5_p_Asp767Asn"].astype(float),
            "bg_mtrB_Met517Leu": cryp["bg_mtrB_p_Met517Leu"].astype(float),
            "bg_mtrB_Pro18Ser": cryp["bg_mtrB_p_Pro18Ser"].astype(float),
            "bg_glpK_Val460Ala": cryp["bg_glpK_p_Val460Ala"].astype(float),
            "epi_Rv0678_x_efflux": cryp["Rv0678_rare_disruption"].astype(float) * eff_cryp,
        }
    )
    y_tr = cryp["log2_mic"].astype(float).values
    y_tr_r = cryp["y_R"].astype(int).values
    grand_mean = float(y_tr.mean())
    site_means = pd.Series(y_tr).groupby(cryp["site_id"].astype(str).values).transform("mean").values
    reg = RidgeCV(alphas=np.logspace(0, 3, 13)).fit(X_tr[feat_cols].values, y_tr - site_means)
    tr_pred = np.clip(grand_mean + reg.predict(X_tr[feat_cols].values), MIC_MIN_LOG2, MIC_MAX_LOG2)
    neg_tr = tr_pred[y_tr_r == 0]
    thr_red = float(np.quantile(neg_tr, 0.990))
    thr_yel = float(np.quantile(neg_tr, 0.960))

    loc_pred = np.clip(grand_mean + reg.predict(iso[feat_cols].values), MIC_MIN_LOG2, MIC_MAX_LOG2)
    iso["pred_log2_mic"] = loc_pred
    iso["risk_tier"] = np.where(
        loc_pred >= thr_red - 1e-9, "High_confidence_R",
        np.where(loc_pred > thr_yel, "Gray_zone_alert", "Predicted_S"),
    )
    iso["traffic_light"] = np.where(
        loc_pred >= thr_red - 1e-9, "RED_Confirmed_R",
        np.where(loc_pred > thr_yel, "YELLOW_GrayZone_Alert", "GREEN_Susceptible"),
    )
    iso.to_csv(RES_DIR / "merged_local_wgs_locked_traffic_light.csv", index=False)

    # Export clean de-identified table of ALL flagged isolates (High_confidence_R & Gray_zone_alert)
    flagged = iso[iso["risk_tier"] != "Predicted_S"].sort_values("pred_log2_mic", ascending=False).copy()
    rare_df = df[(df["is_rare"] == 1) & (df["gene"].isin(["Rv0678", "atpE", "pepQ", "mmpL5", "mmpS5", "Rv1979c", "glpK"]))]
    flag_rows = []
    for r in flagged.itertuples():
        sub = rare_df[rare_df["anon_id"] == r.anon_id].sort_values("disruption", ascending=False)
        drv = sorted(
            {g for g in ["Rv0678", "atpE", "pepQ"] if getattr(r, f"{g}_rare_disruption" if g != "atpE" else "atpE_aff_or_dis") > 0}
        )
        if not drv and r.Rv1979c_rare_present > 0:
            drv = ["Rv1979c"]
        if not drv and r.glpK_rare_present > 0:
            drv = ["glpK"]
        mut_list = []
        for mr in sub.itertuples():
            v_lbl = mr.aa1 if mr.aa1 else str(mr.var_type)
            mut_list.append(f"{mr.gene}:{v_lbl}({mr.var_type};d={mr.disruption:.2f})")
        flag_rows.append({
            "anon_id": r.anon_id,
            "lineage": r.lineage,
            "risk_tier": r.risk_tier,
            "pred_log2_mic": round(float(r.pred_log2_mic), 4),
            "driving_bdq_genes": ";".join(drv) if drv else "lineage_bg_only",
            "max_core_disruption": round(float(max(r.Rv0678_rare_disruption, r.atpE_aff_or_dis, r.pepQ_rare_disruption)), 4),
            "rare_coding_variants": "; ".join(mut_list) if mut_list else "none",
        })
    flag_df = pd.DataFrame(flag_rows)
    flag_df.to_csv(RES_DIR / "merged_local_wgs_flagged_variants.csv", index=False)

    print(f"\n=== UNIFIED 13-FEATURE SHENZHEN ROUTINE WGS SURVEILLANCE (n={len(iso)}) ===")
    print(f"Full-13 cutoffs: alpha={reg.alpha_:.1f}, q99={thr_red:.4f}, q96={thr_yel:.4f}")
    vc = iso["risk_tier"].value_counts()
    for k in ["Predicted_S", "Gray_zone_alert", "High_confidence_R"]:
        v = int(vc.get(k, 0))
        print(f"  {k:20s}: {v:4d} ({100.0 * v / len(iso):.2f}%)")
    print(f"\n=== FLAGGED ISOLATES DE-IDENTIFIED BREAKDOWN (n={len(flag_df)}) ===")
    print(flag_df.to_string(index=False))


if __name__ == "__main__":
    main()
