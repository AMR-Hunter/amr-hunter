"""Merged Step 6: Re-run Local Chinese Clinical WGS Stress Test (n = 1,183) using the EXACT
Locked CRyPTIC Site-Deconfounded Zero-Leakage Model & Quantile Thresholds (Zero Manual Rules!).
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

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

CRISPRI_2026_TARGETS = {
    "Rv3800c": ("pks13", "Chapman_bioRxiv_2026_SynergisticGeneralist"),
    "Rv1854c": ("ndh", "Ho_AAC_2026_Ndh2_CollateralVulnerability"),
    "Rv0392c": ("ndhA", "Respiratory_ETC_Ndh2_Paralog"),
    "Rv2196": ("qcrB", "Respiratory_Cyt_bc1_BDQ_Synergy"),
    "Rv1623c": ("cydA", "Cyt_bd_Oxidase_BDQ_SyntheticLethal"),
    "Rv1622c": ("cydB", "Cyt_bd_Oxidase_BDQ_SyntheticLethal"),
    "Rv0206c": ("mmpL3", "Chapman_bioRxiv_2026_MycolicTransporter"),
    "Rv2245": ("kasA", "RockLab_Nature_2026_KasA_PptT_Synergy"),
    "Rv2794c": ("pptT", "RockLab_Nature_2026_KasA_PptT_Synergy"),
    "Rv1304": ("atpB", "ATP_Synthase_Complex"),
    "Rv1308": ("atpA", "ATP_Synthase_Complex"),
    "Rv1310": ("atpD", "ATP_Synthase_Complex"),
    "Rv3547": ("ddn", "BPaL_Pretomanid_Activator"),
    "Rv3261": ("fbiA", "BPaL_F420_Biosynthesis"),
    "Rv3262": ("fbiB", "BPaL_F420_Biosynthesis"),
    "Rv1173": ("fbiC", "BPaL_F420_Biosynthesis"),
    "Rv0407": ("fgd1", "BPaL_F420_Reductase"),
    "Rv0701": ("rplC", "BPaL_Linezolid_Target"),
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
    df_all = df_all[df_all["anon_id"].isin(clean_ids)].copy()

    # Unified n=1,170 clean-cohort expanded 28-gene panel screen (BDQ 10 + 18 2026 CRISPRi/BPaL targets)
    all_targets = {k: (v, "BDQ_10Gene_Core") for k, v in BDQ_10_LOCI.items()}
    all_targets.update(CRISPRI_2026_TARGETS)
    df_panel = df_all[df_all["symbol"].isin(all_targets.keys())].copy()
    sc_p = df_panel.groupby(["symbol", "pos", "ref", "alt"])["anon_id"].nunique().reset_index(name="n_carriers")
    sc_p["af"] = sc_p["n_carriers"] / n_iso
    df_panel = df_panel.merge(sc_p, on=["symbol", "pos", "ref", "alt"], how="left")
    df_panel["is_rare"] = (df_panel["af"] < 0.05).astype(int)
    df_panel["is_lof"] = df_panel["var_type"].astype(str).str.lower().str.contains("frame|stop|nonsense|start_lost|deletion|insertion").astype(int)
    panel_rows = []
    for rv, (gname, grp) in all_targets.items():
        sub = df_panel[df_panel["symbol"] == rv]
        sub_r = sub[sub["is_rare"] == 1]
        sub_l = sub_r[sub_r["is_lof"] == 1]
        top_v = sub_r.groupby(["peptide", "var_type"])["anon_id"].nunique().sort_values(ascending=False).head(3)
        top_str = "; ".join(f"{k[0]}({k[1]}:{v})" for k, v in top_v.items())
        panel_rows.append({
            "group": grp, "rv_locus": rv, "gene": gname,
            "any_carriers": int(sub["anon_id"].nunique()),
            "rare_carriers_AFlt5pct": int(sub_r["anon_id"].nunique()),
            "rare_pct": 100.0 * sub_r["anon_id"].nunique() / n_iso,
            "rare_lof_carriers": int(sub_l["anon_id"].nunique()),
            "rare_in_L2": len(set(sub_r["anon_id"]) & l2_ids),
            "rare_in_L4": len(set(sub_r["anon_id"]) & l4_ids),
            "top_rare_variants": top_str,
        })
    pd.DataFrame(panel_rows).sort_values(["group", "rare_pct"], ascending=[True, False]).to_csv(
        RES_DIR / "internal_expanded_panel_screen.csv", index=False
    )

    df = df_all[df_all["symbol"].isin(BDQ_10_LOCI.keys())].copy()
    df["gene"] = df["symbol"].map(BDQ_10_LOCI)

    # Cohort AF (<5% = rare)
    sc = df.groupby(["symbol", "pos", "ref", "alt"])["anon_id"].nunique().reset_index(name="n_carriers")
    sc["af"] = sc["n_carriers"] / n_iso
    df = df.merge(sc, on=["symbol", "pos", "ref", "alt"], how="left")
    df["is_rare"] = (df["af"] < 0.05).astype(int)
    df["is_lof"] = df["var_type"].astype(str).str.lower().str.contains("frame|stop|nonsense|start_lost|deletion|insertion").astype(int)
    df["aa1"] = [parse_peptide_to_aa1(c, p) for c, p in zip(df["loc_gene"], df["peptide"])]

    # Load deduplicated BDQ-SatDB scores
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
    wt_plddt = db_mut[(db_mut["evo_delta"].abs() <= 0.5) & db_mut["boltz_plddt"].notna()].groupby("gene")["boltz_plddt"].median().to_dict()
    wt_aff = float(db_mut[(db_mut["gene"] == "atpE") & (db_mut["evo_delta"].abs() <= 0.5)]["boltz_affinity_pred_value"].median())
    db_aa = db_mut.groupby(["gene", "aa_change"], as_index=False).agg(
        evo_delta=("evo_delta", "min"),
        boltz_plddt=("boltz_plddt", "min"),
        boltz_aff=("boltz_affinity_pred_value", "max"),
    )
    db_lookup = {(r["gene"], r["aa_change"]): r for _, r in db_aa.iterrows()}

    # Score rare variants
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
        aff_s = float(np.clip(float(rec["boltz_aff"]) - wt_aff, 0.0, 1.0)) if (r.gene == "atpE" and pd.notna(rec["boltz_aff"])) else 0.0
        dis_vals.append(float(np.clip(max(evo_d, b_d, aff_s), 0.0, 1.0)))
    df["disruption"] = dis_vals

    # Aggregate per isolate for the 6-feature locked portable model (identical to Shenzhen!)
    iso = qc[["anon_id", "lineage"]].copy()
    for g in ["Rv0678", "atpE", "pepQ", "mmpL5", "Rv1979c"]:
        sub = df[(df["gene"] == g) & (df["is_rare"] == 1)]
        dmax = sub.groupby("anon_id")["disruption"].max()
        pres = sub.groupby("anon_id").size().gt(0).astype(float)
        if g == "atpE":
            iso["atpE_aff_or_dis"] = iso["anon_id"].map(dmax).fillna(0.0)
        elif g == "Rv1979c":
            iso["Rv1979c_rare_present"] = iso["anon_id"].map(pres).fillna(0.0)
        else:
            iso[f"{g}_rare_disruption"] = iso["anon_id"].map(dmax).fillna(0.0)
    iso["epi_Rv0678_x_mmpL5"] = iso["Rv0678_rare_disruption"] * iso["mmpL5_rare_disruption"]

    # Fit EXACT locked CRyPTIC site-deconfounded portable model
    cryp = pd.read_csv(CRYP_PATH, low_memory=False)
    feat_cols = [
        "Rv0678_rare_disruption", "atpE_aff_or_dis", "pepQ_rare_disruption",
        "mmpL5_rare_disruption", "Rv1979c_rare_present", "epi_Rv0678_x_mmpL5",
    ]
    X_tr = pd.DataFrame({
        "Rv0678_rare_disruption": cryp["Rv0678_rare_disruption"].astype(float),
        "atpE_aff_or_dis": np.maximum(cryp["atpE_aff_shift"].astype(float), cryp["atpE_rare_disruption"].astype(float)),
        "pepQ_rare_disruption": cryp["pepQ_rare_disruption"].astype(float),
        "mmpL5_rare_disruption": cryp["mmpL5_rare_disruption"].astype(float),
        "Rv1979c_rare_present": cryp["Rv1979c_rare_present"].astype(float),
        "epi_Rv0678_x_mmpL5": cryp["Rv0678_rare_disruption"].astype(float) * cryp["mmpL5_rare_disruption"].astype(float),
    })
    y_tr = cryp["log2_mic"].astype(float).values
    y_tr_r = cryp["y_R"].astype(int).values
    grand_mean = float(y_tr.mean())
    site_means = pd.Series(y_tr).groupby(cryp["site_id"].astype(str).values).transform("mean").values
    scaler = StandardScaler()
    reg = RidgeCV(alphas=np.logspace(1, 4, 13)).fit(scaler.fit_transform(X_tr[feat_cols].values), y_tr - site_means)
    tr_pred = np.clip(grand_mean + reg.predict(scaler.transform(X_tr[feat_cols].values)), MIC_MIN_LOG2, MIC_MAX_LOG2)
    neg_tr = tr_pred[y_tr_r == 0]
    thr_red = float(np.quantile(neg_tr, 0.990))
    thr_yel = float(np.quantile(neg_tr, 0.960))

    loc_pred = np.clip(grand_mean + reg.predict(scaler.transform(iso[feat_cols].values)), MIC_MIN_LOG2, MIC_MAX_LOG2)
    iso["pred_log2_mic"] = loc_pred
    iso["traffic_light"] = np.where(
        loc_pred >= thr_red - 1e-9, "RED_Confirmed_R",
        np.where(loc_pred > thr_yel, "YELLOW_GrayZone_Alert", "GREEN_Susceptible")
    )
    iso.to_csv(RES_DIR / "merged_local_wgs_locked_traffic_light.csv", index=False)

    vc_tl = iso["traffic_light"].value_counts()
    print(f"=== LOCKED ZERO-LEAKAGE LOCAL CHINESE WGS STRESS TEST (n={len(iso)}) ===")
    for k in ["GREEN_Susceptible", "YELLOW_GrayZone_Alert", "RED_Confirmed_R"]:
        v = int(vc_tl.get(k, 0))
        print(f"  {k:24s}: {v:4d} ({100.0 * v / len(iso):.2f}%)")


if __name__ == "__main__":
    main()
