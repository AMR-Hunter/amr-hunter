"""Step 08: Unified 6-Feature Pure-Genetic Shenzhen Routine Clinical WGS Surveillance (n = 1,170).

Round-3 fixes:
  - Uses the EXACT identical unified 6-feature pure-genetic FWL model & q99.0/q98.0 cutoffs
    from Table S3 (ZERO lineage covariates at inference, ZERO Beijing/L2 baseline shift!).
  - Exports ALL flagged isolates (High_confidence_R & Gray_zone_alert) AND ALL 13 rare
    Rv0678 coding carriers (including Predicted_S carriers with exact AA change & Evo 2 score).
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INT_DIR = ROOT / "data" / "internal_restricted"
RES_DIR = ROOT / "results" / "tables"
DB_PATH = ROOT / "data" / "public" / "amr_hunter_db_final.db"
ESM2_PATH = ROOT / "data" / "public" / "esm2_bdq_satdb_scores.csv"
WEIGHTS_PATH = RES_DIR / "merged_zero_leakage_receipt_weights.csv"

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

    # Clean 10-locus rare coding variant prevalence summary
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

    # Load Dual-LM (Evo 2 /15 + phenotype-blind p99-scaled ESM-2 3B) scores from BDQ-SatDB
    conn = sqlite3.connect(DB_PATH)
    db_mut = pd.read_sql(
        """
        SELECT g.name AS gene, m.aa_change, m.evo_delta
        FROM mutations m JOIN genes g ON m.gene_id = g.id
        WHERE m.aa_change IS NOT NULL AND m.aa_change != ''
        """,
        conn,
    )
    conn.close()
    db_aa = db_mut.groupby(["gene", "aa_change"], as_index=False).agg(evo_delta=("evo_delta", "min"))
    db_lookup = {(r["gene"], r["aa_change"]): float(r["evo_delta"]) for _, r in db_aa.iterrows() if pd.notna(r["evo_delta"])}
    esm_df = pd.read_csv(ESM2_PATH)
    esm_p99_3b = float(np.quantile(np.clip(-esm_df["esm2_3b_llr"].dropna().values, 0.0, None), 0.99))
    esm_lookup = {
        (str(r.gene), str(r.aa_change)): float(np.clip(-float(r.esm2_3b_llr), 0.0, esm_p99_3b) / esm_p99_3b)
        for r in esm_df.itertuples(index=False) if pd.notna(r.esm2_3b_llr)
    }

    # Score rare coding variants (Dual-LM + non-essential LoF; pepQ LoF-only; essential atpE missense-only)
    dis_vals = []
    evo_raw_vals = []
    unmod_vals = []
    for r in df.itertuples():
        if r.is_rare == 0:
            dis_vals.append(0.0)
            evo_raw_vals.append(np.nan)
            unmod_vals.append(0)
            continue
        if r.is_lof == 1 and r.gene != "atpE":
            dis_vals.append(1.0)
            evo_raw_vals.append(np.nan)
            unmod_vals.append(0)
            continue
        if r.is_lof == 1 and r.gene == "atpE":
            dis_vals.append(0.0)
            evo_raw_vals.append(np.nan)
            unmod_vals.append(1)
            continue
        if r.gene == "pepQ":
            # Clinical-safety rule: pepQ missense excluded (0.0); only canonical LoF scores 1.0
            dis_vals.append(0.0)
            evo_raw_vals.append(db_lookup.get((r.gene, r.aa1), np.nan))
            unmod_vals.append(0)
            continue
        ev = db_lookup.get((r.gene, r.aa1))
        es = esm_lookup.get((r.gene, r.aa1))
        if ev is not None and es is not None:
            dis_vals.append(0.5 * (float(np.clip(-ev, 0.0, 15.0) / 15.0) + es))
            evo_raw_vals.append(ev)
            unmod_vals.append(0)
        elif ev is not None:
            dis_vals.append(float(np.clip(-ev, 0.0, 15.0) / 15.0))
            evo_raw_vals.append(ev)
            unmod_vals.append(0)
        elif es is not None:
            dis_vals.append(es)
            evo_raw_vals.append(np.nan)
            unmod_vals.append(0)
        else:
            dis_vals.append(0.0)
            evo_raw_vals.append(np.nan)
            unmod_vals.append(1 if r.gene in ("Rv0678", "atpE", "mmpL5", "mmpS5") else 0)
    df["disruption"] = dis_vals
    df["evo_delta"] = evo_raw_vals
    df["is_unmodeled"] = unmod_vals

    # Aggregate 5 core/efflux genes + prior epistasis
    iso = qc[["anon_id", "lineage"]].copy()
    for g in ["Rv0678", "atpE", "pepQ", "mmpL5", "mmpS5"]:
        sub = df[(df["gene"] == g) & (df["is_rare"] == 1)]
        dmax = sub.groupby("anon_id")["disruption"].max()
        iso[f"{g}_rare_disruption"] = iso["anon_id"].map(dmax).fillna(0.0)
        if g in ("pepQ", "mmpL5", "mmpS5"):
            lmax = sub.groupby("anon_id")["is_lof"].max()
            iso[f"{g}_rare_lof"] = iso["anon_id"].map(lmax).fillna(0.0)
    unmod_ids = set(df.loc[(df["is_rare"] == 1) & (df["is_unmodeled"] == 1), "anon_id"])
    iso["unmodeled_flag"] = iso["anon_id"].isin(unmod_ids).astype(int)
    iso["epi_Rv0678_x_efflux"] = iso["Rv0678_rare_disruption"].astype(float) * np.maximum(
        iso["mmpL5_rare_lof"].astype(float), iso["mmpS5_rare_lof"].astype(float)
    )

    # Load exact finalized Dual-LM 6-feature pure-genetic model parameters (Table S3)
    wdf = pd.read_csv(WEIGHTS_PATH)
    w6 = dict(zip(wdf["feature"], wdf["w_raw_delta_log2_mic"]))
    base_wt = float(wdf["base_wt_log2_mic"].iloc[0])
    thr_red = float(wdf["q99_high_conf_R_cutoff"].iloc[0])
    q_col = "q985_gray_zone_cutoff" if "q985_gray_zone_cutoff" in wdf.columns else "q98_gray_zone_cutoff"
    thr_yel = float(wdf[q_col].iloc[0])
    sel_alpha = float(wdf["selected_ridge_alpha"].iloc[0])

    loc_pred = np.clip(
        base_wt
        + w6["Rv0678_rare_dual_lm"] * iso["Rv0678_rare_disruption"].values
        + w6["atpE_rare_dual_lm"] * iso["atpE_rare_disruption"].values
        + w6["pepQ_rare_lof"] * iso["pepQ_rare_lof"].values
        + w6["mmpL5_rare_dual_lm"] * iso["mmpL5_rare_disruption"].values
        + w6["mmpS5_rare_dual_lm"] * iso["mmpS5_rare_disruption"].values
        + w6["epi_Rv0678_x_efflux"] * iso["epi_Rv0678_x_efflux"].values,
        MIC_MIN_LOG2,
        MIC_MAX_LOG2,
    )
    iso["pred_log2_mic"] = loc_pred
    iso["risk_tier"] = np.where(
        loc_pred > thr_red, "High_confidence_R",
        np.where(loc_pred > thr_yel, "Gray_zone_alert", "Predicted_S"),
    )
    iso.to_csv(RES_DIR / "merged_local_wgs_locked_traffic_light.csv", index=False)

    rare_5 = df[(df["is_rare"] == 1) & (df["gene"].isin(["Rv0678", "atpE", "pepQ", "mmpL5", "mmpS5"]))]

    def summarize_isos(sub_iso: pd.DataFrame) -> pd.DataFrame:
        out_rows = []
        for r in sub_iso.itertuples():
            sub = rare_5[rare_5["anon_id"] == r.anon_id].sort_values("disruption", ascending=False)
            drv = sorted({g for g in ["Rv0678", "atpE", "pepQ"] if getattr(r, f"{g}_rare_disruption") > 0})
            mut_list = []
            for mr in sub.itertuples():
                v_lbl = mr.aa1 if mr.aa1 else str(mr.var_type)
                ev_s = f"evo={mr.evo_delta:.2f};" if pd.notna(mr.evo_delta) else ""
                mut_list.append(f"{mr.gene}:{v_lbl}({mr.var_type};{ev_s}d={mr.disruption:.3f})")
            out_rows.append({
                "anon_id": r.anon_id,
                "lineage": r.lineage,
                "risk_tier": r.risk_tier,
                "pred_log2_mic": round(float(r.pred_log2_mic), 4),
                "driving_bdq_genes": ";".join(drv) if drv else "none",
                "max_core_disruption": round(float(max(r.Rv0678_rare_disruption, r.atpE_rare_disruption, r.pepQ_rare_disruption)), 4),
                "rare_coding_variants": "; ".join(mut_list) if mut_list else "none",
            })
        return pd.DataFrame(out_rows)

    flag_df = summarize_isos(iso[iso["risk_tier"] != "Predicted_S"].sort_values("pred_log2_mic", ascending=False))
    flag_df.to_csv(RES_DIR / "merged_local_wgs_flagged_variants.csv", index=False)

    rv0678_ids = set(df.loc[(df["gene"] == "Rv0678") & (df["is_rare"] == 1), "anon_id"])
    rv0678_all = summarize_isos(iso[iso["anon_id"].isin(rv0678_ids)].sort_values("pred_log2_mic", ascending=False))
    rv0678_all.to_csv(RES_DIR / "merged_local_wgs_rv0678_all13.csv", index=False)

    print(f"\n=== UNIFIED 6-FEATURE PURE-GENETIC SHENZHEN ROUTINE WGS SURVEILLANCE (n={len(iso)}) ===")
    print(f"alpha={sel_alpha:.4f}, base_wt={base_wt:.4f}, q99={thr_red:.4f}, q98={thr_yel:.4f}")
    vc = iso["risk_tier"].value_counts()
    for k in ["Predicted_S", "Gray_zone_alert", "High_confidence_R"]:
        v = int(vc.get(k, 0))
        print(f"  {k:20s}: {v:4d} ({100.0 * v / len(iso):.2f}%)")
    print(f"\n=== ALL FLAGGED ISOLATES (n={len(flag_df)}) ===")
    print(flag_df.to_string(index=False))
    print(f"\n=== ALL {len(rv0678_all)} RARE Rv0678 CODING CARRIERS (incl. Predicted_S) ===")
    print(rv0678_all.to_string(index=False))


if __name__ == "__main__":
    main()
