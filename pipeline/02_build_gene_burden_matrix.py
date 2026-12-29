"""Step 2: Match CRyPTIC variants to BDQ-SatDB (CDS + Regulatory + LoF) and fold into
continuous gene-level Evo 2 + Boltz-2 functional burden scores for all 8,535 isolates.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "public" / "amr_hunter_db_final.db"
VAR_CALLS_PATH = (
    ROOT / "data" / "public" / "final_external_bdq_phenotype_validation_variant_calls.csv"
)
ISO_CALLS_PATH = (
    ROOT / "data" / "public" / "final_external_bdq_phenotype_validation_isolates.csv"
)
RESULTS_DIR = ROOT / "results" / "tables"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_GENES = [
    "atpE", "Rv0678", "pepQ", "mmpS5", "mmpL5",
    "mtrA", "mtrB", "lpqB", "Rv1979c", "glpK",
]

AA3_TO_AA1 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
    "Ter": "*", "Stop": "*", "*": "*",
}

LOF_CLASSES = {"frameshift", "nonsense", "start_lost"}


def normalize_aa(s: object) -> str:
    if pd.isna(s):
        return ""
    text = str(s).strip()
    if text.startswith("p."):
        body = text[2:]
        m = re.fullmatch(r"([A-Za-z*]+)(\d+)([A-Za-z*]+)", body)
        if m:
            a1 = AA3_TO_AA1.get(m.group(1), m.group(1))
            a2 = AA3_TO_AA1.get(m.group(3), m.group(3))
            return f"{a1}{m.group(2)}{a2}"
    return text


def parse_hgvs_c(s: object) -> tuple[int | None, str, str]:
    """Parse c.1134C>T or c.-11C>A -> (pos, ref, alt)."""
    if pd.isna(s):
        return (None, "", "")
    m = re.fullmatch(r"c\.(-?\d+)([ACGT])>([ACGT])", str(s).strip())
    if m:
        return (int(m.group(1)), m.group(2), m.group(3))
    return (None, "", "")


def parse_mic_to_log2(mic_val: object) -> tuple[float, int]:
    """Convert CRyPTIC BDQ MIC string to (log2_mic, censor_flag).
    censor_flag: -1 for left-censored (<=), 0 for exact, +1 for right-censored (>).
    For right-censored >x, assign next doubling dilution 2*x (standard Tobit/interval convention).
    For left-censored <=x, assign x (already at lower assay bound).
    """
    s = str(mic_val).strip()
    if s.startswith("<="):
        v = float(s[2:])
        return (float(np.log2(v)), -1)
    if s.startswith(">"):
        v = float(s[1:]) * 2.0
        return (float(np.log2(v)), 1)
    v = float(s)
    return (float(np.log2(v)), 0)


def extract_site_id(unique_id: object) -> str:
    m = re.match(r"(site\.\d+)", str(unique_id))
    return m.group(1) if m else "site.unknown"


def main() -> None:
    conn = sqlite3.connect(DB_PATH)
    db_mut = pd.read_sql(
        """
        SELECT g.name AS gene, m.pos, m.ref, m.alt, m.aa_change, m.region_type,
               m.evo_delta, m.boltz_ptm, m.boltz_iptm, m.boltz_plddt,
               m.boltz_affinity_pred_value, m.status, m.functional_state,
               m.resistance_phenotype, m.evidence_code
        FROM mutations m
        JOIN genes g ON m.gene_id = g.id
        """,
        conn,
    )
    conn.close()

    # Wild-type baseline Boltz metrics per gene (median of near-neutral variants |evo_delta| <= 0.5)
    wt_ref = (
        db_mut[(db_mut["evo_delta"].abs() <= 0.5) & (db_mut["boltz_ptm"].notna())]
        .groupby("gene")
        .agg(
            wt_ptm=("boltz_ptm", "median"),
            wt_iptm=("boltz_iptm", "median"),
            wt_plddt=("boltz_plddt", "median"),
            wt_aff=("boltz_affinity_pred_value", "median"),
        )
        .reset_index()
    )
    print("Gene wild-type Boltz reference medians (near-neutral variants):")
    print(wt_ref.to_string(index=False))

    # Build lookup 1: by (gene, aa_norm) for protein substitutions & nonsense
    # Official Boltz-2 affinity_pred_value = log10(IC50 in uM): HIGHER = weaker binding = resistance escape
    # -> aggregate with "max" (worst predicted binding loss per amino-acid substitution)
    db_mut["aa_norm"] = db_mut["aa_change"].map(normalize_aa)
    db_aa = (
        db_mut[db_mut["aa_norm"] != ""]
        .groupby(["gene", "aa_norm"], as_index=False)
        .agg(
            evo_delta=("evo_delta", "min"),
            boltz_ptm=("boltz_ptm", "min"),
            boltz_iptm=("boltz_iptm", "min"),
            boltz_plddt=("boltz_plddt", "min"),
            boltz_aff=("boltz_affinity_pred_value", "max"),
            db_status=("status", "first"),
        )
    )

    # Export explicit atpE canonical comparison table (Evo 2 vs. monomeric Boltz-2 log10(IC50 uM))
    atpe_syn_mask = (
        (db_mut["gene"] == "atpE")
        & (db_mut["region_type"] == "CDS")
        & db_mut["aa_change"].astype(str).str.fullmatch(r"([A-Z*])\d+\1")
        & db_mut["boltz_affinity_pred_value"].notna()
    )
    wt_aff_atpe_syn = float(db_mut.loc[atpe_syn_mask, "boltz_affinity_pred_value"].median())
    role_map = {
        "A63P": "Canonical_R", "D28A": "Canonical_R", "D28V": "Canonical_R",
        "D28G": "Canonical_R", "D28N": "Canonical_R", "E61D": "Canonical_R",
        "I66M": "Canonical_R", "A63V": "Canonical_R",
        "L59V": "Reduced_Susc_Reported",
        "I66V": "Neutral_Control",
    }
    known_atpe = list(role_map.keys())
    atpe_ctrl = (
        db_mut[(db_mut["gene"] == "atpE") & (db_mut["aa_change"].isin(known_atpe))]
        .groupby("aa_change", as_index=False)
        .agg(
            evo_delta=("evo_delta", "min"),
            boltz_plddt=("boltz_plddt", "min"),
            boltz_aff=("boltz_affinity_pred_value", "max"),
        )
        .rename(columns={"aa_change": "variant", "boltz_aff": "boltz_aff_log10_ic50_uM"})
    )
    atpe_ctrl["role"] = atpe_ctrl["variant"].map(role_map)
    atpe_ctrl["evo_disruption_scaled"] = np.clip(-atpe_ctrl["evo_delta"], 0.0, 15.0) / 15.0
    atpe_ctrl["wt_syn_median_affinity"] = wt_aff_atpe_syn
    atpe_ctrl["delta_log10_ic50_mt_minus_wt"] = atpe_ctrl["boltz_aff_log10_ic50_uM"] - atpe_ctrl["wt_syn_median_affinity"]
    atpe_ctrl["boltz_affinity_shift_scaled"] = np.clip(atpe_ctrl["delta_log10_ic50_mt_minus_wt"] / 0.25, 0.0, 1.0)
    atpe_ctrl = atpe_ctrl.sort_values(["evo_disruption_scaled", "delta_log10_ic50_mt_minus_wt"], ascending=[False, False])
    atpe_ctrl[[
        "variant", "role", "evo_delta", "evo_disruption_scaled", "boltz_plddt",
        "boltz_aff_log10_ic50_uM", "wt_syn_median_affinity",
        "delta_log10_ic50_mt_minus_wt", "boltz_affinity_shift_scaled",
    ]].to_csv(RESULTS_DIR / "merged_atpe_boltz_positive_controls.csv", index=False)

    # Build lookup 2: by (gene, pos, ref, alt) for c. coding SNVs and c.- regulatory SNVs
    db_nt = (
        db_mut[db_mut["pos"].notna()]
        .groupby(["gene", "pos", "ref", "alt"], as_index=False)
        .agg(
            evo_delta_nt=("evo_delta", "min"),
            boltz_ptm_nt=("boltz_ptm", "min"),
            boltz_iptm_nt=("boltz_iptm", "min"),
            boltz_plddt_nt=("boltz_plddt", "min"),
            boltz_aff_nt=("boltz_affinity_pred_value", "max"),
        )
    )

    # Load CRyPTIC variant calls
    vc = pd.read_csv(VAR_CALLS_PATH, low_memory=False)
    vc["aa_norm"] = vc["mutation"].map(normalize_aa)
    parsed_c = vc["mutation"].map(parse_hgvs_c)
    vc["c_pos"] = [t[0] for t in parsed_c]
    vc["c_ref"] = [t[1] for t in parsed_c]
    vc["c_alt"] = [t[2] for t in parsed_c]

    # Join both lookups
    m = vc.merge(db_aa, on=["gene", "aa_norm"], how="left")
    m = m.merge(
        db_nt,
        left_on=["gene", "c_pos", "c_ref", "c_alt"],
        right_on=["gene", "pos", "ref", "alt"],
        how="left",
    )
    for col in ["evo_delta", "boltz_ptm", "boltz_iptm", "boltz_plddt", "boltz_aff"]:
        m[col] = m[col].combine_first(m[f"{col}_nt"])
    m.drop(columns=["pos", "ref", "alt", "evo_delta_nt", "boltz_ptm_nt", "boltz_iptm_nt", "boltz_plddt_nt", "boltz_aff_nt"], inplace=True)

    # Merge WT Boltz reference to compute delta structural disruption
    m = m.merge(wt_ref, on="gene", how="left")

    # Classify consequence flags (STRICT canonical molecular LoF only; zero dependency on v1.0 thresholds!)
    m["is_lof"] = (
        m["variant_class"].isin(LOF_CLASSES)
        | m["mutation"].astype(str).str.contains(r"fs|\*|Ter|Met1\?", regex=True, na=False)
    ).astype(int)
    m["is_reg"] = (
        (m["region_type"].astype(str).str.upper() == "REGULATORY")
        | (m["variant_class"].astype(str) == "regulatory")
    ).astype(int)
    m["is_inframe"] = (m["variant_class"].astype(str) == "inframe_indel").astype(int)
    m["is_synonymous"] = (
        m["evidence_code"].astype(str).str.contains("SYNONYMOUS", na=False)
    ).astype(int)

    # Continuous variant-level functional disruption scores (zero-shot, strictly from Evo 2 + Boltz-2 + consequence):
    # 1) evo_disruption: -evo_delta clipped at [0, 15] / 15 -> [0, 1]; LoF gets 1.0, inframe_indel gets 0.6 if missing
    evo_raw = np.where(m["evo_delta"].notna(), np.clip(-m["evo_delta"], 0.0, 15.0) / 15.0, np.nan)
    m["evo_disruption"] = evo_raw
    m.loc[m["is_lof"] == 1, "evo_disruption"] = np.maximum(
        m.loc[m["is_lof"] == 1, "evo_disruption"].fillna(0.0), 1.0
    )
    m.loc[(m["is_inframe"] == 1) & (m["evo_disruption"].isna()), "evo_disruption"] = 0.60
    m.loc[m["is_synonymous"] == 1, "evo_disruption"] = 0.0
    m["evo_disruption"] = m["evo_disruption"].fillna(0.0)

    # 2) boltz_disruption: drop in min(ptm, iptm) or plddt relative to WT, scaled to [0, 1]
    core_mt = np.fmin(m["boltz_ptm"], m["boltz_iptm"])
    core_mt = np.where(np.isnan(core_mt), m["boltz_ptm"], core_mt)
    core_wt = np.fmin(m["wt_ptm"], m["wt_iptm"])
    core_wt = np.where(np.isnan(core_wt), m["wt_ptm"], core_wt)
    delta_core = np.clip(core_wt - core_mt, 0.0, 0.30) / 0.30
    delta_plddt = np.clip(m["wt_plddt"] - m["boltz_plddt"], 0.0, 0.25) / 0.25
    boltz_dis = np.nanmax(np.vstack([delta_core, delta_plddt]), axis=0)
    m["boltz_disruption"] = np.where(np.isnan(boltz_dis), 0.0, boltz_dis)
    m.loc[m["is_lof"] == 1, "boltz_disruption"] = np.maximum(
        m.loc[m["is_lof"] == 1, "boltz_disruption"], 1.0
    )
    m.loc[m["is_synonymous"] == 1, "boltz_disruption"] = 0.0

    # 3) atpE affinity shift (official Boltz-2 log10(IC50 in uM): HIGHER = weaker BDQ binding = resistance escape)
    m["affinity_shift"] = np.where(
        (m["gene"] == "atpE") & m["boltz_aff"].notna() & m["wt_aff"].notna(),
        np.clip((m["boltz_aff"] - m["wt_aff"]) / 0.25, 0.0, 1.0),
        0.0,
    )

    # 4) Unified zero-shot variant disruption score ∈ [0, 1]
    # Combines sequence evolutionary constraint (Evo 2) + structural collapse (Boltz-2) + LoF
    m["disruption_score"] = np.clip(
        np.maximum.reduce([
            m["evo_disruption"].values,
            m["boltz_disruption"].values,
            m["is_lof"].values.astype(float),
        ]),
        0.0,
        1.0,
    )

    # Print match audit
    valid = m[m["gene"].notna()]
    matched_pct = 100.0 * (valid["evo_delta"].notna() | (valid["is_lof"] == 1)).mean()
    print(f"\nEnhanced match + LoF coverage across {len(valid)} variant calls: {matched_pct:.2f}%")
    cov = (
        valid.groupby("gene")
        .agg(
            n_calls=("unique_id", "size"),
            evo_matched=("evo_delta", lambda s: s.notna().sum()),
            lof_calls=("is_lof", "sum"),
            reg_calls=("is_reg", "sum"),
            mean_disruption=("disruption_score", "mean"),
        )
    )
    print(cov.to_string())

    # Save enriched variant calls
    out_var = RESULTS_DIR / "cryptic_variants_enriched.csv"
    m.to_csv(out_var, index=False)
    print(f"\nSaved enriched variant table -> {out_var} ({len(m)} rows)")

    # --- Fold variant calls to isolate x gene continuous burden matrix ---
    iso = pd.read_csv(ISO_CALLS_PATH)
    iso["site_id"] = iso["unique_id"].map(extract_site_id)
    iso["y_R"] = (iso["bdq_binary_phenotype"] == "R").astype(int)
    mic_parsed = iso["bdq_mic"].map(parse_mic_to_log2)
    iso["log2_mic"] = [t[0] for t in mic_parsed]
    iso["mic_censor"] = [t[1] for t in mic_parsed]
    iso["v1_pred_R"] = (iso["amr_hunter_isolate_prediction"] == "R").astype(int)

    # Identify high-frequency lineage/background polymorphisms (>5% allele frequency in cohort)
    # so we can separate lineage-tagging background variants from rare/functional disruption!
    var_freq = (
        valid.groupby(["gene", "mutation"])["unique_id"]
        .nunique()
        .reset_index(name="n_isolates")
    )
    var_freq["af"] = var_freq["n_isolates"] / len(iso)
    common_bg = var_freq[var_freq["af"] >= 0.05].sort_values("af", ascending=False)
    print("\nCommon background polymorphisms (AF >= 5% in CRyPTIC):")
    print(common_bg.to_string(index=False))

    # Flag common background markers on variant table
    bg_set = set(zip(common_bg["gene"], common_bg["mutation"]))
    m["is_common_bg"] = [
        1 if (g, mut) in bg_set else 0 for g, mut in zip(m["gene"], m["mutation"])
    ]

    # Create explicit lineage-proxy columns for top common background variants (for deconfounding!)
    bg_cols = {}
    for _, row in common_bg.iterrows():
        cname = f"bg_{row['gene']}_{re.sub(r'[^A-Za-z0-9]+', '_', str(row['mutation'])).strip('_')}"
        carriers = set(
            m.loc[(m["gene"] == row["gene"]) & (m["mutation"] == row["mutation"]), "unique_id"]
        )
        bg_cols[cname] = iso["unique_id"].isin(carriers).astype(int)
    iso = pd.concat([iso, pd.DataFrame(bg_cols, index=iso.index)], axis=1)

    # Fold per-gene burden (BOTH all non-synonymous variants AND rare/non-background variants)
    feat_frames = []
    for gene in TARGET_GENES:
        sub = m[(m["gene"] == gene) & (m["is_synonymous"] == 0)]
        sub_rare = sub[sub["is_common_bg"] == 0]

        g_all = sub.groupby("unique_id").agg(
            **{
                f"{gene}_disruption": ("disruption_score", "max"),
                f"{gene}_evo": ("evo_disruption", "max"),
                f"{gene}_boltz": ("boltz_disruption", "max"),
                f"{gene}_lof": ("is_lof", "max"),
                f"{gene}_reg": ("is_reg", "max"),
                f"{gene}_n_mut": ("mutation", "nunique"),
                f"{gene}_r_call": ("amr_hunter_prediction", lambda s: int((s == "R").any())),
            }
        )
        g_rare = sub_rare.groupby("unique_id").agg(
            **{
                f"{gene}_rare_disruption": ("disruption_score", "max"),
                f"{gene}_rare_present": ("mutation", lambda s: 1),
            }
        )
        if gene == "atpE":
            g_aff = sub.groupby("unique_id").agg(atpE_aff_shift=("affinity_shift", "max"))
            g_all = g_all.join(g_aff, how="left")
        feat_frames.append(g_all.join(g_rare, how="left"))

    gene_matrix = pd.concat(feat_frames, axis=1)
    iso_full = iso.merge(gene_matrix, left_on="unique_id", right_index=True, how="left")
    fill_cols = [c for c in gene_matrix.columns]
    iso_full[fill_cols] = iso_full[fill_cols].fillna(0.0)

    out_iso = RESULTS_DIR / "cryptic_gene_burden_matrix.csv"
    iso_full.to_csv(out_iso, index=False)
    print(f"\nSaved 8,535-isolate gene burden matrix -> {out_iso} (shape={iso_full.shape})")

    # Quick diagnostic: mean gene disruption in R vs S isolates
    print("\nMean rare_disruption & lof by BDQ phenotype (R vs S):")
    diag_rows = []
    for g in TARGET_GENES:
        r_sub = iso_full[iso_full["y_R"] == 1]
        s_sub = iso_full[iso_full["y_R"] == 0]
        diag_rows.append({
            "gene": g,
            "R_rare_dis": r_sub[f"{g}_rare_disruption"].mean(),
            "S_rare_dis": s_sub[f"{g}_rare_disruption"].mean(),
            "R_lof_pct": 100 * r_sub[f"{g}_lof"].mean(),
            "S_lof_pct": 100 * s_sub[f"{g}_lof"].mean(),
            "R_present_pct": 100 * r_sub[f"{g}_rare_present"].mean(),
            "S_present_pct": 100 * s_sub[f"{g}_rare_present"].mean(),
        })
    print(pd.DataFrame(diag_rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
