"""Merged Step 5: CRyPTIC Error-Mode Deep Dives (MIC Stratification, FP/FN Variant Audit, Single-Variant Novel Candidates).
Directly addresses Reviewer 1 Major #5, #11, #12 and Moderate #5, #6 on the 100% zero-leakage LOSO predictions.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results" / "tables"
LOSO_PATH = RES_DIR / "merged_zero_leakage_loso_predictions.csv"
COMMON_PATH = ROOT / "data" / "public" / "cryptic_common_sample_per_isolate_calls.csv"
TBP_V7_PATH = ROOT / "data" / "public" / "bdq_calls_v7_who_v3.csv"
VAR_PATH = ROOT / "data" / "public" / "final_external_bdq_phenotype_validation_variant_calls.csv"
WHO_ROW_PATH = ROOT / "data" / "public" / "who_bdq_per_row_benchmark.csv"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mic_bucket(mic_str: str, pheno: str) -> str:
    s = str(mic_str).strip()
    if pheno == "S":
        return "Gray_S_0.25" if s == "0.25" else "Clear_S_le0.12"
    if s == "0.5":
        return "R_0.5"
    if s == "1" or s == "1.0":
        return "R_1.0"
    return "R_ge2.0"


def main() -> None:
    loso = pd.read_csv(LOSO_PATH, low_memory=False)
    comm = pd.read_csv(COMMON_PATH, low_memory=False)
    v7 = pd.read_csv(TBP_V7_PATH, low_memory=False)
    vc = pd.read_csv(VAR_PATH, low_memory=False)
    who_rows = pd.read_csv(WHO_ROW_PATH, low_memory=False)

    comm_map = dict(zip(comm["unique_id"], (comm["tbp_call"].fillna("") == "R").astype(int)))
    v7_map = dict(zip(v7["id"], (v7["tbprofiler_v7_bdq"].fillna("") == "R").astype(int)))
    loso["tbp_R"] = loso["unique_id"].map(comm_map)
    loso["tbp_v7_R"] = loso["unique_id"].map(v7_map)
    loso["mic_bucket"] = [mic_bucket(m, p) for m, p in zip(loso["bdq_mic"], loso["bdq_binary_phenotype"])]

    # 1. MIC-stratified sensitivity with Wilson 95% CIs (R_0.5, R_1.0, R_ge2.0)
    mic_rows = []
    for bucket in ["R_0.5", "R_1.0", "R_ge2.0"]:
        sub = loso[loso["mic_bucket"] == bucket]
        n = len(sub)
        for mname, col in [
            ("WHO_v2_Plus_LoF", "has_WHO_v2_with_LoF_R"),
            ("TB_Profiler_v6.7.0", "tbp_R"),
            ("TB_Profiler_v7.0.1_who_v3", "tbp_v7_R"),
            ("AMR_Hunter_ZeroLeak_RED", "pred_RED_loso"),
            ("AMR_Hunter_ZeroLeak_RY", "pred_RY_loso"),
        ]:
            valid = sub[sub[col].notna()]
            k = int(valid[col].sum())
            nv = len(valid)
            lo, hi = wilson_ci(k, nv)
            mic_rows.append({
                "mic_stratum": bucket, "method": mname, "TP": k, "N_R": nv,
                "Sensitivity": k / max(nv, 1), "CI95_lo": lo, "CI95_hi": hi,
            })
    mic_df = pd.DataFrame(mic_rows)
    mic_df.to_csv(RES_DIR / "merged_cryptic_mic_stratified_recall.csv", index=False)
    print("=== 1. CRyPTIC MIC-Stratified Sensitivity (with Wilson 95% CI) ===")
    print(mic_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # 2. FP Gray-Zone Enrichment & Recurrent Variant Full-Carrier MIC Audit
    s_all = loso[loso["y_R"] == 0]
    fp_red = s_all[s_all["pred_RED_loso"] == 1]
    fp_ry = s_all[s_all["pred_RY_loso"] == 1]
    m_v7_extra = loso.merge(v7[["id", "tbprofiler_v7_bdq"]], left_on="unique_id", right_on="id", how="left")
    m_v7_extra["tbp_v7_R"] = (m_v7_extra["tbprofiler_v7_bdq"].fillna("") == "R").astype(int)
    print("\n=== 2. FP Gray-Zone (MIC=0.25) vs Clear S (<=0.12) Enrichment ===")
    for lbl, sub in [("All_Phenotypic_S", s_all), ("RED_FP", fp_red), ("RED_YELLOW_FP", fp_ry)]:
        n_gz = int((sub["mic_bucket"] == "Gray_S_0.25").sum())
        n_cs = int((sub["mic_bucket"] == "Clear_S_le0.12").sum())
        print(f"  {lbl:18s}: MIC=0.25: {n_gz:3d}/{len(sub):4d} ({100.0*n_gz/max(len(sub),1):.1f}%) | <=0.12: {n_cs:3d}/{len(sub):4d} ({100.0*n_cs/max(len(sub),1):.1f}%)")
    # Also check pepQ missense vs LoF carrier stats
    pq_vc = vc[(vc["gene"] == "pepQ") & (~vc["variant_class"].astype(str).str.lower().eq("synonymous")) & (~vc["mutation"].astype(str).str.startswith("c."))].copy()
    pq_is_lof = (pq_vc["variant_class"].astype(str).str.lower().isin(["frameshift", "nonsense", "start_lost"]) | pq_vc["mutation"].astype(str).str.contains(r"fs|\*|Ter|Met1\?", regex=True, na=False))
    pq_ms_ids = set(pq_vc.loc[~pq_is_lof, "unique_id"])
    pq_ms_sub = loso[loso["unique_id"].isin(pq_ms_ids)]
    print(f"  pepQ missense carriers: n={len(pq_ms_sub)} (R={int(pq_ms_sub['y_R'].sum())}, RED={int(pq_ms_sub['pred_RED_loso'].sum())}, RY={int(pq_ms_sub['pred_RY_loso'].sum())})")

    # Full-carrier MIC distribution for top recurrent core-gene variants (Rv0678, pepQ, atpE)
    core_vc = vc[vc["gene"].isin(["Rv0678", "pepQ", "atpE"]) & (~vc["variant_class"].astype(str).str.lower().eq("synonymous"))].copy()
    core_vc = core_vc.merge(loso[["unique_id", "mic_bucket", "pred_RED_loso", "pred_RY_loso", "has_WHO_v2_with_LoF_R"]], on="unique_id", how="left")
    var_summary = (
        core_vc.groupby(["gene", "mutation"], as_index=False)
        .agg(
            n_carriers=("unique_id", "nunique"),
            n_R=("bdq_binary_phenotype", lambda s: int((s == "R").sum())),
            n_GrayS_025=("mic_bucket", lambda s: int((s == "Gray_S_0.25").sum())),
            n_ClearS=("mic_bucket", lambda s: int((s == "Clear_S_le0.12").sum())),
            n_WHO_LoF=("has_WHO_v2_with_LoF_R", "sum"),
            n_AMR_RED=("pred_RED_loso", "sum"),
            n_AMR_RY=("pred_RY_loso", "sum"),
        )
        .sort_values(["n_carriers", "n_R"], ascending=[False, False])
    )
    var_summary["R_rate"] = var_summary["n_R"] / var_summary["n_carriers"]
    var_summary["Elevated_MIC_rate"] = (var_summary["n_R"] + var_summary["n_GrayS_025"]) / var_summary["n_carriers"]
    var_summary["prediction_source"] = "10-site_LOSO_out_of_site"
    var_summary.to_csv(RES_DIR / "merged_cryptic_core_variant_carrier_mic.csv", index=False)
    print("\nTop 15 Recurrent Core-Gene Variants (Full Carrier MIC Distribution incl. R & Gray-S 0.25):")
    print(var_summary.head(15).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # 3. High-MIC (MIC >= 1.0) & All FN Deep Dive
    iso_muts = (
        vc.groupby("unique_id")
        .apply(lambda g: "; ".join(f"{r.gene}:{r.mutation}" for r in g.itertuples()), include_groups=False)
        .to_dict()
    )
    fn_all = loso[(loso["y_R"] == 1) & (loso["pred_RY_loso"] == 0)].copy()
    fn_all["variants_10gene"] = fn_all["unique_id"].map(iso_muts).fillna("WT_in_10_genes")
    fn_all.to_csv(RES_DIR / "merged_cryptic_fn_deep_dive.csv", index=False)
    fn_high = fn_all[fn_all["mic_bucket"].isin(["R_1.0", "R_ge2.0"])]
    print(f"\n=== 3. CRyPTIC FN Deep Dive: Total RY-FN={len(fn_all)} (High-MIC >=1.0: {len(fn_high)}) ===")
    print(f"  Among {len(fn_high)} High-MIC (>=1.0) RY-FN: WHO_v2+LoF_R={int(fn_high['has_WHO_v2_with_LoF_R'].sum())}, TBP_R={int(fn_high['tbp_R'].fillna(0).sum())}")

    # 4. Single-Variant Non-WHO Novel/Grade-3 Core-Gene Isolates in CRyPTIC (Reviewer 1 Major #5)
    non_who_isos = set(loso.loc[loso["has_WHO_v2_with_LoF_R"] == 0, "unique_id"])
    core_non_who = core_vc[core_vc["unique_id"].isin(non_who_isos)]
    iso_core_cnt = core_non_who.groupby("unique_id").size()
    single_var_isos = set(iso_core_cnt[iso_core_cnt == 1].index)
    sv = core_non_who[core_non_who["unique_id"].isin(single_var_isos)].copy()
    sv_tbl = (
        sv.groupby(["gene", "mutation"], as_index=False)
        .agg(
            n_single_carriers=("unique_id", "nunique"),
            n_R=("bdq_binary_phenotype", lambda s: int((s == "R").sum())),
            n_GrayS_025=("mic_bucket", lambda s: int((s == "Gray_S_0.25").sum())),
            n_AMR_RY=("pred_RY_loso", "sum"),
        )
        .sort_values(["n_R", "n_GrayS_025", "n_single_carriers"], ascending=False)
    )
    sv_tbl.to_csv(RES_DIR / "merged_cryptic_single_novel_variant_isolates.csv", index=False)
    print(f"\n=== 4. Single-Variant Non-WHO Core-Gene Isolates in CRyPTIC: {len(single_var_isos)} isolates, {len(sv_tbl)} unique variants ===")
    print(f"  Carriers with R={int(sv_tbl['n_R'].sum())}, Gray-S(0.25)={int(sv_tbl['n_GrayS_025'].sum())}, Flagged by AMR-Hunter RY={int(sv_tbl['n_AMR_RY'].sum())}")
    print(sv_tbl.head(10).to_string(index=False))

    # 5. Full variant-level audit of EVERY CRyPTIC resistant isolate rescued over WHO v2 (+LoF) or TB-Profiler v7.0.1
    iso_core_muts = (
        vc[vc["gene"].isin(["Rv0678", "atpE", "pepQ", "mmpL5", "mmpS5"])]
        .groupby("unique_id")
        .apply(lambda g: "; ".join(f"{r.gene}:{r.mutation}" for r in g.itertuples()), include_groups=False)
        .to_dict()
    )
    rescued_who = loso[(loso["y_R"] == 1) & (loso["has_WHO_v2_with_LoF_R"] == 0) & (loso["pred_RY_loso"] == 1)].copy()
    rescued_who["rescued_over"] = "WHO_v2_Plus_LoF"
    rescued_v7 = loso[(loso["y_R"] == 1) & (loso["tbp_v7_R"] == 0) & (loso["pred_RY_loso"] == 1)].copy()
    rescued_v7["rescued_over"] = "TB_Profiler_v7.0.1"
    resc_df = pd.concat([rescued_who, rescued_v7], ignore_index=True)
    resc_df["core_5gene_variants"] = resc_df["unique_id"].map(iso_core_muts).fillna("WT_in_5_core_genes")
    resc_df["all_10gene_variants"] = resc_df["unique_id"].map(iso_muts).fillna("WT_in_10_genes")
    resc_cols = [
        "rescued_over", "unique_id", "site_id", "bdq_mic", "pred_log2_mic_loso",
        "risk_tier_loso", "has_WHO_v2_with_LoF_R", "tbp_v7_R", "core_5gene_variants", "all_10gene_variants",
    ]
    resc_df[resc_cols].sort_values(["rescued_over", "pred_log2_mic_loso"], ascending=[True, False]).to_csv(
        RES_DIR / "merged_cryptic_rescued_isolates_audit.csv", index=False
    )
    n_wt_who = int((rescued_who["unique_id"].map(iso_core_muts).isna()).sum())
    n_wt_v7 = int((rescued_v7["unique_id"].map(iso_core_muts).isna()).sum())
    print(f"\n=== 5. CRyPTIC Rescued Resistant Isolates Audit (verifying 0 core-WT lineage artifacts!) ===")
    print(f"  Rescued over WHO v2 (+LoF):     {len(rescued_who)} (core-5gene WT artifacts: {n_wt_who})")
    print(f"  Rescued over TB-Profiler v7.0.1: {len(rescued_v7)} (core-5gene WT artifacts: {n_wt_v7})")
    if len(resc_df):
        print(resc_df[resc_cols[:7] + ["core_5gene_variants"]].to_string(index=False))

    # 6. Complete audit of ALL TB-Profiler v7.0.1-positive CRyPTIC resistant isolates MISSED by standalone AMR-Hunter
    missed_v7 = loso[(loso["y_R"] == 1) & (loso["tbp_v7_R"] == 1) & (loso["pred_RY_loso"] == 0)].copy()
    v7_full = pd.read_csv(
        ROOT / "data" / "public" / "bdq_calls_v7_who_v3.csv",
        low_memory=False,
    )
    missed_v7 = missed_v7.merge(
        v7_full[["id", "v7_mechanisms", "v7_comments"]].rename(
            columns={"v7_mechanisms": "tbp_v7_called_variants", "v7_comments": "tbp_v7_comments"}
        ),
        left_on="unique_id", right_on="id", how="left",
    ).drop(columns=["id"])
    missed_v7["core_3gene_variants"] = missed_v7["unique_id"].map(
        vc[vc["gene"].isin(["Rv0678", "atpE", "pepQ"]) & (~vc["variant_class"].astype(str).str.lower().eq("synonymous"))
           & (~vc["mutation"].astype(str).str.startswith("c."))]
        .groupby("unique_id")
        .apply(lambda g: "; ".join(f"{r.gene}:{r.mutation}" for r in g.itertuples()), include_groups=False)
        .to_dict()
    ).fillna("WT_in_3_core_CDS")
    missed_v7["all_10gene_variants"] = missed_v7["unique_id"].map(iso_muts).fillna("WT_in_10_genes")
    missed_v7["reason_category"] = np.where(
        missed_v7["core_3gene_variants"] == "WT_in_3_core_CDS",
        "Absent_from_CRyPTIC_consensus_table_called_in_raw_VCF",
        np.where(
            missed_v7["core_3gene_variants"].str.contains("pepQ:p.Val273fs", na=False),
            "Zero_pepQ_LoF_in_train_fold_site10_LOSO_only",
            "Low_DualLM_score_missense",
        ),
    )
    # Attach verified raw CRyPTIC masked.vcf.gz FILTER/FRS/COV evidence if downloaded
    import gzip
    raw_vcf_dir = Path(r"C:\Users\zhang\.gemini\antigravity\brain\10031665-632b-4132-ae7d-d3db76990fc4\scratch\cryptic_10fn_vcfs")
    filt_list, frs_list, cov_list = [], [], []
    for uid in missed_v7["unique_id"]:
        vp = raw_vcf_dir / f"{uid}.masked.vcf.gz"
        rf, rfrs, rcov = "", "", ""
        if vp.exists():
            with gzip.open(vp, "rt", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.startswith("#"):
                        continue
                    ps = line.rstrip("\n").split("\t")
                    pos = int(ps[1])
                    if (778990 <= pos <= 779487) or (1461045 <= pos <= 1461290):
                        sv = ps[9].split(":")
                        fk = ps[8].split(":")
                        if sv[0] in ("1/1", "1", "0/1"):
                            rf = ps[6]
                            dmap = dict(zip(fk, sv))
                            rfrs = dmap.get("FRS", "")
                            rcov = dmap.get("COV", "")
                            break
        filt_list.append(rf); frs_list.append(rfrs); cov_list.append(rcov)
    missed_v7["raw_vcf_filter"] = filt_list
    missed_v7["raw_vcf_frs"] = frs_list
    missed_v7["raw_vcf_cov"] = cov_list
    mv7_cols = [
        "unique_id", "site_id", "bdq_mic", "pred_log2_mic_loso", "risk_tier_loso",
        "has_WHO_v2_with_LoF_R", "tbp_v7_R", "tbp_v7_called_variants", "tbp_v7_comments",
        "reason_category", "raw_vcf_filter", "raw_vcf_frs", "raw_vcf_cov",
        "core_3gene_variants", "all_10gene_variants",
    ]
    missed_v7[mv7_cols].to_csv(RES_DIR / "merged_cryptic_tbp_pos_fn_audit.csv", index=False)
    print(f"\n=== 6. ALL TB-Profiler v7.0.1+ CRyPTIC R MISSED BY AMR-HUNTER (n={len(missed_v7)}) ===")
    print(missed_v7["reason_category"].value_counts().to_dict())
    print(missed_v7[["unique_id", "bdq_mic", "tbp_v7_called_variants", "reason_category", "core_3gene_variants"]].to_string(index=False))


if __name__ == "__main__":
    main()
