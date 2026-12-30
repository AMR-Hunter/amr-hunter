"""Step 10: Build the Clean Master Supplementary Tables Excel Workbook
(results/Additional_file_1_Supplementary_Tables.xlsx)
consolidating 13 rigorous, publication-ready supplementary tables for Genome Medicine
(Round-3 unified 6-feature pure-genetic FWL model, q99.0/q98.0, zero lineage covariates at inference,
plus completed PRJNA1257273 n = 744 raw-read WGS audit).
"""
from __future__ import annotations

import shutil
from pathlib import Path
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results" / "tables"
OUT_PATH = ROOT / "results" / "Additional_file_1_Supplementary_Tables.xlsx"
SUB_PATH = ROOT / "results" / "Additional_file_1_Supplementary_Tables.xlsx"


def load_clean_tables() -> list[tuple[str, str, pd.DataFrame]]:
    t1 = pd.read_csv(RES_DIR / "merged_satdb_per_gene_audit.csv", low_memory=False)
    t2 = pd.read_csv(RES_DIR / "deconfounded_main_effects_mic.csv", low_memory=False)

    # Table S3: Finalized 6-Feature Pure-Genetic FWL Parameters + Single Universal Formula + atpE Foundation Comparison
    w6 = pd.read_csv(RES_DIR / "merged_zero_leakage_receipt_weights.csv", low_memory=False)
    w6.insert(0, "block", "Finalized_6_Feature_FWL_Parameters")
    f_note = pd.DataFrame([
        {
            "block": "Universal_Prediction_Formula",
            "feature": "All_cohorts_unified_mode",
            "feature_group": "y_hat = clip(base_wt + sum(w_raw_j * x_j), log2(0.008), log2(4.0)); zero lineage covariates at inference; High-conf R > q99.0, Gray-zone > q98.5",
        },
    ])
    atpe_ctrl = pd.read_csv(RES_DIR / "merged_atpe_boltz_positive_controls.csv", low_memory=False)
    atpe_ctrl.insert(0, "block", "atpE_Evo2_vs_ESM2_vs_Monomeric_Boltz2")
    atpe_rule = pd.DataFrame([{
        "block": "atpE_Unified_Benchmark_Criterion",
        "feature": "d > neutral control p.Ile66Val (and tier check)",
        "feature_group": "AMR-Hunter (Dual-LM): 7/8 canonical R = High-conf. R (8/8 >= Gray-zone), neutral I66V = Gray-zone (NOT High-conf. R; d > I66V = 7/8) | Evo 2: 8/8 (>0.303) | ESM-2 3B: 6/8 (>0.215) | ESM-2 650M: 4/8 (>0.091) | Monomeric Boltz-2: 1/8 (>0.096)",
    }])
    t3 = pd.concat([w6, f_note, atpe_rule, atpe_ctrl], ignore_index=True)

    # Table S4: Unified Within-Fold Ablation (Dual-LM, pepQ LoF, bounded LoF epi, Tobit MLE, WGS L1–L4)
    t4_net = pd.read_csv(RES_DIR / "merged_zero_leakage_benchmark.csv", low_memory=False)
    t4_net.insert(0, "ablation_block", "Epistasis_pepQ_Scaling_Sensitivity")
    t4_comp = pd.read_csv(RES_DIR / "merged_component_ablation.csv", low_memory=False)
    t4_comp.insert(0, "ablation_block", "Factorial_Component_Ablation_incl_DualLM_and_Matched_Boltz2")
    t4_tobit = pd.read_csv(RES_DIR / "merged_tobit_sensitivity.csv", low_memory=False)
    t4_tobit.insert(0, "ablation_block", "Tobit_Interval_Censored_MLE_Sensitivity")
    t4_cal = pd.read_csv(RES_DIR / "merged_calibration_and_lineage_fairness.csv", low_memory=False)
    t4_cal.insert(0, "ablation_block", "Calibration_and_WGS_Lineage_Fairness")
    t4 = pd.concat([t4_net, t4_comp, t4_tobit, t4_cal], ignore_index=True)

    # Table S5: Clean Matched-Denominator Comparator Benchmark (exclude legacy TB-Profiler v6.7.0)
    t5 = pd.read_csv(RES_DIR / "merged_fair_comparator_benchmark.csv", low_memory=False)
    t5 = t5[~t5["method"].str.contains("v6.7", na=False)].reset_index(drop=True)
    t5["method"] = t5["method"].replace({
        "TB_Profiler_v7.0.1_who_v3": "TB_Profiler_v7.0.1_WHOv3_based",
    })

    # Table S6: Unified n=8,375 Stratified Rescue + Rescued Audit + ALL 10 TB-Profiler+ Missed FN Audit
    t6_str = pd.read_csv(RES_DIR / "merged_cryptic_novel_vs_who_stratified.csv", low_memory=False)
    t6_str.insert(0, "block", "Stratified_Metrics_n8375")
    t6_aud = pd.read_csv(RES_DIR / "merged_cryptic_rescued_isolates_audit.csv", low_memory=False)
    t6_aud.insert(0, "block", "Rescued_Resistant_Isolates_Audit")
    t6_fn10 = pd.read_csv(RES_DIR / "merged_cryptic_tbp_pos_fn_audit.csv", low_memory=False)
    t6_fn10.insert(0, "block", "TB_Profiler_v7_Positive_Missed_By_AMR_Hunter_n10")
    t6 = pd.concat([t6_str, t6_aud, t6_fn10], ignore_index=True)

    # Table S7: Resistant BDQ MIC-Stratified Sensitivity (clean headers)
    t7 = pd.read_csv(RES_DIR / "merged_cryptic_mic_stratified_recall.csv", low_memory=False)
    t7 = t7[~t7["method"].str.contains("v6.7", na=False)].reset_index(drop=True)
    t7["method"] = t7["method"].replace({
        "TB_Profiler_v7.0.1_who_v3": "TB_Profiler_v7.0.1_WHOv3_based",
        "AMR_Hunter_ZeroLeak_RED": "AMR_Hunter_LOSO_HighConf_R",
        "AMR_Hunter_ZeroLeak_RY": "AMR_Hunter_LOSO_R_and_GrayZone",
    })

    # Table S8: Variant-Level Carrier MIC Distribution (recurrent core-gene variants)
    t8 = pd.read_csv(RES_DIR / "merged_cryptic_core_variant_carrier_mic.csv", low_memory=False).rename(columns={
        "n_AMR_RED": "n_AMR_HighConf_R",
        "n_AMR_RY": "n_AMR_R_and_GrayZone",
    })

    # Tables S9-S10: External Validation (unified 6-feature model, Indeterminate flags, Rv0678 unified)
    t9 = pd.read_csv(RES_DIR / "merged_shenzhen_locked_predictions.csv", low_memory=False)
    t9["bdq_cfz_mut"] = t9["bdq_cfz_mut"].astype(str).str.replace(r"\bmmpR\b", "Rv0678", regex=True)
    t9 = t9.rename(columns={"pred_RED": "pred_HighConf_R", "pred_RY": "pred_R_and_GrayZone"})

    t10 = pd.read_csv(RES_DIR / "merged_south_africa_locked_predictions.csv", low_memory=False)
    t10 = t10.rename(columns={"pred_RED": "pred_HighConf_R", "pred_RY": "pred_R_and_GrayZone"})

    # Table S11: External Sensitivity Analyses (incl. SA 35 unique-genotype exact McNemar p-values)
    t11 = pd.read_csv(RES_DIR / "merged_external_sensitivity_analyses.csv", low_memory=False)

    # Table S12: Clean Shenzhen Routine Clinical WGS Surveillance (10-locus + 18 flagged + all 13 Rv0678 carriers)
    p10 = pd.read_csv(RES_DIR / "internal_expanded_panel_screen.csv", low_memory=False)
    p10.insert(0, "block", "Ten_Locus_Rare_Coding_Prevalence")
    fl18 = pd.read_csv(RES_DIR / "merged_local_wgs_flagged_variants.csv", low_memory=False)
    fl18.insert(0, "block", "Flagged_Isolates_Deidentified_Variants")
    rv13 = pd.read_csv(RES_DIR / "merged_local_wgs_rv0678_all13.csv", low_memory=False)
    rv13.insert(0, "block", "All_13_Rare_Rv0678_Coding_Carriers")
    t12 = pd.concat([p10, fl18, rv13], ignore_index=True)

    # Table S13: Completed PRJNA1257273 (KwaZulu-Natal, South Africa; n = 744 total, 712 clean) Raw-Read WGS Audit
    s13_prev = pd.read_csv(RES_DIR / "prjna1257273_raw_wgs_10locus_prevalence.csv", low_memory=False)
    s13_prev.insert(0, "block", "A_10Locus_Rare_Coding_Prevalence_Clean_n712")

    s13_sc = pd.read_csv(RES_DIR / "prjna1257273_raw_wgs_per_isolate_scores.csv", low_memory=False)
    s13_cl = s13_sc[s13_sc["is_outlier_gt50_calls"] == 0]
    sum_rows = []
    for lbl, sub in [("ALL_isolates_n744", s13_sc), ("CLEAN_le50_calls_n712", s13_cl)]:
        n = len(sub)
        sum_rows.append({
            "block": "B1_Alert_Summary_vs_Trivial",
            "subset": lbl,
            "n_isolates": n,
            "HighConf_R_n": int((sub["risk_tier"] == "High_confidence_R").sum()),
            "HighConf_R_pct": round(100.0 * (sub["risk_tier"] == "High_confidence_R").sum() / n, 2),
            "GrayZone_n": int((sub["risk_tier"] == "Gray_zone_alert").sum()),
            "GrayZone_pct": round(100.0 * (sub["risk_tier"] == "Gray_zone_alert").sum() / n, 2),
            "R_and_GrayZone_n": int(sub["risk_tier"].isin(["High_confidence_R", "Gray_zone_alert"]).sum()),
            "R_and_GrayZone_pct": round(100.0 * sub["risk_tier"].isin(["High_confidence_R", "Gray_zone_alert"]).sum() / n, 2),
            "Predicted_S_n": int((sub["risk_tier"] == "Predicted_S").sum()),
            "Predicted_S_pct": round(100.0 * (sub["risk_tier"] == "Predicted_S").sum() / n, 2),
            "Trivial_Any_Core3_n": int(sub["trivial_any_core3_nonsyn"].sum()),
            "Trivial_Any_Core3_pct": round(100.0 * sub["trivial_any_core3_nonsyn"].sum() / n, 2),
            "DoubleMut_Rv0678_Efflux_AnyCoding_n": int(sub["is_double_mutant_rv0678_efflux_anycoding"].sum()),
            "DoubleMut_Rv0678_Efflux_LoF_n": int(sub["is_double_mutant_rv0678_efflux_lof"].sum()),
        })
    s13_b1 = pd.DataFrame(sum_rows)

    s13_b2 = s13_sc[
        (s13_sc["is_double_mutant_rv0678_efflux_anycoding"] == 1)
        | ((s13_sc["is_outlier_gt50_calls"] == 0) & (s13_sc["trivial_any_core3_nonsyn"] == 1) & (s13_sc["risk_tier"] == "Predicted_S"))
    ].copy()
    s13_b2.insert(0, "block", "B2_DoubleMutant_and_Deescalated_Core3")

    s13_het = pd.read_csv(RES_DIR / "prjna1257273_raw_wgs_heteroresistance_audit.csv", low_memory=False)
    s13_c1 = s13_het[s13_het["audit_category"] == "coding_Rv0678_subconsensus_5to50"].copy().sort_values(["af"], ascending=False)
    s13_c1.insert(0, "block", "C1_Clean_WT_Coding_Rv0678_Subconsensus_5to50pct")
    s13_c2 = s13_het[s13_het["audit_category"] == "dominant_missed_by_baq_gt50"].copy().sort_values(["af"], ascending=False)
    s13_c2.insert(0, "block", "C2_Clean_WT_Dominant_BAQ_Missed_gt50pct")
    s13_c = pd.concat([s13_c1, s13_c2], ignore_index=True)

    s13_cov = pd.read_csv(RES_DIR / "prjna1257273_raw_wgs_deletion_coverage_audit.csv", low_memory=False)
    clean_ids = set(s13_cl["run_accession"])
    s13_d = s13_cov[
        (s13_cov["low_coverage_or_deletion_flag"] == 1) & (s13_cov["run_accession"].isin(clean_ids))
    ].copy().sort_values(["whole_gene_deletion", "zero_cov_bp", "pct_ge10x"], ascending=[False, False, True])
    s13_d.insert(0, "block", "D_Clean_WholeGeneDel_and_LowCoverage_Flags")

    t13 = pd.concat([s13_prev, s13_b1, s13_b2, s13_c, s13_d], ignore_index=True)

    return [
        ("Table_S1_BDQ_SatDB", "True molecular-biology consequence audit of core modeled BDQ-SatDB (39,156 unique SNVs: 26,227 missense, 999 nonsense, 78 start-lost, 79 stop-lost, 9,607 synonymous; + 2,166 Rv0678 regulatory) and Boltz-2 coverage (9,580 CDS; 9,287 missense)", t1),
        ("Table_S2_Main_Effects", "Site- and lineage-deconfounded gene-level main effects on quantitative BDQ log2(MIC) in CRyPTIC (n = 8,535), incl. explicit lpqB row (0 rare carriers) and satdb_modeled flag", t2),
        ("Table_S3_Model_Parameters", "AMR-Hunter (Dual-LM: Evo 2 + ESM-2 3B p99) 6-feature pure-genetic natural-scale FWL RidgeCV parameters (base_wt=-4.845138, alpha=1.0, pepQ LoF-only, bounded -w_Rv0678 <= w_epi <= 0, q99.0/q98.5 cutoffs) and atpE controls (neutral I66V = Gray-zone, NOT High-conf. R)", t3),
        ("Table_S4_Ablation", "Within-fold ablation benchmark: pepQ LoF-only vs missense, bounded LoF vs continuous epistasis, natural-scale vs SD-std, 14-row factorial component ablation (incl. Dual-LM, matched dEvo > -8.0 Evo 2 vs Boltz-2, ESM-2 650M/3B + p99), converged interval-censored Tobit MLE sensitivity, in-fold LOSO calibration (Brier, Platt slope), and mutually exclusive official CRyPTIC WGS lineage fairness (L1-L4)", t4),
        ("Table_S5_Comparators", "Matched-denominator (n = 8,375) and full-cohort (n = 8,535) comparator benchmark incl. Hybrid Triage (WHO v2 [+LoF] + AMR-Hunter, TB-Profiler v7.0.1 + AMR-Hunter)", t5),
        ("Table_S6_Novel_Strata", "Unified matched-denominator (n = 8,375) stratified rescue, variant audit of every rescued resistant isolate, AND complete audit of all 10 TB-Profiler v7.0.1-positive CRyPTIC resistant isolates missed by standalone AMR-Hunter (incl. raw masked.vcf.gz FILTER/FRS/COV proof: 9/9 consensus-absent calls are FILTER=MIN_FRS, FRS=0.522-0.887; 1/10 pepQ p.Val273fs site.10-only LOSO)", t6),
        ("Table_S7_MIC_Recall", "CRyPTIC sensitivity stratified by resistant BDQ MIC (0.5, 1.0, >=2.0 ug/mL) with Wilson 95% CIs", t7),
        ("Table_S8_Carrier_MIC", "Full-carrier MIC distribution (R, Gray-zone S 0.25, Clear S <=0.12) for recurrent core-gene variants in CRyPTIC (prediction_source = 10-site_LOSO_out_of_site)", t8),
        ("Table_S9_Shenzhen_99", "Zero-retraining external validation (AMR-Hunter Dual-LM, q99.0/q98.5) on Shenzhen, China MDR/RR-TB cohort (Li et al., 2026; n = 99; 24 R / 75 S at >=0.25 ug/mL), incl. native ESM-2 3B MNV scoring of atpE A63L (M86)", t9),
        ("Table_S10_SouthAfrica_428", "Zero-retraining external validation (AMR-Hunter Dual-LM, q99.0/q98.5) on KwaZulu-Natal, South Africa cohort (Ngema et al., 2026; PRJNA1257273; n = 428; 88 R / 340 S), incl. standardized WHO v2 (+LoF) and unmodeled flags", t10),
        ("Table_S11_External_Sensitivity", "External sensitivity analyses: trivial baseline, Hybrid Triage, AMR-Hunter (Dual-LM) vs. Evo 2 & ESM-2 650M/3B (incl. p99) across Shenzhen (BDQ >=0.25, >=0.5, CFZ) and South Africa (n = 428 and 35 unique resistant genotypes) with exact McNemar p-values", t11),
        ("Table_S12_Shenzhen_WGS_1170", "Shenzhen routine clinical WGS surveillance (2013-2026; n = 1,170 clean isolates; non-overlapping w/ Li et al., 2026): 10-locus rare coding prevalence, all 10 flagged isolates (100% pure Rv0678; 0 pepQ missense false alarms), and all 13 rare Rv0678 coding carriers", t12),
        ("Table_S13_PRJNA1257273_Raw_WGS", "Completed raw paired-end WGS audit of NCBI BioProject PRJNA1257273 (KwaZulu-Natal, South Africa; n = 744 total, 712 clean <=50 calls; EXACT 0 YA* overlap w/ CRyPTIC site.10): Block A clean n=712 10-locus rare coding prevalence, Block B1/B2 locked AMR-Hunter vs trivial baseline & double-mutant audit (AnyCoding=1, LoF=0), Block C1 coding Rv0678 sub-consensus 5%-50% AF (8 isolates, 17 alleles) & C2 4 BAQ-missed >50% alleles (SRR33384331 Rv0678 R89L 77.7% + 3 mmpL5), Block D whole-gene Rv1979c deletion vs 8 low-coverage events", t13),
    ]


def main() -> None:
    tables = load_clean_tables()
    index_rows = [
        {"Sheet_Name": sheet, "Rows": len(df), "Description": desc}
        for sheet, desc, df in tables
    ]

    header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=10)

    with pd.ExcelWriter(OUT_PATH, engine="openpyxl") as writer:
        pd.DataFrame(index_rows).to_excel(writer, sheet_name="README_Index", index=False)
        for sheet, _, df in tables:
            df.to_excel(writer, sheet_name=sheet, index=False)

        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")
            for col in ws.columns:
                max_len = max(len(str(c.value or "")) for c in col[:50])
                ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 3, 12), 48)

    if SUB_PATH.parent.exists() and SUB_PATH.resolve() != OUT_PATH.resolve():
        shutil.copy2(OUT_PATH, SUB_PATH)
        print(f"Copied clean master workbook -> {SUB_PATH}")
    print(f"Saved clean master workbook ({len(tables)} supplementary tables) -> {OUT_PATH}")


if __name__ == "__main__":
    main()
