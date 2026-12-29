"""Step 10: Build the Clean Master Supplementary Tables Excel Workbook
(results/Additional_file_1_Supplementary_Tables.xlsx)
consolidating 12 rigorous, publication-ready supplementary tables for Genome Medicine.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results" / "tables"
OUT_PATH = ROOT / "results" / "Additional_file_1_Supplementary_Tables.xlsx"


def load_clean_tables() -> list[tuple[str, str, pd.DataFrame]]:
    t1 = pd.read_csv(RES_DIR / "merged_satdb_per_gene_audit.csv", low_memory=False)
    t2 = pd.read_csv(RES_DIR / "deconfounded_main_effects_mic.csv", low_memory=False)

    # Table S3: Complete 13-Feature Model Parameters + Exact Formulas + atpE Evo 2 vs Monomeric Boltz-2 Comparison
    w13 = pd.read_csv(RES_DIR / "merged_zero_leakage_receipt_weights.csv", low_memory=False)
    w13.insert(0, "block", "Finalized_13_Feature_RidgeCV_Parameters")
    f_note = pd.DataFrame([
        {
            "block": "Exact_Prediction_Formula",
            "feature": "Full_13_mode_Shenzhen_WGS_1170",
            "feature_group": "Formula: y_hat = grand_mean + ridge_intercept + sum(w_j * x_j) = grand_mean + sum(w_j * (x_j - cryptic_train_mean_j)); clipped to [log2(0.008), log2(4.0)]",
        },
        {
            "block": "Exact_Prediction_Formula",
            "feature": "Marginalized_mode_External_SZ_SA",
            "feature_group": "Formula: y_hat = grand_mean + sum_observed(w_j * x_j); unobserved bg_* covariates fixed at training means (absorbed into baseline); clipped to [log2(0.008), log2(4.0)]",
        },
    ])
    atpe_ctrl = pd.read_csv(RES_DIR / "merged_atpe_boltz_positive_controls.csv", low_memory=False)
    atpe_ctrl.insert(0, "block", "atpE_Evo2_vs_Monomeric_Boltz2")
    t3 = pd.concat([w13, f_note, atpe_ctrl], ignore_index=True)

    # Table S4: Unified Within-Fold Ablation (Epistasis LOSO/5x5 CV + 6-Arm Factorial Component Ablation)
    t4_net = pd.read_csv(RES_DIR / "merged_zero_leakage_benchmark.csv", low_memory=False)
    t4_net.insert(0, "ablation_block", "Prior_Epistasis_Ablation")
    t4_comp = pd.read_csv(RES_DIR / "merged_component_ablation.csv", low_memory=False)
    t4_comp.insert(0, "ablation_block", "Factorial_Component_Ablation")
    t4 = pd.concat([t4_net, t4_comp], ignore_index=True).rename(columns={
        "RED_TP": "HighConf_R_TP", "RED_FP": "HighConf_R_FP",
        "RED_recall_R": "HighConf_R_Sens", "RED_spec_R": "HighConf_R_Spec", "RED_ppv_R": "HighConf_R_PPV",
        "RED_FP_sd": "HighConf_R_FP_sd",
        "RY_TP": "R_and_GrayZone_TP", "RY_FP": "R_and_GrayZone_FP",
        "RY_recall_R": "R_and_GrayZone_Sens", "RY_spec_R": "R_and_GrayZone_Spec", "RY_ppv_R": "R_and_GrayZone_PPV",
        "RY_recall_ElevMIC": "R_and_GrayZone_ElevMIC_Sens",
        "RY_FP_sd": "R_and_GrayZone_FP_sd", "RY_recall_R_sd": "R_and_GrayZone_Sens_sd",
        "RY_recall_ElevMIC_sd": "R_and_GrayZone_ElevMIC_Sens_sd",
    })

    # Table S5: Clean Matched-Denominator Comparator Benchmark (exclude legacy TB-Profiler v6.7.0)
    t5 = pd.read_csv(RES_DIR / "merged_fair_comparator_benchmark.csv", low_memory=False)
    t5 = t5[~t5["method"].str.contains("v6.7", na=False)].reset_index(drop=True)
    t5["method"] = t5["method"].replace({
        "TB_Profiler_v7.0.1_who_v3": "TB_Profiler_v7.0.1_WHOv3_based",
        "AMR_Hunter_ZeroLeak_LOSO_RED": "AMR_Hunter_LOSO_HighConf_R",
        "AMR_Hunter_ZeroLeak_LOSO_RED_YELLOW": "AMR_Hunter_LOSO_R_and_GrayZone",
    })

    # Table S6: Stratified non-WHO v2 (+LoF) AND non-TB-Profiler v7.0.1 validation
    t6 = pd.read_csv(RES_DIR / "merged_cryptic_novel_vs_who_stratified.csv", low_memory=False).rename(columns={
        "RED_TP": "HighConf_R_TP", "RED_FP": "HighConf_R_FP",
        "RED_rec": "HighConf_R_Sens", "RED_spec": "HighConf_R_Spec", "RED_ppv": "HighConf_R_PPV",
        "RY_TP": "R_and_GrayZone_TP", "RY_FP": "R_and_GrayZone_FP",
        "RY_rec": "R_and_GrayZone_Sens", "RY_spec": "R_and_GrayZone_Spec", "RY_ppv": "R_and_GrayZone_PPV",
    })

    # Table S7: Resistant BDQ MIC-Stratified Sensitivity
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

    # Tables S9-S10: External Validation (standardized column & tier names, Rv0678 unified)
    tier_map = {
        "RED_Confirmed_R": "High_confidence_R",
        "YELLOW_GrayZone_Alert": "Gray_zone_alert",
        "GREEN_Susceptible": "Predicted_S",
    }
    t9 = pd.read_csv(RES_DIR / "merged_shenzhen_locked_predictions.csv", low_memory=False)
    t9["bdq_cfz_mut"] = t9["bdq_cfz_mut"].astype(str).str.replace(r"\bmmpR\b", "Rv0678", regex=True)
    t9 = t9.rename(columns={
        "pred_RED": "pred_HighConf_R",
        "pred_RY": "pred_R_and_GrayZone",
        "traffic_light": "risk_tier",
    })
    t9["risk_tier"] = t9["risk_tier"].replace(tier_map)

    t10 = pd.read_csv(RES_DIR / "merged_south_africa_locked_predictions.csv", low_memory=False)
    t10 = t10.rename(columns={
        "pred_RED": "pred_HighConf_R",
        "pred_RY": "pred_R_and_GrayZone",
        "traffic_light": "risk_tier",
    })
    t10["risk_tier"] = t10["risk_tier"].replace(tier_map)

    # Table S11: External Sensitivity Analyses (Trivial baseline, SZ >=0.5, SZ CFZ, SA 35 genotypes)
    t11 = pd.read_csv(RES_DIR / "merged_external_sensitivity_analyses.csv", low_memory=False)

    # Table S12: Clean Shenzhen Routine Clinical WGS Surveillance (n=1,170: 10-locus panel + 20 flagged isolates)
    p10 = pd.read_csv(RES_DIR / "internal_expanded_panel_screen.csv", low_memory=False)
    p10.insert(0, "block", "Ten_Locus_Rare_Coding_Prevalence")
    fl20 = pd.read_csv(RES_DIR / "merged_local_wgs_flagged_variants.csv", low_memory=False)
    fl20.insert(0, "block", "Flagged_Isolates_Deidentified_Variants")
    t12 = pd.concat([p10, fl20], ignore_index=True)

    return [
        ("Table_S1_BDQ_SatDB", "True molecular-biology consequence audit of core modeled BDQ-SatDB (39,156 unique SNVs: 26,227 missense, 999 nonsense, 78 start-lost, 79 stop-lost, 9,607 synonymous; + 2,166 Rv0678 regulatory) and Boltz-2 coverage (9,580 structures)", t1),
        ("Table_S2_Main_Effects", "Site- and lineage-deconfounded gene-level main effects on quantitative BDQ log2(MIC) in CRyPTIC (n = 8,535)", t2),
        ("Table_S3_Model_Parameters", "Complete finalized 13-feature prior-epistasis RidgeCV parameters (weights, alpha, grand_mean, ridge_intercept, exact Full-13 & Marginalized formulas, q99/q96 cutoffs) and atpE canonical comparison (Evo 2 vs. monomeric Boltz-2 log10[IC50 uM])", t3),
        ("Table_S4_Ablation", "Unified within-fold ablation benchmark: prior-epistasis ablation (LOSO & Repeated 5x5 CV, incl. SD across 20 random permutations) and 6-arm factorial component ablation (incl. trivial baseline & Evo 2+LoF+epistasis without Boltz-2)", t4),
        ("Table_S5_Comparators", "Matched-denominator (n = 8,375) and full-cohort (n = 8,535) comparator benchmark (WHO v2 (+LoF), TB-Profiler v7.0.1 (WHO v3-based), AMR-Hunter)", t5),
        ("Table_S6_Novel_Strata", "CRyPTIC stratified rescue on non-WHO v2 (+LoF) isolates (n = 8,427) and non-TB-Profiler v7.0.1 (WHO v3-based) isolates (n = 8,238)", t6),
        ("Table_S7_MIC_Recall", "CRyPTIC sensitivity stratified by resistant BDQ MIC (0.5, 1.0, >=2.0 ug/mL) with Wilson 95% CIs", t7),
        ("Table_S8_Carrier_MIC", "Full-carrier MIC distribution (R, Gray-zone S 0.25, Clear S <=0.12) for recurrent core-gene variants in CRyPTIC", t8),
        ("Table_S9_Shenzhen_99", "Zero-retraining external validation (unified 13-feature model) on Shenzhen, China MDR/RR-TB cohort (Li et al., 2026; n = 99; 24 R / 75 S at >=0.25 ug/mL)", t9),
        ("Table_S10_SouthAfrica_428", "Zero-retraining external validation (unified 13-feature model) on KwaZulu-Natal, South Africa cohort (Ngema et al., 2026; PRJNA1257273; n = 428; 88 R / 340 S)", t10),
        ("Table_S11_External_Sensitivity", "External sensitivity analyses: trivial any-core-nonsynonymous baseline, unified Shenzhen BDQ >=0.5 ug/mL breakpoint, Shenzhen clofazimine (CFZ) cross-resistance, and South Africa unique-genotype recall (n = 35)", t11),
        ("Table_S12_Shenzhen_WGS_1170", "Shenzhen routine clinical WGS surveillance (n = 1,170 clean isolates): 10-locus rare coding variant prevalence (lineage SNPs & intergenic excluded) and de-identified mutation breakdown of all 20 flagged isolates", t12),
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

    print(f"Saved clean master workbook ({len(tables)} supplementary tables) -> {OUT_PATH}")


if __name__ == "__main__":
    main()
