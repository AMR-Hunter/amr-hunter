"""Step 10: Build the Streamlined Master Supplementary Tables Excel Workbook
(results/Additional_file_1_Supplementary_Tables.xlsx)
consolidating 12 publication-focused supplementary tables for Genome Medicine.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results" / "tables"
DATA_PUBLIC_DIR = ROOT / "data" / "public"
OUT_PATH = ROOT / "results" / "Additional_file_1_Supplementary_Tables.xlsx"


def _compute_stratum_row(name: str, sub: pd.DataFrame) -> dict:
    y = sub["y_R"].astype(int).values
    n = len(sub)
    n_r = int(y.sum())
    n_s = n - n_r
    auc = float(roc_auc_score(y, sub["pred_log2_mic_loso"].astype(float).values))
    r_tp = int(((sub["pred_RED_loso"] == 1) & (y == 1)).sum())
    r_fp = int(((sub["pred_RED_loso"] == 1) & (y == 0)).sum())
    ry_tp = int(((sub["pred_RY_loso"] == 1) & (y == 1)).sum())
    ry_fp = int(((sub["pred_RY_loso"] == 1) & (y == 0)).sum())
    return {
        "stratum": name,
        "n_isolates": n,
        "n_R": n_r,
        "n_S": n_s,
        "binR_auroc": auc,
        "RED_TP": r_tp,
        "RED_FP": r_fp,
        "RED_rec": r_tp / max(n_r, 1),
        "RED_spec": (n_s - r_fp) / max(n_s, 1),
        "RED_ppv": r_tp / max(r_tp + r_fp, 1),
        "RY_TP": ry_tp,
        "RY_FP": ry_fp,
        "RY_rec": ry_tp / max(n_r, 1),
        "RY_spec": (n_s - ry_fp) / max(n_s, 1),
        "RY_ppv": ry_tp / max(ry_tp + ry_fp, 1),
    }


def load_clean_tables() -> list[tuple[str, str, pd.DataFrame]]:
    t1 = pd.read_csv(RES_DIR / "merged_satdb_per_gene_audit.csv", low_memory=False)
    t2 = pd.read_csv(RES_DIR / "deconfounded_main_effects_mic.csv", low_memory=False)
    t3 = pd.read_csv(RES_DIR / "deconfounded_epistasis_mic.csv", low_memory=False)

    # Table S4: Unified Within-Fold Ablation (Network LOSO/CV + Feature Component Ablation)
    t4_net = pd.read_csv(RES_DIR / "merged_zero_leakage_benchmark.csv", low_memory=False)
    t4_net.insert(0, "ablation_block", "Network_Epistasis_Ablation")
    t4_comp = pd.read_csv(RES_DIR / "merged_component_ablation.csv", low_memory=False)
    t4_comp.insert(0, "ablation_block", "Feature_Component_Ablation")
    t4 = pd.concat([t4_net, t4_comp], ignore_index=True)
    t4["arm"] = t4["arm"].replace({
        "2_RandomGraph_20x": "2_RandomPermutation_20x",
        "3_AMR_Hunter_DualEpistasis": "3_AMR_Hunter_FullEpistasis",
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
    t6_base = pd.read_csv(RES_DIR / "merged_cryptic_novel_vs_who_stratified.csv", low_memory=False)
    loso = pd.read_csv(RES_DIR / "merged_zero_leakage_loso_predictions.csv", low_memory=False)
    v7 = pd.read_csv(DATA_PUBLIC_DIR / "bdq_calls_v7_who_v3.csv", low_memory=False)
    m_v7 = loso.merge(v7[["id", "tbprofiler_v7_bdq"]], left_on="unique_id", right_on="id", how="inner")
    m_v7["tbp_v7_R"] = (m_v7["tbprofiler_v7_bdq"].fillna("") == "R").astype(int)
    t6_extra = pd.DataFrame([
        _compute_stratum_row("TB_Profiler_v7.0.1_Positive_Isolates", m_v7[m_v7["tbp_v7_R"] == 1]),
        _compute_stratum_row("Non_TB_Profiler_v7.0.1_Only", m_v7[m_v7["tbp_v7_R"] == 0]),
    ])
    t6 = pd.concat([t6_base, t6_extra], ignore_index=True)

    # Table S7: Resistant BDQ MIC-Stratified Sensitivity
    t7 = pd.read_csv(RES_DIR / "merged_cryptic_mic_stratified_recall.csv", low_memory=False)
    t7 = t7[~t7["method"].str.contains("v6.7", na=False)].reset_index(drop=True)
    t7["method"] = t7["method"].replace({
        "TB_Profiler_v7.0.1_who_v3": "TB_Profiler_v7.0.1_WHOv3_based",
        "AMR_Hunter_ZeroLeak_RED": "AMR_Hunter_LOSO_HighConf_R",
        "AMR_Hunter_ZeroLeak_RY": "AMR_Hunter_LOSO_R_and_GrayZone",
    })

    # Table S8: Variant-Level Carrier MIC Distribution (recurrent core-gene variants)
    t8 = pd.read_csv(RES_DIR / "merged_cryptic_core_variant_carrier_mic.csv", low_memory=False)

    # Tables S9-S10: External Validation (standardized column & tier names)
    tier_map = {
        "RED_Confirmed_R": "High_confidence_R",
        "YELLOW_GrayZone_Alert": "Gray_zone_alert",
        "GREEN_Susceptible": "Predicted_S",
    }
    t9 = pd.read_csv(RES_DIR / "merged_shenzhen_locked_predictions.csv", low_memory=False)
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

    # Tables S11-S12: Chinese Clinical WGS Surveillance (n=1,170: Expanded Panel + Panel & Top 100 CMH)
    t11_panel = pd.read_csv(RES_DIR / "internal_expanded_panel_screen.csv", low_memory=False)
    t11_cmh_raw = pd.read_csv(RES_DIR / "internal_convergent_epistasis_deconfounded.csv", low_memory=False)
    t11_cmh_valid = t11_cmh_raw[
        (t11_cmh_raw["fdr_q"] < 0.05)
        & t11_cmh_raw["cmh_odds_ratio"].notna()
        & np.isfinite(t11_cmh_raw["cmh_odds_ratio"])
        & (t11_cmh_raw["cmh_odds_ratio"] < 1e4)
    ].copy()

    cmh_panel = t11_cmh_valid[t11_cmh_valid["is_known_panel"] == 1].sort_values("fdr_q", ascending=True).copy()
    cmh_panel["_pair_key"] = cmh_panel.apply(
        lambda r: tuple(sorted([str(r["seed_gene"]), str(r["partner_gene"])])), axis=1
    )
    cmh_panel = cmh_panel.drop_duplicates(subset=["_pair_key"]).drop(columns=["_pair_key"]).reset_index(drop=True)
    cmh_panel.insert(0, "panel_block", "BDQ_CRISPRi_Panel")

    cmh_gw = (
        t11_cmh_valid[t11_cmh_valid["is_known_panel"] == 0]
        .sort_values("fdr_q", ascending=True)
        .head(100)
        .reset_index(drop=True)
    )
    cmh_gw.insert(0, "panel_block", "GenomeWide_Top100")

    t11_cmh = pd.concat([cmh_panel, cmh_gw], ignore_index=True)

    return [
        ("Table_S1_BDQ_SatDB", "Core modeled BDQ-SatDB mutational space (39,156 unique SNVs: 36,990 CDS across 10 BDQ loci + 2,166 Rv0678 regulatory variants)", t1),
        ("Table_S2_Main_Effects", "Site- and lineage-deconfounded gene-level main effects on quantitative BDQ log2(MIC) in CRyPTIC (n = 8,535)", t2),
        ("Table_S3_Epistasis", "Site- and lineage-deconfounded pairwise non-essential epistasis scan on quantitative BDQ log2(MIC) in CRyPTIC", t3),
        ("Table_S4_Ablation", "Unified within-fold ablation benchmark: network epistasis ablation (5x5 CV & LOSO) and feature component ablation (LoF vs Evo 2 vs Boltz-2 vs Full)", t4),
        ("Table_S5_Comparators", "Matched-denominator (n = 8,375) and full-cohort (n = 8,535) comparator benchmark (WHO v2 (+LoF), TB-Profiler v7.0.1 (WHO v3-based), AMR-Hunter)", t5),
        ("Table_S6_Novel_Strata", "CRyPTIC stratified validation on non-WHO v2 (+LoF) isolates (n = 8,427) and non-TB-Profiler v7.0.1 (WHO v3-based) isolates (n = 8,238)", t6),
        ("Table_S7_MIC_Recall", "CRyPTIC sensitivity stratified by resistant BDQ MIC (0.5, 1.0, >=2.0 ug/mL) with Wilson 95% CIs", t7),
        ("Table_S8_Carrier_MIC", "Full-carrier MIC distribution (R, Gray-zone S 0.25, Clear S <=0.12) for recurrent core-gene variants in CRyPTIC", t8),
        ("Table_S9_Shenzhen_99", "Zero-retraining blind external validation (unified 17-feature model) on Shenzhen, China MDR/RR-TB cohort (Li et al., 2026; n = 99; 24 R / 75 S)", t9),
        ("Table_S10_SouthAfrica_428", "Zero-retraining blind external validation (unified 17-feature model) on KwaZulu-Natal, South Africa cohort (Ngema et al., 2026; PRJNA1257273; n = 428; 88 R / 340 S)", t10),
        ("Table_S11_Shenzhen_WGS_Panel", "Rare variant prevalence across BDQ core loci and CRISPRi-linked BDQ-susceptibility essential genes in Shenzhen routine clinical WGS (n = 1,170 clean isolates)", t11_panel),
        ("Table_S12_Shenzhen_WGS_CMH", "20-subclade CMH phylogenetically deconfounded convergent co-mutation pairs (FDR q < 0.05) in Shenzhen routine clinical WGS (n = 1,170): all 8 unique BDQ/CRISPRi panel pairs followed by top 100 genome-wide pairs", t11_cmh),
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
                ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 3, 12), 46)

    print(f"Saved streamlined master workbook ({len(tables)} supplementary tables) -> {OUT_PATH}")


if __name__ == "__main__":
    main()
