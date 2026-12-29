"""Step 10: Build the Streamlined Master Supplementary Tables Excel Workbook
(3_分析结果与论文图表/Additional_File_1_Merged_Supplementary_Tables.xlsx)
consolidating 11 publication-focused, zero-leakage supplementary tables for Genome Medicine.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results" / "tables"
OUT_PATH = ROOT / "results" / "Additional_file_1_Supplementary_Tables.xlsx"


def load_clean_tables() -> list[tuple[str, str, pd.DataFrame]]:
    t1 = pd.read_csv(RES_DIR / "merged_satdb_per_gene_audit.csv", low_memory=False)
    t2 = pd.read_csv(RES_DIR / "deconfounded_main_effects_mic.csv", low_memory=False)
    t3 = pd.read_csv(RES_DIR / "deconfounded_epistasis_mic.csv", low_memory=False)

    # Table S4: Unified Zero-Leakage Ablation (Network LOSO/CV + Feature Component Ablation)
    t4_net = pd.read_csv(RES_DIR / "merged_zero_leakage_benchmark.csv", low_memory=False)
    t4_net.insert(0, "ablation_block", "Network_Epistasis_Ablation")
    t4_comp = pd.read_csv(RES_DIR / "merged_component_ablation.csv", low_memory=False)
    t4_comp.insert(0, "ablation_block", "Feature_Component_Ablation")
    t4 = pd.concat([t4_net, t4_comp], ignore_index=True)

    # Table S5: Clean Matched-Denominator Comparator Benchmark (exclude legacy TB-Profiler v6.7.0)
    t5 = pd.read_csv(RES_DIR / "merged_fair_comparator_benchmark.csv", low_memory=False)
    t5 = t5[~t5["method"].str.contains("v6.7", na=False)].reset_index(drop=True)

    t6 = pd.read_csv(RES_DIR / "merged_cryptic_novel_vs_who_stratified.csv", low_memory=False)
    t7 = pd.read_csv(RES_DIR / "merged_cryptic_mic_stratified_recall.csv", low_memory=False)
    t7 = t7[~t7["method"].str.contains("v6.7", na=False)].reset_index(drop=True)

    # Table S8: Variant-Level Carrier MIC Distribution (recurrent core-gene variants)
    t8 = pd.read_csv(RES_DIR / "merged_cryptic_core_variant_carrier_mic.csv", low_memory=False)

    t9 = pd.read_csv(RES_DIR / "merged_shenzhen_locked_predictions.csv", low_memory=False)
    t10 = pd.read_csv(RES_DIR / "merged_south_africa_locked_predictions.csv", low_memory=False)

    # Table S11: Chinese Clinical WGS Surveillance (n=1,170: Expanded Panel + Top CMH Co-Mutations)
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
        ("Table_S4_ZeroLeak_Ablation", "Unified zero-leakage ablation benchmark: network epistasis ablation (5x5 CV & LOSO) and feature component ablation (LoF vs Evo 2 vs Boltz-2 vs Full)", t4),
        ("Table_S5_Comparators", "Matched-denominator (n = 8,375) and full-cohort (n = 8,535) comparator benchmark (WHO v2+LoF, TB-Profiler v7.0.1 [tbdb/WHO v3], AMR-Hunter)", t5),
        ("Table_S6_Novel_Strata", "CRyPTIC stratified validation on non-WHO v2 (+LoF) isolates (n = 8,427) and non-TB-Profiler v7 (tbdb/WHO v3) isolates (n = 8,238)", t6),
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
