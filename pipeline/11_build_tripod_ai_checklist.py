"""Step 11: Build official TRIPOD+AI 27-item reporting checklist (Additional_file_3_TRIPOD_AI_Checklist.xlsx).

Reference: Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for
reporting clinical prediction models that use regression or machine learning methods. BMJ 2024;385:e078378.
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[2]
SUB_OUT = ROOT / "results" / "Additional_file_3_TRIPOD_AI_Checklist.xlsx"
RES_OUT = ROOT / "results" / "Additional_file_3_TRIPOD_AI_Checklist.xlsx"

ROWS = [
    ("Title", "1", "Title", "Identify the study as developing or evaluating the performance of a multivariable prediction model, the target population, and the outcome to be predicted.", "Yes", "Title (p. 1): Identifies AMR-Hunter integrating foundation models and epistasis for bedaquiline resistance stratification in Mycobacterium tuberculosis."),
    ("Abstract", "2", "Abstract", "Provide a structured summary covering objectives, study design, setting, participants, sample size, predictors, outcome, statistical methods, key performance metrics, and conclusions.", "Yes", "Abstract (p. 1; 348/350 words): Background, Methods, Results, and Conclusions reporting AMR-Hunter (Dual-LM: Evo 2 + ESM-2 3B), CRyPTIC (n = 8,535; 71 R), matched n = 8,375, Hybrid Triage (53.5% sens, 97.8% spec, marginal PPV 6.0%), Shenzhen (n = 99; p = 0.039/0.070), South Africa (n = 428; p = 0.0074 vs. WHO v2 [+LoF], p = 0.0225 vs. TB-Profiler v7.0.1), and routine WGS (2013–2026; n = 1,170; 99.15% S, 10 pure Rv0678 alerts)."),
    ("Introduction", "3a", "Background", "Explain the healthcare context and rationale for developing or evaluating the prediction model, including existing models.", "Yes", "Background: Details BDQ resistance dispersion in Rv0678, borderline MICs, efflux epistasis, static catalogue gaps (WHO v2, TB-Profiler v7.0.1), and prior AI/PLM models (MD-CNN, FARM, AMRscope)."),
    ("Introduction", "3b", "Objectives", "Specify the study objectives, including whether development and/or evaluation of a prediction model is performed.", "Yes", "Background (final paragraph): States development of phenotype-blind BDQ-SatDB, Dual-LM (Evo 2 + ESM-2 3B) natural-scale FWL six-feature pure-genetic model, 14-row factorial ablation (incl. matched ΔEvo > −8.0 Boltz-2 subset & converged Tobit MLE), and zero-retraining cross-continent validation."),
    ("Introduction", "3c", "Fairness & bias context", "Describe relevant health equity, lineage, or subgroup fairness considerations if applicable.", "Yes", "Background & Methods: Explicitly addresses M. tuberculosis clonal lineage bias (e.g., Beijing L2.2.1 vs. L4) and enforces zero lineage covariates at inference."),
    ("Methods", "4", "Data sources", "Describe the sources of data separately for development and evaluation (study design, dates, registries/cohorts).", "Yes", "Methods – Study design and data sources; Table 1; Additional file 2: Fig. S1 (CRyPTIC compendium, Shenzhen MDR/RR-TB n = 99, KwaZulu-Natal South Africa curated n = 428 + raw WGS audit PRJNA1257273 n = 744, Shenzhen routine WGS n = 1,170)."),
    ("Methods", "5", "Participants & eligibility", "Describe participant/isolate eligibility criteria, recruitment/collection setting, and exclusions.", "Yes", "Methods & Additional file 2 (Section 1.2 & 1.5): CRyPTIC 12,289 -> 8,535 HIGH-quality BDQ MICs -> 8,375 matched with TB-Profiler v7.0.1; 13 hypermutators (>2,500 SNPs) excluded from Shenzhen routine WGS (n = 1,170); 32 outlier runs (>50 calls across 10 loci) excluded in clean PRJNA1257273 raw WGS audit (712/744)."),
    ("Methods", "6", "Data preparation", "Describe preprocessing, quality control, variant mapping, and handling of censored or rare observations.", "Yes", "Methods – BDQ-SatDB & CRyPTIC mapping; Additional file 2 (Section 1.1–1.2): Strand-oriented Evo 2/ESM-2 scoring, canonical non-essential LoF, essential atpE missense-only rule, AF >= 5% lineage SNP separation, and BDQ MIC censoring (1,423 <=, 7,103 exact, 9 >)."),
    ("Methods", "7", "Outcome definition", "Clearly define the predicted outcome, how and when measured, and any thresholds/breakpoints.", "Yes", "Methods & Table 1: Quantitative log2(BDQ MIC) and binary resistance across platform-specific breakpoints (CRyPTIC >= 0.5 ug/mL, Shenzhen >= 0.25 & harmonized >= 0.5 ug/mL, South Africa MGIT > 1.0 ug/mL); CFZ cross-resistance in Shenzhen."),
    ("Methods", "8", "Predictors", "Define all predictors used in the model, including how and when measured, and blindedness to outcomes.", "Yes", "Methods & Additional file 1 (Table S3): Six pure-genetic features (Rv0678, atpE missense-only, pepQ LoF-only, mmpL5, mmpS5, epi_Rv0678_x_efflux); Dual-LM scores (Evo 2 /15 + p99-scaled ESM-2 3B) computed phenotype-blind prior to calibration."),
    ("Methods", "9", "Sample size", "Explain how the study size was arrived at and note effective sample size / events per predictor.", "Yes", "Methods, Table 1 & Discussion (Limitations): All eligible isolates in public/local cohorts used; explicitly notes limited resistant events (n = 71 R in CRyPTIC; 26/27 Rv0678 + efflux LoF double mutants clustered at site.05; 3/3 pepQ LoF carriers at site.10)."),
    ("Methods", "10", "Missing & unmodeled data", "Describe how missing data or unmodeled inputs (e.g., MNVs, inframe indels) were handled.", "Yes", "Methods & amr_hunter_cli.py v1.0.0: Same-codon MNVs (e.g., atpE A63L) natively scored by ESM-2 3B; unmodeled inframe indels (e.g., pepQ Val79_Gly80ins, CRyPTIC inframe indels = 0.0) explicitly flagged as Indeterminate_Unmodeled."),
    ("Methods", "11", "Statistical & ML modeling", "Describe model type, specification, tuning, feature selection, constraints, and hyperparameters.", "Yes", "Methods & Additional file 1 (Table S3–S4): Exact Frisch-Waugh-Lovell (FWL) site + official WGS L1–L4 residualization in training only, natural-scale RidgeCV (alpha = 1.0), pepQ LoF-only, bounded LoF-only efflux epistasis (-w_Rv0678 <= w_epi <= 0), converged interval-censored Tobit MLE sensitivity."),
    ("Methods", "12", "Class imbalance & thresholds", "Describe methods used to address class imbalance and derive classification thresholds/risk tiers.", "Yes", "Methods: Three-tier stratification calibrated strictly inside training folds (q99.0 = -4.094816 High-confidence R; q98.5 = -4.716832 Gray-zone alert, > base_WT = -4.845138 in all 10 LOSO folds)."),
    ("Methods", "13", "Internal validation", "Describe resampling/cross-validation methods used to assess overfitting and optimism.", "Yes", "Methods & Results (Fig. 3A; Table S4): Repeated 5x5 stratified CV and 10-site leave-one-site-out (LOSO) with FWL residualization, RidgeCV alpha, Platt logistic recalibration, and thresholds refitted strictly inside every training fold."),
    ("Methods", "14", "Performance metrics & comparators", "Specify all discrimination, calibration, regression, and clinical utility metrics and comparator models.", "Yes", "Methods & Results (Tables S4–S6, S11): AUROC, AUPRC, R2, RMSE, out-of-site Brier score (0.0080 vs null 0.0083), in-fold Platt calibration slope/intercept (0.9606 / -0.1881), MIC slope/intercept, sensitivity, specificity, PPV, exact McNemar p-values vs. WHO v2 (+LoF), TB-Profiler v7.0.1, Hybrid Triage (incl. marginal PPV), trivial baseline, Dual-LM vs. single-LM & Boltz-2."),
    ("Methods", "15", "Subgroup & sensitivity analyses", "Describe subgroup, MIC-tier, breakpoint-harmonized, and deduplication sensitivity analyses.", "Yes", "Methods & Results (Tables S6–S7, S11): MIC-tier recall (0.5, 1.0, >=2.0 ug/mL), matched non-WHO/non-TBP rescue & 10-FN raw masked.vcf.gz audit (9/9 FILTER=MIN_FRS), Shenzhen harmonized >=0.5 ug/mL and CFZ cross-resistance, South Africa 35 unique-genotype exact McNemar tests."),
    ("Methods", "16", "Model fairness / lineage bias", "Explain evaluation of model behavior across subpopulations or lineages.", "Yes", "Methods, Results & Table S4: Lineage-free pure-genetic inference plus mutually exclusive official CRyPTIC WGS main-lineage fairness stratification (Lineage 1–4 + Other; sum = 8,535 / 71 R / 109 FP) reporting both specificity and sensitivity alongside core-3 WT resistant fractions."),
    ("Methods", "17", "Model explainability & reproducibility", "Describe interpretability tools, code/software availability, and computational requirements.", "Yes", "Declarations & Additional file 2 (Section 1.4): Exact interpretable linear score breakdown per locus; GPU-free raw-VCF CLI (amr_hunter_cli.py v1.0.0 with GT check, same-codon MNV ESM-2 3B scoring, cis-epistasis & atpE co-occurrence warning + 382.8 KB JSON.gz bundle); complete pipeline at https://github.com/AMR-Hunter/amr-hunter."),
    ("Results", "18", "Participant flow & characteristics", "Describe participant flow, exclusions, and baseline characteristics across cohorts.", "Yes", "Results, Table 1 & Additional file 2 (Fig. S1): Complete counts from 12,289 CRyPTIC compendium to 8,535 / 8,375 matched, Shenzhen n = 99, South Africa n = 428 (0 YA* overlap w/ CRyPTIC site.10), and routine WGS (2013–2026) n = 1,170."),
    ("Results", "19", "Model specification", "Present the final prediction model (coefficients, intercept, cutoffs) in full to allow individual prediction.", "Yes", "Results (Fig. 2C), Additional file 1 (Table S3), and bdq_satdb_6feat_model.json.gz: Exact Dual-LM weights (Rv0678 +2.4759, atpE +2.3943, pepQ_LoF +2.2600, mmpL5 -1.3024, mmpS5 -1.3387, bounded LoF epi -2.3670), alpha = 1.0, base_wt = -4.845138, q99.0 = -4.094816, q98.5 = -4.716832."),
    ("Results", "20", "Model performance", "Report overall and comparator performance metrics with confidence intervals for internal and external validation.", "Yes", "Results (Figs. 3–5; Tables S4–S13): Fold-invariant LOSO ranking (delta_genetic), 14-row ablation + Tobit MLE, matched CRyPTIC & Hybrid Triage benchmarks, Shenzhen BDQ/CFZ (p = 0.039/0.070), complete Dual-LM vs. single-LM external rows (Table S11), South Africa (p = 0.0074 vs. WHO v2 [+LoF], p = 0.0042 vs. WHO v2 published, p = 0.0225 vs. TB-Profiler v7.0.1; 35 unique genotypes p = 0.0078/0.0312; clean n = 712 PRJNA1257273 audit in Table S13), and routine WGS (99.15% S, 10 pure Rv0678 alerts)."),
    ("Results", "21", "Heterogeneity & error analysis", "Report performance heterogeneity across sites/MIC tiers and audit false positives/negatives.", "Yes", "Results & Tables S6–S10, S12: site.05 double-mutant cluster & site.10 pepQ LoF audit, borderline 0.25 ug/mL FP enrichment (41.3% RED, 32.9% R+Gray), all rescued isolates verified as true Rv0678 missense, full 10 TB-Profiler+ FN audit w/ raw masked.vcf.gz FILTER=MIN_FRS proof (9/9 FRS 0.522–0.887; 1/10 pepQ V273fs), and all 13 rare Rv0678 routine WGS carriers audited."),
    ("Discussion", "22", "Interpretation", "Give an overall interpretation of results, including comparisons with prior models and clinical utility.", "Yes", "Discussion: Interprets sequence-LM dominance over monomeric Boltz-2 (incl. matched ΔEvo > −8.0 subset), explains oligomeric AtpE c9-ring biology, Evo 2 /15 vs. ESM-2 p99 saturation, and hybrid clinical triage deployment."),
    ("Discussion", "23", "Limitations", "Discuss study limitations, sources of bias, unmeasured confounders, and generalizability.", "Yes", "Discussion (Limitations): Small resistant count (71 R), site.05 clustering of 26/27 LoF double mutants & site.10 clustering of 3/3 pepQ LoF carriers, lack of external phenotypic double-mutant validation, unlinked sample-to-SRA IDs in Ngema et al. (clean PRJNA1257273 n=712 raw WGS audit in Table S13, 0 YA* overlap w/ CRyPTIC site.10), Rv0678 p.Gly25Ser (d = 0.040; KZN_075 & SRR33384376) remaining low-score missense failure mode (while Dual-LM rescued M146T, R50Q, L40F & atpE A63L), triple-mutant atpE D28N/A63V negative offset from mmpL5 main effect (-1.30; mitigated by CLI warning), 9/9 CRyPTIC MIN_FRS (0.522–0.887) raw-VCF vs. consensus-table asymmetry, monomeric Boltz-2 ΔEvo > −8.0 scope, bcftools BAQ / indel-aware heteroresistance / Kraken2 QC, and future multimeric Boltz-2/AlphaFold 3."),
    ("Discussion", "24", "Usability & next steps", "Discuss implementation context, user requirements, and recommended future validation.", "Yes", "Discussion & Conclusions: Highlights GPU-free VCF CLI for clinical pipelines, oligomeric complex Boltz-2 modeling (AtpE c9-ring, Rv0678 dimer-DNA), and prospective external double-mutant validation."),
    ("Declarations", "25-27", "Funding, COI, Data & Code", "Report funding sources, competing interests, ethics, and exact availability of data and code.", "Yes", "Declarations (Ethics, Funding, Competing interests, Availability of data and materials): All public data, ESM-2 scores, pipeline scripts, and CLI openly archived at https://github.com/AMR-Hunter/amr-hunter; restricted individual-level WGS properly noted."),
]


def main() -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "TRIPOD_AI_Checklist"
    ws.views.sheetView[0].showGridLines = True

    headers = ["Section", "Item_No", "Topic", "TRIPOD_AI_Item", "Reported", "Manuscript_Section_and_Details"]
    ws.append(headers)

    navy = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    zebra = PatternFill(start_color="F4F7FA", end_color="F4F7FA", fill_type="solid")
    yes_fill = PatternFill(start_color="E6F4EA", end_color="E6F4EA", fill_type="solid")
    thin = Side(border_style="thin", color="CFD8DC")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for col_idx, _ in enumerate(headers, start=1):
        c = ws.cell(row=1, column=col_idx)
        c.fill = navy
        c.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = border
    ws.row_dimensions[1].height = 28

    widths = [15, 10, 24, 52, 11, 64]
    for col_idx, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(col_idx)].width = w

    for r_idx, row in enumerate(ROWS, start=2):
        ws.append(list(row))
        max_lines = 1
        for c_idx, val in enumerate(row, start=1):
            cell = ws.cell(row=r_idx, column=c_idx)
            cell.font = Font(name="Calibri", size=10, color="111827")
            cell.border = border
            horiz = "center" if c_idx in (2, 5) else "left"
            cell.alignment = Alignment(horizontal=horiz, vertical="top", wrap_text=True)
            if c_idx == 5:
                cell.fill = yes_fill
                cell.font = Font(name="Calibri", size=10, bold=True, color="137333")
            elif r_idx % 2 == 1:
                cell.fill = zebra
            est_lines = math.ceil(len(str(val)) / max(widths[c_idx - 1] - 2, 10))
            max_lines = max(max_lines, est_lines)
        ws.row_dimensions[r_idx].height = max(24, min(110, max_lines * 14 + 8))

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:F{len(ROWS)+1}"

    # Add compact README/Reference tab
    ws2 = wb.create_sheet("Reference_Note")
    ws2.column_dimensions["A"].width = 96
    notes = [
        "Additional file 3: TRIPOD+AI Reporting Checklist for AMR-Hunter",
        "Guidance cited: Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ 2024;385:e078378 (doi:10.1136/bmj-2023-078378).",
        "Model version: AMR-Hunter v1.0.0 (unified lineage-unbiased Dual-LM 6-feature pure-genetic natural-scale FWL RidgeCV; Evo 2 + p99-scaled ESM-2 3B + non-essential canonical LoF + pepQ LoF-only + bounded LoF-only Rv0678 x mmpS5/mmpL5 efflux epistasis).",
        "Note: Cross-referenced to finalized manuscript AMR-Hunter_Manuscript.docx and clean raw paired-end WGS audit of PRJNA1257273 (n = 744 total, 712 clean; Additional file 1: Table S13).",
    ]
    for idx, line in enumerate(notes, start=1):
        c = ws2.cell(row=idx, column=1, value=line)
        c.font = Font(name="Calibri", size=11, bold=(idx == 1))
        c.alignment = Alignment(wrap_text=True, vertical="center")
        ws2.row_dimensions[idx].height = 28 if idx == 1 else 38

    SUB_OUT.parent.mkdir(parents=True, exist_ok=True)
    RES_OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(SUB_OUT)
    if SUB_OUT.resolve() != RES_OUT.resolve():
        shutil.copy2(SUB_OUT, RES_OUT)
    print(f"Saved TRIPOD+AI checklist ({len(ROWS)} rows) to:\n  {SUB_OUT}\n  {RES_OUT}")


if __name__ == "__main__":
    main()
