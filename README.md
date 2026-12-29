# AMR-Hunter

**AMR-Hunter: Integrating Foundation Models and Epistasis for Quantitative Bedaquiline Resistance Stratification in *Mycobacterium tuberculosis***

Lulu Zhang and Feng Wang  
Shenzhen Center for Chronic Disease Control, Shenzhen, Guangdong 518020, China

---

## Overview

AMR-Hunter is an interpretable, leakage-free 13-feature framework that pairs phenotype-blind foundation-model variant scoring (**Evo 2** and **Boltz-2**) with biology-prior *Rv0678* × *mmpS5*/*mmpL5* efflux epistasis to stratify quantitative bedaquiline (BDQ) minimum inhibitory concentration (MIC) elevation into three clinical risk tiers (**High-confidence R**, **Gray-zone alert**, and **Predicted S**).

### Key Findings

- **True codon-consequence BDQ-SatDB (`n = 39,156` unique SNVs across 10 loci):** `26,227` missense, `999` nonsense, `78` start-lost, `79` stop-lost, `9,607` synonymous, and `2,166` *Rv0678* upstream regulatory SNVs; `9,580` Boltz-2 3D structures (`100.0%` *atpE*, `79.5%` *Rv0678*, and `63.6%` *pepQ* missense coverage; `ΔEvo > −8.0` triage rule for *Rv0678*/*pepQ* and larger loci).
- **Evo 2 dominates zero-shot missense scoring over monomeric Boltz-2:** Under the official Boltz-2 `affinity_pred_value = log₁₀(IC₅₀ in µM)` scale (higher = weaker binding), six-arm factorial ablations establish that **Evo 2**—not monomeric Boltz-2—drives zero-shot missense discrimination across both *Rv0678* (AUROC `0.721`, Spearman ρ = `+0.444`, *p* = `1.05 × 10⁻⁵`) and all eight canonical *atpE* escape mutations (`0.48–1.00`, incl. `D28N` at `0.51`, vs. `0.34` for `L59V` and `0.30` for neutral control `I66V`). Monomeric Boltz-2 shifted toward weaker binding only for `D28N` (`+0.234` vs. synonymous WT median `+0.1703`), consistent with native BDQ binding across the oligomeric *c*₉-ring/subunit-*a* interface rather than an isolated monomer.
- **Leakage-free 13-feature biology-prior RidgeCV (`α = 1.0`, `w_epi ≤ 0`):** Grand mean `−4.8653`, RidgeCV intercept `+0.2385` (effective Full-13 intercept `−4.6267`). Exact Full-13 (`q99 = −3.8254`, `q96 = −4.3080`) and Marginalized (`q99 = −4.1053`, `q96 = −4.7774`) formulas and weights are archived in `results/tables/merged_zero_leakage_receipt_weights.csv` and `Table_S3_Model_Parameters`.
- **CRyPTIC internal validation (`n = 8,535` HIGH-quality BDQ MICs from `12,289` compendium; matched `n = 8,375`):**
  - Enforcing the biology-prior non-positivity constraint (`w_epi ≤ 0`) prevents small-sample sign reversal on the `site.05` holdout (where 27/30 double mutants cluster; unconstrained `w_epi = +0.3017`). Repeated 5×5 CV improves *R*² (`0.162` vs. `0.148`), elevated-MIC AUROC (`0.835` vs. `0.830`), and elevated-MIC recall (`37.2%` vs. `34.9%`); 10-site LOSO improves *R*² (`0.108` vs. `0.098`) and binary-R AUPRC by `+12.0%` (`0.137` vs. `0.122`).
  - High-confidence R (`35.2%`, `25/71`, **`99.04%` spec., `81 FP`, PPV `23.6%`**) cuts false positives by **72.4%** vs. a trivial any-core-nonsynonymous baseline (`81` vs. `294`; PPV `23.6%` vs. `8.7%`) and by **22.1%** vs. TB-Profiler v7.0.1 (`81` vs. `104`, *p* = `0.013`).
  - Combined R and Gray-zone (`43.7%`, `31/71`, `96.30%` spec.) rescues **24.5% (`13/53`)** of WHO v2 (+LoF)–missed and **15.8% (`6/38`)** of TB-Profiler v7.0.1–missed resistant isolates (~97% specificity), detects CRyPTIC `site.04` *atpE* `E61D` (`MIC = 2.0 µg/mL`), and flags **35.1% (`54/154`)** of borderline `0.25 µg/mL` isolates (`46.9%` of High-confidence R false positives).
- **Zero-retraining external validation (BDQ and clofazimine):**
  - **Shenzhen, China (`n = 99`; Li et al., 2026):** Pearson *r* = `0.645`, Spearman ρ = `0.505`; `66.7% (16/24)` sensitivity at `98.7%` specificity (`100% [16/16]` core-mutant R; vs. `33.3%` WHO v2 and `37.5%` TB-Profiler v7.0.1). At a harmonized `≥0.5 µg/mL` breakpoint: AUROC `0.918`, `86.7% (13/15)` sensitivity (`95.2%` spec.). Zero-shot **clofazimine (CFZ) cross-resistance**: AUROC `0.904`, `80.0% (16/20)` sensitivity at `98.7%` specificity (vs. `40.0%` and `45.0%`).
  - **KwaZulu-Natal, South Africa (`n = 428`; Ngema et al., 2026):** AUROC `0.938`, `93.2% (82/88)` sensitivity at `98.5%` specificity (vs. `76.1%` WHO v2, *p* = `0.0023`; `79.5%` TB-Profiler v7.0.1, *p* = `0.013`); **88.6% (`31/35`)** recall across unique resistant genotypes.
- **Routine clinical WGS surveillance (`n = 1,170`, Shenzhen):** Lean **1.71%** total alert burden (`98.29%` Predicted S, `1.20%` Gray-zone, `0.51%` High-confidence R), with de-identified mutation audit of all 20 flagged isolates (`Table_S12_Shenzhen_WGS_1170`).

---

## Repository Structure

```text
amr-hunter/
├── run_all.py                          # End-to-end reproducible runner (Steps 01–10)
├── requirements.txt                    # Python dependencies
├── CITATION.cff                        # Software citation metadata
├── data/
│   ├── public/                         # Compressed public DB (amr_hunter_db_final.db.gz) & CRyPTIC benchmark inputs
│   └── external/                       # Published external tables (Shenzhen n=99, South Africa n=428)
├── pipeline/
│   ├── 01_audit_satdb.py               # True codon-consequence & Boltz-2 coverage audit
│   ├── 02_build_gene_burden_matrix.py  # Feature matrix + corrected atpE Boltz-2 affinity sign
│   ├── 03_mine_deconfounded_epistasis.py # Descriptive HC1 OLS main-effect & efflux-epistasis verification
│   ├── 04_zero_leakage_mic_engine.py   # 13-feature prior-epistasis RidgeCV, 5x5 CV/LOSO, 6-arm ablation
│   ├── 05_fair_comparator_benchmark.py # Matched CRyPTIC benchmark (WHO v2, TB-Profiler v6.7/v7.0.1)
│   ├── 06_shenzhen_blind_validation.py # Zero-retraining Shenzhen, South Africa, CFZ & sensitivity analyses
│   ├── 07_error_and_novel_deep_dive.py # Stratified rescue, MIC-tier recall, carrier MIC audit
│   ├── 08_chinese_wgs_surveillance.py  # Routine WGS 10-locus audit (skipped if restricted inputs absent)
│   ├── 09_generate_figures.py          # Regenerates Figures 2–5 and Fig. S1 (PNG + PDF)
│   └── 10_build_supplementary_tables.py # Builds 12-sheet Additional_file_1_Supplementary_Tables.xlsx
└── results/
    ├── Additional_file_1_Supplementary_Tables.xlsx
    ├── tables/                         # All CSV result tables (incl. de-identified 20-flagged WGS audit)
    └── figures/                        # High-resolution PNG & PDF figures
```

---

## Quick Start

```bash
pip install -r requirements.txt
python run_all.py
```

Note: Ethics-restricted individual-level inputs for Step 08 (`data/internal_restricted/`) are excluded from this public repository; `run_all.py` automatically skips Step 08 when absent and uses the precomputed de-identified summary tables in `results/tables/` (`internal_expanded_panel_screen.csv`, `merged_local_wgs_locked_traffic_light.csv`, and `merged_local_wgs_flagged_variants.csv`) to reproduce Fig. 5 and Tables S1–S12 cleanly.

## License

MIT License (see `LICENSE`).
