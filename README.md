# AMR-Hunter

**AMR-Hunter: Integrating Foundation Models and Epistasis for Quantitative Bedaquiline Resistance Stratification in *Mycobacterium tuberculosis***

Lulu Zhang and Feng Wang  
Shenzhen Center for Chronic Disease Control, Shenzhen, Guangdong 518020, China

---

## Overview

AMR-Hunter (**v1.0.0**) is an interpretable, **lineage-unbiased six-feature** framework integrating a zero-shot **Dual-LM sequence ensemble** (**Evo 2** `/15` + phenotype-blind `p99`-scaled **ESM-2 3B**), canonical non-essential loss-of-function (LoF) rules, ***pepQ* LoF-only coding**, and **bounded LoF-only** *Rv0678* × *mmpS5*/*mmpL5* efflux epistasis (`−w_Rv0678 ≤ w_epi ≤ 0`) to stratify bedaquiline (BDQ) resistance risk into three clinical tiers (**High-confidence R**, **Gray-zone alert**, and **Predicted S**). Training uses exact natural-scale Frisch–Waugh–Lovell (FWL) site and official CRyPTIC whole-genome lineage (`L1–L4 + Other`) deconfounding with RidgeCV (`α = 1.0`); **inference uses zero lineage covariates**, ensuring identical mutations receive identical risk scores regardless of *M. tuberculosis* lineage.

### Key Findings

- **True codon-consequence BDQ-SatDB (`n = 39,156` unique SNVs across 10 loci):** `26,227` missense, `999` nonsense, `78` start-lost, `79` stop-lost, `9,607` synonymous, and `2,166` *Rv0678* upstream regulatory SNVs, plus `32,756` paired **ESM-2 (650M & 3B)** zero-shot LLR scores (`data/public/esm2_bdq_satdb_scores.csv`) and `9,580` CDS (`9,287` missense) monomeric Boltz-2 3D ablation structures.
- **Dual-LM outperforms monomeric Boltz-2, LoF, and single-LM baselines:** Under identical natural-scale FWL 10-site LOSO validation, monomeric Boltz-2 alone (`ΔEvo > −8.0` subset) performs near chance (`AUPRC 0.0111`, `1/49` High-confidence R; Evo 2 on the identical subset reaches `0.0309`), canonical LoF alone reaches `0.0431`, and Boltz-2 + LoF + epistasis (`ΔEvo > −8.0` subset) reaches `0.0424`. Overlaying monomeric Boltz-2 onto Evo 2 + LoF + epistasis adds zero gain (`0.0765` vs. `0.0766`). Combining **Evo 2 + p99-scaled ESM-2 3B (`Dual-LM`)** achieves the highest full-cohort LOSO AUROC (`0.7099`; `AUPRC 0.0814`; `5×5 CV AUROC 0.7187`, `AUPRC 0.0900`), natively scores MNVs such as *atpE* `p.Ala63Leu`, rescues *Rv0678* `p.Met146Thr`, `p.Arg50Gln`, and `p.Leu40Phe`, and keeps neutral control *atpE* `p.Ile66Val` out of High-confidence R (`Gray-zone`, while calling `7/8` canonical R `High-confidence R` and `8/8 ≥ Gray-zone`).
- **Unified lineage-unbiased 6-feature FWL model (`α = 1.0`, `−w_Rv0678 ≤ w_epi ≤ 0`):**
  - Universal equation: `ŷ = clip(base_WT + X₆ @ w, log₂(0.008), log₂(4.0))` with `base_WT = −4.845138`, `q99.0 = −4.094816` (`Δ = +0.7503`, High-confidence R), and `q98.5 = −4.716832` (`Δ = +0.1283`, Gray-zone alert).
  - Weights: `Rv0678 (+2.4759)`, `atpE (+2.3943)`, `epi_Rv0678_x_efflux (−2.3670)`, `pepQ_LoF (+2.2600)`, `mmpS5 (−1.3387)`, `mmpL5 (−1.3024)`.
  - Converged interval-censored Tobit MLE sensitivity (`L-BFGS-B`, `193` iterations, `σ = 1.0692`): `Rv0678 (+2.5179)`, `atpE (+2.3068)`, `pepQ_LoF (+2.1917)`, `mmpL5 (−2.3622)`, `mmpS5 (−2.5856)`, `epi (−2.6544)`.
- **CRyPTIC internal validation (`n = 8,535`; matched `n = 8,375`):**
  - `pepQ` LoF-only eliminates uninformative missense alerts (`0/123` resistant in CRyPTIC; `−25` LOSO High-confidence R FPs, `109` vs. `134`; `+3` R+Gray TP, `28` vs. `25`), and Dual-LM cuts combined false positives **48%** vs. a trivial any-core-nonsynonymous baseline (`152` vs. `290` at `28/71` TP).
  - Matched `n = 8,375`: High-confidence R reaches **`33.8%` (`24/71`; `98.75%` spec., `104` FP — matching TB-Profiler v7.0.1!)**; combined R+Gray reaches **`39.4%` (`28/71`; `98.24%` spec.; *p* = `0.0063` vs. WHO v2 [+LoF] `25.4%`, *p* = `0.30` vs. TB-Profiler v7.0.1 `46.5%`)**. Hybrid **TB-Profiler v7.0.1 + AMR-Hunter** reaches **`53.5%` (`38/71`; `97.81%` spec., *p* = `0.0625`; marginal PPV `6.0%` [`5/83`] vs. `14.9%` [`11/74`] over WHO v2 [+LoF])**.
  - Raw `masked.vcf.gz` audit of all `10` TB-Profiler v7.0.1–positive FNs (`Table_S6`): **`9/10` were `1/1` `FILTER=MIN_FRS` calls (`FRS 0.522–0.887`, incl. `atpE A63P` & 8 `Rv0678` frameshifts) excluded by CRyPTIC's consensus table** (all 9 rescued on raw VCF input), and `1/10` was `site.10` `pepQ:p.Val273fs` (missed only in LOSO because all `3/3` `pepQ` LoF carriers sit at `site.10`; called `High_confidence_R` in full-fit/CLI).
  - Official mutually exclusive CRyPTIC WGS lineage fairness (sum = `8,535 / 71 R / 109 High-conf. FP`): High-conf. R specificity is `99.6%` (L1), `98.4%` (L2), `99.5%` (L3), `98.7%` (L4), and `100.0%` (Other).
- **Zero-retraining external validation (BDQ and clofazimine):**
  - **Shenzhen, China (`n = 99`; Li et al., 2026):** `54.2%` (`100%` spec.) High-confidence R and **`66.7%` (`16/24`; `98.7%` spec.)** R+Gray (*p* = `0.0391` vs. WHO v2 [+LoF], *p* = `0.0703` vs. TB-Profiler v7.0.1); Spearman `ρ = 0.538` (*p* = `9.7 × 10⁻⁹`), Mann–Whitney *p* = `2.6 × 10⁻¹¹`; `M86` (*atpE* `A63L` MNV) natively scored by ESM-2 3B (`0` unmodeled flags); harmonized `≥0.5 µg/mL` AUROC `0.914`; zero-shot **CFZ AUROC `0.900`**.
  - **KwaZulu-Natal, South Africa (`n = 428`; Ngema et al., 2026):** **`AUROC 0.960`**, `87.5%` (`77/88`; `98.8%` spec.) High-confidence R, **`92.0%` (`81/88`; `98.5%` spec.)** R+Gray (*p* = `0.0042` vs. WHO v2 published, *p* = `0.0074` vs. standardized WHO v2 [+LoF], *p* = `0.0225` vs. TB-Profiler v7.0.1; **`85.7%` [`30/35`] unique resistant genotypes**, *p* = `0.0078` / `0.0312`).
  - **Clean raw-read WGS audit of `PRJNA1257273` (`n = 712/744` clean; exact `0` YA-ID overlap with CRyPTIC `site.10`; `Table_S13`):** `113` High-conf. R (`15.87%`), `13` Gray-zone (`1.83%`), `586` Predicted S (`82.30%`), `0` LoF double mutants (`1` missense co-carrier `SRR33384540`), `8` WT isolates with `17` coding *Rv0678* heteroresistant SNVs (`5.1–37.1%` AF), `4` BAQ-missed `>50%` alleles, and one whole-gene `Rv1979c` deletion (`SRR33384596`).
- **Routine clinical WGS surveillance (`2013–2026`, `n = 1,170`, Shenzhen; non-overlapping with Li et al., 2026):** **`99.15%` (`1,160/1,170`) Predicted S**, `0.34%` (`4`) Gray-zone, `0.51%` (`6`) High-confidence R — **all 10 alerts (`0.85%`) are 100% pure *Rv0678*** (`0` *pepQ* missense or lineage artifacts).

---

## GPU-Free Clinical VCF CLI (`amr_hunter_cli.py`, v1.0.0)

Runs purely on the Python standard library using the compact bundled Dual-LM lookup table `data/bdq_satdb_6feat_model.json.gz` (~382.8 KB), featuring GT-aware VCF parsing, native ESM-2 3B scoring of same-codon MNVs, *pepQ* LoF-only coding, bounded LoF-only efflux epistasis, and explicit `cis`-linkage / *atpE* co-occurrence warnings:

```bash
python amr_hunter_cli.py --variants "Rv0678:p.Arg94Leu"
python amr_hunter_cli.py --variants "atpE:p.Ala63Leu"
python amr_hunter_cli.py --variants "Rv0678:p.Asp47fs,mmpL5:p.Trp200*"
python amr_hunter_cli.py --vcf sample.vcf.gz --json
python amr_hunter_cli.py --tsv cohort_variants.tsv --out predictions.tsv
```

Unmodeled in-frame indels on core genes (e.g., *pepQ* `Val79_Gly80ins`) are explicitly flagged as `Indeterminate_Unmodeled` instead of being silently scored as wild-type. Because standard short-read VCFs omit non-coding promoter substitutions, *IS6110* insertions, and whole-gene deletions, clinical workflows should pair `amr_hunter_cli.py` with upstream/promoter rules and depth-based structural-variant (SV) callers.

---

## Repository Structure

```text
amr-hunter/
├── amr_hunter_cli.py                   # GPU-free stdlib-only clinical VCF/variant CLI (v1.0.0)
├── export_cli_model.py                 # Exports Dual-LM data/bdq_satdb_6feat_model.json.gz
├── run_all.py                          # End-to-end reproducible runner (Steps 01–10)
├── requirements.txt                    # Python dependencies for full pipeline
├── CITATION.cff                        # Software citation metadata
├── cloud_gpu/
│   └── run_prjna1257273_fast.py        # Two-Pass AWS S3 WGS caller for PRJNA1257273
├── data/
│   ├── bdq_satdb_6feat_model.json.gz   # Compact 382.8 KB Dual-LM CLI bundle (v1.0.0)
│   ├── public/                         # BDQ-SatDB, ESM-2 scores, official CRyPTIC lineages
│   └── external/                       # External tables (Shenzhen n=99, SA n=428, PRJNA1257273)
├── pipeline/
│   ├── 01_audit_satdb.py               # True codon-consequence & Boltz-2 coverage audit
│   ├── 02_build_gene_burden_matrix.py  # Dual-LM + ESM-2 (p99) + official WGS lineages
│   ├── 03_mine_deconfounded_epistasis.py # Site/lineage-adjusted main-effect & epistasis OLS
│   ├── 04_zero_leakage_mic_engine.py   # Natural-scale FWL RidgeCV, Tobit MLE, L1–L4 fairness
│   ├── 05_fair_comparator_benchmark.py # Unified n=8,375 CRyPTIC & hybrid benchmark
│   ├── 06_shenzhen_blind_validation.py # Zero-retraining SZ, SA, CFZ, Dual-LM vs single-LM
│   ├── 07_error_and_novel_deep_dive.py # Rescued & 10 TBP+ FN raw-VCF audits + MIC-tier recall
│   ├── 08_chinese_wgs_surveillance.py  # Routine WGS 10-locus audit (skipped if restricted absent)
│   ├── 08b_prjna1257273_raw_wgs_audit.py # Clean n=712 raw WGS audit + 0 YA* overlap check
│   ├── 09_generate_figures.py          # Regenerates Figures 2–5 and Fig. S1 (PNG + PDF)
│   ├── 10_build_supplementary_tables.py # Builds Additional_file_1_Supplementary_Tables.xlsx
│   └── 11_build_tripod_ai_checklist.py # Builds Additional_file_3_TRIPOD_AI_Checklist.xlsx
└── results/
    ├── Additional_file_1_Supplementary_Tables.xlsx
    ├── Additional_file_3_TRIPOD_AI_Checklist.xlsx
    ├── tables/                         # All CSV result tables
    └── figures/                        # High-resolution PNG & PDF figures
```

## Full Pipeline Quick Start

```bash
pip install -r requirements.txt
python run_all.py
```

Note: Ethics-restricted individual-level inputs for Step 08 (`data/internal_restricted/`) are excluded from this public repository; `run_all.py` automatically skips Step 08 when absent and uses the de-identified summary tables in `results/tables/`.

## License

MIT License (see `LICENSE`).
