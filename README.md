# AMR-Hunter

**Integrating Foundation Models and Epistasis for Quantitative Bedaquiline Resistance Prediction in *Mycobacterium tuberculosis***

AMR-Hunter is an interpretable computational framework that combines phenotype-blind genomic and structural foundation models (**Evo 2** and **Boltz-2**) with site- and lineage-deconfounded epistasis modeling and quantitative minimum inhibitory concentration (MIC) modeling for bedaquiline (BDQ) resistance in *Mycobacterium tuberculosis*.

## Repository Structure

```text
amr-hunter/
├── run_all.py                 # One-command reproducible pipeline runner
├── requirements.txt           # Python dependencies
├── pipeline/                  # Modular analysis scripts (Steps 01–10)
│   ├── 01_audit_satdb.py
│   ├── 02_build_gene_burden_matrix.py
│   ├── 03_mine_deconfounded_epistasis.py
│   ├── 04_zero_leakage_mic_engine.py
│   ├── 05_fair_comparator_benchmark.py
│   ├── 06_shenzhen_blind_validation.py
│   ├── 07_error_and_novel_deep_dive.py
│   ├── 08_chinese_wgs_surveillance.py
│   ├── 09_generate_figures.py
│   └── 10_build_supplementary_tables.py
├── data/
│   ├── public/                # BDQ-SatDB (compressed SQLite), CRyPTIC & TB-Profiler v7 tables
│   ├── external/              # Shenzhen (n = 99) & South Africa (n = 428) external validation tables
│   └── priors/                # CRISPRi-linked BDQ-susceptibility essential-gene priors
└── results/
    ├── tables/                # Generated CSV tables (plus de-identified local WGS summaries)
    ├── figures/               # Publication-grade Figures 2–5 & Fig. S1 (PNG + PDF)
    └── Additional_file_1_Supplementary_Tables.xlsx
```

## Quick Start

```bash
git clone https://github.com/AMR-Hunter/amr-hunter.git
cd amr-hunter
pip install -r requirements.txt
python run_all.py
```

On first execution, `run_all.py` automatically decompresses `data/public/amr_hunter_db_final.db.gz` and `data/public/who_v3_tbprofiler_mutations.json.gz`, executes all public modeling, cross-validation, external validation, and figure-generation steps (~40 seconds on a standard desktop CPU), and writes all publication figures and `results/Additional_file_1_Supplementary_Tables.xlsx`.

> **Note on clinical WGS privacy:** Raw sequencing reads and isolate-level files for the 1,170 routine clinical WGS isolates from Shenzhen are ethics-restricted and excluded from this repository. Precomputed de-identified summary tables (`results/tables/internal_*.csv` and `merged_local_wgs_locked_traffic_light.csv`) are bundled so Figure 5 and Supplementary Tables S11–S12 reproduce out of the box.

## License

MIT License (see `LICENSE`).
