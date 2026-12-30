"""Step 08b: Raw WGS Audit for NCBI BioProject PRJNA1257273 (KwaZulu-Natal, South Africa).

Reads the 3 merged CSVs produced by `cloud_gpu/run_prjna1257273_fast.py`:
  - prjna1257273_consensus_variants.csv
  - prjna1257273_minor_heteroresistance.csv
  - prjna1257273_locus_coverage.csv

Applies the EXACT locked 6-feature pure-genetic FWL model (`amr_hunter_cli.py` +
`bdq_satdb_6feat_model.json.gz`, ZERO lineage covariates at inference) to audit:
  1. Unselected 10-locus rare coding variant prevalence (lineage SNPs & AF>=5% excluded).
  2. Per-isolate AMR-Hunter risk tier vs. trivial any-core-nonsynonymous baseline,
     double-mutant (`Rv0678 + mmpL5/mmpS5`) detection, and unmodeled MNV/inframe flags.
  3. Sub-consensus minor-allele heteroresistance (1%-80% AF) across 5 core/efflux loci.
  4. Putative large deletions / IS6110 disruptions (`pct_ge10x < 90%` or `zero_cov_bp >= 50`).
  5. Outlier / possible mixed-species or hypermutator QC flags (>50 consensus calls across 10 loci).

Usage:
    python 08b_prjna1257273_raw_wgs_audit.py
    python 08b_prjna1257273_raw_wgs_audit.py --selftest
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT / "data" / "external"
DEFAULT_OUT_DIR = ROOT / "results" / "tables"

# Support both main workspace layout (`amr_hunter_cli.py`) and GitHub repo layout (`amr_hunter_cli.py`)
CLI_CANDIDATES = [
    ROOT / "amr_hunter_cli.py",
    ROOT / "amr_hunter_cli.py",
]
MODEL_CANDIDATES = [
    ROOT / "data" / "bdq_satdb_6feat_model.json.gz",
    ROOT / "data" / "bdq_satdb_6feat_model.json.gz",
]

TEN_GENES = [
    "atpE", "Rv0678", "pepQ", "mmpS5", "mmpL5",
    "mtrA", "mtrB", "lpqB", "Rv1979c", "glpK",
]
CORE_3 = {"Rv0678", "atpE", "pepQ"}
CORE_5 = {"Rv0678", "atpE", "pepQ", "mmpL5", "mmpS5"}

# Common CRyPTIC lineage polymorphisms (AF >= 5%) excluded from rare-variant burden
BG_SET = {
    ("mmpL5", "I948V"),
    ("mmpL5", "T794I"),
    ("mmpL5", "D767N"),
    ("mtrB", "M517L"),
    ("mtrB", "P18S"),
    ("glpK", "V460A"),
    ("Rv1979c", "D286G"),
}


def _import_cli():
    for cand in CLI_CANDIDATES:
        if cand.exists():
            spec = importlib.util.spec_from_file_location("amr_hunter_cli", cand)
            mod = importlib.util.module_from_spec(spec)
            assert spec and spec.loader
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError(f"Could not locate amr_hunter_cli.py in {CLI_CANDIDATES}")


def _find_model(override: Path | None) -> Path:
    if override is not None:
        return override
    for cand in MODEL_CANDIDATES:
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Could not locate bdq_satdb_6feat_model.json.gz in {MODEL_CANDIDATES}")


def _is_coding_nonsyn(cons: str) -> bool:
    c = str(cons).lower()
    return c in (
        "missense", "nonsense", "frameshift", "inframe_indel",
        "start_lost", "stop_lost", "mnv",
    )


def _is_lof(cons: str) -> bool:
    c = str(cons).lower()
    return c in ("nonsense", "frameshift", "start_lost")


def _normalize_var_for_cli(cons: str, aa_change: str) -> str:
    c = str(cons).lower()
    aa = str(aa_change).strip()
    if c == "mnv":
        return aa if "MNV" in aa else f"{aa}_MNV"
    if c == "inframe_indel":
        return aa if "inframe" in aa.lower() else f"{aa}_inframe"
    if c == "frameshift":
        return aa if "fs" in aa else f"{aa}fs"
    return aa


def run_audit(data_dir: Path, out_dir: Path, model_path: Path | None = None) -> Dict[str, pd.DataFrame]:
    cli = _import_cli()
    bundle = cli.load_bundle(_find_model(model_path))
    out_dir.mkdir(parents=True, exist_ok=True)

    cons_p = data_dir / "prjna1257273_consensus_variants.csv"
    het_p = data_dir / "prjna1257273_minor_heteroresistance.csv"
    cov_p = data_dir / "prjna1257273_locus_coverage.csv"

    cov = pd.read_csv(cov_p)
    if cons_p.exists() and cons_p.stat().st_size > 10:
        cons = pd.read_csv(cons_p)
        if "empty" in cons.columns and len(cons.columns) == 1:
            cons = pd.DataFrame(columns=[
                "run_accession", "sample_accession", "pos", "ref", "alt",
                "qual", "dp", "alt_dp", "af", "gene", "region", "consequence",
                "aa_change", "nt_change", "sample_title", "sample_alias",
            ])
    else:
        cons = pd.DataFrame()

    if het_p.exists() and het_p.stat().st_size > 10:
        het = pd.read_csv(het_p)
        if "empty" in het.columns and len(het.columns) == 1:
            het = pd.DataFrame()
    else:
        het = pd.DataFrame()

    # Universe of isolates from coverage table (covers consensus-WT isolates too!)
    iso_meta = (
        cov[["run_accession", "sample_accession", "sample_title", "sample_alias"]]
        .drop_duplicates(subset=["run_accession"])
        .sort_values("run_accession")
        .reset_index(drop=True)
    )
    n_iso = len(iso_meta)

    # Identify consensus coding variants & compute cohort AF
    if len(cons) > 0:
        cons["region"] = cons["region"].astype(str)
        cons["gene"] = cons["gene"].astype(str)
        cons["consequence"] = cons["consequence"].astype(str)
        cons["aa_change"] = cons["aa_change"].astype(str)
        n_calls_per_run = cons.groupby("run_accession").size().to_dict()
        cds = cons[cons["region"].str.upper() == "CDS"].copy()
        cds["aa_norm"] = [cli.normalize_aa1(x) for x in cds["aa_change"]]
        cds["is_bg_set"] = [1 if (g, a) in BG_SET else 0 for g, a in zip(cds["gene"], cds["aa_norm"])]
        af_df = (
            cds.groupby(["gene", "pos", "ref", "alt"])["run_accession"]
            .nunique()
            .reset_index(name="n_carriers")
        )
        af_df["cohort_af"] = af_df["n_carriers"] / max(n_iso, 1)
        cds = cds.merge(af_df, on=["gene", "pos", "ref", "alt"], how="left")
        cds["is_rare_nonsyn"] = (
            cds["consequence"].map(_is_coding_nonsyn)
            & (cds["is_bg_set"] == 0)
            & (cds["cohort_af"] < 0.05)
        ).astype(int)
        cds["is_rare_lof"] = (
            (cds["is_rare_nonsyn"] == 1) & cds["consequence"].map(_is_lof)
        ).astype(int)
    else:
        n_calls_per_run = {}
        cds = pd.DataFrame(columns=[
            "run_accession", "gene", "pos", "ref", "alt", "consequence",
            "aa_change", "aa_norm", "is_bg_set", "cohort_af", "is_rare_nonsyn", "is_rare_lof",
        ])

    # Identify clean runs (<=50 total consensus calls across 10 loci) FIRST so Block A aligns 100% with Blocks B1/C/D
    if len(cons) > 0:
        n_calls_per_run = cons.groupby("run_accession").size().to_dict()
    else:
        n_calls_per_run = {}
    clean_runs = set(r for r in iso_meta["run_accession"] if n_calls_per_run.get(r, 0) <= 50)
    n_clean = len(clean_runs)

    # 1. 10-locus rare coding prevalence strictly on CLEAN genomes (excluding >50-call outliers/contamination)
    prev_rows = []
    for g in TEN_GENES:
        sub = cds[(cds["gene"] == g) & (cds["is_rare_nonsyn"] == 1) & (cds["run_accession"].isin(clean_runs))]
        sub_lof = sub[sub["is_rare_lof"] == 1]
        n_rare = int(sub["run_accession"].nunique())
        n_lof = int(sub_lof["run_accession"].nunique())
        prev_rows.append({
            "gene": g,
            "n_clean_isolates": n_clean,
            "rare_coding_carriers": n_rare,
            "rare_coding_pct": round(100.0 * n_rare / max(n_clean, 1), 2),
            "rare_lof_carriers": n_lof,
            "rare_missense_other_carriers": n_rare - n_lof,
        })
    prev_df = pd.DataFrame(prev_rows).sort_values("rare_coding_pct", ascending=False).reset_index(drop=True)
    prev_df.to_csv(out_dir / "prjna1257273_raw_wgs_10locus_prevalence.csv", index=False)

    # 2. Per-isolate AMR-Hunter scoring vs trivial baseline & double-mutant audit
    rare_by_run: Dict[str, List[Tuple[str, str, str, str]]] = {}
    if len(cds) > 0:
        for r in cds[cds["is_rare_nonsyn"] == 1].itertuples(index=False):
            v_cli = _normalize_var_for_cli(r.consequence, r.aa_change)
            rare_by_run.setdefault(r.run_accession, []).append((r.gene, v_cli, r.consequence, r.aa_change))

    score_rows = []
    consensus_wt_5core = set()
    for m in iso_meta.itertuples(index=False):
        run_acc = m.run_accession
        items = rare_by_run.get(run_acc, [])
        core5_items = [(g, v_cli) for g, v_cli, _, _ in items if g in CORE_5]
        core3_items = [(g, v_cli) for g, v_cli, _, _ in items if g in CORE_3]
        efflux_items = [(g, v_cli) for g, v_cli, _, _ in items if g in ("mmpL5", "mmpS5")]
        rv0678_items = [(g, v_cli) for g, v_cli, _, _ in items if g == "Rv0678"]
        if not core5_items:
            consensus_wt_5core.add(run_acc)

        pred = cli.predict_isolate(core5_items, bundle, sample_id=run_acc)
        n_total_calls = int(n_calls_per_run.get(run_acc, 0))
        is_outlier = int(n_total_calls > 50)
        is_double_any = int(len(rv0678_items) > 0 and len(efflux_items) > 0)
        efflux_lof_items = [(g, v_cli) for g, v_cli, csq, _ in items if g in ("mmpL5", "mmpS5") and _is_lof(csq)]
        is_double_lof = int(len(rv0678_items) > 0 and len(efflux_lof_items) > 0)
        trivial_any_core3 = int(len(core3_items) > 0)
        drive_muts = ";".join(f"{g}:{aa}" for g, _, _, aa in items if g in CORE_5)

        score_rows.append({
            "run_accession": run_acc,
            "sample_accession": m.sample_accession,
            "sample_title": m.sample_title,
            "sample_alias": m.sample_alias,
            "n_total_10locus_calls": n_total_calls,
            "is_outlier_gt50_calls": is_outlier,
            "predicted_log2_mic": pred["predicted_log2_mic"],
            "predicted_mic_ug_ml": pred["predicted_mic_ug_ml"],
            "risk_tier": pred["risk_tier"],
            "trivial_any_core3_nonsyn": trivial_any_core3,
            "is_double_mutant_rv0678_efflux_anycoding": is_double_any,
            "is_double_mutant_rv0678_efflux_lof": is_double_lof,
            "unmodeled_variants": pred["unmodeled_variants"],
            "core5_rare_variants": drive_muts,
        })
    score_df = pd.DataFrame(score_rows)
    score_df.to_csv(out_dir / "prjna1257273_raw_wgs_per_isolate_scores.csv", index=False)

    # 3. Sub-consensus minor-allele heteroresistance audit (cleanly separating coding 5%-50%, BAQ-missed >50%, and upstream/artifact)
    if len(het) > 0:
        het_df = het.copy()
        het_df["is_consensus_wt_5core"] = het_df["run_accession"].isin(consensus_wt_5core).astype(int)
        het_df["is_outlier_gt50_calls"] = het_df["run_accession"].map(
            lambda x: int(n_calls_per_run.get(x, 0) > 50)
        )
        def _cat_het(row) -> str:
            if row["is_outlier_gt50_calls"] == 1:
                return "outlier_gt50_calls"
            if row["is_consensus_wt_5core"] == 0:
                return "non_wt_consensus"
            if str(row["region"]).upper() != "CDS":
                return "upstream_noncoding_or_clustered_artifact"
            if row["af"] >= 0.50:
                return "dominant_missed_by_baq_gt50"
            if row["gene"] == "Rv0678" and 0.05 <= row["af"] < 0.50:
                return "coding_Rv0678_subconsensus_5to50"
            return "other_coding_minor_allele"
        het_df["audit_category"] = het_df.apply(_cat_het, axis=1)
        het_df = het_df.sort_values(["audit_category", "af"], ascending=[True, False])
    else:
        het_df = pd.DataFrame(columns=[
            "run_accession", "sample_accession", "pos", "ref", "alt", "dp", "alt_dp", "af",
            "gene", "region", "consequence", "aa_change", "nt_change",
            "is_consensus_wt_5core", "is_outlier_gt50_calls", "audit_category",
        ])
    het_df.to_csv(out_dir / "prjna1257273_raw_wgs_heteroresistance_audit.csv", index=False)

    # 4. Large-deletion / low-coverage audit (distinguishing true whole-gene deletion vs low-depth dip)
    med_dp_by_run = cov.groupby("run_accession")["mean_depth"].median().to_dict()
    cov_flagged = cov.copy()
    cov_flagged["isolate_median_depth"] = cov_flagged["run_accession"].map(med_dp_by_run)
    cov_flagged["low_coverage_or_deletion_flag"] = (
        ((cov_flagged["pct_ge10x"] < 90.0) | (cov_flagged["zero_cov_bp"] >= 50))
        & (cov_flagged["isolate_median_depth"] >= 20.0)
    ).astype(int)
    cov_flagged["whole_gene_deletion"] = (
        (cov_flagged["zero_cov_bp"] >= 200)
        & (cov_flagged["pct_ge10x"] < 50.0)
        & (cov_flagged["isolate_median_depth"] >= 20.0)
    ).astype(int)
    cov_flagged = cov_flagged.sort_values(["whole_gene_deletion", "low_coverage_or_deletion_flag", "pct_ge10x"], ascending=[False, False, True])
    cov_flagged.to_csv(out_dir / "prjna1257273_raw_wgs_deletion_coverage_audit.csv", index=False)

    # Explicit YA* ID overlap check against CRyPTIC site.10 (zero sample leakage verification)
    cryp_path = out_dir / "cryptic_gene_burden_matrix.csv"
    if cryp_path.exists():
        cdf = pd.read_csv(cryp_path, usecols=["unique_id"])
        cryp_ya = set(cdf["unique_id"].astype(str).str.extract(r"(YA\d+)", expand=False).dropna())
        sa_ya = set(iso_meta["sample_alias"].astype(str).str.extract(r"(YA\d+)", expand=False).dropna()) | set(
            iso_meta["sample_title"].astype(str).str.extract(r"(YA\d+)", expand=False).dropna()
        )
        print(f"CRyPTIC site.10 YA* overlap check: |CRyPTIC YA|={len(cryp_ya)}, |PRJNA1257273 YA|={len(sa_ya)}, EXACT OVERLAP={len(cryp_ya & sa_ya)}")

    # Print crisp summary report
    print(f"=== PRJNA1257273 RAW WGS AUDIT SUMMARY (n = {n_iso} runs) ===")
    n_out = int(score_df["is_outlier_gt50_calls"].sum())
    print(f"Outlier (>50 consensus calls across 10 loci): {n_out}")
    for label, sub in [("ALL isolates", score_df), ("CLEAN (<=50 calls)", score_df[score_df["is_outlier_gt50_calls"] == 0])]:
        n = len(sub)
        if n == 0:
            continue
        hc = int((sub["risk_tier"] == "High_confidence_R").sum())
        gz = int((sub["risk_tier"] == "Gray_zone_alert").sum())
        ind = int((sub["risk_tier"] == "Indeterminate_Unmodeled").sum())
        ps = int((sub["risk_tier"] == "Predicted_S").sum())
        triv = int(sub["trivial_any_core3_nonsyn"].sum())
        dbl = int(sub["is_double_mutant_rv0678_efflux_anycoding"].sum())
        dbl_lof = int(sub["is_double_mutant_rv0678_efflux_lof"].sum())
        print(
            f"  [{label:18s}] n={n:3d} | HighConf_R={hc:3d} ({100*hc/n:.2f}%) | "
            f"GrayZone={gz:3d} ({100*gz/n:.2f}%) | Indet={ind:2d} | Pred_S={ps:3d} ({100*ps/n:.2f}%) | "
            f"Trivial_Core3={triv:3d} ({100*triv/n:.2f}%) | DoubleMut_AnyCoding={dbl} | DoubleMut_LoF={dbl_lof}"
        )
    print(f"Heteroresistance rows (1%-80% AF): {len(het_df)} "
          f"(coding Rv0678 5%-50%: {int((het_df['audit_category']=='coding_Rv0678_subconsensus_5to50').sum()) if len(het_df) else 0} | "
          f"dominant BAQ-missed >50%: {int((het_df['audit_category']=='dominant_missed_by_baq_gt50').sum()) if len(het_df) else 0})")
    print(f"Coverage flags: whole_gene_deletion={int(cov_flagged['whole_gene_deletion'].sum())}, low_coverage_or_deletion_flag={int(cov_flagged['low_coverage_or_deletion_flag'].sum())}")
    dbl_df = score_df[score_df["is_double_mutant_rv0678_efflux_anycoding"] == 1]
    if len(dbl_df) > 0:
        print("Double-mutant isolates (Rv0678 + mmpL5/mmpS5):")
        print(dbl_df[["run_accession", "sample_alias", "risk_tier", "predicted_log2_mic", "core5_rare_variants"]].to_string(index=False))

    return {"prevalence": prev_df, "scores": score_df, "hetero": het_df, "coverage": cov_flagged}


def _selftest() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        data_d = tdir / "in"
        out_d = tdir / "out"
        data_d.mkdir()
        runs = ["R_WT", "R_R94L", "R_DBL", "R_MNV", "R_DEL"] + [f"R_BG_{i:02d}" for i in range(25)]
        cov_rows = []
        for r in runs:
            for g in TEN_GENES:
                is_del = (r == "R_DEL" and g == "Rv0678")
                cov_rows.append({
                    "run_accession": r, "sample_accession": f"S_{r}",
                    "sample_title": r, "sample_alias": r, "gene": g,
                    "mean_depth": 1.0 if is_del else 85.0,
                    "pct_ge10x": 5.0 if is_del else 100.0,
                    "zero_cov_bp": 450 if is_del else 0,
                })
        pd.DataFrame(cov_rows).to_csv(data_d / "prjna1257273_locus_coverage.csv", index=False)

        cons_rows = [
            # Lineage SNP on WT (must be ignored)
            {"run_accession": "R_WT", "sample_accession": "S_R_WT", "pos": 775639, "ref": "T", "alt": "C",
             "qual": 200, "dp": 80, "alt_dp": 80, "af": 1.0, "gene": "mmpL5", "region": "CDS",
             "consequence": "missense", "aa_change": "I948V", "nt_change": "c.2842A>G", "sample_title": "R_WT", "sample_alias": "R_WT"},
            # Rv0678 R94L
            {"run_accession": "R_R94L", "sample_accession": "S_R_R94L", "pos": 779270, "ref": "G", "alt": "T",
             "qual": 200, "dp": 80, "alt_dp": 80, "af": 1.0, "gene": "Rv0678", "region": "CDS",
             "consequence": "missense", "aa_change": "R94L", "nt_change": "c.281G>T", "sample_title": "R_R94L", "sample_alias": "R_R94L"},
            # Double mutant Rv0678 Asp47fs + mmpL5 Trp200*
            {"run_accession": "R_DBL", "sample_accession": "S_R_DBL", "pos": 779130, "ref": "T", "alt": "TC",
             "qual": 200, "dp": 80, "alt_dp": 80, "af": 1.0, "gene": "Rv0678", "region": "CDS",
             "consequence": "frameshift", "aa_change": "p.47fs", "nt_change": "c.141dup", "sample_title": "R_DBL", "sample_alias": "R_DBL"},
            {"run_accession": "R_DBL", "sample_accession": "S_R_DBL", "pos": 777880, "ref": "C", "alt": "T",
             "qual": 200, "dp": 80, "alt_dp": 80, "af": 1.0, "gene": "mmpL5", "region": "CDS",
             "consequence": "nonsense", "aa_change": "W200*", "nt_change": "c.599G>A", "sample_title": "R_DBL", "sample_alias": "R_DBL"},
            # Unmodeled atpE MNV
            {"run_accession": "R_MNV", "sample_accession": "S_R_MNV", "pos": 1461232, "ref": "GC", "alt": "CT",
             "qual": 200, "dp": 80, "alt_dp": 80, "af": 1.0, "gene": "atpE", "region": "CDS",
             "consequence": "mnv", "aa_change": "MNV_codon63", "nt_change": "c.187GC>CT", "sample_title": "R_MNV", "sample_alias": "R_MNV"},
        ]
        pd.DataFrame(cons_rows).to_csv(data_d / "prjna1257273_consensus_variants.csv", index=False)

        het_rows = [
            {"run_accession": "R_WT", "sample_accession": "S_R_WT", "pos": 779299, "ref": "G", "alt": "A",
             "dp": 90, "alt_dp": 12, "af": 0.1333, "gene": "Rv0678", "region": "CDS",
             "consequence": "missense", "aa_change": "E104K", "nt_change": "c.310G>A",
             "sample_title": "R_WT", "sample_alias": "R_WT"},
        ]
        pd.DataFrame(het_rows).to_csv(data_d / "prjna1257273_minor_heteroresistance.csv", index=False)

        res = run_audit(data_d, out_d)
        sc = res["scores"].set_index("run_accession")
        assert sc.loc["R_WT", "risk_tier"] == "Predicted_S", sc.loc["R_WT"].to_dict()
        assert sc.loc["R_R94L", "risk_tier"] in ("High_confidence_R", "Gray_zone_alert"), sc.loc["R_R94L"].to_dict()
        assert sc.loc["R_DBL", "is_double_mutant_rv0678_efflux_anycoding"] == 1
        assert sc.loc["R_DBL", "is_double_mutant_rv0678_efflux_lof"] == 1
        assert sc.loc["R_DBL", "risk_tier"] == "Predicted_S", sc.loc["R_DBL"].to_dict()
        assert sc.loc["R_MNV", "risk_tier"] == "Indeterminate_Unmodeled", sc.loc["R_MNV"].to_dict()
        assert int(res["coverage"]["whole_gene_deletion"].sum()) == 1
        assert int(res["coverage"]["low_coverage_or_deletion_flag"].sum()) == 1
        assert int(res["hetero"]["is_consensus_wt_5core"].sum()) == 1
        print("SELFTEST PASSED: all 6 synthetic assertions verified!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit raw PRJNA1257273 WGS outputs with locked 6-feature AMR-Hunter CLI")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
        return
    run_audit(args.data_dir, args.out_dir, args.model)


if __name__ == "__main__":
    main()
