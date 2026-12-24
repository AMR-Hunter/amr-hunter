"""End-to-end reproducible pipeline for AMR-Hunter.

Automatically decompresses bundled public databases (.db.gz and .json.gz) on first run,
executes Steps 01-10 (automatically skipping Step 08 if ethics-restricted local WGS inputs
are not placed in data/internal_restricted/), and reproduces all manuscript tables and figures.
"""
from __future__ import annotations

import gzip
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PIPE = ROOT / "pipeline"
PUB = ROOT / "data" / "public"

STEPS = [
    ("01_audit_satdb.py", False),
    ("02_build_gene_burden_matrix.py", False),
    ("03_mine_deconfounded_epistasis.py", False),
    ("04_zero_leakage_mic_engine.py", False),
    ("05_fair_comparator_benchmark.py", False),
    ("06_shenzhen_blind_validation.py", False),
    ("07_error_and_novel_deep_dive.py", False),
    ("08_chinese_wgs_surveillance.py", True),
    ("09_generate_figures.py", False),
    ("10_build_supplementary_tables.py", False),
]


def ensure_decompressed(gz_name: str, target_name: str) -> None:
    target = PUB / target_name
    gz_path = PUB / gz_name
    if not target.exists() and gz_path.exists():
        print(f"Decompressing {gz_name} -> {target_name} ...")
        with gzip.open(gz_path, "rb") as f_in, open(target, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)


def main() -> None:
    ensure_decompressed("amr_hunter_db_final.db.gz", "amr_hunter_db_final.db")
    ensure_decompressed("who_v3_tbprofiler_mutations.json.gz", "who_v3_tbprofiler_mutations.json")

    for script, optional_internal in STEPS:
        path = PIPE / script
        if optional_internal and not (ROOT / "data" / "internal_restricted" / "internal_wgs_qc_deidentified.csv").exists():
            print(f"[SKIP] {script} (ethics-restricted local WGS inputs not included; precomputed de-identified summary tables in results/tables/ will be used for Fig. 5 & Tables S11-S12)")
            continue
        print(f"\n==================== Running {script} ====================")
        res = subprocess.run([sys.executable, str(path)], check=False)
        if res.returncode != 0:
            raise SystemExit(f"Step failed: {script} (exit code {res.returncode})")

    print("\nAll AMR-Hunter pipeline steps completed successfully.")


if __name__ == "__main__":
    main()
