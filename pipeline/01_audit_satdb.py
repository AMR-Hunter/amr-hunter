"""Merged Step 1: Audit and deduplicate BDQ-SatDB (amr_hunter_db_final.db).
Exports exact, reproducible per-gene variant counts (CDS vs Regulatory, Evo 2 coverage, Boltz-2 coverage)
for the unified AMR-Hunter manuscript.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "public" / "amr_hunter_db_final.db"
RES_DIR = ROOT / "results" / "tables"
RES_DIR.mkdir(parents=True, exist_ok=True)

TARGET_GENES = [
    "atpE", "Rv0678", "pepQ", "mmpS5", "mmpL5",
    "mtrA", "mtrB", "lpqB", "Rv1979c", "glpK",
]


def main() -> None:
    conn = sqlite3.connect(DB_PATH)
    genes_df = pd.read_sql("SELECT * FROM genes", conn)
    print("=== Genes Table ===")
    print(genes_df.to_string(index=False))

    q = """
    SELECT g.name AS gene,
           COUNT(DISTINCT CASE WHEN m.region_type='CDS' THEN m.pos || '|' || m.ref || '|' || m.alt END) AS unique_cds_variants,
           COUNT(DISTINCT CASE WHEN g.name='Rv0678' AND m.region_type='REGULATORY' THEN m.pos || '|' || m.ref || '|' || m.alt END) AS modeled_reg_variants,
           COUNT(DISTINCT CASE WHEN m.region_type='CDS' AND m.evo_delta IS NOT NULL THEN m.pos || '|' || m.ref || '|' || m.alt END) AS cds_evo_scored,
           COUNT(DISTINCT CASE WHEN g.name='Rv0678' AND m.region_type='REGULATORY' AND m.evo_delta IS NOT NULL THEN m.pos || '|' || m.ref || '|' || m.alt END) AS reg_evo_scored,
           COUNT(DISTINCT CASE WHEN m.region_type='CDS' AND m.boltz_ptm IS NOT NULL THEN m.pos || '|' || m.ref || '|' || m.alt END) AS cds_boltz_scored,
           COUNT(DISTINCT CASE WHEN m.region_type='CDS' AND m.status='LOSS_OF_FUNCTION' THEN m.pos || '|' || m.ref || '|' || m.alt END) AS cds_lof_status,
           COUNT(DISTINCT CASE WHEN m.region_type='CDS' AND m.status='LETHAL_SKIP' THEN m.pos || '|' || m.ref || '|' || m.alt END) AS cds_lethal_skip,
           COUNT(DISTINCT CASE WHEN m.region_type='CDS' AND m.status='BOLTZ_READY' THEN m.pos || '|' || m.ref || '|' || m.alt END) AS cds_boltz_pending
    FROM mutations m
    JOIN genes g ON m.gene_id = g.id
    GROUP BY g.id
    ORDER BY g.id
    """
    summary = pd.read_sql(q, conn)
    conn.close()
    summary["core_modeled_variants"] = summary["unique_cds_variants"] + summary["modeled_reg_variants"]

    print("\n=== Per-Gene BDQ-SatDB Audit (All Genes in DB) ===")
    print(summary.to_string(index=False))

    bdq_sum = summary[summary["gene"].isin(TARGET_GENES)].copy()
    print("\n=== 10 BDQ Target Genes Totals ===")
    totals = bdq_sum.drop(columns=["gene"]).sum()
    for k, v in totals.items():
        print(f"  {k:26s}: {int(v):,}")

    bdq_sum.to_csv(RES_DIR / "merged_satdb_per_gene_audit.csv", index=False)
    print(f"\nSaved -> {RES_DIR / 'merged_satdb_per_gene_audit.csv'}")


if __name__ == "__main__":
    main()
