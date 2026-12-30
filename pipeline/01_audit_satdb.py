"""Step 01: Audit and deduplicate BDQ-SatDB (amr_hunter_db_final.db).
Exports exact, strictly conserved molecular-biology consequence counts
(missense, nonsense, start_lost, stop_lost, synonymous) plus Evo 2 and Boltz-2
coverage per locus across the 10 BDQ-associated genes.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "public" / "amr_hunter_db_final.db"
RES_DIR = ROOT / "results" / "tables"
RES_DIR.mkdir(parents=True, exist_ok=True)

TARGET_GENES = [
    "atpE", "Rv0678", "pepQ", "mmpS5", "mmpL5",
    "mtrA", "mtrB", "lpqB", "Rv1979c", "glpK",
]


def classify_snv_consequence(aa: object) -> str:
    if pd.isna(aa) or not str(aa).strip():
        return "other"
    s = str(aa).strip()
    m = re.fullmatch(r"([A-Z*])(\d+)([A-Z*])", s)
    if not m:
        return "other"
    a1, pos, a2 = m.group(1), int(m.group(2)), m.group(3)
    if a1 == a2:
        return "synonymous"
    if pos == 1 and a1 in ("M", "V", "L") and a2 != a1:
        return "start_lost"
    if a1 == "*" and a2 != "*":
        return "stop_lost"
    if a2 == "*":
        return "nonsense"
    return "missense"


def main() -> None:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(
        """
        SELECT g.name AS gene, m.pos, m.ref, m.alt, m.region_type, m.aa_change,
               m.evo_delta, m.boltz_plddt, m.boltz_ptm
        FROM mutations m
        JOIN genes g ON m.gene_id = g.id
        """,
        conn,
    )
    conn.close()

    df = df[df["gene"].isin(TARGET_GENES)].copy()

    # Deduplicate CDS on (gene, pos, ref, alt), preferring rows with Boltz-2 scores
    cds = df[df["region_type"] == "CDS"].copy()
    cds["_has_boltz"] = cds["boltz_plddt"].notna().astype(int)
    cds["_has_evo"] = cds["evo_delta"].notna().astype(int)
    cds_u = (
        cds.sort_values(["_has_boltz", "_has_evo"], ascending=[False, False])
        .drop_duplicates(subset=["gene", "pos", "ref", "alt"])
        .copy()
    )
    cds_u["consequence"] = cds_u["aa_change"].map(classify_snv_consequence)

    # Deduplicate Rv0678 upstream regulatory SNVs on (pos, ref, alt)
    reg = df[(df["gene"] == "Rv0678") & (df["region_type"] == "REGULATORY")].copy()
    reg["_has_evo"] = reg["evo_delta"].notna().astype(int)
    reg_u = (
        reg.sort_values(["_has_evo"], ascending=[False])
        .drop_duplicates(subset=["pos", "ref", "alt"])
        .copy()
    )

    rows = []
    for g in TARGET_GENES:
        gc = cds_u[cds_u["gene"] == g]
        vc = gc["consequence"].value_counts()
        n_ms = int(vc.get("missense", 0))
        n_ns = int(vc.get("nonsense", 0))
        n_sl = int(vc.get("start_lost", 0))
        n_st = int(vc.get("stop_lost", 0))
        n_sy = int(vc.get("synonymous", 0))
        n_ot = int(vc.get("other", 0))
        assert n_ot == 0, f"Unexpected 'other' consequence in {g}: {n_ot}"
        n_cds = len(gc)
        assert n_ms + n_ns + n_sl + n_st + n_sy == n_cds, f"Conservation failure in {g}"

        n_reg = len(reg_u) if g == "Rv0678" else 0
        n_reg_evo = int(reg_u["evo_delta"].notna().sum()) if g == "Rv0678" else 0
        n_cds_evo = int(gc["evo_delta"].notna().sum())
        n_boltz_all = int(gc["boltz_plddt"].notna().sum())
        n_boltz_ms = int(((gc["consequence"] == "missense") & gc["boltz_plddt"].notna()).sum())
        ms_pct = 100.0 * n_boltz_ms / max(n_ms, 1)

        rows.append({
            "gene": g,
            "unique_cds_variants": n_cds,
            "cds_missense": n_ms,
            "cds_nonsense": n_ns,
            "cds_start_lost": n_sl,
            "cds_stop_lost": n_st,
            "cds_synonymous": n_sy,
            "modeled_reg_variants": n_reg,
            "cds_evo_scored": n_cds_evo,
            "reg_evo_scored": n_reg_evo,
            "cds_boltz_scored": n_boltz_all,
            "missense_boltz_scored": n_boltz_ms,
            "missense_boltz_pct": round(ms_pct, 1),
            "core_modeled_variants": n_cds + n_reg,
        })

    bdq_sum = pd.DataFrame(rows)
    print("=== True Molecular-Biology BDQ-SatDB Audit (10 BDQ Loci, Strictly Conserved) ===")
    print(bdq_sum.to_string(index=False))

    print("\n=== Totals ===")
    for col in [
        "unique_cds_variants", "cds_missense", "cds_nonsense", "cds_start_lost",
        "cds_stop_lost", "cds_synonymous", "modeled_reg_variants",
        "cds_evo_scored", "reg_evo_scored", "cds_boltz_scored",
        "missense_boltz_scored", "core_modeled_variants",
    ]:
        print(f"  {col:24s}: {int(bdq_sum[col].sum()):,}")

    bdq_sum.to_csv(RES_DIR / "merged_satdb_per_gene_audit.csv", index=False)
    print(f"\nSaved -> {RES_DIR / 'merged_satdb_per_gene_audit.csv'}")


if __name__ == "__main__":
    main()
