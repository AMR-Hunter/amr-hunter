"""Export compact GPU-free AMR-Hunter v1.0.0 lookup bundle (bdq_satdb_6feat_model.json.gz)
combining Dual-LM (Evo 2 /15 + phenotype-blind p99-scaled ESM-2 3B) scores for amr_hunter_cli.py.
"""
from __future__ import annotations

import gzip
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "public" / "amr_hunter_db_final.db"
ESM2_PATH = ROOT / "data" / "public" / "esm2_bdq_satdb_scores.csv"
W_PATH = ROOT / "results" / "tables" / "merged_zero_leakage_receipt_weights.csv"

OUT_PATHS = [
    ROOT / "data" / "bdq_satdb_6feat_model.json.gz",
    ROOT / "data" / "bdq_satdb_6feat_model.json.gz",
]

# Exact H37Rv (NC_000962.3) CDS coordinates & strand verified directly against clinical WGS annotations
H37RV_LOCI = {
    "Rv0678": {"locus_tag": "Rv0678", "start": 778990, "end": 779487, "strand": "+", "essential": False},
    "atpE":   {"locus_tag": "Rv1305", "start": 1461045, "end": 1461290, "strand": "+", "essential": True},
    "pepQ":   {"locus_tag": "Rv2535c", "start": 2859300, "end": 2860418, "strand": "-", "essential": False},
    "mmpS5":  {"locus_tag": "Rv0677c", "start": 778477, "end": 778905, "strand": "-", "essential": False},
    "mmpL5":  {"locus_tag": "Rv0676c", "start": 775586, "end": 778480, "strand": "-", "essential": False},
}

LINEAGE_EXCLUDED = {
    "mmpL5": ["I948V", "T794I", "D767N"],
}


def main() -> None:
    conn = sqlite3.connect(DB_PATH)
    genes = pd.read_sql(
        "SELECT id, name FROM genes WHERE name IN ('Rv0678','atpE','pepQ','mmpL5','mmpS5')",
        conn,
    )
    muts = pd.read_sql(
        """
        SELECT g.name AS gene, m.pos, m.ref, m.alt, m.aa_change, m.evo_delta
        FROM mutations m JOIN genes g ON m.gene_id = g.id
        WHERE g.name IN ('Rv0678','atpE','pepQ','mmpL5','mmpS5')
          AND m.aa_change IS NOT NULL AND m.aa_change != ''
          AND m.evo_delta IS NOT NULL
        """,
        conn,
    )
    for r in genes.itertuples(index=False):
        g = str(r.name)
        expected_len = H37RV_LOCI[g]["end"] - H37RV_LOCI[g]["start"] + 1
        all_pos = pd.read_sql(
            "SELECT DISTINCT pos, ref FROM mutations WHERE gene_id = ? AND region_type = 'CDS' AND pos >= 1 AND pos <= ?",
            conn,
            params=(int(r.id), expected_len),
        )
        arr = [""] * expected_len
        for pr in all_pos.itertuples(index=False):
            p1 = int(pr.pos) - 1
            b = str(pr.ref).upper()
            if arr[p1] == "":
                arr[p1] = b
            else:
                assert arr[p1] == b, f"{g} conflicting ref at CDS pos {pr.pos}: {arr[p1]} vs {b}"
        assert all(len(c) == 1 for c in arr), f"{g} missing CDS bases: {sum(c=='' for c in arr)}"
        seq = "".join(arr)
        assert seq[:3] in ("ATG", "GTG", "TTG"), f"{g} invalid start codon: {seq[:3]}"
        assert seq[-3:] in ("TAA", "TAG", "TGA"), f"{g} invalid stop codon: {seq[-3:]}"
        H37RV_LOCI[g]["cds_dna"] = seq
        print(f"  Verified {g:6s} CDS: {len(seq)} bp, start={seq[:3]}, stop={seq[-3:]}")
    conn.close()

    # Evo 2 AA1 -> disruption score (clip(-evo_delta, 0, 15)/15)
    agg = muts.groupby(["gene", "aa_change"], as_index=False)["evo_delta"].min()
    aa_evo: dict[str, dict[str, float]] = {}
    for g, sub in agg.groupby("gene"):
        aa_evo[str(g)] = {
            str(r.aa_change): round(float(np.clip(-float(r.evo_delta), 0.0, 15.0) / 15.0), 6)
            for r in sub.itertuples(index=False)
        }

    # ESM-2 3B AA1 -> phenotype-blind BDQ-SatDB p99-scaled disruption score (natively covers MNVs!)
    esm_df = pd.read_csv(ESM2_PATH)
    esm_p99_3b = float(np.quantile(np.clip(-esm_df["esm2_3b_llr"].dropna().values, 0.0, None), 0.99))
    esm_sub = esm_df[esm_df["gene"].isin(H37RV_LOCI.keys()) & esm_df["esm2_3b_llr"].notna()]
    aa_esm3b: dict[str, dict[str, float]] = {}
    for g, sub in esm_sub.groupby("gene"):
        aa_esm3b[str(g)] = {
            str(r.aa_change): round(float(np.clip(-float(r.esm2_3b_llr), 0.0, esm_p99_3b) / esm_p99_3b), 6)
            for r in sub.itertuples(index=False)
        }

    # Dual-LM mean ensemble (mean of whichever models cover the AA substitution!)
    aa_scores: dict[str, dict[str, float]] = {}
    for g in H37RV_LOCI.keys():
        ev_d = aa_evo.get(g, {})
        es_d = aa_esm3b.get(g, {})
        keys = sorted(set(ev_d.keys()) | set(es_d.keys()))
        merged: dict[str, float] = {}
        for k in keys:
            in_ev = k in ev_d
            in_es = k in es_d
            if in_ev and in_es:
                merged[k] = round(0.5 * (ev_d[k] + es_d[k]), 6)
            elif in_ev:
                merged[k] = ev_d[k]
            else:
                merged[k] = es_d[k]
        aa_scores[g] = merged

    wdf = pd.read_csv(W_PATH)
    weights = {str(r.feature): float(r.w_raw_delta_log2_mic) for r in wdf.itertuples(index=False)}
    row0 = wdf.iloc[0]

    q985_col = "q985_gray_zone_cutoff" if "q985_gray_zone_cutoff" in wdf.columns else "q98_gray_zone_cutoff"
    bundle = {
        "model_version": "AMR-Hunter v1.0.0 (Dual-LM: Evo 2 + ESM-2 3B, pepQ LoF-only, bounded LoF-only efflux epistasis)",
        "reference": "Mycobacterium tuberculosis H37Rv (NC_000962.3)",
        "pepq_lof_only": True,
        "epi_mode": "bounded_lof_only",
        "esm2_3b_p99_denom": round(esm_p99_3b, 6),
        "mic_clip_log2": [float(np.log2(0.008)), float(np.log2(4.0))],
        "selected_ridge_alpha": float(row0["selected_ridge_alpha"]),
        "base_wt_log2_mic": float(row0["base_wt_log2_mic"]),
        "q99_high_conf_R_cutoff": float(row0["q99_high_conf_R_cutoff"]),
        "q985_gray_zone_cutoff": float(row0[q985_col]),
        "weights": weights,
        "loci": H37RV_LOCI,
        "lineage_excluded_aa1": LINEAGE_EXCLUDED,
        "aa_scores": aa_scores,
        "aa_scores_esm2_3b_p99": aa_esm3b,
    }

    for out_p in OUT_PATHS:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(out_p, "wt", encoding="utf-8") as fh:
            json.dump(bundle, fh, separators=(",", ":"))
        print(f"Wrote {out_p} ({out_p.stat().st_size / 1024:.1f} KB)")

    print(f"ESM-2 3B p99 denom={esm_p99_3b:.4f} | Dual-LM AA counts:", {k: len(v) for k, v in aa_scores.items()})


if __name__ == "__main__":
    main()
