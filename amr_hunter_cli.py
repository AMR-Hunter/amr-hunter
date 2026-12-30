#!/usr/bin/env python3
"""AMR-Hunter v1.0.0 CLI: GPU-free, stdlib-only bedaquiline (BDQ) resistance & risk-tier predictor
for Mycobacterium tuberculosis H37Rv (NC_000962.3).

Uses the finalized unified 6-feature pure-genetic natural-scale Frisch-Waugh-Lovell (FWL) RidgeCV
model (Dual-LM: Evo 2 + phenotype-blind p99-scaled ESM-2 3B, canonical non-essential LoF,
pepQ LoF-only, bounded LoF-only Rv0678 x mmpS5/mmpL5 efflux epistasis; ZERO lineage covariates
at inference) bundled in `data/bdq_satdb_6feat_model.json.gz`.

Examples:
  python amr_hunter_cli.py --variants "Rv0678:p.Arg94Leu"
  python amr_hunter_cli.py --variants "atpE:p.Ala63Leu"
  python amr_hunter_cli.py --variants "Rv0678:p.Asp47fs,mmpL5:p.Trp200*"
  python amr_hunter_cli.py --vcf sample.vcf.gz --json
  python amr_hunter_cli.py --tsv cohort_variants.tsv --out predictions.tsv
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

AA3_TO_AA1 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
    "Ter": "*", "Stop": "*", "*": "*",
}

TABLE11 = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*", "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V", "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
GENE_ALIASES = {
    "mmpR": "Rv0678", "mmpR5": "Rv0678", "rv0678": "Rv0678",
    "Rv1305": "atpE", "atpe": "atpE",
    "Rv2535c": "pepQ", "pepq": "pepQ",
    "Rv0677c": "mmpS5", "mmps5": "mmpS5",
    "Rv0676c": "mmpL5", "mmpl5": "mmpL5",
}


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def load_bundle(model_path: Path | None = None) -> dict:
    if model_path is None:
        model_path = Path(__file__).resolve().parent / "data" / "bdq_satdb_6feat_model.json.gz"
    with gzip.open(model_path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def canonical_gene(g: str) -> str:
    return GENE_ALIASES.get(g.strip(), g.strip())


def normalize_aa1(aa: str) -> str:
    s = re.sub(r"_MNV$", "", aa.strip())
    if s.startswith("p."):
        s = s[2:]
    m3 = re.fullmatch(r"([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|\*)", s)
    if m3 and m3.group(1) in AA3_TO_AA1 and m3.group(3) in AA3_TO_AA1:
        return f"{AA3_TO_AA1[m3.group(1)]}{m3.group(2)}{AA3_TO_AA1[m3.group(3)]}"
    return s


def parse_vcf(vcf_path: Path, bundle: dict) -> List[Tuple[str, str]]:
    """Translate raw unannotated H37Rv VCF records overlapping the 5 deployed BDQ loci.

    Respects GT field when present (ignores homozygous reference 0/0 and missing ./. calls).
    Groups multiple SNVs within the same codon into a single amino-acid substitution (natively
    scored by ESM-2 3B in AMR-Hunter) or p.codon<N>MNV if unresolvable.
    """
    loci = bundle["loci"]
    opener = gzip.open if str(vcf_path).endswith(".gz") else open
    variants: List[Tuple[str, str]] = []
    snvs_by_codon: Dict[Tuple[str, int], List[Tuple[int, str, str, str]]] = {}
    with opener(vcf_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            if len(parts) >= 10:
                fmt_keys = parts[8].split(":")
                sample_vals = parts[9].split(":")
                if fmt_keys and fmt_keys[0] == "GT" and sample_vals:
                    gt = sample_vals[0]
                    if gt in ("0", "0/0", "0|0", ".", "./.", ".|."):
                        continue
            try:
                pos = int(parts[1])
            except ValueError:
                continue
            ref = parts[3].upper()
            alts = [a.upper() for a in parts[4].split(",") if a and a != "." and a != "*"]
            for alt in alts:
                for gene, info in loci.items():
                    s, e, strand, cds = info["start"], info["end"], info["strand"], info["cds_dna"]
                    if not (s <= pos <= e):
                        continue
                    delta_len = len(alt) - len(ref)
                    if strand == "+":
                        rel0 = pos - s
                        a_seq = alt
                    else:
                        rel0 = (e - pos) - (len(ref) - 1)
                        a_seq = revcomp(alt)
                    if rel0 < 0 or rel0 >= len(cds):
                        continue
                    codon_idx = rel0 // 3
                    if delta_len != 0:
                        tag = "fs" if (abs(delta_len) % 3 != 0) else "inframe_indel"
                        variants.append((gene, f"p.{codon_idx + 1}{tag}"))
                    elif len(ref) == 1 and len(alt) == 1:
                        frame = rel0 % 3
                        wt_codon = cds[codon_idx * 3 : codon_idx * 3 + 3]
                        if len(wt_codon) != 3:
                            continue
                        snvs_by_codon.setdefault((gene, codon_idx), []).append((frame, a_seq, wt_codon, ref))
                    elif len(ref) == len(alt) and rel0 % 3 == 0 and rel0 + len(alt) <= len(cds) and len(alt) <= 3:
                        wt_codon = cds[codon_idx * 3 : codon_idx * 3 + 3]
                        mt_codon = a_seq + wt_codon[len(a_seq) :]
                        wt_aa = TABLE11.get(wt_codon, "X")
                        mt_aa = TABLE11.get(mt_codon, "X")
                        if wt_aa != mt_aa and "X" not in (wt_aa, mt_aa):
                            variants.append((gene, f"{wt_aa}{codon_idx + 1}{mt_aa}_MNV"))
                        else:
                            variants.append((gene, f"p.codon{codon_idx + 1}MNV"))
                    else:
                        variants.append((gene, f"p.codon{codon_idx + 1}MNV"))

    for (gene, codon_idx), items in snvs_by_codon.items():
        wt_codon = items[0][2]
        if len(items) >= 2:
            chars = list(wt_codon)
            for frame, a_seq, _, _ in items:
                chars[frame] = a_seq
            mt_codon = "".join(chars)
            wt_aa = TABLE11.get(wt_codon, "X")
            mt_aa = TABLE11.get(mt_codon, "X")
            if wt_aa != mt_aa and "X" not in (wt_aa, mt_aa):
                variants.append((gene, f"{wt_aa}{codon_idx + 1}{mt_aa}_MNV"))
            else:
                variants.append((gene, f"p.codon{codon_idx + 1}MNV"))
        else:
            frame, a_seq, wt_codon, _ = items[0]
            mt_codon = wt_codon[:frame] + a_seq + wt_codon[frame + 1 :]
            wt_aa = TABLE11.get(wt_codon, "X")
            mt_aa = TABLE11.get(mt_codon, "X")
            aa_pos = codon_idx + 1
            if aa_pos == 1 and wt_codon in ("ATG", "GTG", "TTG") and mt_codon not in ("ATG", "GTG", "TTG"):
                variants.append((gene, f"p.{wt_aa}1{mt_aa}"))
            elif wt_aa != mt_aa:
                variants.append((gene, f"{wt_aa}{aa_pos}{mt_aa}"))
    return variants


def parse_variant_string(var_str: str) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    if not var_str or var_str.strip().upper() in ("WT", "NONE", "-"):
        return out
    for tok in re.split(r"[,;+]+", var_str.strip()):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            g, v = tok.split(":", 1)
        elif " " in tok:
            g, v = tok.split(None, 1)
        else:
            continue
        out.append((canonical_gene(g), v.strip()))
    return out


def predict_isolate(variants: List[Tuple[str, str]], bundle: dict, sample_id: str = "sample") -> dict:
    loci = bundle["loci"]
    w = bundle["weights"]
    base_wt = float(bundle["base_wt_log2_mic"])
    q99 = float(bundle["q99_high_conf_R_cutoff"])
    q_gray = float(bundle.get("q985_gray_zone_cutoff", bundle.get("q98_gray_zone_cutoff")))
    lo_clip, hi_clip = bundle["mic_clip_log2"]
    aa_scores = bundle["aa_scores"]
    aa_esm3b = bundle.get("aa_scores_esm2_3b_p99", {})
    pepq_lof_only = bool(bundle.get("pepq_lof_only", False))
    excluded = {g: set(vs) for g, vs in bundle["lineage_excluded_aa1"].items()}

    rv_key = "Rv0678_rare_dual_lm" if "Rv0678_rare_dual_lm" in w else "Rv0678_rare_disruption"
    at_key = "atpE_rare_dual_lm" if "atpE_rare_dual_lm" in w else "atpE_rare_disruption"
    pq_key = "pepQ_rare_lof" if "pepQ_rare_lof" in w else "pepQ_rare_disruption"
    l5_key = "mmpL5_rare_dual_lm" if "mmpL5_rare_dual_lm" in w else "mmpL5_rare_disruption"
    s5_key = "mmpS5_rare_dual_lm" if "mmpS5_rare_dual_lm" in w else "mmpS5_rare_disruption"
    gene_to_key = {"Rv0678": rv_key, "atpE": at_key, "pepQ": pq_key, "mmpL5": l5_key, "mmpS5": s5_key}

    feats = {k: 0.0 for k in (rv_key, at_key, pq_key, l5_key, s5_key)}
    efflux_lof_flag = {"mmpL5": 0.0, "mmpS5": 0.0}
    ignored_lineage: List[str] = []
    unmodeled: List[str] = []
    details: List[dict] = []

    for gene_raw, raw_v in variants:
        gene = canonical_gene(gene_raw)
        if gene not in loci:
            continue
        v_clean = raw_v.strip()
        if v_clean.startswith(("c.", "Upstream", "upstream")):
            details.append({"gene": gene, "variant": v_clean, "status": "noncoding_not_in_6feat", "disruption": 0.0})
            continue
        aa1 = normalize_aa1(v_clean)
        if aa1 in excluded.get(gene, set()):
            ignored_lineage.append(f"{gene}:{aa1}")
            details.append({"gene": gene, "variant": aa1, "status": "lineage_polymorphism_excluded", "disruption": 0.0})
            continue

        is_start_loss = bool(re.fullmatch(r"[MV]1[A-Z*]", aa1)) and not (gene == "atpE" and aa1 == "M1M")
        is_lof = ("fs" in v_clean or "Stop" in v_clean or "*" in aa1 or is_start_loss)
        is_syn = bool(re.fullmatch(r"([A-Z])\d+\1", aa1))
        is_inframe = any(k in v_clean.lower() for k in ("inframe", "ins", "del", "dup")) and not is_lof
        is_mnv_tag = "MNV" in v_clean

        if is_syn:
            dis = 0.0
            status = "synonymous"
        elif is_lof and not loci[gene]["essential"]:
            dis = 1.0
            status = "canonical_LoF"
            if gene in efflux_lof_flag:
                efflux_lof_flag[gene] = 1.0
        elif is_lof and loci[gene]["essential"]:
            dis = 0.0
            status = "essential_gene_LoF_unmodeled"
            unmodeled.append(f"{gene}:{v_clean}")
        elif is_inframe:
            dis = 0.0
            status = "unmodeled_inframe_indel"
            unmodeled.append(f"{gene}:{v_clean}")
        elif gene == "pepQ" and pepq_lof_only:
            dis = 0.0
            status = "pepQ_missense_excluded"
        elif is_mnv_tag and aa1 in aa_esm3b.get(gene, {}):
            dis = float(aa_esm3b[gene][aa1])
            status = "esm2_3b_mnv_scored"
        elif is_mnv_tag:
            dis = 0.0
            status = "unmodeled_MNV"
            unmodeled.append(f"{gene}:{v_clean}")
        elif aa1 in aa_scores.get(gene, {}):
            dis = float(aa_scores[gene][aa1])
            status = "dual_lm_scored" if aa_esm3b else "evo2_scored"
        else:
            dis = 0.0
            status = "unmodeled_variant"
            unmodeled.append(f"{gene}:{v_clean}")

        fkey = gene_to_key[gene]
        feats[fkey] = max(feats[fkey], dis)
        details.append({"gene": gene, "variant": v_clean, "status": status, "disruption": round(dis, 4)})

    # Bounded clinical-safety LoF-only efflux epistasis (-w_Rv0678 <= w_epi <= 0)
    epi = feats[rv_key] * max(efflux_lof_flag["mmpL5"], efflux_lof_flag["mmpS5"])
    feats["epi_Rv0678_x_efflux"] = epi

    receipt = {k: round(feats[k] * float(w[k]), 6) for k in w}
    raw_pred = base_wt + sum(feats[k] * float(w[k]) for k in w)
    pred_log2 = min(max(raw_pred, lo_clip), hi_clip)

    if pred_log2 > q99:
        tier = "High_confidence_R"
    elif pred_log2 > q_gray:
        tier = "Gray_zone_alert"
    elif unmodeled:
        tier = "Indeterminate_Unmodeled"
    else:
        tier = "Predicted_S"

    cis_note = (
        "Epistatic re-sensitization assumes cis-linkage (same clone); verify absence of mixed infection or heteroresistance."
        if epi > 0.0 else ""
    )
    if feats[at_key] > 0.0 and max(efflux_lof_flag["mmpL5"], efflux_lof_flag["mmpS5"]) > 0.0:
        extra_note = " Co-occurring atpE target mutation detected: mmpL5/mmpS5 LoF may numerically lower score independently of target-site resistance; verify atpE manually."
        cis_note = (cis_note + extra_note).strip()

    return {
        "sample_id": sample_id,
        "predicted_log2_mic": round(pred_log2, 6),
        "relative_risk_score_log2": round(pred_log2, 6),
        "delta_score_above_wt": round(pred_log2 - base_wt, 6),
        "predicted_mic_ug_ml": round(2.0 ** pred_log2, 5),
        "risk_tier": tier,
        "base_wt_log2_mic": round(base_wt, 6),
        "q99_cutoff": round(q99, 6),
        "q985_cutoff": round(q_gray, 6),
        "ignored_lineage_variants": ";".join(ignored_lineage),
        "unmodeled_variants": ";".join(unmodeled),
        "cis_epistasis_note": cis_note,
        "additive_receipt": receipt,
        "variant_details": details,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="AMR-Hunter v1.0.0 GPU-free BDQ resistance & risk-tier CLI (H37Rv)")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--vcf", type=Path, help="Input H37Rv VCF or VCF.GZ file")
    grp.add_argument("--variants", type=str, help='Comma-separated variants, e.g. "Rv0678:p.Arg94Leu,atpE:p.Ala63Leu"')
    grp.add_argument("--tsv", type=Path, help="Batch TSV with columns: sample_id, variants")
    ap.add_argument("--sample-id", type=str, default="sample", help="Sample identifier for --vcf / --variants")
    ap.add_argument("--model", type=Path, default=None, help="Optional path to bdq_satdb_6feat_model.json.gz")
    ap.add_argument("--json", action="store_true", help="Print JSON output")
    ap.add_argument("--out", type=Path, default=None, help="Write TSV output to file")
    args = ap.parse_args()

    bundle = load_bundle(args.model)
    results: List[dict] = []
    if args.vcf:
        vars_list = parse_vcf(args.vcf, bundle)
        results.append(predict_isolate(vars_list, bundle, sample_id=args.sample_id or args.vcf.stem))
    elif args.variants:
        vars_list = parse_variant_string(args.variants)
        results.append(predict_isolate(vars_list, bundle, sample_id=args.sample_id))
    else:
        with args.tsv.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                sid = row.get("sample_id") or row.get("id") or "sample"
                vstr = row.get("variants") or ""
                results.append(predict_isolate(parse_variant_string(vstr), bundle, sample_id=sid))

    if args.out:
        cols = [
            "sample_id", "risk_tier", "relative_risk_score_log2", "delta_score_above_wt",
            "predicted_mic_ug_ml", "ignored_lineage_variants", "unmodeled_variants", "cis_epistasis_note",
        ]
        with args.out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
            writer.writeheader()
            for r in results:
                writer.writerow({k: r[k] for k in cols})
    if args.json or (not args.out and len(results) == 1):
        print(json.dumps(results if len(results) > 1 else results[0], indent=2))
    elif not args.out:
        print("sample_id\trisk_tier\trel_score_log2\tdelta_wt\tpred_mic_ug_ml\tignored_lineage\tunmodeled")
        for r in results:
            print(
                f"{r['sample_id']}\t{r['risk_tier']}\t{r['relative_risk_score_log2']:.6f}\t"
                f"{r['delta_score_above_wt']:+.6f}\t{r['predicted_mic_ug_ml']:.5f}\t"
                f"{r['ignored_lineage_variants']}\t{r['unmodeled_variants']}"
            )


if __name__ == "__main__":
    main()
