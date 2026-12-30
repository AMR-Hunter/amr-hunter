"""Merged Step 3: Fair, Matched-Denominator Comparator Benchmark on CRyPTIC (n = 8,375 common & n = 8,535 full).

Fixes Reviewer 1 Major #8 & #9:
  - Properly implements WHO Catalogue v2 WITH generic LoF rules (Rv0678/pepQ frameshift/nonsense/start-loss).
  - Evaluates all comparators (WHO v2 exact, WHO v2 + generic LoF, TB-Profiler v6.7.0 who_v2+,
    and Zero-Leakage AMR-Hunter LOSO Red / Red+Yellow) on the EXACT SAME denominator (n = 8,375
    isolates where TB-Profiler succeeded) as well as full n = 8,535.
  - Reports exact Wilson 95% CIs and two-sided exact McNemar p-values.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results" / "tables"
LOSO_PATH = RES_DIR / "merged_zero_leakage_loso_predictions.csv"
COMMON_PATH = ROOT / "data" / "public" / "cryptic_common_sample_per_isolate_calls.csv"
TBP_V7_PATH = ROOT / "data" / "public" / "bdq_calls_v7_who_v3.csv"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def exact_mcnemar(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> Tuple[int, int, float]:
    aa = a[mask]
    bb = b[mask]
    n10 = int(((aa == 1) & (bb == 0)).sum())
    n01 = int(((aa == 0) & (bb == 1)).sum())
    if n10 + n01 == 0:
        return n10, n01, 1.0
    p = float(stats.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue)
    return n10, n01, p


def summarize(cohort: str, name: str, pred: np.ndarray, y: np.ndarray) -> Dict[str, object]:
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    n_r = tp + fn
    n_s = tn + fp
    rec = tp / max(n_r, 1)
    spec = tn / max(n_s, 1)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)
    r_lo, r_hi = wilson_ci(tp, n_r)
    s_lo, s_hi = wilson_ci(tn, n_s)
    p_lo, p_hi = wilson_ci(tp, tp + fp)
    return {
        "cohort": cohort,
        "method": name,
        "N": len(y),
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Sensitivity": rec, "Sens_CI95": f"{r_lo:.3f}-{r_hi:.3f}",
        "Specificity": spec, "Spec_CI95": f"{s_lo:.4f}-{s_hi:.4f}",
        "PPV": ppv, "PPV_CI95": f"{p_lo:.3f}-{p_hi:.3f}",
        "NPV": npv,
    }


def main() -> None:
    loso = pd.read_csv(LOSO_PATH, low_memory=False)
    comm = pd.read_csv(COMMON_PATH, low_memory=False)
    v7 = pd.read_csv(TBP_V7_PATH, low_memory=False)
    m = loso.merge(comm[["unique_id", "tbp_call", "catalogue_call"]], on="unique_id", how="left")
    m = m.merge(v7[["id", "tbprofiler_v7_bdq"]], left_on="unique_id", right_on="id", how="left")

    # Matched denominator: isolates present in cryptic_common_sample_per_isolate_calls.csv (n = 8,375 where TB-Profiler ran)
    comm_ids = set(comm["unique_id"])
    m["tbp_ran"] = m["unique_id"].isin(comm_ids).astype(int)
    m["tbp_is_R"] = (m["tbp_call"].fillna("") == "R").astype(int)
    m["tbp_v7_is_R"] = (m["tbprofiler_v7_bdq"].fillna("") == "R").astype(int)
    m["tbp_v7_is_RW"] = m["tbprofiler_v7_bdq"].fillna("").isin(["R", "W"]).astype(int)
    m_common = m[m["tbp_ran"] == 1].copy()
    print(f"Full CRyPTIC N={len(m)} (R={m['y_R'].sum()}) | Matched TB-Profiler N={len(m_common)} (R={m_common['y_R'].sum()}, missing={len(m)-len(m_common)})")

    rows: List[Dict[str, object]] = []
    for cohort_name, sub in [("Matched_n8375", m_common), ("Full_n8535", m)]:
        y = sub["y_R"].values
        who_exact = sub["has_WHO_exact_R"].values
        who_lof = sub["has_WHO_v2_with_LoF_R"].values
        amr_red = sub["pred_RED_loso"].values
        amr_ry = sub["pred_RY_loso"].values

        rows.append(summarize(cohort_name, "WHO_v2_Exact_Only", who_exact, y))
        rows.append(summarize(cohort_name, "WHO_v2_Plus_Generic_LoF", who_lof, y))
        if cohort_name == "Matched_n8375":
            rows.append(summarize(cohort_name, "TB_Profiler_v6.7.0_who_v2+", sub["tbp_is_R"].values, y))
            rows.append(summarize(cohort_name, "TB_Profiler_v7.0.1_who_v3", sub["tbp_v7_is_R"].values, y))
        rows.append(summarize(cohort_name, "AMR_Hunter_ZeroLeak_LOSO_HighConf_R", amr_red, y))
        rows.append(summarize(cohort_name, "AMR_Hunter_ZeroLeak_LOSO_R_and_GrayZone", amr_ry, y))
        # Clinical Hybrid Triage: static catalogue safety net OR AMR-Hunter zero-shot rescue!
        rows.append(summarize(cohort_name, "Hybrid_WHO_v2_LoF_plus_AMR_Hunter_RY", np.maximum(who_lof, amr_ry), y))
        if cohort_name == "Matched_n8375":
            tbp_v7 = sub["tbp_v7_is_R"].values
            rows.append(summarize(cohort_name, "Hybrid_TB_Profiler_v7_plus_AMR_Hunter_RY", np.maximum(tbp_v7, amr_ry), y))

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RES_DIR / "merged_fair_comparator_benchmark.csv", index=False)
    print("\n=== FAIR MATCHED-DENOMINATOR COMPARATOR BENCHMARK ===")
    print(res_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Pairwise exact McNemar tests on Matched n=8,375
    y = m_common["y_R"].values
    r_mask = y == 1
    s_mask = y == 0
    methods = {
        "WHO_v2_LoF": m_common["has_WHO_v2_with_LoF_R"].values,
        "TB_Profiler_v6.7": m_common["tbp_is_R"].values,
        "TB_Profiler_v7.0_WHOv3": m_common["tbp_v7_is_R"].values,
        "AMR_RED": m_common["pred_RED_loso"].values,
        "AMR_RY": m_common["pred_RY_loso"].values,
        "Hybrid_WHO_AMR": np.maximum(m_common["has_WHO_v2_with_LoF_R"].values, m_common["pred_RY_loso"].values),
        "Hybrid_TBPv7_AMR": np.maximum(m_common["tbp_v7_is_R"].values, m_common["pred_RY_loso"].values),
    }
    print("\n=== Exact Two-Sided McNemar Tests on Matched n=8,375 ===")
    mcn_rows = []
    for a_name, b_name in [
        ("AMR_RED", "WHO_v2_LoF"),
        ("AMR_RY", "WHO_v2_LoF"),
        ("AMR_RED", "TB_Profiler_v6.7"),
        ("AMR_RY", "TB_Profiler_v6.7"),
        ("AMR_RED", "TB_Profiler_v7.0_WHOv3"),
        ("AMR_RY", "TB_Profiler_v7.0_WHOv3"),
        ("Hybrid_WHO_AMR", "WHO_v2_LoF"),
        ("Hybrid_TBPv7_AMR", "TB_Profiler_v7.0_WHOv3"),
        ("TB_Profiler_v7.0_WHOv3", "TB_Profiler_v6.7"),
        ("TB_Profiler_v6.7", "WHO_v2_LoF"),
    ]:
        s10, s01, p_sens = exact_mcnemar(methods[a_name], methods[b_name], r_mask)
        f10, f01, p_spec = exact_mcnemar(methods[a_name], methods[b_name], s_mask)
        mcn_rows.append({
            "Method_A": a_name, "Method_B": b_name,
            "Sens_A_only": s10, "Sens_B_only": s01, "McNemar_Sens_p": p_sens,
            "FP_A_only": f10, "FP_B_only": f01, "McNemar_Spec_p": p_spec,
        })
    mcn_df = pd.DataFrame(mcn_rows)
    mcn_df.to_csv(RES_DIR / "merged_fair_comparator_mcnemar.csv", index=False)
    print(mcn_df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # Exact marginal PPV of Hybrid Triage additions (isolates flagged ONLY by AMR-Hunter!)
    print("\n=== Hybrid Triage Incremental Marginal PPV (AMR-Hunter-ONLY additions) ===")
    for label, base_col in [
        ("Added_over_WHO_v2_LoF", "has_WHO_v2_with_LoF_R"),
        ("Added_over_TB_Profiler_v7.0.1", "tbp_v7_is_R"),
    ]:
        add_mask = (m_common["pred_RY_loso"].values == 1) & (m_common[base_col].values == 0)
        n_add = int(add_mask.sum())
        tp_add = int((add_mask & (y == 1)).sum())
        fp_add = int((add_mask & (y == 0)).sum())
        ppv_add = 100.0 * tp_add / max(n_add, 1)
        print(f"  {label:32s}: {tp_add} TP / {fp_add} FP (n={n_add}, marginal PPV = {ppv_add:.2f}%)")


if __name__ == "__main__":
    main()
