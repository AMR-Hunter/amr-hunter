"""Step 06: AMR-Hunter (Dual-LM: Evo 2 + ESM-2 3B, pepQ LoF-only, bounded LoF-only efflux epistasis)
— Dual-Continent External Validation & Complete Sensitivity Analyses (incl. Trivial Baseline,
Hybrid Triage, Single-LM vs. Dual-LM side-by-side, Native MNV Coverage for atpE A63L,
Shenzhen >=0.5 ug/mL & CFZ Cross-Resistance, and South Africa 35 Unique-Genotype McNemar tests).
"""
from __future__ import annotations

import importlib.util
import json
import re
import sqlite3
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "public" / "amr_hunter_db_final.db"
ESM2_PATH = ROOT / "data" / "public" / "esm2_bdq_satdb_scores.csv"
CRYP_PATH = ROOT / "results" / "tables" / "cryptic_gene_burden_matrix.csv"
WEIGHTS_PATH = ROOT / "results" / "tables" / "merged_zero_leakage_receipt_weights.csv"
SZ_PATH = ROOT / "data" / "external" / "shenzhen_table_s2_99.csv"
SA_PATH = ROOT / "data" / "external" / "ngema2026_table2_428.csv"
WHO_V3_JSON = ROOT / "data" / "public" / "who_v3_tbprofiler_mutations.json"
RES_DIR = ROOT / "results" / "tables"

AA1_TO_AA3 = {
    "A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys",
    "Q": "Gln", "E": "Glu", "G": "Gly", "H": "His", "I": "Ile",
    "L": "Leu", "K": "Lys", "M": "Met", "F": "Phe", "P": "Pro",
    "S": "Ser", "T": "Thr", "W": "Trp", "Y": "Tyr", "V": "Val",
    "*": "Ter",
}
AA3_TO_AA1 = {v: k for k, v in AA1_TO_AA3.items()}

MIC_MIN_LOG2 = float(np.log2(0.008))
MIC_MAX_LOG2 = float(np.log2(4.0))


def load_tbprofiler_v7_bdq_r_set() -> set[tuple[str, str]]:
    with open(WHO_V3_JSON, encoding="utf-8") as fh:
        db = json.load(fh)
    gene_map = {"Rv0678": "Rv0678", "Rv1305": "atpE", "Rv2535c": "pepQ"}
    r_set: set[tuple[str, str]] = set()
    for rv, gname in gene_map.items():
        for mut_key, mut_obj in db.get(rv, {}).items():
            for ann in mut_obj.get("annotations", []):
                if ann.get("type") == "drug_resistance" and ann.get("drug") == "bedaquiline":
                    r_set.add((gname, mut_key))
    return r_set


def to_hgvs_p3(aa: str) -> str:
    s = aa.strip()
    m1 = re.fullmatch(r"([A-Z*])(\d+)([A-Z*])", s)
    if m1 and m1.group(1) in AA1_TO_AA3 and m1.group(3) in AA1_TO_AA3:
        return f"p.{AA1_TO_AA3[m1.group(1)]}{m1.group(2)}{AA1_TO_AA3[m1.group(3)]}"
    m3 = re.fullmatch(r"([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|\*)", s)
    if m3:
        end = "Ter" if m3.group(3) == "*" else m3.group(3)
        return f"p.{m3.group(1)}{m3.group(2)}{end}"
    return s


def to_aa1(aa: str) -> str:
    s = aa.strip()
    m3 = re.fullmatch(r"([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|\*)", s)
    if m3 and m3.group(1) in AA3_TO_AA1:
        end = "*" if m3.group(3) == "*" else AA3_TO_AA1.get(m3.group(3), m3.group(3))
        return f"{AA3_TO_AA1[m3.group(1)]}{m3.group(2)}{end}"
    return s


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def score_6feat(df_in: pd.DataFrame, w6: dict[str, float], base_wt: float) -> np.ndarray:
    """Unified 6-feature pure-genetic model (supports both Dual-LM & single-LM arms)."""
    rv_k = "Rv0678_rare_dual_lm" if "Rv0678_rare_dual_lm" in w6 else "Rv0678_rare_disruption"
    at_k = "atpE_rare_dual_lm" if "atpE_rare_dual_lm" in w6 else "atpE_rare_disruption"
    pq_k = "pepQ_rare_lof" if "pepQ_rare_lof" in w6 else "pepQ_rare_disruption"
    l5_k = "mmpL5_rare_dual_lm" if "mmpL5_rare_dual_lm" in w6 else "mmpL5_rare_disruption"
    s5_k = "mmpS5_rare_dual_lm" if "mmpS5_rare_dual_lm" in w6 else "mmpS5_rare_disruption"

    rv = df_in["Rv0678_rare_disruption"].astype(float).values
    at = df_in["atpE_rare_disruption"].astype(float).values
    pq = df_in["pepQ_rare_lof"].astype(float).values if "pepQ_rare_lof" in w6 else df_in["pepQ_rare_disruption"].astype(float).values
    l5 = df_in["mmpL5_rare_disruption"].astype(float).values
    s5 = df_in["mmpS5_rare_disruption"].astype(float).values if "mmpS5_rare_disruption" in df_in.columns else np.zeros(len(df_in))
    l5_lof = df_in["mmpL5_rare_lof"].astype(float).values if "mmpL5_rare_lof" in df_in.columns else np.zeros(len(df_in))
    s5_lof = df_in["mmpS5_rare_lof"].astype(float).values if "mmpS5_rare_lof" in df_in.columns else np.zeros(len(df_in))
    epi = rv * np.maximum(l5_lof, s5_lof)
    raw = (
        base_wt
        + w6[rv_k] * rv
        + w6[at_k] * at
        + w6[pq_k] * pq
        + w6[l5_k] * l5
        + w6[s5_k] * s5
        + w6["epi_Rv0678_x_efflux"] * epi
    )
    return np.clip(raw, MIC_MIN_LOG2, MIC_MAX_LOG2)


def is_inframe_or_unmodeled(gene: str, aa: str, has_score: bool) -> bool:
    if "fs" in aa or "Stop" in aa or "*" in aa:
        return False
    if re.fullmatch(r"(?:Met|Val|M|V)1[A-Za-z]+", aa):
        return False
    if aa.startswith(("c.", "Upstream")):
        return False
    if "ins" in aa or "del" in aa or "dup" in aa:
        return True
    if gene in ("Rv0678", "atpE", "pepQ", "mmpL5", "mmpS5") and not has_score:
        return True
    return False


def score_variant_tokens(
    muts_raw: str,
    primary_lookup: dict,
    who_v3_r_set: set[tuple[str, str]],
    esm3b_p99_lookup: dict | None = None,
    pepq_lof_only: bool = True,
) -> dict:
    """Score variant tokens; when esm3b_p99_lookup is provided, uses Dual-LM mean ensemble
    (mean of whichever models cover the substitution, natively rescuing MNVs like atpE A63L!).
    """
    f = {
        "Rv0678_rare_disruption": 0.0,
        "atpE_rare_disruption": 0.0,
        "pepQ_rare_disruption": 0.0,
        "pepQ_rare_lof": 0.0,
        "mmpL5_rare_disruption": 0.0,
        "mmpS5_rare_disruption": 0.0,
        "mmpL5_rare_lof": 0.0,
        "mmpS5_rare_lof": 0.0,
        "any_core_nonsyn": 0,
        "who_v3_R": 0,
        "generic_lof_core": 0,
        "unmodeled_variant_flag": 0,
        "unmodeled_variants": "",
        "mnv_rescued_by_esm2": "",
    }
    unmod_list: list[str] = []
    mnv_list: list[str] = []
    if muts_raw != "WT":
        for tok in muts_raw.split("+"):
            parts = tok.strip().split()
            if len(parts) != 2:
                continue
            g_raw, aa = parts[0], parts[1]
            gene = "Rv0678" if g_raw == "mmpR" else g_raw
            is_noncoding = aa.startswith(("c.", "Upstream"))
            if gene in ("Rv0678", "atpE", "pepQ") and not is_noncoding:
                f["any_core_nonsyn"] = 1
            is_start_loss = bool(re.fullmatch(r"(?:Met|Val|M|V)1[A-Za-z]+", aa))
            is_lof = 1 if ("fs" in aa or "Stop" in aa or "*" in aa or is_start_loss) else 0
            if gene in ("Rv0678", "pepQ") and is_lof == 1:
                f["generic_lof_core"] = 1
            if (gene in ("Rv0678", "pepQ") and is_lof == 1) or ((gene, to_hgvs_p3(aa)) in who_v3_r_set):
                f["who_v3_R"] = 1
            aa1 = to_aa1(aa)
            rec_p = primary_lookup.get((gene, aa1))
            rec_s = esm3b_p99_lookup.get((gene, aa1)) if esm3b_p99_lookup is not None else None
            has_p = rec_p is not None and pd.notna(rec_p["evo_delta"])
            has_s = rec_s is not None and pd.notna(rec_s["esm_scaled"])
            is_inframe = any(k in aa for k in ("ins", "del", "dup")) and not is_lof

            # Compute disruption score (Dual-LM if esm3b_p99_lookup supplied, else single-LM)
            if is_lof and gene != "atpE":
                dis = 1.0
            elif is_lof and gene == "atpE":
                dis = 0.0
            elif is_noncoding:
                dis = 0.0
            elif is_inframe:
                dis = 0.0
            elif gene == "pepQ" and pepq_lof_only:
                dis = 0.0
            elif esm3b_p99_lookup is not None:
                if has_p and has_s:
                    ep = float(np.clip(-float(rec_p["evo_delta"]), 0.0, 15.0) / 15.0)
                    dis = 0.5 * (ep + float(rec_s["esm_scaled"]))
                elif has_p:
                    dis = float(np.clip(-float(rec_p["evo_delta"]), 0.0, 15.0) / 15.0)
                elif has_s:
                    dis = float(rec_s["esm_scaled"])
                    mnv_list.append(f"{gene}:{aa}(d={dis:.4f})")
                else:
                    dis = 0.0
            elif has_p:
                dis = float(np.clip(-float(rec_p["evo_delta"]), 0.0, 15.0) / 15.0)
            else:
                dis = 0.0

            if gene in ("Rv0678", "atpE", "pepQ", "mmpL5", "mmpS5"):
                if is_inframe_or_unmodeled(gene, aa, has_p or has_s):
                    # In AMR-Hunter, pepQ missense is intentionally excluded (0.0), not Indeterminate
                    if not (gene == "pepQ" and pepq_lof_only and not is_inframe):
                        f["unmodeled_variant_flag"] = 1
                        unmod_list.append(f"{gene}:{aa}")

            if gene == "Rv0678":
                f["Rv0678_rare_disruption"] = max(f["Rv0678_rare_disruption"], dis)
            elif gene == "atpE":
                f["atpE_rare_disruption"] = max(f["atpE_rare_disruption"], dis)
            elif gene == "pepQ":
                f["pepQ_rare_disruption"] = max(f["pepQ_rare_disruption"], dis)
                if is_lof:
                    f["pepQ_rare_lof"] = 1.0
            elif gene == "mmpL5":
                f["mmpL5_rare_disruption"] = max(f["mmpL5_rare_disruption"], dis)
                if is_lof:
                    f["mmpL5_rare_lof"] = 1.0
            elif gene == "mmpS5":
                f["mmpS5_rare_disruption"] = max(f["mmpS5_rare_disruption"], dis)
                if is_lof:
                    f["mmpS5_rare_lof"] = 1.0
    f["unmodeled_variants"] = "; ".join(unmod_list)
    f["mnv_rescued_by_esm2"] = "; ".join(mnv_list)
    return f


def eval_binary(analysis: str, method: str, pred: np.ndarray, y: np.ndarray, auroc: float = np.nan) -> dict:
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    r_lo, r_hi = clopper_pearson(tp, tp + fn)
    s_lo, s_hi = clopper_pearson(tn, tn + fp)
    p_lo, p_hi = clopper_pearson(tp, tp + fp) if (tp + fp) > 0 else (0.0, 0.0)
    return {
        "analysis": analysis, "method": method, "N": len(y),
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Sensitivity": tp / max(tp + fn, 1), "Sens_CI95": f"{r_lo:.3f}-{r_hi:.3f}",
        "Specificity": tn / max(tn + fp, 1), "Spec_CI95": f"{s_lo:.3f}-{s_hi:.3f}",
        "PPV": tp / max(tp + fp, 1), "PPV_CI95": f"{p_lo:.3f}-{p_hi:.3f}",
        "AUROC": auroc,
    }


def mcnemar_p(a: np.ndarray, b: np.ndarray, y: np.ndarray) -> float:
    n10 = int(((a == y) & (b != y)).sum())
    n01 = int(((a != y) & (b == y)).sum())
    return float(stats.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0


def summarize_cohort(df_out: pd.DataFrame, y: np.ndarray, include_who_v2_lof: bool = False) -> pd.DataFrame:
    who_v2 = df_out["who_v2_R"].values
    who_v3 = df_out["who_v3_R"].values
    cols = [("WHO_Catalogue_v2_Published", "who_v2_R")]
    if include_who_v2_lof:
        cols.append(("WHO_Catalogue_v2_Plus_LoF", "who_v2_plus_lof_R"))
    cols += [
        ("TB_Profiler_v7_tbdb_WHOv3", "who_v3_R"),
        ("AMR_Hunter_HighConf_R_q99", "pred_RED"),
        ("AMR_Hunter_R_and_GrayZone_q985", "pred_RY"),
    ]
    rows = []
    for name, col in cols:
        p = df_out[col].values
        d = eval_binary("Primary", name, p, y)
        rows.append({
            "Method": name, "TP": d["TP"], "TN": d["TN"], "FP": d["FP"], "FN": d["FN"],
            "Sensitivity": d["Sensitivity"], "Sens_CI95": d["Sens_CI95"],
            "Specificity": d["Specificity"], "Spec_CI95": d["Spec_CI95"],
            "PPV": d["PPV"], "PPV_CI95": d["PPV_CI95"],
            "McNemar_vs_WHOv2_p": np.nan if col == "who_v2_R" else mcnemar_p(p, who_v2, y),
            "McNemar_vs_TBProf_v7_p": np.nan if col == "who_v3_R" else mcnemar_p(p, who_v3, y),
        })
    return pd.DataFrame(rows)


def main() -> None:
    wdf = pd.read_csv(WEIGHTS_PATH)
    w6 = dict(zip(wdf["feature"], wdf["w_raw_delta_log2_mic"]))
    base_wt = float(wdf["base_wt_log2_mic"].iloc[0])
    thr_red = float(wdf["q99_high_conf_R_cutoff"].iloc[0])
    q_col = "q985_gray_zone_cutoff" if "q985_gray_zone_cutoff" in wdf.columns else "q98_gray_zone_cutoff"
    thr_yel = float(wdf[q_col].iloc[0])
    assert thr_yel > base_wt + 1e-6

    sz = pd.read_csv(SZ_PATH, low_memory=False)
    sa = pd.read_csv(SA_PATH, low_memory=False)

    conn = sqlite3.connect(DB_PATH)
    db_mut = pd.read_sql(
        """
        SELECT g.name AS gene, m.aa_change, m.evo_delta
        FROM mutations m JOIN genes g ON m.gene_id = g.id
        WHERE m.aa_change IS NOT NULL AND m.aa_change != ''
        """,
        conn,
    )
    conn.close()
    db_aa = db_mut.groupby(["gene", "aa_change"], as_index=False).agg(evo_delta=("evo_delta", "min"))
    db_lookup = {(r["gene"], r["aa_change"]): r for _, r in db_aa.iterrows()}
    who_v3_r_set = load_tbprofiler_v7_bdq_r_set()

    esm_df = pd.read_csv(ESM2_PATH)
    esm_p99_3b = float(np.quantile(np.clip(-esm_df["esm2_3b_llr"].dropna().values, 0.0, None), 0.99))
    esm3b_p99_lookup = {
        (str(r.gene), str(r.aa_change)): {
            "esm_scaled": float(np.clip(-float(r.esm2_3b_llr), 0.0, esm_p99_3b) / esm_p99_3b)
        }
        for r in esm_df.itertuples(index=False) if pd.notna(r.esm2_3b_llr)
    }

    print(
        f"Loaded AMR-Hunter Dual-LM model: base_wt={base_wt:.6f}, "
        f"q99.0={thr_red:.6f} (+{thr_red-base_wt:.4f}), q98.5={thr_yel:.6f} (+{thr_yel-base_wt:.4f}), "
        f"ESM-2 3B p99={esm_p99_3b:.4f}"
    )

    # --- EXTERNAL COHORT 1: SHENZHEN, CHINA (n = 99) ---
    sz_rows = []
    for _, row in sz.iterrows():
        f = score_variant_tokens(
            str(row["bdq_cfz_mut"]).strip(), db_lookup, who_v3_r_set,
            esm3b_p99_lookup=esm3b_p99_lookup, pepq_lof_only=True,
        )
        f["who_v2_R"] = 1 if ("1) Assoc w R" in str(row["who_cat"]) or "2) Assoc w R" in str(row["who_cat"])) else 0
        f["who_v2_plus_lof_R"] = max(f["who_v2_R"], f["generic_lof_core"])
        sz_rows.append(f)
    sz_f = pd.DataFrame(sz_rows)
    sz_pred = score_6feat(sz_f, w6, base_wt)
    sz_out = pd.concat([sz, sz_f], axis=1)
    sz_out["pred_log2_mic"] = sz_pred
    sz_out["pred_RED"] = (sz_pred > thr_red).astype(int)
    sz_out["pred_RY"] = (sz_pred > thr_yel).astype(int)
    sz_out["risk_tier"] = np.where(
        sz_out["pred_RED"] == 1, "High_confidence_R",
        np.where(sz_out["pred_RY"] == 1, "Gray_zone_alert",
                 np.where(sz_out["unmodeled_variant_flag"] == 1, "Indeterminate_Unmodeled", "Predicted_S")),
    )
    sz_out.to_csv(RES_DIR / "merged_shenzhen_locked_predictions.csv", index=False)

    y_sz = sz_out["y_R"].astype(int).values
    mic_sz = sz_out["log2_mic"].astype(float).values
    r_p, p_p = stats.pearsonr(sz_pred, mic_sz)
    r_s, p_s = stats.spearmanr(sz_pred, mic_sz)
    sz_sum = summarize_cohort(sz_out, y_sz, include_who_v2_lof=True)
    sz_sum.to_csv(RES_DIR / "merged_shenzhen_locked_summary.csv", index=False)
    print("\n=== EXTERNAL COHORT 1: SHENZHEN, CHINA (n = 99; 24 R / 75 S at >=0.25) ===")
    print(f"Pearson r={r_p:.4f} (p={p_p:.2e}), Spearman rho={r_s:.4f} (p={p_s:.2e}), AUROC={roc_auc_score(y_sz, sz_pred):.4f}, AUPRC={average_precision_score(y_sz, sz_pred):.4f}")
    print(f"MNVs natively scored by ESM-2 3B: {sz_out.loc[sz_out['mnv_rescued_by_esm2']!='', ['ID','bdq_cfz_mut','mnv_rescued_by_esm2','atpE_rare_disruption']].to_dict('records')}")
    print(f"Unmodeled/Indeterminate flagged: {int(sz_out['unmodeled_variant_flag'].sum())}")
    print(sz_sum.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # --- EXTERNAL COHORT 2: KWAZULU-NATAL, SOUTH AFRICA (n = 428) ---
    sa_rows = [
        score_variant_tokens(
            str(row["bdq_mut"]).strip(), db_lookup, who_v3_r_set,
            esm3b_p99_lookup=esm3b_p99_lookup, pepq_lof_only=True,
        )
        for _, row in sa.iterrows()
    ]
    sa_f = pd.DataFrame(sa_rows)
    sa_pred = score_6feat(sa_f, w6, base_wt)
    sa_out = pd.concat([sa, sa_f], axis=1)
    sa_out["who_v2_plus_lof_R"] = np.maximum(sa_out["who_v2_R"].astype(int), sa_out["generic_lof_core"].astype(int))
    sa_out["pred_log2_mic"] = sa_pred
    sa_out["pred_RED"] = (sa_pred > thr_red).astype(int)
    sa_out["pred_RY"] = (sa_pred > thr_yel).astype(int)
    sa_out["risk_tier"] = np.where(
        sa_out["pred_RED"] == 1, "High_confidence_R",
        np.where(sa_out["pred_RY"] == 1, "Gray_zone_alert",
                 np.where(sa_out["unmodeled_variant_flag"] == 1, "Indeterminate_Unmodeled", "Predicted_S")),
    )
    sa_out.to_csv(RES_DIR / "merged_south_africa_locked_predictions.csv", index=False)

    y_sa = sa_out["y_R"].astype(int).values
    sa_sum = summarize_cohort(sa_out, y_sa, include_who_v2_lof=True)
    sa_sum.to_csv(RES_DIR / "merged_south_africa_locked_summary.csv", index=False)
    print("\n=== EXTERNAL COHORT 2: KWAZULU-NATAL, SOUTH AFRICA (n = 428; 88 R / 340 S) ===")
    print(f"AUROC={roc_auc_score(y_sa, sa_pred):.4f}, AUPRC={average_precision_score(y_sa, sa_pred):.4f}")
    print(f"Unmodeled/Indeterminate flagged: {int(sa_out['unmodeled_variant_flag'].sum())} -> {sa_out.loc[sa_out['unmodeled_variant_flag']==1, ['isolate_id','bdq_mut','unmodeled_variants']].head(10).to_dict('records')}")
    print(sa_sum.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # --- SENSITIVITY ANALYSES (Table S11) ---
    sens_rows = []
    sens_rows.append(eval_binary("SZ_n99_BDQ_ge0.25", "Trivial_Any_Core_NonSyn", sz_out["any_core_nonsyn"].values, y_sz))
    sens_rows.append(eval_binary("SA_n428_BDQ", "Trivial_Any_Core_NonSyn", sa_out["any_core_nonsyn"].values, y_sa))

    # Compare single-LM backbones (Evo 2, ESM-2 650M/3B + p99) under IDENTICAL protocol
    # (natural-scale FWL, WGS L1–L4, pepQ LoF-only, bounded LoF-only epistasis, q99.0/q98.5!)
    spec04 = importlib.util.spec_from_file_location("mod04", Path(__file__).resolve().parent / "04_zero_leakage_mic_engine.py")
    m04 = importlib.util.module_from_spec(spec04)
    assert spec04 and spec04.loader
    spec04.loader.exec_module(m04)
    cryp_df = pd.read_csv(CRYP_PATH, low_memory=False)
    Z_cryp = m04.build_nuisance_matrix(cryp_df)
    y_mic_c = cryp_df["log2_mic"].astype(float).values
    y_r_c = cryp_df["y_R"].astype(int).values
    pepq_lof_c = cryp_df["pepQ_rare_lof"].astype(float).values
    efflux_lof_c = np.maximum(cryp_df["mmpL5_rare_lof"].astype(float).values, cryp_df["mmpS5_rare_lof"].astype(float).values)

    y_sz_05 = (sz_out["bdq_mic"].astype(float) >= 0.5).astype(int).values
    y_sz_cfz = (sz_out["cfz_dst"].astype(str) == "R").astype(int).values

    for tag, lkp_p, lkp_s, burden_suf in [
        ("Evo2_SingleLM_6Feat", db_lookup, None, "rare_disruption"),
        ("ESM2_650M_6Feat", {(str(r.gene), str(r.aa_change)): {"evo_delta": float(r.esm2_650m_llr)} for r in esm_df.itertuples(index=False) if pd.notna(r.esm2_650m_llr)}, None, "rare_esm2_650m"),
        ("ESM2_650M_p99_6Feat", {(str(r.gene), str(r.aa_change)): {"evo_delta": float(r.esm2_650m_llr) * (15.0 / float(np.quantile(np.clip(-esm_df["esm2_650m_llr"].dropna().values, 0.0, None), 0.99)))} for r in esm_df.itertuples(index=False) if pd.notna(r.esm2_650m_llr)}, None, "rare_esm2_650m_qscale"),
        ("ESM2_3B_6Feat", {(str(r.gene), str(r.aa_change)): {"evo_delta": float(r.esm2_3b_llr)} for r in esm_df.itertuples(index=False) if pd.notna(r.esm2_3b_llr)}, None, "rare_esm2_3b"),
        ("ESM2_3B_p99_6Feat", {(str(r.gene), str(r.aa_change)): {"evo_delta": float(r.esm2_3b_llr) * (15.0 / esm_p99_3b)} for r in esm_df.itertuples(index=False) if pd.notna(r.esm2_3b_llr)}, None, "rare_esm2_3b_qscale"),
    ]:
        X_e = m04.add_efflux_epi(m04.build_5gene_block(cryp_df, burden_suf, pepq_override=pepq_lof_c), efflux_lof_c)
        w_raw_e, _, _, _, bwt_e = m04.fwl_fit_ridge(X_e, y_mic_c, Z_cryp, m04.ALPHAS, nonpos_col_idx=5, standardize_sd=False, cap_epi_to_rv=True)
        tr_e = np.clip(bwt_e + X_e @ w_raw_e, MIC_MIN_LOG2, MIC_MAX_LOG2)
        t_red_e = float(np.quantile(tr_e[y_r_c == 0], m04.RED_Q))
        t_yel_e = float(np.quantile(tr_e[y_r_c == 0], m04.YEL_Q))
        w6_e = dict(zip(m04.CORE_6_NAMES, w_raw_e))
        sz_ef = pd.DataFrame([score_variant_tokens(str(m), lkp_p, who_v3_r_set, esm3b_p99_lookup=lkp_s, pepq_lof_only=True) for m in sz["bdq_cfz_mut"].fillna("WT")])
        sa_ef = pd.DataFrame([score_variant_tokens(str(m), lkp_p, who_v3_r_set, esm3b_p99_lookup=lkp_s, pepq_lof_only=True) for m in sa["bdq_mut"].fillna("WT")])
        sz_ep = score_6feat(sz_ef, w6_e, bwt_e)
        sa_ep = score_6feat(sa_ef, w6_e, bwt_e)
        sz_er, sz_ey = (sz_ep > t_red_e).astype(int), (sz_ep > t_yel_e).astype(int)
        sa_er, sa_ey = (sa_ep > t_red_e).astype(int), (sa_ep > t_yel_e).astype(int)
        for aname, tier, pred_v, y_v, cont_v, who_v, w2l_v, v7_v in [
            ("SZ_n99_BDQ_ge0.25", "HighConf_R", sz_er, y_sz, sz_ep, sz_out["who_v2_R"].values, sz_out["who_v2_plus_lof_R"].values, sz_out["who_v3_R"].values),
            ("SZ_n99_BDQ_ge0.25", "R_and_GrayZone", sz_ey, y_sz, sz_ep, sz_out["who_v2_R"].values, sz_out["who_v2_plus_lof_R"].values, sz_out["who_v3_R"].values),
            ("SZ_n99_BDQ_ge0.5", "HighConf_R", sz_er, y_sz_05, sz_ep, sz_out["who_v2_R"].values, sz_out["who_v2_plus_lof_R"].values, sz_out["who_v3_R"].values),
            ("SZ_n99_BDQ_ge0.5", "R_and_GrayZone", sz_ey, y_sz_05, sz_ep, sz_out["who_v2_R"].values, sz_out["who_v2_plus_lof_R"].values, sz_out["who_v3_R"].values),
            ("SZ_n99_CFZ_CrossResistance", "HighConf_R", sz_er, y_sz_cfz, sz_ep, sz_out["who_v2_R"].values, sz_out["who_v2_plus_lof_R"].values, sz_out["who_v3_R"].values),
            ("SZ_n99_CFZ_CrossResistance", "R_and_GrayZone", sz_ey, y_sz_cfz, sz_ep, sz_out["who_v2_R"].values, sz_out["who_v2_plus_lof_R"].values, sz_out["who_v3_R"].values),
            ("SA_n428_BDQ", "HighConf_R", sa_er, y_sa, sa_ep, sa_out["who_v2_R"].values, sa_out["who_v2_plus_lof_R"].values, sa_out["who_v3_R"].values),
            ("SA_n428_BDQ", "R_and_GrayZone", sa_ey, y_sa, sa_ep, sa_out["who_v2_R"].values, sa_out["who_v2_plus_lof_R"].values, sa_out["who_v3_R"].values),
        ]:
            rec_e = eval_binary(aname, f"{tag}_{tier}", pred_v, y_v, float(roc_auc_score(y_v, cont_v)))
            rec_e["McNemar_vs_WHOv2_p"] = mcnemar_p(pred_v, who_v, y_v)
            rec_e["McNemar_vs_WHOv2LoF_p"] = mcnemar_p(pred_v, w2l_v, y_v)
            rec_e["McNemar_vs_TBProf_v7_p"] = mcnemar_p(pred_v, v7_v, y_v)
            sens_rows.append(rec_e)
        sa_et = sa_out[["bdq_mut", "y_R", "who_v2_R", "who_v2_plus_lof_R", "who_v3_R"]].copy()
        sa_et["p_red"], sa_et["p_ry"] = sa_er, sa_ey
        uv_e = sa_et[sa_et["y_R"] == 1].groupby("bdq_mut", as_index=False)[["who_v2_R", "who_v2_plus_lof_R", "who_v3_R", "p_red", "p_ry"]].max()
        for tier, col_e in [("HighConf_R", "p_red"), ("R_and_GrayZone", "p_ry")]:
            tp_e = int(uv_e[col_e].sum())
            lo_e, hi_e = clopper_pearson(tp_e, len(uv_e))
            y_uv_e = np.ones(len(uv_e), dtype=int)
            sens_rows.append({
                "analysis": "SA_Unique_Genotypes_n35_R", "method": f"{tag}_{tier}", "N": len(uv_e),
                "TP": tp_e, "TN": 0, "FP": 0, "FN": len(uv_e) - tp_e,
                "Sensitivity": tp_e / len(uv_e), "Sens_CI95": f"{lo_e:.3f}-{hi_e:.3f}",
                "Specificity": np.nan, "Spec_CI95": "", "PPV": np.nan, "PPV_CI95": "", "AUROC": np.nan,
                "McNemar_vs_WHOv2_p": mcnemar_p(uv_e[col_e].values, uv_e["who_v2_R"].values, y_uv_e),
                "McNemar_vs_WHOv2LoF_p": mcnemar_p(uv_e[col_e].values, uv_e["who_v2_plus_lof_R"].values, y_uv_e),
                "McNemar_vs_TBProf_v7_p": mcnemar_p(uv_e[col_e].values, uv_e["who_v3_R"].values, y_uv_e),
            })

    # Dual-LM Deployed side-by-side rows across ALL endpoints
    auc_sz_d = float(roc_auc_score(y_sz, sz_pred))
    auc_sz_05 = float(roc_auc_score(y_sz_05, sz_pred))
    auc_sz_cfz = float(roc_auc_score(y_sz_cfz, sz_pred))
    auc_sa_d = float(roc_auc_score(y_sa, sa_pred))
    for aname, tier, pred_v, y_v, auc_v, who_v, w2l_v, v7_v in [
        ("SZ_n99_BDQ_ge0.25", "HighConf_R", sz_out["pred_RED"].values, y_sz, auc_sz_d, sz_out["who_v2_R"].values, sz_out["who_v2_plus_lof_R"].values, sz_out["who_v3_R"].values),
        ("SZ_n99_BDQ_ge0.25", "R_and_GrayZone", sz_out["pred_RY"].values, y_sz, auc_sz_d, sz_out["who_v2_R"].values, sz_out["who_v2_plus_lof_R"].values, sz_out["who_v3_R"].values),
        ("SZ_n99_BDQ_ge0.5", "HighConf_R", sz_out["pred_RED"].values, y_sz_05, auc_sz_05, sz_out["who_v2_R"].values, sz_out["who_v2_plus_lof_R"].values, sz_out["who_v3_R"].values),
        ("SZ_n99_BDQ_ge0.5", "R_and_GrayZone", sz_out["pred_RY"].values, y_sz_05, auc_sz_05, sz_out["who_v2_R"].values, sz_out["who_v2_plus_lof_R"].values, sz_out["who_v3_R"].values),
        ("SZ_n99_CFZ_CrossResistance", "HighConf_R", sz_out["pred_RED"].values, y_sz_cfz, auc_sz_cfz, sz_out["who_v2_R"].values, sz_out["who_v2_plus_lof_R"].values, sz_out["who_v3_R"].values),
        ("SZ_n99_CFZ_CrossResistance", "R_and_GrayZone", sz_out["pred_RY"].values, y_sz_cfz, auc_sz_cfz, sz_out["who_v2_R"].values, sz_out["who_v2_plus_lof_R"].values, sz_out["who_v3_R"].values),
        ("SA_n428_BDQ", "HighConf_R", sa_out["pred_RED"].values, y_sa, auc_sa_d, sa_out["who_v2_R"].values, sa_out["who_v2_plus_lof_R"].values, sa_out["who_v3_R"].values),
        ("SA_n428_BDQ", "R_and_GrayZone", sa_out["pred_RY"].values, y_sa, auc_sa_d, sa_out["who_v2_R"].values, sa_out["who_v2_plus_lof_R"].values, sa_out["who_v3_R"].values),
    ]:
        rec_d = eval_binary(aname, f"DualLM_Deployed_{tier}", pred_v, y_v, auc_v)
        rec_d["McNemar_vs_WHOv2_p"] = mcnemar_p(pred_v, who_v, y_v)
        rec_d["McNemar_vs_WHOv2LoF_p"] = mcnemar_p(pred_v, w2l_v, y_v)
        rec_d["McNemar_vs_TBProf_v7_p"] = mcnemar_p(pred_v, v7_v, y_v)
        sens_rows.append(rec_d)

    for lbl, col in [("WHO_v2", "who_v2_R"), ("TB_Profiler_v7.0.1", "who_v3_R")]:
        sens_rows.append(eval_binary("SZ_n99_BDQ_ge0.5", lbl, sz_out[col].values, y_sz_05))
        sens_rows.append(eval_binary("SZ_n99_CFZ_CrossResistance", lbl, sz_out[col].values, y_sz_cfz))

    # South Africa 35 unique resistant genotypes WITH exact McNemar p-values!
    sa_r = sa_out[sa_out["y_R"] == 1]
    uv = sa_r.groupby("bdq_mut", as_index=False)[["who_v2_R", "who_v2_plus_lof_R", "who_v3_R", "pred_RED", "pred_RY"]].max()
    y_uv = np.ones(len(uv), dtype=int)
    for lbl, col in [
        ("WHO_v2_Published", "who_v2_R"),
        ("WHO_v2_Plus_LoF", "who_v2_plus_lof_R"),
        ("TB_Profiler_v7.0.1", "who_v3_R"),
        ("DualLM_Deployed_HighConf_R", "pred_RED"),
        ("DualLM_Deployed_R_and_GrayZone", "pred_RY"),
    ]:
        tp = int(uv[col].sum())
        lo, hi = clopper_pearson(tp, len(uv))
        sens_rows.append({
            "analysis": "SA_Unique_Genotypes_n35_R", "method": lbl, "N": len(uv),
            "TP": tp, "TN": 0, "FP": 0, "FN": len(uv) - tp,
            "Sensitivity": tp / len(uv), "Sens_CI95": f"{lo:.3f}-{hi:.3f}",
            "Specificity": np.nan, "Spec_CI95": "", "PPV": np.nan, "PPV_CI95": "", "AUROC": np.nan,
            "McNemar_vs_WHOv2_p": np.nan if col == "who_v2_R" else mcnemar_p(uv[col].values, uv["who_v2_R"].values, y_uv),
            "McNemar_vs_WHOv2LoF_p": np.nan if col == "who_v2_plus_lof_R" else mcnemar_p(uv[col].values, uv["who_v2_plus_lof_R"].values, y_uv),
            "McNemar_vs_TBProf_v7_p": np.nan if col == "who_v3_R" else mcnemar_p(uv[col].values, uv["who_v3_R"].values, y_uv),
        })

    # Hybrid Clinical Triage on both external cohorts
    sens_rows.append(eval_binary("SZ_n99_BDQ_ge0.25", "Hybrid_WHOv2LoF_plus_AMR_Hunter_RY", np.maximum(sz_out["who_v2_plus_lof_R"].values, sz_out["pred_RY"].values), y_sz))
    sens_rows.append(eval_binary("SZ_n99_BDQ_ge0.25", "Hybrid_TBProfv7_plus_AMR_Hunter_RY", np.maximum(sz_out["who_v3_R"].values, sz_out["pred_RY"].values), y_sz))
    sens_rows.append(eval_binary("SA_n428_BDQ", "Hybrid_WHOv2LoF_plus_AMR_Hunter_RY", np.maximum(sa_out["who_v2_plus_lof_R"].values, sa_out["pred_RY"].values), y_sa))
    sens_rows.append(eval_binary("SA_n428_BDQ", "Hybrid_TBProfv7_plus_AMR_Hunter_RY", np.maximum(sa_out["who_v3_R"].values, sa_out["pred_RY"].values), y_sa))

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(RES_DIR / "merged_external_sensitivity_analyses.csv", index=False)
    print("\n=== EXTERNAL SENSITIVITY ANALYSES (Dual-LM vs Single-LMs vs Trivial vs Hybrid) ===")
    print(sens_df[["analysis", "method", "N", "TP", "FP", "Sensitivity", "Sens_CI95", "Specificity", "AUROC", "McNemar_vs_WHOv2LoF_p", "McNemar_vs_TBProf_v7_p"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
