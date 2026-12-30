"""Step 09: Generate Publication-Grade Figures (300 DPI PNG + Vector PDF)
for the Unified, Zero-Leakage 6-Feature Pure-Genetic FWL AMR-Hunter Manuscript (Round 3).

Fixes ALL Round-3 visual & scientific issues:
- Figure 2: Clean spacing in Panel B (zero text on x=0 or border collisions); ALL 6 finalized
  pure-genetic FWL RidgeCV weights in Panel C (zero lineage covariates at inference).
- Figure 3: Panel A = crisp 8-arm LOSO factorial ablation (Rare-Carrier AUROC & Full-Cohort AUPRC,
  dual clean horizontal panels, NO mixed-unit axis; incl. ESM-2 650M/3B, Evo 2, Boltz-2, LoF);
  Panel B = TWO separate non-overlapping pairwise McNemar brackets on n=8,375;
  Panel C = Wilson 95% CIs, ticks 0..100, zero overlap on error bars;
  Panel D = 5 consistent MIC strata matching Panel C (<=0.12, 0.25, 0.5, 1.0, >=2.0 ug/mL).
- Figure 4: Panel A = x+y jittered WT points + explicit TN/FN counts; Panel B = neutral exact
  McNemar p-values (NO promotional 1.8x on p=0.070); Panel C = South Africa n=428 (AUROC=0.960)
  with standardized WHO v2 (+LoF) & dynamic p-values; Panel D = dynamic recovered count.
- Figure 5: Clean 10-locus rare coding prevalence, 18 flagged isolates (Rv0678: 9, pepQ: 9),
  and FIXED Panel C x-axis spacing (zero label collision!).
- Figure S1: Unified 6-feature FWL flow + FIXED Panel B parallel independent branches (NO arrow
  from Non-WHO v2 to Non-TB-Profiler!).
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "xtick.color": "#1e293b",
    "ytick.color": "#1e293b",
    "text.color": "#0f172a",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

GENES = [
    "Rv0678", "Rv1979c", "atpE", "pepQ", "mmpL5", "mmpS5",
    "mtrA", "mtrB", "lpqB", "glpK", "M. tuberculosis",
]
_GENE_PATTERN = re.compile(r"\b(" + "|".join(re.escape(g) for g in GENES) + r")\b")


def it_gene(g: str) -> str:
    return rf"$\it{{{g}}}$"


def italicize_genes(text: str) -> str:
    return _GENE_PATTERN.sub(lambda m: rf"$\it{{{m.group(1)}}}$", text)


def fmt_sci_p(val: float) -> str:
    if not np.isfinite(val) or val <= 0:
        return "<10^{-300}"
    if val >= 0.01:
        return f"{val:.3f}"
    if val >= 0.001:
        return f"{val:.4f}"
    exp = int(math.floor(math.log10(val)))
    mant = val / (10 ** exp)
    return rf"{mant:.1f} \times 10^{{{exp}}}"


def add_panel_label(ax: plt.Axes, letter: str, title: str, x_offset: float = -0.11, y_offset: float = 1.05) -> None:
    ax.text(
        x_offset, y_offset, letter, transform=ax.transAxes,
        fontsize=13.5, fontweight="bold", va="bottom", ha="left", color="#0f172a"
    )
    ax.set_title(title, loc="left", fontsize=10.2, fontweight="bold", pad=10, color="#0f172a")


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.png & .pdf")


def make_figure2() -> None:
    """Figure 2: BDQ-SatDB Mutational Space, Deconfounded Effects, and ALL 6 Pure-Genetic FWL Weights."""
    sat = pd.read_csv(RES_DIR / "merged_satdb_per_gene_audit.csv")
    main_eff = pd.read_csv(RES_DIR / "deconfounded_main_effects_mic.csv")
    epi_eff = pd.read_csv(RES_DIR / "deconfounded_epistasis_mic.csv")
    weights = pd.read_csv(RES_DIR / "merged_zero_leakage_receipt_weights.csv")

    fig, axes = plt.subplots(
        1, 3, figsize=(15.4, 6.0), dpi=300,
        gridspec_kw={"width_ratios": [1.0, 1.24, 1.04], "wspace": 0.48}
    )

    # Panel A: True Conserved Mutational Space + Exact Missense Boltz-2 Coverage
    ax = axes[0]
    sat_s = sat.sort_values("core_modeled_variants", ascending=True)
    y = np.arange(len(sat_s))
    ax.barh(y, sat_s["cds_boltz_scored"], color="#0f766e", label="CDS: Evo 2 + Boltz-2\n(9,580 CDS; 9,287 ms)")
    cds_evo_only = sat_s["unique_cds_variants"] - sat_s["cds_boltz_scored"]
    ax.barh(y, cds_evo_only, left=sat_s["cds_boltz_scored"], color="#38bdf8", label="CDS: Evo 2 only")
    ax.barh(y, sat_s["modeled_reg_variants"], left=sat_s["unique_cds_variants"], color="#cbd5e1",
            label=rf"{it_gene('Rv0678')} regulatory: Evo 2")
    for idx, r in enumerate(sat_s.itertuples()):
        tot = int(r.core_modeled_variants)
        extra = ""
        if r.gene == "atpE":
            extra = " (100%)"
        elif r.gene == "Rv0678":
            extra = " (79.5%*)"
        elif r.gene == "pepQ":
            extra = " (63.6%*)"
        ax.text(tot + 140, idx, f"{tot:,}{extra}", va="center", fontsize=8.8,
                fontweight="bold" if extra else "normal",
                color="#0f766e" if extra else "#0f172a")
    ax.set_yticks(y)
    ax.set_yticklabels([it_gene(g) for g in sat_s["gene"]], fontsize=10.6)
    ax.set_xlim(0, 12400)
    ax.tick_params(axis="x", labelsize=9.2)
    ax.set_xlabel(r"Core modeled variants ($\it{n}$ = 39,156)", fontsize=10.6)
    add_panel_label(ax, "A", "BDQ-SatDB core mutational space", x_offset=-0.16)
    ax.legend(fontsize=7.6, loc="lower right", bbox_to_anchor=(0.99, 0.08), frameon=True, facecolor="white", edgecolor="#e2e8f0")
    ax.text(0.98, 0.015, "* % of missense SNVs with Boltz-2 structures", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.5, color="#0f766e")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Deconfounded Main Effects & Efflux Epistasis (ZERO collision with x=0 or borders!)
    ax = axes[1]
    sel_items = []
    for g, feat, lbl in [
        ("atpE", "rare_disruption", "atpE rare disruption"),
        ("Rv0678", "rare_disruption", "Rv0678 rare disruption"),
        ("pepQ", "rare_disruption", "pepQ rare disruption"),
        ("mmpL5", "rare_disruption", "mmpL5 rare disruption"),
        ("mmpL5", "lof", "mmpL5 canonical LoF"),
        ("mmpS5", "rare_disruption", "mmpS5 rare disruption"),
    ]:
        r = main_eff[(main_eff["gene"] == g) & (main_eff["feature"] == feat)]
        if len(r):
            r = r.iloc[0]
            sel_items.append((lbl, float(r["delta_log2_mic"]), float(r["se"]), float(r["fdr_q"]), float(r["p_value"])))

    r_ep = epi_eff[
        (epi_eff["mode"] == "disruption_x_lof")
        & (epi_eff["gene_a"] == "Rv0678")
        & (epi_eff["gene_b"] == "mmpL5")
    ].iloc[0]
    sel_items.append(("Rv0678 × mmpL5 (LoF)", float(r_ep["epistasis_beta_mic"]), float(r_ep["se"]), float(r_ep["fdr_q"]), float(r_ep["p_value"])))

    bdf = pd.DataFrame(sel_items, columns=["label", "beta", "se", "q", "p"]).sort_values("beta")
    yb = np.arange(len(bdf))
    cols = ["#be123c" if v > 0 else "#0284c7" for v in bdf["beta"]]
    ax.axvline(0, color="#64748b", lw=1.0, ls="--", zorder=1)
    ax.errorbar(bdf["beta"], yb, xerr=1.96 * bdf["se"], fmt="none", ecolor="#334155", elinewidth=1.25, capsize=3.2, zorder=3)
    ax.scatter(bdf["beta"], yb, c=cols, s=62, zorder=4, edgecolors="white", linewidth=0.7)
    for idx, r in enumerate(bdf.itertuples()):
        if "atpE" in r.label:
            annot = rf"{r.beta:+.2f} ($\it{{p}}$={r.p:.3f}, $\it{{q}}$={r.q:.3f})"
        else:
            annot = rf"{r.beta:+.2f} ($\it{{q}} = {fmt_sci_p(r.q)}$)"
        if r.beta < 0:
            if r.beta < -1.8:
                ax.text(-5.45, idx + 0.25, annot, ha="left", va="bottom", fontsize=8.5,
                        zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.95))
            else:
                ax.text(-0.22, idx + 0.25, annot, ha="right", va="bottom", fontsize=8.5,
                        zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.95))
        else:
            ax.text(0.18, idx + 0.25, annot, ha="left", va="bottom", fontsize=8.5,
                    zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.95))
    ax.set_yticks(yb)
    ax.set_yticklabels([italicize_genes(l) for l in bdf["label"]], fontsize=10.1)
    ax.set_xlim(-5.65, 6.85)
    ax.set_ylim(-0.6, len(bdf) - 0.05)
    ax.tick_params(axis="x", labelsize=9.2)
    ax.set_xlabel(r"Deconfounded $\Delta\log_2(\mathrm{MIC})$ (±95% CI)", fontsize=10.6)
    add_panel_label(ax, "B", "Deconfounded main and efflux effects", x_offset=-0.27)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: ALL 6 Finalized Pure-Genetic FWL RidgeCV Weights (zero lineage covariates at inference)
    ax = axes[2]
    all_w = weights.sort_values("w_raw_delta_log2_mic")
    yc = np.arange(len(all_w))
    w_vals = all_w["w_raw_delta_log2_mic"].values
    w_cols = ["#be123c" if v > 0 else "#0f766e" for v in w_vals]
    ax.axvline(0, color="#64748b", lw=1.0, ls="--")
    ax.barh(yc, w_vals, color=w_cols, height=0.58)
    for idx, v in enumerate(w_vals):
        ha = "left" if v >= 0 else "right"
        dx = 0.10 if v >= 0 else -0.10
        ax.text(v + dx, idx, f"{v:+.2f}", va="center", ha=ha, fontsize=9.3, fontweight="bold")

    def _clean_feat(f: str) -> str:
        s = (
            f.replace("epi_Rv0678_x_efflux", "EPI: Rv0678 × efflux LoF\n(bounded: −w_Rv ≤ w ≤ 0)")
             .replace("atpE_rare_dual_lm", "atpE missense\n(Dual-LM)")
             .replace("pepQ_rare_lof", "pepQ (LoF only)")
             .replace("_rare_dual_lm", " (Dual-LM)")
             .replace("_rare_disruption", " disruption")
        )
        return italicize_genes(s)

    ax.set_yticks(yc)
    ax.set_yticklabels([_clean_feat(f) for f in all_w["feature"]], fontsize=9.5)
    ax.set_xlim(-3.25, 3.65)
    ax.tick_params(axis="x", labelsize=9.2)
    ax.set_xlabel(r"Linear FWL weight per unit ($\Delta$score)", fontsize=10.4)
    add_panel_label(ax, "C", "Pure-genetic Dual-LM weights", x_offset=-0.31)
    alpha_val = float(weights["selected_ridge_alpha"].iloc[0])
    bwt_val = float(weights["base_wt_log2_mic"].iloc[0])
    ax.text(
        0.98, 0.04,
        rf"FWL site + WGS L1–L4" + "\n" + rf"$\alpha$ = {alpha_val:.1f} | WT = {bwt_val:.2f}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.0, color="#475569",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor="#cbd5e1")
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_fig(fig, "Figure2_Merged_SatDB_and_Epistasis")


def make_figure3() -> None:
    """Figure 3: Unified 6-Feature Pure-Genetic FWL Validation on CRyPTIC (n = 8,535)."""
    comp = pd.read_csv(RES_DIR / "merged_component_ablation.csv")
    bm = pd.read_csv(RES_DIR / "merged_zero_leakage_benchmark.csv")
    mcn = pd.read_csv(RES_DIR / "merged_fair_comparator_mcnemar.csv")
    mic_str = pd.read_csv(RES_DIR / "merged_cryptic_mic_stratified_recall.csv")
    loso_pred = pd.read_csv(RES_DIR / "merged_zero_leakage_loso_predictions.csv")

    fig = plt.figure(figsize=(15.6, 10.8), dpi=300)
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.25)

    # Panel A: Split cleanly into twin horizontal sub-axes (Rare-Carrier AUROC | Full-Cohort AUPRC — ZERO mixed units!)
    gs_a = gs[0, 0].subgridspec(1, 2, wspace=0.10)
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1], sharey=ax_a1)

    loso_c = comp[(comp["scheme"] == "Leave_One_Site_Out") & comp["carrier_R_auroc"].notna()].copy()
    arm_order = [
        ("03_Monomeric_Boltz2_Only_NoLoF_dEvoGtM8", "Boltz-2 only (ΔEvo > −8.0)", "#c084fc"),
        ("05_Evo2_Only_Matched_Boltz2_dEvoGtM8_Subset", "Evo 2 matched (ΔEvo > −8.0)", "#7dd3fc"),
        ("02_Canonical_LoF_Only", "Canonical LoF only", "#94a3b8"),
        ("04_Monomeric_Boltz2_LoF_LoFEpi_dEvoGtM8", "Boltz-2 + LoF + Epi (ΔEvo>−8)", "#a855f7"),
        ("06_Evo2_Only_NoLoF_NoEpi", "Evo 2 only (no LoF/epi)", "#38bdf8"),
        ("07_Evo2_LoF_LoFEpi", "Evo 2 + LoF + Epi", "#2563eb"),
        ("08_Evo2_Boltz2_LoF_LoFEpi", "Evo 2 + Boltz-2 + LoF + Epi", "#f97316"),
        ("10_ESM2_650M_p99_LoF_LoFEpi", "ESM-2 650M (p99) + LoF + Epi", "#0ea5e9"),
        ("12_ESM2_3B_p99_LoF_LoFEpi", "ESM-2 3B (p99) + LoF + Epi", "#0f766e"),
        ("14_DualLM_Evo2_ESM2_3B_LoF_LoFEpi_Deployed", "AMR-Hunter (Dual-LM)", "#dc2626"),
    ]
    ya = np.arange(len(arm_order))
    lbls_a, aucs, auprcs, cols_a = [], [], [], []
    for key, lbl, col in arm_order:
        r = loso_c[loso_c["arm"] == key].iloc[0]
        lbls_a.append(lbl)
        aucs.append(float(r["carrier_R_auroc"]))
        auprcs.append(float(r["binary_R_auprc"]))
        cols_a.append(col)

    ax_a1.barh(ya, aucs, color=cols_a, height=0.64)
    ax_a2.barh(ya, auprcs, color=cols_a, height=0.64)
    for i, (av, pv) in enumerate(zip(aucs, auprcs)):
        ax_a1.text(av + 0.012, i, f"{av:.3f}", va="center", fontsize=6.5, fontweight="bold")
        ax_a2.text(pv + 0.0025, i, f"{pv:.3f}", va="center", fontsize=6.5, fontweight="bold")
    ax_a1.set_yticks(ya)
    ax_a1.set_yticklabels(lbls_a, fontsize=7.0)
    ax_a1.set_xlim(0.42, 1.09)
    ax_a1.set_xlabel(r"Carrier AUROC ($\it{n}$ = 927)", fontsize=8.5)
    ax_a2.set_xlim(0.0, 0.118)
    ax_a2.set_xlabel(r"Full AUPRC ($\it{n}$ = 8,535)", fontsize=8.5)
    plt.setp(ax_a2.get_yticklabels(), visible=False)
    for ax_s in (ax_a1, ax_a2):
        ax_s.spines["top"].set_visible(False)
        ax_s.spines["right"].set_visible(False)
    ax_a1.text(-0.56, 1.05, "A", transform=ax_a1.transAxes, fontsize=13.5, fontweight="bold", va="bottom", ha="left")
    ax_a1.text(-0.43, 1.055, "LOSO factorial ablation across foundation models", transform=ax_a1.transAxes, fontsize=10.2, fontweight="bold", va="bottom", ha="left")

    # Panel B: Matched-Denominator Comparators (n = 8,375) with TWO separate non-overlapping brackets!
    ax = fig.add_subplot(gs[0, 1])
    m8 = pd.read_csv(RES_DIR / "merged_fair_comparator_benchmark.csv")
    m8 = m8[m8["cohort"] == "Matched_n8375"].copy()
    order = [
        ("WHO_v2_Plus_Generic_LoF", "WHO v2\n(+LoF)", "#64748b"),
        ("TB_Profiler_v7.0.1_who_v3", "TB-Profiler\nv7.0.1", "#1d4ed8"),
        ("AMR_Hunter_ZeroLeak_LOSO_HighConf_R", "AMR-Hunter\nHigh-conf. R", "#dc2626"),
        ("AMR_Hunter_ZeroLeak_LOSO_R_and_GrayZone", "AMR-Hunter\nR + Gray (q98.5)", "#f59e0b"),
        ("Hybrid_TB_Profiler_v7_plus_AMR_Hunter_RY", "Hybrid TBP v7\n+ AMR-Hunter", "#0f766e"),
    ]
    xb = np.arange(len(order))
    sens, lo_err, hi_err, specs, cols_b, xlbl = [], [], [], [], [], []
    for key, lbl, col in order:
        r = m8[m8["method"] == key].iloc[0]
        s = float(r["Sensitivity"]) * 100
        ci_lo, ci_hi = [float(v) * 100 for v in str(r["Sens_CI95"]).split("-")]
        sens.append(s)
        lo_err.append(s - ci_lo)
        hi_err.append(ci_hi - s)
        specs.append(float(r["Specificity"]) * 100)
        cols_b.append(col)
        xlbl.append(lbl)
    bars = ax.bar(xb, sens, color=cols_b, width=0.58, yerr=[lo_err, hi_err], capsize=3.6, error_kw={"elinewidth": 1.0})
    for idx, (bar, s, sp) in enumerate(zip(bars, sens, specs)):
        ax.text(bar.get_x() + bar.get_width() / 2, s + hi_err[idx] + 1.6, f"{s:.1f}%\n(Spec {sp:.1f}%)",
                ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    p_who = float(mcn[(mcn["Method_A"] == "AMR_RY") & (mcn["Method_B"] == "WHO_v2_LoF")]["McNemar_Sens_p"].iloc[0])
    p_v7 = float(mcn[(mcn["Method_A"] == "AMR_RY") & (mcn["Method_B"] == "TB_Profiler_v7.0_WHOv3")]["McNemar_Sens_p"].iloc[0])
    p_hyb = float(mcn[(mcn["Method_A"] == "Hybrid_TBPv7_AMR") & (mcn["Method_B"] == "TB_Profiler_v7.0_WHOv3")]["McNemar_Sens_p"].iloc[0])
    ax.plot([1, 1, 4, 4], [73.5, 76.0, 76.0, 73.5], color="#0f766e", lw=1.0)
    ax.text(2.5, 76.7, rf"Hybrid vs. TB-Profiler v7.0.1: $\it{{p}}$ = {p_hyb:.4f}", ha="center", va="bottom", fontsize=6.8, color="#0f766e", fontweight="bold")
    ax.plot([0, 0, 3, 3], [83.5, 86.0, 86.0, 83.5], color="#0f172a", lw=1.0)
    ax.text(1.5, 86.7, rf"AMR-Hunter R+Gray vs. WHO v2 (+LoF): $\it{{p}}$ = {p_who:.4f} | vs. v7.0.1: $\it{{p}}$ = {p_v7:.2f}", ha="center", va="bottom", fontsize=6.6, color="#0f172a", fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(xlbl, fontsize=7.5)
    ax.set_ylim(0, 96)
    ax.set_ylabel(r"Sensitivity on matched CRyPTIC (%, $\it{n}$ = 8,375)", fontsize=9.0)
    add_panel_label(ax, "B", "Matched-denominator comparator benchmark", x_offset=-0.12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Sensitivity Across Resistant MIC Strata (Wilson 95% CIs, ticks 0..100, zero overlap!)
    ax = fig.add_subplot(gs[1, 0])
    strata = ["R_0.5", "R_1.0", "R_ge2.0"]
    st_lbl = [
        "MIC = 0.5 µg/mL\n" + r"($\it{n}$ = 48)",
        "MIC = 1.0 µg/mL\n" + r"($\it{n}$ = 12)",
        "MIC ≥ 2.0 µg/mL\n" + r"($\it{n}$ = 11)",
    ]
    methods_c = [
        ("WHO_v2_Plus_LoF", "WHO v2 (+LoF)", "#64748b"),
        ("TB_Profiler_v7.0.1_who_v3", "TB-Profiler v7.0.1 (WHO v3-based)", "#1d4ed8"),
        ("AMR_Hunter_ZeroLeak_RED", "AMR-Hunter High-conf. R (q99)", "#dc2626"),
        ("AMR_Hunter_ZeroLeak_RY", "AMR-Hunter R + Gray (q98.5)", "#f59e0b"),
    ]
    xc = np.arange(len(strata))
    wc = 0.19
    for j, (mk, ml, mc) in enumerate(methods_c):
        vals, lo_e, hi_e = [], [], []
        for s in strata:
            row_s = mic_str[(mic_str["mic_stratum"] == s) & (mic_str["method"] == mk)].iloc[0]
            v = 100.0 * float(row_s["Sensitivity"])
            ci_lo = 100.0 * float(row_s["CI95_lo"])
            ci_hi = 100.0 * float(row_s["CI95_hi"])
            vals.append(v)
            lo_e.append(max(0.0, v - ci_lo))
            hi_e.append(max(0.0, ci_hi - v))
        pos = xc + (j - 1.5) * wc
        b = ax.bar(pos, vals, wc, label=ml, color=mc,
                   yerr=[lo_e, hi_e], capsize=2.8, error_kw={"elinewidth": 0.9, "ecolor": "#334155"})
        for bar, v, he in zip(b, vals, hi_e):
            ax.text(bar.get_x() + bar.get_width() / 2, v + he + 2.2, f"{v:.0f}%",
                    ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(st_lbl, fontsize=8.8)
    ax.set_ylim(0, 106)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Sensitivity within MIC stratum (%)", fontsize=9.2)
    add_panel_label(ax, "C", "Sensitivity across resistant MIC strata", x_offset=-0.12)
    ax.legend(fontsize=7.5, loc="upper right", frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel D: Three-Tier Risk Stratification Across 5 Consistent MIC Strata (matching Panel C!)
    ax = fig.add_subplot(gs[1, 1])
    def _tier5(mic_s, ph):
        if ph == "S":
            return "2_Gray_S_0.25" if str(mic_s).strip() == "0.25" else "1_Clear_S_le0.12"
        s = str(mic_s).strip()
        if s == "0.5":
            return "3_R_0.5"
        if s in ("1", "1.0"):
            return "4_R_1.0"
        return "5_R_ge2.0"

    loso_pred["mic_tier5"] = [_tier5(m, p) for m, p in zip(loso_pred["bdq_mic"], loso_pred["bdq_binary_phenotype"])]
    ct = pd.crosstab(loso_pred["mic_tier5"], loso_pred["risk_tier_loso"], normalize="index") * 100.0
    cnts = loso_pred["mic_tier5"].value_counts()
    tiers5 = ["1_Clear_S_le0.12", "2_Gray_S_0.25", "3_R_0.5", "4_R_1.0", "5_R_ge2.0"]
    tlbl5 = [
        f"≤0.12\n(n={cnts['1_Clear_S_le0.12']:,})",
        f"0.25 (S)\n(n={cnts['2_Gray_S_0.25']})",
        f"0.5 (R)\n(n={cnts['3_R_0.5']})",
        f"1.0 (R)\n(n={cnts['4_R_1.0']})",
        f"≥2.0 (R)\n(n={cnts['5_R_ge2.0']})",
    ]
    r_v = [ct.loc[t, "High_confidence_R"] if "High_confidence_R" in ct.columns else 0 for t in tiers5]
    y_v = [ct.loc[t, "Gray_zone_alert"] if "Gray_zone_alert" in ct.columns else 0 for t in tiers5]
    g_v = [ct.loc[t, "Predicted_S"] if "Predicted_S" in ct.columns else 0 for t in tiers5]
    xd = np.arange(len(tiers5))
    ax.bar(xd, r_v, color="#dc2626", label="High-conf. R (q99)")
    ax.bar(xd, y_v, bottom=r_v, color="#f59e0b", label="Gray-zone (q98.5)")
    ax.bar(xd, g_v, bottom=np.array(r_v) + np.array(y_v), color="#10b981", alpha=0.80, label="Predicted S")
    for i in range(len(tiers5)):
        tot = r_v[i] + y_v[i]
        y_box = min(tot + 3.0, 82)
        ax.text(i, y_box, f"{tot:.1f}%", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color="#0f172a",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.4, alpha=0.86))
    ax.set_xticks(xd)
    ax.set_xticklabels(tlbl5, fontsize=8.3)
    ax.set_xlabel("Measured BDQ MIC stratum (µg/mL)", fontsize=9.0, labelpad=6)
    ax.set_ylim(0, 122)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Isolate proportion (%)", fontsize=9.2)
    add_panel_label(ax, "D", "Three-tier risk stratification across MIC strata", x_offset=-0.12)
    ax.legend(fontsize=7.7, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.01))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_fig(fig, "Figure3_Merged_CRyPTIC_ZeroLeakage_Validation")


def make_figure4() -> None:
    """Figure 4: Dual-Continent Zero-Retraining External Validation (Unified 6-Feature Pure-Genetic Model)."""
    sz = pd.read_csv(RES_DIR / "merged_shenzhen_locked_predictions.csv")
    sm = pd.read_csv(RES_DIR / "merged_shenzhen_locked_summary.csv")
    sa = pd.read_csv(RES_DIR / "merged_south_africa_locked_predictions.csv")
    sa_sm = pd.read_csv(RES_DIR / "merged_south_africa_locked_summary.csv")
    wdf = pd.read_csv(RES_DIR / "merged_zero_leakage_receipt_weights.csv")

    q99 = float(wdf["q99_high_conf_R_cutoff"].iloc[0])
    q_col = "q985_gray_zone_cutoff" if "q985_gray_zone_cutoff" in wdf.columns else "q98_gray_zone_cutoff"
    q98 = float(wdf[q_col].iloc[0])

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.8), dpi=300, gridspec_kw={"hspace": 0.34, "wspace": 0.28})

    # Panel A: Shenzhen Observed vs Predicted log2(MIC) with x+y jitter on WT & explicit TN/FN annotation
    ax = axes[0, 0]
    rng = np.random.default_rng(42)
    xj = rng.normal(0, 0.11, size=len(sz))
    is_wt_s = (sz["any_core_nonsyn"] == 0)
    yj = np.where(is_wt_s, rng.normal(0, 0.045, size=len(sz)), 0.0)
    tl_colors = {
        "High_confidence_R": "#dc2626",
        "Gray_zone_alert": "#f59e0b",
        "Indeterminate_Unmodeled": "#7c3aed",
        "Predicted_S": "#10b981",
    }
    for tl, prefix in [
        ("High_confidence_R", "High-conf. R"),
        ("Gray_zone_alert", "Gray-zone"),
        ("Indeterminate_Unmodeled", "Indeterminate"),
        ("Predicted_S", "Predicted S"),
    ]:
        sub = sz[sz["risk_tier"] == tl]
        if len(sub) == 0:
            continue
        idx = sub.index.values
        ax.scatter(sub["log2_mic"] + xj[idx], sub["pred_log2_mic"] + yj[idx], c=tl_colors[tl], s=44, alpha=0.82,
                   edgecolors="white", linewidth=0.45, label=rf"{prefix} ($\it{{n}}$={len(sub)})", zorder=4)
    ax.axvline(np.log2(0.18), color="#475569", ls=":", lw=1.1, label="Shenzhen CC (0.125/0.25 µg/mL)")
    ax.axhline(q99, color="#dc2626", ls="--", lw=1.0, alpha=0.8)
    ax.axhline(q98, color="#d97706", ls="--", lw=1.0, alpha=0.8)
    ax.text(-6.95, q99 + 0.08, "CRyPTIC q99.0 (High-conf. R)", fontsize=7.3, color="#b91c1c", fontweight="bold")
    ax.text(-6.95, q98 + 0.08, "CRyPTIC q98.5 (Gray-zone)", fontsize=7.3, color="#b45309", fontweight="bold")

    wt_tn = int(((sz["any_core_nonsyn"] == 0) & (sz["y_R"] == 0)).sum())
    wt_fn = int(((sz["any_core_nonsyn"] == 0) & (sz["y_R"] == 1)).sum())
    ax.annotate(
        f"Core-3 WT (Rv0678/atpE/pepQ):\n{wt_tn} TN (≤0.125), {wt_fn} FN (≥0.25)",
        xy=(-3.2, -4.85), xytext=(-2.6, -5.45),
        fontsize=6.9, color="#334155",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor="#cbd5e1"),
        arrowprops=dict(arrowstyle="->", color="#64748b", lw=0.8),
    )

    r_p, p_p = stats.pearsonr(sz["pred_log2_mic"], sz["log2_mic"])
    r_s, p_s = stats.spearmanr(sz["pred_log2_mic"], sz["log2_mic"])
    _, p_mw = stats.mannwhitneyu(
        sz.loc[sz["y_R"] == 1, "pred_log2_mic"],
        sz.loc[sz["y_R"] == 0, "pred_log2_mic"],
        alternative="two-sided",
    )
    sz_auc = roc_auc_score(sz["y_R"], sz["pred_log2_mic"])
    sz_ap = average_precision_score(sz["y_R"], sz["pred_log2_mic"])
    sa_auc = roc_auc_score(sa["y_R"], sa["pred_log2_mic"])
    ax.text(
        0.03, 0.96,
        rf"Spearman $\rho$ = {r_s:.3f} ($\it{{p}} = {fmt_sci_p(p_s)}$)" + "\n"
        + rf"Mann–Whitney $\it{{p}} = {fmt_sci_p(p_mw)}$" + "\n"
        + rf"AUROC = {sz_auc:.3f} | AUPRC = {sz_ap:.3f}" + "\n"
        + rf"(Pearson $\it{{r}}$ = {r_p:.3f}, $\it{{p}} = {fmt_sci_p(p_p)}$)",
        transform=ax.transAxes, va="top", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1")
    )
    ax.set_xlim(-7.2, 2.2)
    ax.set_ylim(-5.65, -1.95)
    ax.set_xlabel(r"Observed BDQ $\log_2(\mathrm{MIC})$ (µg/mL)", fontsize=9.2)
    ax.set_ylabel(r"Predicted $\log_2(\mathrm{MIC})$ score", fontsize=9.2)
    add_panel_label(ax, "A", r"Shenzhen MIC score stratification ($\it{n}$ = 99)", x_offset=-0.12)
    ax.legend(fontsize=6.8, loc="lower left", bbox_to_anchor=(0.02, 0.02), ncol=1, frameon=True, facecolor="white", edgecolor="#e2e8f0", framealpha=0.95)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    def _plot_ext_bars(ax_p, sum_df, triv_vals, xlbls, ylim_top, brk_y, brk_txt, title_str, letter):
        x = np.array([0.0, 1.75, 3.50])
        w = 0.22
        m_order = [
            ("WHO_Catalogue_v2_Plus_LoF", "WHO v2 (+LoF)", "#94a3b8"),
            ("TB_Profiler_v7_tbdb_WHOv3", "TB-Profiler v7.0.1", "#1d4ed8"),
            ("Trivial_Any_Core_NonSyn", "Any core non-syn.", "#64748b"),
            ("AMR_Hunter_HighConf_R_q99", "AMR-Hunter High-conf. R", "#dc2626"),
            ("AMR_Hunter_R_and_GrayZone_q985", "AMR-Hunter R + Gray", "#f59e0b"),
        ]
        for j, (mk, ml, mc) in enumerate(m_order):
            if mk == "Trivial_Any_Core_NonSyn":
                vals, lo_e, hi_e = triv_vals
                bars = ax_p.bar(x + (j - 2.0) * w, vals, w, label=ml, color=mc, hatch="//", edgecolor="white",
                                yerr=[lo_e, hi_e], capsize=2.2, error_kw={"elinewidth": 0.8, "ecolor": "#334155"})
            else:
                r = sum_df[sum_df["Method"] == mk].iloc[0]
                vals = [100 * r["Sensitivity"], 100 * r["Specificity"], 100 * r["PPV"]]
                cis = [r["Sens_CI95"], r["Spec_CI95"], r["PPV_CI95"]]
                lo_e = [max(0.0, vals[k] - 100 * float(cis[k].split("-")[0])) for k in range(3)]
                hi_e = [max(0.0, 100 * float(cis[k].split("-")[1]) - vals[k]) for k in range(3)]
                bars = ax_p.bar(x + (j - 2.0) * w, vals, w, label=ml, color=mc,
                                yerr=[lo_e, hi_e], capsize=2.2, error_kw={"elinewidth": 0.8, "ecolor": "#334155"})
            for k, (bar, v, he) in enumerate(zip(bars, vals, hi_e)):
                lbl_v = "100" if v >= 99.95 else f"{v:.1f}"
                if k == 0:
                    y_pos = v + he + 1.6
                else:
                    # Stagger ALL 5 labels cleanly so zero overlap across adjacent bars!
                    y_pos = v + he + (1.6 if j in (0, 2, 4) else 7.4)
                ax_p.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{lbl_v}",
                          ha="center", va="bottom", fontsize=6.2, fontweight="bold")
        # Clear bracket strictly connecting WHO v2 (+LoF) [j=0] to AMR-Hunter R+Gray [j=4]
        ax_p.plot([-2.0 * w, -2.0 * w, 2.0 * w, 2.0 * w], [brk_y - 3, brk_y, brk_y, brk_y - 3], color="#0f172a", lw=1.0)
        ax_p.text(0.0, brk_y + 2.0, brk_txt, ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#0f172a")
        ax_p.set_xticks(x)
        ax_p.set_xticklabels(xlbls, fontsize=8.8)
        ax_p.set_xlim(-0.88, 4.35)
        ax_p.set_ylim(0, ylim_top)
        ax_p.set_yticks([0, 20, 40, 60, 80, 100])
        ax_p.set_ylabel("Percentage (%)", fontsize=9.2)
        add_panel_label(ax_p, letter, title_str, x_offset=-0.12)
        ax_p.legend(fontsize=6.5, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
        ax_p.spines["top"].set_visible(False)
        ax_p.spines["right"].set_visible(False)

    def _triv_stats(df_c):
        yc = df_c["y_R"].astype(int).values
        pc = df_c["any_core_nonsyn"].astype(int).values
        tp = int(((pc == 1) & (yc == 1)).sum()); fn = int(((pc == 0) & (yc == 1)).sum())
        tn = int(((pc == 0) & (yc == 0)).sum()); fp = int(((pc == 1) & (yc == 0)).sum())
        def _cp(k, n):
            lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
            hi = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
            return 100 * lo, 100 * hi
        vs = [100 * tp / (tp + fn), 100 * tn / (tn + fp), 100 * tp / (tp + fp)]
        cs = [_cp(tp, tp + fn), _cp(tn, tn + fp), _cp(tp, tp + fp)]
        return vs, [max(0.0, vs[k] - cs[k][0]) for k in range(3)], [max(0.0, cs[k][1] - vs[k]) for k in range(3)]

    sz_ry = sm[sm["Method"] == "AMR_Hunter_R_and_GrayZone_q985"].iloc[0]
    sa_ry = sa_sm[sa_sm["Method"] == "AMR_Hunter_R_and_GrayZone_q985"].iloc[0]
    sz_p2 = float(sz_ry["McNemar_vs_WHOv2_p"])
    sz_p3 = float(sz_ry["McNemar_vs_TBProf_v7_p"])
    _y_sa = sa["y_R"].astype(int).values
    _a_sa = sa["pred_RY"].astype(int).values
    _b_sa = sa["who_v2_plus_lof_R"].astype(int).values
    _n10 = int(((_a_sa == _y_sa) & (_b_sa != _y_sa)).sum())
    _n01 = int(((_a_sa != _y_sa) & (_b_sa == _y_sa)).sum())
    sa_p2_lof = float(stats.binomtest(min(_n10, _n01), _n10 + _n01, 0.5).pvalue) if (_n10 + _n01) > 0 else 1.0
    sa_p3 = float(sa_ry["McNemar_vs_TBProf_v7_p"])

    _plot_ext_bars(
        axes[0, 1], sm, _triv_stats(sz),
        ["Sensitivity\n" + r"($\it{n}$ = 24 R)", "Specificity\n" + r"($\it{n}$ = 75 S)", "PPV"],
        160, 114,
        rf"R+Gray vs. WHO v2 (+LoF): $\it{{p}}$ = {sz_p2:.3f}" + "\n" + rf"R+Gray vs. TB-Profiler v7.0.1: $\it{{p}}$ = {sz_p3:.3f}",
        r"Shenzhen external validation ($\it{n}$ = 99)", "B"
    )
    _plot_ext_bars(
        axes[1, 0], sa_sm, _triv_stats(sa),
        ["Sensitivity\n" + r"($\it{n}$ = 88 R)", "Specificity\n" + r"($\it{n}$ = 340 S)", "PPV"],
        158, 115,
        rf"R+Gray vs. WHO v2 (+LoF): $\it{{p}}$ = {sa_p2_lof:.4f}" + "\n" + rf"R+Gray vs. TB-Profiler v7.0.1: $\it{{p}}$ = {sa_p3:.3f}",
        rf"South Africa external validation ($\it{{n}}$ = 428; AUROC = {sa_auc:.3f})", "C"
    )

    # Panel D: Non-WHO v2 (+LoF) Resistant Variants in South Africa (dynamic counts!)
    ax = axes[1, 1]
    sa_nw = sa[(sa["y_R"] == 1) & (sa["who_v2_plus_lof_R"] == 0)].copy()
    sa_grp = (
        sa_nw.groupby("bdq_mut", as_index=False)
        .agg(n_iso=("y_R", "count"), n_v3=("who_v3_R", "sum"), n_red=("pred_RED", "sum"), n_ry=("pred_RY", "sum"))
        .sort_values(["n_ry", "n_red", "n_iso"], ascending=[True, True, True])
    )
    tot_nw = int(sa_grp["n_iso"].sum())
    tot_rec = int(sa_grp["n_ry"].sum())
    yd = np.arange(len(sa_grp))
    colors_d = ["#dc2626" if r.n_red > 0 else ("#f59e0b" if r.n_ry > 0 else "#cbd5e1") for r in sa_grp.itertuples()]
    ax.barh(yd, sa_grp["n_iso"], color=colors_d, height=0.68)
    for idx, r in enumerate(sa_grp.itertuples()):
        tag = "High-conf. R" if r.n_red > 0 else ("Gray-zone" if r.n_ry > 0 else "Missed")
        v3_tag = " [v7+]" if r.n_v3 > 0 else ""
        ax.text(r.n_iso + 0.08, idx, f"{int(r.n_iso)} ({tag}{v3_tag})", va="center", fontsize=7.3)
    ax.set_yticks(yd)
    ax.set_yticklabels([italicize_genes(m.replace("Upstream_ins", "upstream ins.")) for m in sa_grp["bdq_mut"]], fontsize=7.7)
    ax.set_xlim(0, 5.25)
    ax.set_xlabel(rf"Non-WHO v2 (+LoF) BDQ-R isolates ($\it{{n}}$ = {tot_nw}; {tot_rec}/{tot_nw} recovered)", fontsize=9.0)
    add_panel_label(ax, "D", rf"South Africa non-WHO v2 (+LoF) variants ($\it{{n}}$ = {tot_nw})", x_offset=-0.26)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_fig(fig, "Figure4_Merged_Shenzhen_Blind_Validation")


def make_figure5() -> None:
    """Figure 5: Clean Shenzhen Routine Clinical WGS Surveillance (n = 1,170; 6-Feature Pure-Genetic)."""
    panel = pd.read_csv(RES_DIR / "internal_expanded_panel_screen.csv")
    flags = pd.read_csv(RES_DIR / "merged_local_wgs_flagged_variants.csv")
    loc_tl = pd.read_csv(RES_DIR / "merged_local_wgs_locked_traffic_light.csv")

    fig, axes = plt.subplots(
        1, 3, figsize=(15.2, 6.0), dpi=300,
        gridspec_kw={"width_ratios": [1.06, 1.04, 1.04], "wspace": 0.38}
    )

    # Panel A: Clean 10-Locus Rare Coding Variant Prevalence
    ax = axes[0]
    sub_p = panel.sort_values("rare_coding_pct", ascending=True)
    y_a = np.arange(len(sub_p))
    lof_pct = 100.0 * sub_p["rare_lof_carriers"] / len(loc_tl)
    ms_pct = 100.0 * sub_p["rare_missense_other_carriers"] / len(loc_tl)
    ax.barh(y_a, lof_pct, color="#dc2626", label="Canonical LoF")
    ax.barh(y_a, ms_pct, left=lof_pct, color="#2563eb", label="Missense / other coding")
    for idx, r in enumerate(sub_p.itertuples()):
        ax.text(r.rare_coding_pct + 0.14, idx, f"{r.rare_coding_pct:.2f}% ({int(r.rare_coding_carriers)})",
                va="center", fontsize=8.8)
    ax.set_yticks(y_a)
    ax.set_yticklabels([it_gene(g) for g in sub_p["gene"]], fontsize=10.2)
    ax.set_xlim(0, 10.4)
    ax.tick_params(axis="x", labelsize=9.2)
    ax.set_xlabel("Rare coding variant prevalence (AF < 5%, %)", fontsize=10.2)
    add_panel_label(ax, "A", r"10-locus rare coding variants ($\it{n}$ = 1,170)", x_offset=-0.16)
    ax.legend(fontsize=8.6, loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Driving Genes of All 18 Flagged Clinical WGS Isolates (pure-genetic: ZERO lineage/glpK artifacts!)
    ax = axes[1]
    drv_ct = flags.groupby(["driving_bdq_genes", "risk_tier"]).size().unstack(fill_value=0)
    for col in ("High_confidence_R", "Gray_zone_alert"):
        if col not in drv_ct.columns:
            drv_ct[col] = 0
    drv_ct["total"] = drv_ct["High_confidence_R"] + drv_ct["Gray_zone_alert"]
    drv_ct = drv_ct.sort_values("total", ascending=True)
    yb = np.arange(len(drv_ct))
    r_cnt = drv_ct["High_confidence_R"].values
    g_cnt = drv_ct["Gray_zone_alert"].values
    ax.barh(yb, r_cnt, color="#dc2626", height=0.48, label="High-conf. R (q99.0)")
    ax.barh(yb, g_cnt, left=r_cnt, color="#f59e0b", height=0.48, label="Gray-zone (q98.5)")
    for idx, (rv, gv) in enumerate(zip(r_cnt, g_cnt)):
        tot = int(rv + gv)
        parts = []
        if rv > 0:
            parts.append(f"{int(rv)} High-conf.")
        if gv > 0:
            parts.append(f"{int(gv)} Gray")
        ax.text(tot + 0.30, idx, f"{tot}\n({', '.join(parts)})", va="center", ha="left", fontsize=8.8, fontweight="bold")
    ax.set_yticks(yb)
    ax.set_yticklabels([it_gene(g) for g in drv_ct.index], fontsize=10.8)
    ax.set_xlim(0, 16.2)
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12])
    ax.tick_params(axis="x", labelsize=9.2)
    ax.set_ylim(-0.6, len(drv_ct) - 0.3)
    ax.set_xlabel(rf"Flagged routine clinical WGS isolates ($\it{{n}}$ = {len(flags)})", fontsize=10.2)
    add_panel_label(ax, "B", "Primary driving locus of flagged alerts", x_offset=-0.18)
    ax.legend(fontsize=8.6, loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Three-Tier Call Distribution — FIXED x-axis spacing (zero label overlap!)
    ax = axes[2]
    vc = loc_tl["risk_tier"].value_counts()
    cats = ["Predicted_S", "Gray_zone_alert", "High_confidence_R"]
    clbl = ["Predicted S", "Gray-zone\n(q98.5)", "High-conf. R\n(q99.0)"]
    vals = [int(vc.get(c, 0)) for c in cats]
    pcts = [100.0 * v / len(loc_tl) for v in vals]
    xc = np.arange(3)
    bars = ax.bar(xc, pcts, color=["#10b981", "#f59e0b", "#dc2626"], width=0.52)
    for bar, v, p in zip(bars, vals, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2, p + 1.8,
            f"{p:.2f}%\n" + rf"($\it{{n}}$ = {v:,})",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold"
        )
    ax.set_xticks(xc)
    ax.set_xticklabels(clbl, fontsize=10.0)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 116)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="y", labelsize=9.2)
    ax.set_ylabel("Proportion of clinical cohort (%)", fontsize=10.2)
    add_panel_label(ax, "C", r"Routine WGS call distribution ($\it{n}$ = 1,170)", x_offset=-0.16)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_fig(fig, "Figure5_Merged_Chinese_WGS_Surveillance")


def _flow_box(ax, x, y, w, h, title, body, fc="#ffffff", ec="#334155", title_c="#0f172a", body_c="#334155", lw=1.3):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.005,rounding_size=0.012",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h - 0.015, title, ha="center", va="top", fontsize=8.4, fontweight="bold", color=title_c, zorder=4)
    if body:
        ax.text(x + w / 2, y + (h - 0.032) / 2, body, ha="center", va="center", fontsize=7.2, color=body_c, linespacing=1.32, zorder=4)


def _flow_arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.4):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>,head_length=6.0,head_width=3.6",
        color=color, linewidth=lw, zorder=5, mutation_scale=1.0
    )
    ax.add_patch(arr)


def make_figure_s1_flow() -> None:
    """Supplementary Figure S1: Study Cohort, Consequence Audit, and Unified 6-Feature FWL Workflow.
    FIXED Panel B: Non-WHO v2 (+LoF) and Non-TB-Profiler v7.0.1 are parallel independent branches from n=8,375!
    """
    fig, ax = plt.subplots(figsize=(15.8, 8.4), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    cols_meta = [
        (0.012, 0.295, "#f0fdfa", "#0f766e", "A   BDQ-SatDB Variant Space (Zero-Shot)"),
        (0.327, 0.348, "#eff6ff", "#1d4ed8", "B   CRyPTIC Global Cohort (6-Feature FWL Model)"),
        (0.695, 0.293, "#fff7ed", "#c2410c", "C   External Validation & Clinical Surveillance"),
    ]
    for x0, w0, bg, ec, hdr in cols_meta:
        bg_box = FancyBboxPatch(
            (x0, 0.025), w0, 0.94, boxstyle="round,pad=0.006,rounding_size=0.015",
            facecolor=bg, edgecolor=ec, linewidth=1.2, zorder=1
        )
        ax.add_patch(bg_box)
        ax.text(x0 + 0.013, 0.943, hdr, ha="left", va="center", fontsize=9.4, fontweight="bold", color=ec, zorder=2)

    # Column A
    _flow_box(ax, 0.030, 0.785, 0.258, 0.120, "Raw Saturation Mutagenesis Table",
              "49,410 raw variant records across 10 BDQ loci\n(includes overlapping flanking/intergenic spans)",
              ec="#0d9488", title_c="#115e59")
    _flow_box(ax, 0.030, 0.610, 0.258, 0.120, "Genomic Deduplication",
              "45,516 unique SNVs on H37Rv\n(36,990 CDS + 8,526 flanking regulatory)",
              ec="#0d9488", title_c="#115e59")
    _flow_box(ax, 0.030, 0.435, 0.258, 0.120, "Exclude Unmodeled Regulatory Windows",
              rf"Removed 6,360 non-{it_gene('Rv0678')} flanking SNVs" + "\n(not used in feature extraction or scoring)",
              fc="#f8fafc", ec="#94a3b8", title_c="#475569")
    _flow_box(ax, 0.030, 0.205, 0.258, 0.175, "Core Modeled BDQ-SatDB (n = 39,156)",
              "• 26,227 missense | 9,607 syn | 1,156 LoF/stop\n"
              + rf"• 100% Evo 2 (+ 2,166 {it_gene('Rv0678')} reg.)" + "\n"
              + "• 32,756 ESM-2 (650M & 3B) benchmark scores\n"
              + "• 9,580 monomeric Boltz-2 ablation structures",
              fc="#ffffff", ec="#0f766e", title_c="#0f766e", lw=1.8)
    _flow_box(ax, 0.030, 0.055, 0.258, 0.110, "Phenotype-Blind Feature Folding",
              r"Dual-LM (Evo 2 + ESM-2 3B) $\in$ [0, 1] + LoF" + "\n" + rf"({it_gene('atpE')} missense; {it_gene('pepQ')} LoF-only)",
              fc="#ffffff", ec="#0d9488", title_c="#115e59")
    _flow_arrow(ax, 0.159, 0.785, 0.159, 0.733, "#0f766e")
    _flow_arrow(ax, 0.159, 0.610, 0.159, 0.558, "#0f766e")
    _flow_arrow(ax, 0.159, 0.435, 0.159, 0.383, "#0f766e")
    _flow_arrow(ax, 0.159, 0.205, 0.159, 0.168, "#0f766e")

    # Column B (FIXED: parallel independent branches from n=8,375!)
    _flow_box(ax, 0.348, 0.765, 0.306, 0.140, "CRyPTIC Global BDQ Cohort (n = 8,535)",
              "From 12,289 compendium (excl. 3,754 w/o HIGH BDQ MIC)\n"
              + "71 Resistant (MIC ≥ 0.5) / 8,464 Susceptible (≤ 0.25)\n"
              + "10 sites; censoring: 1,423 left, 7,103 exact, 9 right",
              ec="#1d4ed8", title_c="#1e3a8a", lw=1.8)
    _flow_box(ax, 0.348, 0.560, 0.306, 0.150, "Within-Fold FWL 5×5 CV & LOSO Protocol",
              "Training: FWL site + official WGS L1–L4;\n"
              + "Natural-scale RidgeCV (α = 1.0; −w_Rv ≤ w_epi ≤ 0)\n"
              + "Inference: 6 pure-genetic features (q99.0 / q98.5)",
              ec="#2563eb", title_c="#1e40af")
    _flow_box(ax, 0.348, 0.365, 0.306, 0.135, "Matched-Denominator Benchmark (n = 8,375)",
              "Excluded 160 isolates missing TB-Profiler VCF runs\n"
              + "Head-to-head: WHO v2 (+LoF) & TB-Profiler v7.0.1\n"
              + "(Hybrid Triage + Dual-LM vs. single-LM & Boltz-2)",
              ec="#2563eb", title_c="#1e40af", lw=1.5)
    # Parallel independent side-by-side stratified rescue boxes!
    _flow_box(ax, 0.340, 0.085, 0.153, 0.195, "Non-WHO v2 (+LoF)\n(n = 8,272)",
              "Excl. 103 WHO v2\n(+LoF) R calls\nfrom n = 8,375\n\n53 residual R;\n11/53 rescued\n(0 WT artifacts)",
              ec="#2563eb", title_c="#1e40af")
    _flow_box(ax, 0.509, 0.085, 0.153, 0.195, "Non-TB-Profiler v7\n(n = 8,238)",
              "Excl. 137 TB-Prof.\nv7.0.1 R calls\nfrom n = 8,375\n\n38 residual R;\n5/38 rescued\n(0 WT artifacts)",
              ec="#2563eb", title_c="#1e40af")
    _flow_arrow(ax, 0.501, 0.765, 0.501, 0.713, "#1d4ed8")
    _flow_arrow(ax, 0.501, 0.560, 0.501, 0.503, "#1d4ed8")
    # Two INDEPENDENT forked arrows from n = 8,375 directly to each parallel subset box
    _flow_arrow(ax, 0.455, 0.365, 0.416, 0.283, "#1d4ed8")
    _flow_arrow(ax, 0.547, 0.365, 0.585, 0.283, "#1d4ed8")

    # Column C
    _flow_box(ax, 0.712, 0.755, 0.258, 0.150, "External 1: Shenzhen, China (n = 99)",
              "MDR/RR-TB (Li et al., 2026; 24 R / 75 S; 89.9% L2)\n"
              + r"BDQ $\rho$ = 0.538 | High-conf: 54.2% @ 100% Spec" + "\n"
              + "R + Gray: 66.7% @ 98.7% Spec | CFZ AUROC = 0.900",
              fc="#ffffff", ec="#c2410c", title_c="#9a3412", lw=1.7)
    _flow_box(ax, 0.712, 0.560, 0.258, 0.155, "External 2: South Africa (n = 428)",
              "KwaZulu-Natal (Ngema 2026; PRJNA1257273)\n"
              + "88 R / 340 S | AUROC = 0.960 (no retraining)\n"
              + "R + Gray: 92.0% @ 98.5% Spec (85.7% of 35 geno.)\n"
              + r"vs. WHO v2 (+LoF) $\it{p}$=0.0074; v7.0.1 $\it{p}$=0.0225" + "\n"
              + r"+ Raw WGS audit ($\it{n}$ = 744; 712 clean; 0 overlap)",
              fc="#fffbeb", ec="#d97706", title_c="#92400e", lw=1.7)
    _flow_box(ax, 0.712, 0.370, 0.258, 0.125, "Shenzhen Routine WGS (2013–2026)",
              "Non-overlapping w/ Li et al. (2026) (n = 1,183)\n"
              + "QC filter: excluded 13 hypermutators (>2,500 SNPs)",
              ec="#c2410c", title_c="#9a3412")
    _flow_box(ax, 0.712, 0.205, 0.258, 0.125, "Clean Surveillance Cohort (n = 1,170)",
              "99.15% Predicted S | 0.34% Gray | 0.51% High-conf.\n"
              + rf"10 alerts (100% pure {it_gene('Rv0678')}; 0 {it_gene('pepQ')} ms)",
              fc="#ffffff", ec="#c2410c", title_c="#9a3412", lw=1.6)
    _flow_box(ax, 0.712, 0.055, 0.258, 0.110, "External Sensitivity Checks",
              "Trivial non-syn. baseline & Hybrid Triage\n"
              + "Shenzhen BDQ ≥ 0.5 (AUROC = 0.914) & CFZ",
              fc="#ffffff", ec="#ea580c", title_c="#9a3412")
    _flow_arrow(ax, 0.841, 0.370, 0.841, 0.333, "#c2410c")
    _flow_arrow(ax, 0.841, 0.205, 0.841, 0.168, "#c2410c")

    # Cross-column arrows
    _flow_arrow(ax, 0.291, 0.295, 0.345, 0.635, "#0f766e", lw=1.5)
    _flow_arrow(ax, 0.657, 0.640, 0.709, 0.830, "#b91c1c", lw=1.5)
    _flow_arrow(ax, 0.657, 0.625, 0.709, 0.638, "#b91c1c", lw=1.5)
    _flow_arrow(ax, 0.657, 0.600, 0.709, 0.270, "#b91c1c", lw=1.2)

    save_fig(fig, "FigureS1_Study_Cohort_and_Variant_Flow")


def main() -> None:
    make_figure2()
    make_figure3()
    make_figure4()
    make_figure5()
    make_figure_s1_flow()
    print(f"\nAll Round-3 publication-grade figures ready in: {FIG_DIR}")


if __name__ == "__main__":
    main()
