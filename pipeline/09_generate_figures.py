"""Step 09: Generate Publication-Grade Figures (300 DPI PNG + Vector PDF)
for the Unified, Zero-Leakage 13-Feature Prior-Epistasis AMR-Hunter Manuscript.

Key upgrades:
- Figure 2A: True conserved CDS consequences + exact eligible-missense Boltz-2 percentages.
- Figure 2B: Exact CRyPTIC deconfounded main effects (incl. atpE, mmpL5 LoF & disruption) + Rv0678 × mmpL5 (LoF).
- Figure 2C: ALL 13 finalized RidgeCV model weights (zero omitted features).
- Figure 3A: Clean LOSO & 5x5 CV ablation with SD error bars on 20x random-permutation controls (no mixed AUROC/Recall axis confusion).
- Figure 3B-D: Synchronized 13-feature LOSO comparator benchmark, MIC strata, and gray-zone risk tiers.
- Figure 4B-C: Clopper-Pearson 95% CI error bars on ALL bars with zero legend overlap.
- Figure 5: Clean Shenzhen routine WGS surveillance (n = 1,170): 10-locus rare coding prevalence (lineage SNPs & intergenic excluded), driving mutation breakdown of all 20 flagged isolates, and three-tier call rates. ZERO confounded CMH, ZERO mislabeled fbiC.
- Figure S1: Clean CONSORT-style workflow synced to the unified 13-feature model.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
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
    """Figure 2: BDQ-SatDB Mutational Space, Deconfounded Effects, and ALL 13 RidgeCV Weights."""
    sat = pd.read_csv(RES_DIR / "merged_satdb_per_gene_audit.csv")
    main_eff = pd.read_csv(RES_DIR / "deconfounded_main_effects_mic.csv")
    epi_eff = pd.read_csv(RES_DIR / "deconfounded_epistasis_mic.csv")
    weights = pd.read_csv(RES_DIR / "merged_zero_leakage_receipt_weights.csv")

    fig, axes = plt.subplots(
        1, 3, figsize=(18.4, 5.6), dpi=300,
        gridspec_kw={"width_ratios": [1.0, 1.08, 1.06], "wspace": 0.58}
    )

    # Panel A: True Conserved Mutational Space + Exact Missense Boltz-2 Coverage
    ax = axes[0]
    sat_s = sat.sort_values("core_modeled_variants", ascending=True)
    y = np.arange(len(sat_s))
    ax.barh(y, sat_s["cds_boltz_scored"], color="#0f766e", label="CDS: Evo 2 + Boltz-2")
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
        ax.text(tot + 140, idx, f"{tot:,}{extra}", va="center", fontsize=7.4,
                fontweight="bold" if extra else "normal",
                color="#0f766e" if extra else "#0f172a")
    ax.set_yticks(y)
    ax.set_yticklabels([it_gene(g) for g in sat_s["gene"]], fontsize=9.0)
    ax.set_xlim(0, 10800)
    ax.set_xlabel(r"Core modeled variants ($\it{n}$ = 39,156)", fontsize=9.0)
    add_panel_label(ax, "A", "BDQ-SatDB core mutational space", x_offset=-0.16)
    ax.legend(fontsize=7.5, loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0")
    ax.text(0.98, 0.25, "* % of missense SNVs\n  with Boltz-2 structures", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.0, color="#0f766e")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Deconfounded Main Effects (incl. atpE, mmpL5 LoF & disruption) & Prior Efflux Epistasis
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
    ax.errorbar(bdf["beta"], yb, xerr=1.96 * bdf["se"], fmt="none", ecolor="#334155", elinewidth=1.2, capsize=3, zorder=3)
    ax.scatter(bdf["beta"], yb, c=cols, s=56, zorder=4, edgecolors="white", linewidth=0.6)
    for idx, r in enumerate(bdf.itertuples()):
        if "atpE" in r.label:
            annot = rf"{r.beta:+.2f} ($\it{{p}} = {r.p:.3f}$)"
        else:
            annot = rf"{r.beta:+.2f} ($\it{{q}} = {fmt_sci_p(r.q)}$)"
        if 0 < r.beta < 1.2:
            ax.text(r.beta + 0.05, idx + 0.22, annot, ha="left", va="bottom", fontsize=6.9,
                    zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.92))
        elif r.beta >= 2.5:
            ax.text(r.beta - 0.1, idx + 0.22, annot, ha="right", va="bottom", fontsize=6.9,
                    zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.92))
        else:
            ax.text(r.beta, idx + 0.22, annot, ha="center", va="bottom", fontsize=6.9,
                    zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.92))
    ax.set_yticks(yb)
    ax.set_yticklabels([italicize_genes(l) for l in bdf["label"]], fontsize=8.2)
    ax.set_xlim(-3.75, 6.45)
    ax.set_ylim(-0.6, len(bdf) - 0.05)
    ax.set_xlabel(r"Deconfounded $\Delta\log_2(\mathrm{MIC})$ (±95% CI)", fontsize=9.0)
    add_panel_label(ax, "B", "Deconfounded main and efflux effects", x_offset=-0.28)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: ALL 13 Finalized RidgeCV Weights
    ax = axes[2]
    all_w = weights.sort_values("delta_log2_mic_per_unit")
    yc = np.arange(len(all_w))
    w_cols = ["#be123c" if v > 0 else "#0f766e" for v in all_w["delta_log2_mic_per_unit"]]
    ax.axvline(0, color="#64748b", lw=1.0, ls="--")
    ax.barh(yc, all_w["delta_log2_mic_per_unit"], color=w_cols, height=0.64)
    for idx, r in enumerate(all_w.itertuples()):
        v = r.delta_log2_mic_per_unit
        ha = "left" if v >= 0 else "right"
        dx = 0.08 if v >= 0 else -0.08
        ax.text(v + dx, idx, f"{v:+.2f}", va="center", ha=ha, fontsize=7.4, fontweight="bold")

    def _clean_feat(f: str) -> str:
        s = (
            f.replace("epi_Rv0678_x_efflux", "EPI: Rv0678 × efflux disruption")
             .replace("atpE_aff_or_dis", "atpE disruption / affinity")
             .replace("_rare_disruption", " disruption")
             .replace("_rare_present", " rare (0/1)")
             .replace("bg_", "BG: ")
             .replace("_", " ")
        )
        return italicize_genes(s)

    ax.set_yticks(yc)
    ax.set_yticklabels([_clean_feat(f) for f in all_w["feature"]], fontsize=7.8)
    ax.set_xlim(-3.05, 2.75)
    ax.set_xlabel(r"Additive $\Delta\log_2(\mathrm{MIC})$ weight per unit", fontsize=9.0)
    add_panel_label(ax, "C", "All 13 finalized RidgeCV weights", x_offset=-0.34)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_fig(fig, "Figure2_Merged_SatDB_and_Epistasis")


def make_figure3() -> None:
    """Figure 3: Clean 13-Feature CRyPTIC Validation (LOSO & 5x5 CV Ablation with SD,
    Matched Comparators, MIC Strata, and Gray-Zone Risk Tiers)."""
    bench = pd.read_csv(RES_DIR / "merged_zero_leakage_benchmark.csv")
    comp = pd.read_csv(RES_DIR / "merged_fair_comparator_benchmark.csv")
    mic_str = pd.read_csv(RES_DIR / "merged_cryptic_mic_stratified_recall.csv")
    loso_pred = pd.read_csv(RES_DIR / "merged_zero_leakage_loso_predictions.csv")

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.4), dpi=300, gridspec_kw={"hspace": 0.34, "wspace": 0.25})

    # Panel A: Epistasis Ablation (Recall % ONLY — clean single unit, with SD error bars on 20x permutations!)
    ax = axes[0, 0]
    loso_b = bench[bench["scheme"] == "Leave_One_Site_Out"].sort_values("arm")
    cv_b = bench[bench["scheme"] == "Repeated_5x5_CV"].sort_values("arm")
    x = np.arange(3)
    w = 0.20
    lbls = ["Single-gene\n(12 features)", "Random-perm.\ncontrols (20×)", "AMR-Hunter\n(13 features)"]
    def _arr(df_s, col):
        return 100.0 * df_s[col].values
    def _sd(df_s, col):
        sc = f"{col}_sd"
        return 100.0 * df_s[sc].fillna(0.0).values if sc in df_s.columns else np.zeros(len(df_s))

    b1 = ax.bar(x - 1.5 * w, _arr(loso_b, "RY_recall_R"), w, yerr=_sd(loso_b, "RY_recall_R"), capsize=3,
                label="LOSO: R and Gray-zone sensitivity (true R)", color="#be123c")
    b2 = ax.bar(x - 0.5 * w, _arr(loso_b, "RY_recall_ElevMIC"), w, yerr=_sd(loso_b, "RY_recall_ElevMIC"), capsize=3,
                label="LOSO: recall at MIC ≥ 0.25 µg/mL", color="#d97706")
    b3 = ax.bar(x + 0.5 * w, _arr(cv_b, "RY_recall_R"), w, yerr=_sd(cv_b, "RY_recall_R"), capsize=3,
                label="5×5 CV: R and Gray-zone sensitivity (true R)", color="#1d4ed8")
    b4 = ax.bar(x + 1.5 * w, _arr(cv_b, "RY_recall_ElevMIC"), w, yerr=_sd(cv_b, "RY_recall_ElevMIC"), capsize=3,
                label="5×5 CV: recall at MIC ≥ 0.25 µg/mL", color="#0f766e")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.3, f"{h:.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.6)
    ax.set_ylim(0, 62)
    ax.set_ylabel("Sensitivity / recall (%)", fontsize=9.2)
    add_panel_label(ax, "A", "Within-fold epistasis ablation (LOSO & 5×5 CV)", x_offset=-0.12)
    ax.legend(fontsize=7.3, loc="upper left", ncol=1, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Matched-Denominator Comparators (n = 8,375)
    ax = axes[0, 1]
    m8 = comp[comp["cohort"] == "Matched_n8375"].copy()
    order = [
        ("WHO_v2_Plus_Generic_LoF", "WHO v2\n(+LoF)", "#64748b"),
        ("TB_Profiler_v7.0.1_who_v3", "TB-Profiler v7.0.1\n(WHO v3-based)", "#1d4ed8"),
        ("AMR_Hunter_ZeroLeak_LOSO_RED", "AMR-Hunter\nHigh-confidence R", "#dc2626"),
        ("AMR_Hunter_ZeroLeak_LOSO_RED_YELLOW", "AMR-Hunter\nR and Gray-zone", "#f59e0b"),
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
    bars = ax.bar(xb, sens, color=cols_b, width=0.56, yerr=[lo_err, hi_err], capsize=4, error_kw={"elinewidth": 1.1})
    for idx, (bar, s, sp) in enumerate(zip(bars, sens, specs)):
        ax.text(bar.get_x() + bar.get_width() / 2, s + hi_err[idx] + 1.8, f"{s:.1f}%\n(Spec {sp:.1f}%)",
                ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.plot([0, 0, 3, 3], [67, 70, 70, 67], color="#0f172a", lw=1.0)
    mcn = pd.read_csv(RES_DIR / "merged_fair_comparator_mcnemar.csv")
    p_who = float(mcn[(mcn["Method_A"] == "AMR_RY") & (mcn["Method_B"] == "WHO_v2_LoF")]["McNemar_Sens_p"].iloc[0])
    p_v7 = float(mcn[(mcn["Method_A"] == "AMR_RY") & (mcn["Method_B"] == "TB_Profiler_v7.0_WHOv3")]["McNemar_Sens_p"].iloc[0])
    p_who_str = f"{p_who:.5f}" if p_who < 0.001 else f"{p_who:.4f}"
    ax.text(1.5, 71.2, rf"McNemar $\it{{p}}$ = {p_who_str} vs. WHO v2 (+LoF) | $\it{{p}}$ = {p_v7:.2f} vs. v7.0.1",
            ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(xlbl, fontsize=8.0)
    ax.set_ylim(0, 82)
    ax.set_ylabel(r"Sensitivity on matched CRyPTIC (%, $\it{n}$ = 8,375)", fontsize=9.0)
    add_panel_label(ax, "B", "Matched-denominator comparator benchmark", x_offset=-0.12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Sensitivity Across Resistant MIC Strata
    ax = axes[1, 0]
    strata = ["R_0.5", "R_1.0", "R_ge2.0"]
    st_lbl = [
        "MIC = 0.5 µg/mL\n" + r"($\it{n}$ = 48)",
        "MIC = 1.0 µg/mL\n" + r"($\it{n}$ = 12)",
        "MIC ≥ 2.0 µg/mL\n" + r"($\it{n}$ = 11)",
    ]
    methods_c = [
        ("WHO_v2_Plus_LoF", "WHO v2 (+LoF)", "#64748b"),
        ("TB_Profiler_v7.0.1_who_v3", "TB-Profiler v7.0.1 (WHO v3-based)", "#1d4ed8"),
        ("AMR_Hunter_ZeroLeak_RED", "AMR-Hunter High-confidence R (q99)", "#dc2626"),
        ("AMR_Hunter_ZeroLeak_RY", "AMR-Hunter R and Gray-zone (q96)", "#f59e0b"),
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
            ax.text(bar.get_x() + bar.get_width() / 2, v + he + 1.4, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(st_lbl, fontsize=8.8)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Sensitivity within MIC stratum (%)", fontsize=9.2)
    add_panel_label(ax, "C", "Sensitivity across resistant MIC strata", x_offset=-0.12)
    ax.legend(fontsize=7.6, loc="upper right", frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel D: Three-Tier Risk Stratification Across True BDQ MIC Strata
    ax = axes[1, 1]
    loso_pred["mic_tier"] = np.where(
        loso_pred["bdq_binary_phenotype"] == "S",
        np.where(loso_pred["bdq_mic"].astype(str) == "0.25", "2_Gray_S_0.25", "1_Clear_S_le0.12"),
        np.where(loso_pred["bdq_mic"].astype(str) == "0.5", "3_Gray_R_0.5", "4_High_R_ge1.0"),
    )
    ct = pd.crosstab(loso_pred["mic_tier"], loso_pred["risk_tier_loso"], normalize="index") * 100.0
    tiers = ["1_Clear_S_le0.12", "2_Gray_S_0.25", "3_Gray_R_0.5", "4_High_R_ge1.0"]
    tlbl = [
        "Clear S\n" + r"(≤0.12, $\it{n}$=8,310)",
        "Gray-zone S\n" + r"(0.25, $\it{n}$=154)",
        "Low-level R\n" + r"(0.5, $\it{n}$=48)",
        "High-level R\n" + r"(≥1.0, $\it{n}$=23)",
    ]
    r_v = [ct.loc[t, "High_confidence_R"] if "High_confidence_R" in ct.columns else 0 for t in tiers]
    y_v = [ct.loc[t, "Gray_zone_alert"] if "Gray_zone_alert" in ct.columns else 0 for t in tiers]
    g_v = [ct.loc[t, "Predicted_S"] if "Predicted_S" in ct.columns else 0 for t in tiers]
    xd = np.arange(len(tiers))
    ax.bar(xd, r_v, color="#dc2626", label="High-confidence R (q99)")
    ax.bar(xd, y_v, bottom=r_v, color="#f59e0b", label="Gray-zone alert (q96)")
    ax.bar(xd, g_v, bottom=np.array(r_v) + np.array(y_v), color="#10b981", alpha=0.80, label="Predicted S")
    for i in range(len(tiers)):
        tot = r_v[i] + y_v[i]
        ax.text(i, min(tot + 2.5, 86), f"Flagged:\n{tot:.1f}%", ha="center", va="bottom",
                fontsize=7.9, fontweight="bold", color="#0f172a",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.6, alpha=0.82))
    ax.set_xticks(xd)
    ax.set_xticklabels(tlbl, fontsize=8.4)
    ax.set_xlabel("Measured BDQ MIC stratum (µg/mL)", fontsize=9.0, labelpad=6)
    ax.set_ylim(0, 124)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Isolate proportion (%)", fontsize=9.2)
    add_panel_label(ax, "D", "Three-tier risk stratification across MIC strata", x_offset=-0.12)
    ax.legend(fontsize=7.8, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.01))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_fig(fig, "Figure3_Merged_CRyPTIC_ZeroLeakage_Validation")


def make_figure4() -> None:
    """Figure 4: Dual-Continent Zero-Retraining External Validation with Clopper-Pearson 95% CI Error Bars."""
    sz = pd.read_csv(RES_DIR / "merged_shenzhen_locked_predictions.csv")
    sm = pd.read_csv(RES_DIR / "merged_shenzhen_locked_summary.csv")
    sa = pd.read_csv(RES_DIR / "merged_south_africa_locked_predictions.csv")
    sa_sm = pd.read_csv(RES_DIR / "merged_south_africa_locked_summary.csv")

    q99_m = float(pd.read_csv(RES_DIR / "merged_zero_leakage_receipt_weights.csv")["marginalized_q99_cutoff"].iloc[0])
    q96_m = float(pd.read_csv(RES_DIR / "merged_zero_leakage_receipt_weights.csv")["marginalized_q96_cutoff"].iloc[0])

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.8), dpi=300, gridspec_kw={"hspace": 0.34, "wspace": 0.28})

    # Panel A: Shenzhen Observed vs Predicted log2(MIC)
    ax = axes[0, 0]
    rng = np.random.default_rng(42)
    jitter = rng.normal(0, 0.08, size=len(sz))
    tl_colors = {"RED_Confirmed_R": "#dc2626", "YELLOW_GrayZone_Alert": "#f59e0b", "GREEN_Susceptible": "#10b981"}
    for tl, prefix in [("RED_Confirmed_R", "High-confidence R"), ("YELLOW_GrayZone_Alert", "Gray-zone alert"), ("GREEN_Susceptible", "Predicted S")]:
        sub = sz[sz["traffic_light"] == tl]
        idx = sub.index.values
        ax.scatter(sub["log2_mic"] + jitter[idx], sub["pred_log2_mic"], c=tl_colors[tl], s=48, alpha=0.88,
                   edgecolors="white", linewidth=0.5, label=rf"{prefix} ($\it{{n}}$={len(sub)})", zorder=4)
    ax.axvline(np.log2(0.18), color="#475569", ls=":", lw=1.1, label="Shenzhen CC (0.125/0.25 µg/mL)")
    ax.axhline(q99_m, color="#dc2626", ls="--", lw=1.0, alpha=0.8)
    ax.axhline(q96_m, color="#d97706", ls="--", lw=1.0, alpha=0.8)
    ax.text(-6.95, q99_m + 0.08, "CRyPTIC q99 (High-confidence R)", fontsize=7.4, color="#b91c1c", fontweight="bold")
    ax.text(-6.95, q96_m + 0.08, "CRyPTIC q96 (Gray-zone)", fontsize=7.4, color="#b45309", fontweight="bold")
    r_p, p_p = stats.pearsonr(sz["pred_log2_mic"], sz["log2_mic"])
    r_s, p_s = stats.spearmanr(sz["pred_log2_mic"], sz["log2_mic"])
    sz_auc = roc_auc_score(sz["y_R"], sz["pred_log2_mic"])
    sz_ap = average_precision_score(sz["y_R"], sz["pred_log2_mic"])
    sa_auc = roc_auc_score(sa["y_R"], sa["pred_log2_mic"])
    ax.text(
        0.03, 0.96,
        rf"Pearson $\it{{r}}$ = {r_p:.3f} ($\it{{p}} = {fmt_sci_p(p_p)}$)" + "\n"
        + rf"Spearman $\rho$ = {r_s:.3f} ($\it{{p}} = {fmt_sci_p(p_s)}$)" + "\n"
        + f"AUROC = {sz_auc:.3f} | AUPRC = {sz_ap:.3f}",
        transform=ax.transAxes, va="top", fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1")
    )
    ax.set_xlim(-7.2, 2.2)
    ax.set_ylim(-5.65, -1.95)
    ax.set_xlabel(r"Observed BDQ $\log_2(\mathrm{MIC})$ (µg/mL)", fontsize=9.2)
    ax.set_ylabel(r"Predicted $\log_2(\mathrm{MIC})$ score", fontsize=9.2)
    add_panel_label(ax, "A", r"Shenzhen MIC score stratification ($\it{n}$ = 99)", x_offset=-0.12)
    ax.legend(fontsize=7.3, loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", framealpha=0.95)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    def _plot_ext_bars(ax_p, sum_df, xlbls, ylim_top, brk_y, brk_txt, title_str, letter):
        x = np.array([0.0, 1.38, 2.76])
        w = 0.24
        m_order = [
            ("WHO_Catalogue_v2", "WHO v2", "#94a3b8"),
            ("TB_Profiler_v7_tbdb_WHOv3", "TB-Profiler v7.0.1 (WHO v3-based)", "#1d4ed8"),
            ("AMR_Hunter_Locked_RED_q99", "AMR-Hunter High-confidence R (q99)", "#dc2626"),
            ("AMR_Hunter_Locked_RY_q96", "AMR-Hunter R and Gray-zone (q96)", "#f59e0b"),
        ]
        for j, (mk, ml, mc) in enumerate(m_order):
            r = sum_df[sum_df["Method"] == mk].iloc[0]
            vals = [100 * r["Sensitivity"], 100 * r["Specificity"], 100 * r["PPV"]]
            cis = [r["Sens_CI95"], r["Spec_CI95"], r["PPV_CI95"]]
            lo_e = [max(0.0, vals[k] - 100 * float(cis[k].split("-")[0])) for k in range(3)]
            hi_e = [max(0.0, 100 * float(cis[k].split("-")[1]) - vals[k]) for k in range(3)]
            bars = ax_p.bar(x + (j - 1.5) * w, vals, w, label=ml, color=mc,
                            yerr=[lo_e, hi_e], capsize=2.8, error_kw={"elinewidth": 0.9, "ecolor": "#334155"})
            for k, (bar, v, he) in enumerate(zip(bars, vals, hi_e)):
                lbl_v = "100" if v >= 99.95 else f"{v:.1f}"
                y_pos = v + he + (1.6 if k == 0 else (1.5 if j in (0, 2) else 5.0))
                ax_p.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{lbl_v}%",
                          ha="center", va="bottom", fontsize=6.4, fontweight="bold")
        ax_p.plot([-1.5 * w, -1.5 * w, 1.5 * w, 1.5 * w], [brk_y - 3, brk_y, brk_y, brk_y - 3], color="#0f172a", lw=1.0)
        ax_p.text(0.0, brk_y + 1.4, brk_txt, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#b91c1c")
        ax_p.set_xticks(x)
        ax_p.set_xticklabels(xlbls, fontsize=8.8)
        ax_p.set_xlim(-0.70, 3.46)
        ax_p.set_ylim(0, ylim_top)
        ax_p.set_yticks([0, 20, 40, 60, 80, 100])
        ax_p.set_ylabel("Percentage (%)", fontsize=9.2)
        add_panel_label(ax_p, letter, title_str, x_offset=-0.12)
        ax_p.legend(fontsize=7.2, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
        ax_p.spines["top"].set_visible(False)
        ax_p.spines["right"].set_visible(False)

    _plot_ext_bars(
        axes[0, 1], sm,
        ["Sensitivity\n" + r"($\it{n}$ = 24 R)", "Specificity\n" + r"($\it{n}$ = 75 S)", "PPV"],
        142, 95,
        r"2.0× WHO v2 ($\it{p}$ = 0.039)" + "\n" + r"1.8× TB-Profiler v7.0.1 ($\it{p}$ = 0.070)",
        r"Shenzhen external validation ($\it{n}$ = 99)", "B"
    )
    _plot_ext_bars(
        axes[1, 0], sa_sm,
        ["Sensitivity\n" + r"($\it{n}$ = 88 R)", "Specificity\n" + r"($\it{n}$ = 340 S)", "PPV"],
        144, 109,
        r"vs. WHO v2: $\it{p}$ = 0.0023" + "\n" + r"vs. TB-Profiler v7.0.1: $\it{p}$ = 0.013",
        rf"South Africa external validation ($\it{{n}}$ = 428; AUROC = {sa_auc:.3f})", "C"
    )

    # Panel D: Non-WHO v2 Resistant Variants in South Africa
    ax = axes[1, 1]
    sa_nw = sa[(sa["y_R"] == 1) & (sa["who_v2_R"] == 0)].copy()
    sa_grp = (
        sa_nw.groupby("bdq_mut", as_index=False)
        .agg(n_iso=("y_R", "count"), n_v3=("who_v3_R", "sum"), n_red=("pred_RED", "sum"), n_ry=("pred_RY", "sum"))
        .sort_values(["n_ry", "n_red", "n_iso"], ascending=[True, True, True])
    )
    yd = np.arange(len(sa_grp))
    colors_d = ["#dc2626" if r.n_red > 0 else ("#f59e0b" if r.n_ry > 0 else "#cbd5e1") for r in sa_grp.itertuples()]
    ax.barh(yd, sa_grp["n_iso"], color=colors_d, height=0.68)
    for idx, r in enumerate(sa_grp.itertuples()):
        tag = "High-confidence R" if r.n_red > 0 else ("Gray-zone" if r.n_ry > 0 else "Missed")
        v3_tag = " [v7+]" if r.n_v3 > 0 else ""
        ax.text(r.n_iso + 0.08, idx, f"{int(r.n_iso)} ({tag}{v3_tag})", va="center", fontsize=7.2)
    ax.set_yticks(yd)
    ax.set_yticklabels([italicize_genes(m.replace("Upstream_ins", "upstream ins.")) for m in sa_grp["bdq_mut"]], fontsize=7.6)
    ax.set_xlim(0, 5.25)
    ax.set_xlabel(r"Non-WHO v2 BDQ-R isolates ($\it{n}$ = 21; 15/21 recovered)", fontsize=9.0)
    add_panel_label(ax, "D", r"South Africa non-WHO v2 resistant variants ($\it{n}$ = 21)", x_offset=-0.26)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_fig(fig, "Figure4_Merged_Shenzhen_Blind_Validation")


def make_figure5() -> None:
    """Figure 5: Clean Shenzhen Routine Clinical WGS Surveillance (n = 1,170).
    A: Rare coding variant prevalence across the 10 BDQ loci (lineage SNPs & intergenic excluded).
    B: Driving gene & variant-class profile of ALL 20 flagged isolates.
    C: Three-tier clinical alert burden (98.29% Predicted S, 1.20% Gray-zone, 0.51% High-confidence R).
    """
    panel = pd.read_csv(RES_DIR / "internal_expanded_panel_screen.csv")
    flags = pd.read_csv(RES_DIR / "merged_local_wgs_flagged_variants.csv")
    loc_tl = pd.read_csv(RES_DIR / "merged_local_wgs_locked_traffic_light.csv")

    fig, axes = plt.subplots(
        1, 3, figsize=(16.8, 5.2), dpi=300,
        gridspec_kw={"width_ratios": [1.05, 1.15, 0.90], "wspace": 0.42}
    )

    # Panel A: Clean 10-Locus Rare Coding Variant Prevalence (stacked LoF vs missense/other)
    ax = axes[0]
    sub_p = panel.sort_values("rare_coding_pct", ascending=True)
    y_a = np.arange(len(sub_p))
    lof_pct = 100.0 * sub_p["rare_lof_carriers"] / len(loc_tl)
    ms_pct = 100.0 * sub_p["rare_missense_other_carriers"] / len(loc_tl)
    ax.barh(y_a, lof_pct, color="#dc2626", label="Canonical LoF")
    ax.barh(y_a, ms_pct, left=lof_pct, color="#2563eb", label="Missense / other coding")
    for idx, r in enumerate(sub_p.itertuples()):
        ax.text(r.rare_coding_pct + 0.14, idx, f"{r.rare_coding_pct:.2f}% ({int(r.rare_coding_carriers)})",
                va="center", fontsize=7.6)
    ax.set_yticks(y_a)
    ax.set_yticklabels([it_gene(g) for g in sub_p["gene"]], fontsize=8.8)
    ax.set_xlim(0, 9.6)
    ax.set_xlabel("Rare coding variant prevalence (AF < 5%, %)", fontsize=9.0)
    add_panel_label(ax, "A", r"10-locus rare coding variants ($\it{n}$ = 1,170)", x_offset=-0.16)
    ax.legend(fontsize=7.6, loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Driving Genes of All Flagged Clinical WGS Isolates (n = 20)
    ax = axes[1]
    drv_ct = (
        flags.groupby(["driving_bdq_genes", "risk_tier"])
        .size()
        .unstack(fill_value=0)
    )
    for col in ("High_confidence_R", "Gray_zone_alert"):
        if col not in drv_ct.columns:
            drv_ct[col] = 0
    drv_ct["total"] = drv_ct["High_confidence_R"] + drv_ct["Gray_zone_alert"]
    drv_ct = drv_ct.sort_values("total", ascending=True)
    yb = np.arange(len(drv_ct))
    r_cnt = drv_ct["High_confidence_R"].values
    g_cnt = drv_ct["Gray_zone_alert"].values
    ax.barh(yb, r_cnt, color="#dc2626", height=0.55, label="High-confidence R (q99)")
    ax.barh(yb, g_cnt, left=r_cnt, color="#f59e0b", height=0.55, label="Gray-zone alert (q96)")
    for idx, (rv, gv) in enumerate(zip(r_cnt, g_cnt)):
        tot = int(rv + gv)
        parts = []
        if rv > 0:
            parts.append(f"{int(rv)} High-conf.")
        if gv > 0:
            parts.append(f"{int(gv)} Gray")
        ax.text(tot + 0.18, idx, f"{tot} ({', '.join(parts)})", va="center", fontsize=8.0, fontweight="bold")
    ax.set_yticks(yb)
    ax.set_yticklabels([it_gene(g) for g in drv_ct.index], fontsize=9.2)
    ax.set_xlim(0, max(drv_ct["total"]) + 4.8)
    ax.set_xlabel(rf"Flagged routine clinical WGS isolates ($\it{{n}}$ = {len(flags)})", fontsize=9.0)
    add_panel_label(ax, "B", "Primary driving locus of flagged alerts", x_offset=-0.18)
    ax.legend(fontsize=7.6, loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Three-Tier Call Distribution (n = 1,170)
    ax = axes[2]
    vc = loc_tl["risk_tier"].value_counts()
    cats = ["Predicted_S", "Gray_zone_alert", "High_confidence_R"]
    clbl = ["Predicted S", "Gray-zone alert\n(q96)", "High-confidence R\n(q99)"]
    vals = [int(vc.get(c, 0)) for c in cats]
    pcts = [100.0 * v / len(loc_tl) for v in vals]
    bars = ax.bar(clbl, pcts, color=["#10b981", "#f59e0b", "#dc2626"], width=0.52)
    for bar, v, p in zip(bars, vals, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2, p + 1.8,
            f"{p:.2f}%\n" + rf"($\it{{n}}$ = {v:,})",
            ha="center", va="bottom", fontsize=8.4, fontweight="bold"
        )
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Proportion of clinical cohort (%)", fontsize=9.0)
    add_panel_label(ax, "C", r"Routine clinical WGS call distribution ($\it{n}$ = 1,170)", x_offset=-0.16)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_fig(fig, "Figure5_Merged_Chinese_WGS_Surveillance")


def _flow_box(ax, x, y, w, h, title, body, fc="#ffffff", ec="#334155", title_c="#0f172a", body_c="#334155", lw=1.3):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.005,rounding_size=0.012",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h - 0.016, title, ha="center", va="top", fontsize=8.8, fontweight="bold", color=title_c, zorder=4)
    if body:
        ax.text(x + w / 2, y + (h - 0.032) / 2, body, ha="center", va="center", fontsize=7.6, color=body_c, linespacing=1.35, zorder=4)


def _flow_arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.4):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>,head_length=6.0,head_width=3.6",
        color=color, linewidth=lw, zorder=5, mutation_scale=1.0
    )
    ax.add_patch(arr)


def make_figure_s1_flow() -> None:
    """Supplementary Figure S1: Study Cohort, True Consequence Audit, and Unified 13-Feature Workflow."""
    fig, ax = plt.subplots(figsize=(15.2, 8.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    cols_meta = [
        (0.015, 0.305, "#f0fdfa", "#0f766e", "A   BDQ-SatDB Variant Space (Zero-Shot)"),
        (0.345, 0.315, "#eff6ff", "#1d4ed8", "B   CRyPTIC Global Cohort (13-Feature Model)"),
        (0.685, 0.300, "#fff7ed", "#c2410c", "C   External Validation & Clinical Surveillance"),
    ]
    for x0, w0, bg, ec, hdr in cols_meta:
        bg_box = FancyBboxPatch(
            (x0, 0.025), w0, 0.94, boxstyle="round,pad=0.006,rounding_size=0.015",
            facecolor=bg, edgecolor=ec, linewidth=1.2, zorder=1
        )
        ax.add_patch(bg_box)
        ax.text(x0 + 0.014, 0.943, hdr, ha="left", va="center", fontsize=9.6, fontweight="bold", color=ec, zorder=2)

    _flow_box(ax, 0.035, 0.785, 0.265, 0.120, "Raw Saturation Mutagenesis Table",
              "49,410 raw variant records across 10 BDQ loci\n(includes overlapping flanking/intergenic spans)",
              ec="#0d9488", title_c="#115e59")
    _flow_box(ax, 0.035, 0.610, 0.265, 0.120, "Genomic Deduplication",
              "45,516 unique SNVs on H37Rv\n(36,990 CDS + 8,526 flanking regulatory)",
              ec="#0d9488", title_c="#115e59")
    _flow_box(ax, 0.035, 0.435, 0.265, 0.120, "Exclude Unmodeled Regulatory Windows",
              rf"Removed 6,360 non-{it_gene('Rv0678')} flanking SNVs" + "\n(not used in feature extraction or scoring)",
              fc="#f8fafc", ec="#94a3b8", title_c="#475569")
    _flow_box(ax, 0.035, 0.210, 0.265, 0.170, "Core Modeled BDQ-SatDB (n = 39,156)",
              rf"• 26,227 missense | 9,607 syn | 1,156 LoF/stop" + "\n"
              + rf"• 100% Evo 2 scored (+ 2,166 {it_gene('Rv0678')} reg.)" + "\n"
              + "• 9,580 CDS Boltz-2 structures predicted\n"
              + rf"  ({it_gene('atpE')} 100%, {it_gene('Rv0678')} 79.5%, {it_gene('pepQ')} 63.6% ms)",
              fc="#ffffff", ec="#0f766e", title_c="#0f766e", lw=1.8)
    _flow_box(ax, 0.035, 0.055, 0.265, 0.110, "Phenotype-Blind Feature Folding",
              r"Continuous disruption $\in$ [0, 1] per rare variant" + "\nAF ≥ 5% split into 5 lineage background covariates",
              fc="#ffffff", ec="#0d9488", title_c="#115e59")
    _flow_arrow(ax, 0.167, 0.785, 0.167, 0.733, "#0f766e")
    _flow_arrow(ax, 0.167, 0.610, 0.167, 0.558, "#0f766e")
    _flow_arrow(ax, 0.167, 0.435, 0.167, 0.383, "#0f766e")
    _flow_arrow(ax, 0.167, 0.210, 0.167, 0.168, "#0f766e")

    _flow_box(ax, 0.365, 0.765, 0.275, 0.140, "CRyPTIC Global BDQ Cohort (n = 8,535)",
              "From 12,289 compendium (excl. 3,754 w/o HIGH BDQ MIC)\n"
              + "71 Resistant (MIC ≥ 0.5) / 8,464 Susceptible (≤ 0.25)\n"
              + "10 sites; incl. 154 gray-zone S at 0.25 µg/mL",
              ec="#1d4ed8", title_c="#1e3a8a", lw=1.8)
    _flow_box(ax, 0.365, 0.575, 0.275, 0.135, "Within-Fold 5×5 CV & LOSO Protocol",
              "13 biology-prior features (zero CV selection leakage):\n"
              + "• Site centering, RidgeCV weights (α = 1.0)\n"
              + "• Negative-class q99 (High-confidence R) & q96",
              ec="#2563eb", title_c="#1e40af")
    _flow_box(ax, 0.365, 0.395, 0.275, 0.125, "Matched-Denominator Benchmark (n = 8,375)",
              "Excluded 160 isolates missing TB-Profiler VCF runs\n"
              + "Head-to-head: WHO v2 (+LoF) & TB-Profiler v7.0.1",
              ec="#2563eb", title_c="#1e40af")
    _flow_box(ax, 0.365, 0.225, 0.275, 0.125, "Non-WHO v2 (+LoF) Stratified (n = 8,427)",
              "Excluded 108 isolates with WHO v2 (+LoF) R calls\n"
              + "Evaluates 53 missed R (unseen site transfer)",
              ec="#2563eb", title_c="#1e40af")
    _flow_box(ax, 0.365, 0.055, 0.275, 0.125, "Non-TB-Profiler v7.0.1 Stratified (n = 8,238)",
              "Excluded 137 TB-Profiler v7.0.1 R calls (from n = 8,375)\n"
              + "Evaluates 38 residual R (unseen site transfer)",
              ec="#2563eb", title_c="#1e40af")
    _flow_arrow(ax, 0.502, 0.765, 0.502, 0.713, "#1d4ed8")
    _flow_arrow(ax, 0.502, 0.575, 0.502, 0.523, "#1d4ed8")
    _flow_arrow(ax, 0.502, 0.395, 0.502, 0.353, "#1d4ed8")
    _flow_arrow(ax, 0.502, 0.225, 0.502, 0.183, "#1d4ed8")

    _flow_box(ax, 0.705, 0.755, 0.260, 0.150, "External 1: Shenzhen, China (n = 99)",
              "MDR/RR-TB (Li et al., 2026; 24 R / 75 S; 89.9% L2)\n"
              + r"BDQ $\it{r}$ = 0.645 | R & Gray: 66.7% @ 98.7% Spec" + "\n"
              + "CFZ cross-resistance AUROC = 0.904 (80% @ 98.7%)",
              fc="#ffffff", ec="#c2410c", title_c="#9a3412", lw=1.7)
    _flow_box(ax, 0.705, 0.560, 0.260, 0.155, "External 2: South Africa (n = 428)",
              "KwaZulu-Natal (Ngema 2026; PRJNA1257273)\n"
              + "88 R / 340 S | AUROC = 0.938 (No retraining)\n"
              + "R & Gray: 93.2% @ 98.5% Spec (88.6% of 35 geno.)\n"
              + r"(vs. WHO v2 $\it{p}$=0.002; vs. v7.0.1 $\it{p}$=0.013)",
              fc="#fffbeb", ec="#d97706", title_c="#92400e", lw=1.7)
    _flow_box(ax, 0.705, 0.370, 0.260, 0.125, "Shenzhen Routine WGS Intake (n = 1,183)",
              "Institutional TB-SMART isolates (73% Beijing)\n"
              + "QC filter: excluded 13 hypermutators (>2,500 SNPs)",
              ec="#c2410c", title_c="#9a3412")
    _flow_box(ax, 0.705, 0.205, 0.260, 0.125, "Clean Surveillance Cohort (n = 1,170)",
              "98.29% Predicted S | 1.20% Gray | 0.51% High-conf.\n"
              + "20 flagged isolates audited (all coding-only)",
              fc="#ffffff", ec="#c2410c", title_c="#9a3412", lw=1.6)
    _flow_box(ax, 0.705, 0.055, 0.260, 0.110, "External Sensitivity Checks",
              "Trivial non-synonymous baseline (CRyPTIC & ext.)\n"
              + "Unified Shenzhen BDQ ≥ 0.5 µg/mL breakpoint",
              fc="#ffffff", ec="#ea580c", title_c="#9a3412")
    _flow_arrow(ax, 0.835, 0.370, 0.835, 0.333, "#c2410c")
    _flow_arrow(ax, 0.835, 0.205, 0.835, 0.168, "#c2410c")

    _flow_arrow(ax, 0.303, 0.295, 0.362, 0.640, "#0f766e", lw=1.5)
    _flow_arrow(ax, 0.643, 0.655, 0.702, 0.830, "#b91c1c", lw=1.5)
    _flow_arrow(ax, 0.643, 0.640, 0.702, 0.638, "#b91c1c", lw=1.5)
    _flow_arrow(ax, 0.643, 0.615, 0.702, 0.270, "#b91c1c", lw=1.2)

    save_fig(fig, "FigureS1_Study_Cohort_and_Variant_Flow")


def main() -> None:
    make_figure2()
    make_figure3()
    make_figure4()
    make_figure5()
    make_figure_s1_flow()
    print(f"\nAll publication-grade figures (Figures 2-5 + Figure S1) ready in: {FIG_DIR}")


if __name__ == "__main__":
    main()
