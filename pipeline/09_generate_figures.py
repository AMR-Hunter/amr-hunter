"""Step 09: Generate Publication-Grade Figures (300 DPI PNG + Vector PDF)
for the Unified, 100% Zero-Leakage AMR-Hunter Manuscript.

Adheres to Genome Medicine / BMC / Nature publication standards:
- No top-level figure suptitles baked into images (titles belong in Figure Legends)
- Proper italicized bacterial gene nomenclature throughout (e.g., *Rv0678*, *mmpL5*, *atpE*)
- Proper mathematical typography (subscripts, italicized *p*, *q*, *r*, *n*, scientific notation)
- Academic three-tier clinical risk nomenclature (High-confidence R, Gray-zone alert, Predicted S)
- Generates Figures 2-5 + Supplementary Figure S1 (sample & variant flow diagram)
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
    "mtrA", "mtrB", "lpqB", "glpK", "pks13", "mmpL3",
    "ndhA", "ndh", "fbiC", "kasA", "pptT", "cydA", "cydB",
]
_GENE_PATTERN = re.compile(r"\b(" + "|".join(sorted(GENES, key=len, reverse=True)) + r")\b")


def it_gene(name: str) -> str:
    """Wrap a gene symbol in matplotlib italic mathtext."""
    return rf"$\it{{{name}}}$"


def italicize_genes(text: str) -> str:
    """Standardize mmpR -> Rv0678 and italicize all Mtb gene symbols in a label."""
    text = re.sub(r"\bmmpR5?\b", "Rv0678", text)
    return _GENE_PATTERN.sub(lambda m: rf"$\it{{{m.group(1)}}}$", text)


def fmt_sci_p(val: float) -> str:
    """Format a p/q-value in publication scientific notation (e.g., 3.4 × 10⁻¹¹)."""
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
    """Place a clean bold panel letter and concise left-aligned panel title."""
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
    """Figure 2: BDQ-SatDB Mutational Space, Deconfounded Effects, and Additive RidgeCV Weights."""
    sat = pd.read_csv(RES_DIR / "merged_satdb_per_gene_audit.csv")
    main_eff = pd.read_csv(RES_DIR / "deconfounded_main_effects_mic.csv")
    epi_eff = pd.read_csv(RES_DIR / "deconfounded_epistasis_mic.csv")
    weights = pd.read_csv(RES_DIR / "merged_zero_leakage_receipt_weights.csv")

    fig, axes = plt.subplots(
        1, 3, figsize=(18.2, 5.5), dpi=300,
        gridspec_kw={"width_ratios": [1.0, 1.08, 1.04], "wspace": 0.58}
    )

    # Panel A: Core Modeled BDQ-SatDB Space
    ax = axes[0]
    sat_s = sat.sort_values("core_modeled_variants", ascending=True)
    y = np.arange(len(sat_s))
    ax.barh(y, sat_s["cds_boltz_scored"], color="#0f766e", label="CDS: Evo 2 + Boltz-2")
    cds_evo_only = sat_s["unique_cds_variants"] - sat_s["cds_boltz_scored"]
    ax.barh(y, cds_evo_only, left=sat_s["cds_boltz_scored"], color="#38bdf8", label="CDS: Evo 2 triage / LoF")
    ax.barh(y, sat_s["modeled_reg_variants"], left=sat_s["unique_cds_variants"], color="#cbd5e1",
            label=rf"{it_gene('Rv0678')} regulatory: Evo 2")
    for idx, r in enumerate(sat_s.itertuples()):
        tot = int(r.core_modeled_variants)
        star = r" $\star$" if r.gene in ("atpE", "Rv0678", "pepQ") else ""
        ax.text(tot + 150, idx, f"{tot:,}{star}", va="center", fontsize=7.8,
                fontweight="bold" if star else "normal")
    ax.set_yticks(y)
    ax.set_yticklabels([it_gene(g) for g in sat_s["gene"]], fontsize=9.0)
    ax.set_xlim(0, 10800)
    ax.set_xlabel(r"Core modeled variants ($\it{n}$ = 39,156)", fontsize=9.0)
    add_panel_label(ax, "A", "BDQ-SatDB core mutational space", x_offset=-0.16)
    ax.legend(fontsize=7.6, loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0")
    ax.text(0.98, 0.25, r"$\star$ 100% eligible missense Boltz-2", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.2, color="#0f766e", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Site- & Lineage-Deconfounded Main & Epistatic Effects
    ax = axes[1]
    sel_items = []
    for g, feat, lbl in [
        ("Rv0678", "rare_disruption", "Rv0678 rare disruption"),
        ("pepQ", "rare_disruption", "pepQ rare disruption"),
        ("mmpL5", "rare_disruption", "mmpL5 rare disruption"),
        ("mmpS5", "rare_disruption", "mmpS5 rare disruption"),
    ]:
        r = main_eff[(main_eff["gene"] == g) & (main_eff["feature"] == feat)]
        if len(r):
            r = r.iloc[0]
            sel_items.append((lbl, float(r["delta_log2_mic"]), float(r["se"]), float(r["fdr_q"])))

    for mode_val, ga, gb, lbl in [
        ("disruption_x_lof", "Rv0678", "mmpL5", "Rv0678 × mmpL5 (LoF)"),
        ("bg_x_rare_carrier", "Rv1979c", "bg_mtrB_p_Met517Leu", "Rv1979c × mtrB Met517Leu"),
        ("carrier_x_carrier", "mmpL5", "glpK", "mmpL5 × glpK (rare)"),
    ]:
        r = epi_eff[
            (epi_eff["mode"] == mode_val)
            & (epi_eff["gene_a"] == ga)
            & (epi_eff["gene_b"] == gb)
        ]
        if len(r):
            r = r.iloc[0]
            sel_items.append((lbl, float(r["epistasis_beta_mic"]), float(r["se"]), float(r["fdr_q"])))

    bdf = pd.DataFrame(sel_items, columns=["label", "beta", "se", "q"]).sort_values("beta")
    yb = np.arange(len(bdf))
    cols = ["#be123c" if v > 0 else "#0284c7" for v in bdf["beta"]]
    ax.axvline(0, color="#64748b", lw=1.0, ls="--", zorder=1)
    ax.errorbar(bdf["beta"], yb, xerr=1.96 * bdf["se"], fmt="none", ecolor="#334155", elinewidth=1.2, capsize=3, zorder=3)
    ax.scatter(bdf["beta"], yb, c=cols, s=56, zorder=4, edgecolors="white", linewidth=0.6)
    for idx, r in enumerate(bdf.itertuples()):
        q_str = fmt_sci_p(r.q)
        annot = rf"{r.beta:+.2f} ($\it{{q}} = {q_str}$)"
        if 0 < r.beta < 0.9:
            ax.text(r.beta + 0.05, idx + 0.21, annot, ha="left", va="bottom", fontsize=7.0,
                    zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.92))
        elif -0.9 < r.beta < 0:
            ax.text(r.beta - 0.05, idx + 0.21, annot, ha="right", va="bottom", fontsize=7.0,
                    zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.92))
        else:
            ax.text(r.beta, idx + 0.21, annot, ha="center", va="bottom", fontsize=7.0,
                    zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.92))
    ax.set_yticks(yb)
    ax.set_yticklabels([italicize_genes(l) for l in bdf["label"]], fontsize=8.3)
    ax.set_xlim(-3.75, 2.75)
    ax.set_ylim(-0.6, len(bdf) - 0.1)
    ax.set_xlabel(r"Deconfounded $\Delta\log_2(\mathrm{MIC})$ (±95% CI)", fontsize=9.0)
    add_panel_label(ax, "B", "Deconfounded main and epistatic effects", x_offset=-0.28)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Additive Feature Weights (RidgeCV, top 13 by |delta_log2_mic_per_unit|)
    ax = axes[2]
    top_w = (
        weights.reindex(weights["delta_log2_mic_per_unit"].abs().sort_values(ascending=False).index)
        .head(13)
        .sort_values("delta_log2_mic_per_unit")
    )
    yc = np.arange(len(top_w))
    w_cols = ["#be123c" if v > 0 else "#0f766e" for v in top_w["delta_log2_mic_per_unit"]]
    ax.axvline(0, color="#64748b", lw=1.0, ls="--")
    ax.barh(yc, top_w["delta_log2_mic_per_unit"], color=w_cols, height=0.64)
    for idx, r in enumerate(top_w.itertuples()):
        v = r.delta_log2_mic_per_unit
        ha = "left" if v >= 0 else "right"
        dx = 0.09 if v >= 0 else -0.09
        ax.text(v + dx, idx, f"{v:+.2f}", va="center", ha=ha, fontsize=7.5, fontweight="bold")

    def _clean_feat(f: str) -> str:
        s = (
            f.replace("epi_Rv0678_x_efflux_collapse", "EPI: Rv0678 × efflux disruption")
             .replace("epi_Rv1979c_x_mtrB517", "EPI: Rv1979c × mtrB Met517Leu")
             .replace("epi_", "EPI: ")
             .replace("atpE_aff_or_dis", "atpE disruption / affinity")
             .replace("_rare_disruption", " disruption")
             .replace("_rare_present", " rare")
             .replace("Rv0678_reg", "Rv0678 regulatory")
             .replace("bg_", "BG: ")
             .replace("_", " ")
        )
        return italicize_genes(s)

    ax.set_yticks(yc)
    ax.set_yticklabels([_clean_feat(f) for f in top_w["feature"]], fontsize=7.9)
    ax.set_xlim(-2.85, 3.25)
    ax.set_xlabel(r"Additive $\Delta\log_2(\mathrm{MIC})$ weight per unit", fontsize=9.0)
    add_panel_label(ax, "C", "Additive feature weights (RidgeCV)", x_offset=-0.32)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_fig(fig, "Figure2_Merged_SatDB_and_Epistasis")


def make_figure3() -> None:
    """Figure 3: CRyPTIC (n=8,535) Zero-Leakage LOSO Ablation, Matched Comparators, MIC Strata & Risk Tiers."""
    bench = pd.read_csv(RES_DIR / "merged_zero_leakage_benchmark.csv")
    comp = pd.read_csv(RES_DIR / "merged_fair_comparator_benchmark.csv")
    mic_str = pd.read_csv(RES_DIR / "merged_cryptic_mic_stratified_recall.csv")
    loso_pred = pd.read_csv(RES_DIR / "merged_zero_leakage_loso_predictions.csv")

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 10.2), dpi=300, gridspec_kw={"hspace": 0.34, "wspace": 0.24})

    # Panel A: LOSO Ablation
    ax = axes[0, 0]
    loso = bench[bench["scheme"] == "Leave_One_Site_Out"].sort_values("arm")
    x = np.arange(len(loso))
    w = 0.25
    lbls = ["Single-gene\nEvo 2 + Boltz-2", "Random-permutation\ncontrols (20×)", "AMR-Hunter\n(full epistasis)"]
    b1 = ax.bar(x - w, 100 * loso["elevated_auroc"], w, label="Elevated-MIC AUROC (×100)", color="#0f766e")
    b2 = ax.bar(x, 100 * loso["RY_recall_R"], w, label="R and Gray-zone sensitivity (true R)", color="#be123c")
    b3 = ax.bar(x + w, 100 * loso["RY_recall_ElevMIC"], w, label="R and Gray-zone recall (MIC ≥ 0.25)", color="#d97706")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.8)
    ax.set_ylim(0, 96)
    ax.set_ylabel("Percentage / Score (%)", fontsize=9.2)
    add_panel_label(ax, "A", "Leave-one-site-out (LOSO) ablation", x_offset=-0.12)
    ax.legend(fontsize=7.8, loc="upper left", frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Fair Matched-Denominator Comparators (n = 8,375)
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
    ax.plot([0, 0, 3, 3], [71, 74, 74, 71], color="#0f172a", lw=1.0)
    ax.text(1.5, 75.2, r"McNemar $\it{p} = 7.6 \times 10^{-6}$ vs. WHO v2 (+LoF)",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(xlbl, fontsize=8.0)
    ax.set_ylim(0, 86)
    ax.set_ylabel(r"Sensitivity on matched CRyPTIC (%, $\it{n}$ = 8,375)", fontsize=9.0)
    add_panel_label(ax, "B", "Matched-denominator comparator benchmark", x_offset=-0.12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Sensitivity Stratified by Resistant BDQ MIC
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
        vals = [100 * float(mic_str[(mic_str["mic_stratum"] == s) & (mic_str["method"] == mk)]["Sensitivity"].iloc[0]) for s in strata]
        pos = xc + (j - 1.5) * wc
        b = ax.bar(pos, vals, wc, label=ml, color=mc)
        for bar, v in zip(b, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(st_lbl, fontsize=8.8)
    ax.set_ylim(0, 90)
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
    ct = pd.crosstab(loso_pred["mic_tier"], loso_pred["traffic_light_loso"], normalize="index") * 100.0
    tiers = ["1_Clear_S_le0.12", "2_Gray_S_0.25", "3_Gray_R_0.5", "4_High_R_ge1.0"]
    tlbl = [
        "Clear S\n" + r"(≤0.12, $\it{n}$=8,310)",
        "Gray-zone S\n" + r"(0.25, $\it{n}$=154)",
        "Low-level R\n" + r"(0.5, $\it{n}$=48)",
        "High-level R\n" + r"(≥1.0, $\it{n}$=23)",
    ]
    r_v = [ct.loc[t, "RED_Confirmed_R"] if "RED_Confirmed_R" in ct.columns else 0 for t in tiers]
    y_v = [ct.loc[t, "YELLOW_GrayZone_Alert"] if "YELLOW_GrayZone_Alert" in ct.columns else 0 for t in tiers]
    g_v = [ct.loc[t, "GREEN_Susceptible"] if "GREEN_Susceptible" in ct.columns else 0 for t in tiers]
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
    """Figure 4: Strictly Locked Dual-Continent Blind External Validation
    (A-B: Shenzhen, China, n = 99; C-D: KwaZulu-Natal, South Africa, n = 428).
    """
    sz = pd.read_csv(RES_DIR / "merged_shenzhen_locked_predictions.csv")
    sm = pd.read_csv(RES_DIR / "merged_shenzhen_locked_summary.csv")
    sa = pd.read_csv(RES_DIR / "merged_south_africa_locked_predictions.csv")
    sa_sm = pd.read_csv(RES_DIR / "merged_south_africa_locked_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.6), dpi=300, gridspec_kw={"hspace": 0.34, "wspace": 0.28})

    # Panel A: Shenzhen Observed vs Predicted log2(MIC)
    ax = axes[0, 0]
    rng = np.random.default_rng(42)
    jitter = rng.normal(0, 0.08, size=len(sz))
    tl_colors = {
        "RED_Confirmed_R": "#dc2626",
        "YELLOW_GrayZone_Alert": "#f59e0b",
        "GREEN_Susceptible": "#10b981",
    }
    for tl, prefix in [
        ("RED_Confirmed_R", "High-confidence R"),
        ("YELLOW_GrayZone_Alert", "Gray-zone alert"),
        ("GREEN_Susceptible", "Predicted S"),
    ]:
        sub = sz[sz["traffic_light"] == tl]
        idx = sub.index.values
        ax.scatter(
            sub["log2_mic"] + jitter[idx], sub["pred_log2_mic"],
            c=tl_colors[tl], s=48, alpha=0.88, edgecolors="white", linewidth=0.5,
            label=rf"{prefix} ($\it{{n}}$={len(sub)})", zorder=4
        )
    ax.axvline(np.log2(0.18), color="#475569", ls=":", lw=1.1, label="Clinical CC (0.125/0.25 µg/mL)")
    ax.axhline(-4.1075, color="#dc2626", ls="--", lw=1.0, alpha=0.8)
    ax.axhline(-4.7747, color="#d97706", ls="--", lw=1.0, alpha=0.8)
    ax.text(-6.95, -4.02, "CRyPTIC q99 (High-confidence R)", fontsize=7.5, color="#b91c1c", fontweight="bold")
    ax.text(-6.95, -4.69, "CRyPTIC q96 (Gray-zone)", fontsize=7.5, color="#b45309", fontweight="bold")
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
        transform=ax.transAxes, va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1")
    )
    ax.set_xlim(-7.2, 2.2)
    ax.set_ylim(-5.65, -1.95)
    ax.set_xlabel(r"Observed BDQ $\log_2(\mathrm{MIC})$ (µg/mL)", fontsize=9.2)
    ax.set_ylabel(r"Predicted $\log_2(\mathrm{MIC})$", fontsize=9.2)
    add_panel_label(ax, "A", r"Shenzhen quantitative MIC modeling ($\it{n}$ = 99)", x_offset=-0.12)
    ax.legend(fontsize=7.5, loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", framealpha=0.95)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Shenzhen Diagnostic Performance vs WHO v2 & TB-Profiler v7 (tbdb/WHO v3)
    ax = axes[0, 1]
    x = np.array([0.0, 1.32, 2.64])
    w = 0.23
    m_order = [
        ("WHO_Catalogue_v2", "WHO v2", "#94a3b8"),
        ("TB_Profiler_v7_tbdb_WHOv3", "TB-Profiler v7.0.1 (WHO v3-based)", "#1d4ed8"),
        ("AMR_Hunter_Locked_RED_q99", "AMR-Hunter High-confidence R (q99)", "#dc2626"),
        ("AMR_Hunter_Locked_RY_q96", "AMR-Hunter R and Gray-zone (q96)", "#f59e0b"),
    ]
    for j, (mk, ml, mc) in enumerate(m_order):
        r = sm[sm["Method"] == mk].iloc[0]
        vals = [100 * r["Sensitivity"], 100 * r["Specificity"], 100 * r["PPV"]]
        bars = ax.bar(x + (j - 1.5) * w, vals, w, label=ml, color=mc)
        for k, (bar, v) in enumerate(zip(bars, vals)):
            lbl_v = "100" if v >= 99.95 else f"{v:.1f}"
            y_pad = (1.5 if j in (0, 2) else 5.2) if k in (1, 2) else 1.5
            ax.text(bar.get_x() + bar.get_width() / 2, v + y_pad, f"{lbl_v}%",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.plot([-1.5 * w, -1.5 * w, 1.5 * w, 1.5 * w], [76, 80, 80, 76], color="#0f172a", lw=1.0)
    ax.text(0.0, 81.5, r"2.0× WHO v2 ($\it{p}$ = 0.039)" + "\n" + r"1.8× TB-Profiler v7.0.1 ($\it{p}$ = 0.070)",
            ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#b91c1c")
    ax.set_xticks(x)
    ax.set_xticklabels([
        "Sensitivity\n" + r"($\it{n}$ = 24 R)",
        "Specificity\n" + r"($\it{n}$ = 75 S)",
        "PPV",
    ], fontsize=8.8)
    ax.set_xlim(-0.68, 3.32)
    ax.set_ylim(0, 134)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Percentage (%)", fontsize=9.2)
    add_panel_label(ax, "B", r"Shenzhen blind validation ($\it{n}$ = 99)", x_offset=-0.12)
    ax.legend(fontsize=7.2, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: South Africa (Ngema 2026, n = 428) Diagnostic Performance vs WHO v2 & TB-Profiler v7
    ax = axes[1, 0]
    for j, (mk, ml, mc) in enumerate(m_order):
        r = sa_sm[sa_sm["Method"] == mk].iloc[0]
        vals = [100 * r["Sensitivity"], 100 * r["Specificity"], 100 * r["PPV"]]
        bars = ax.bar(x + (j - 1.5) * w, vals, w, label=ml, color=mc)
        for k, (bar, v) in enumerate(zip(bars, vals)):
            y_pad = (1.5 if j in (0, 2) else 5.2) if k in (1, 2) else 1.5
            ax.text(bar.get_x() + bar.get_width() / 2, v + y_pad, f"{v:.1f}%",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.plot([-1.5 * w, -1.5 * w, 1.5 * w, 1.5 * w], [100, 103.5, 103.5, 100], color="#0f172a", lw=1.0)
    ax.text(0.0, 105.0, r"vs. WHO v2: $\it{p}$ = 0.0023" + "\n" + r"vs. TB-Profiler v7.0.1: $\it{p}$ = 0.013",
            ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#b91c1c")
    ax.set_xticks(x)
    ax.set_xticklabels([
        "Sensitivity\n" + r"($\it{n}$ = 88 R)",
        "Specificity\n" + r"($\it{n}$ = 340 S)",
        "PPV",
    ], fontsize=8.8)
    ax.set_xlim(-0.68, 3.32)
    ax.set_ylim(0, 140)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Percentage (%)", fontsize=9.2)
    add_panel_label(ax, "C", rf"South Africa blind validation ($\it{{n}}$ = 428; AUROC = {sa_auc:.3f})", x_offset=-0.12)
    ax.legend(fontsize=7.2, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel D: Non-WHO v2 Resistant Variant Recovery Across Both Continents
    ax = axes[1, 1]
    # Show per-variant non-WHO v2 BDQ-R isolates recovered in South Africa (15/21) & Shenzhen (8/16)
    sa_nw = sa[(sa["y_R"] == 1) & (sa["who_v2_R"] == 0)].copy()
    sa_grp = (
        sa_nw.groupby("bdq_mut", as_index=False)
        .agg(
            n_iso=("y_R", "count"),
            n_v3=("who_v3_R", "sum"),
            n_red=("pred_RED", "sum"),
            n_ry=("pred_RY", "sum"),
            pred=("pred_log2_mic", "mean"),
        )
        .sort_values(["n_ry", "n_red", "n_iso"], ascending=[True, True, True])
    )
    yd = np.arange(len(sa_grp))
    colors_d = [
        "#dc2626" if r.n_red > 0 else ("#f59e0b" if r.n_ry > 0 else "#cbd5e1")
        for r in sa_grp.itertuples()
    ]
    ax.barh(yd, sa_grp["n_iso"], color=colors_d, height=0.68)
    for idx, r in enumerate(sa_grp.itertuples()):
        tag = "High-confidence R" if r.n_red > 0 else ("Gray-zone" if r.n_ry > 0 else "Missed")
        v3_tag = " [v7+]" if r.n_v3 > 0 else ""
        ax.text(r.n_iso + 0.08, idx, f"{int(r.n_iso)} ({tag}{v3_tag})", va="center", fontsize=7.2)
    ax.set_yticks(yd)
    clean_muts = [
        italicize_genes(m.replace("Upstream_ins", "upstream ins."))
        for m in sa_grp["bdq_mut"]
    ]
    ax.set_yticklabels(clean_muts, fontsize=7.6)
    ax.set_xlim(0, 5.25)
    ax.set_xlabel(r"Non-WHO v2 BDQ-R isolates ($\it{n}$ = 21; 15/21 recovered)", fontsize=9.0)
    add_panel_label(ax, "D", r"South Africa non-WHO v2 resistant variants ($\it{n}$ = 21)", x_offset=-0.26)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    save_fig(fig, "Figure4_Merged_Shenzhen_Blind_Validation")


def make_figure5() -> None:
    """Figure 5: Real-World Chinese Clinical WGS Surveillance (n = 1,170 clean isolates)."""
    panel = pd.read_csv(RES_DIR / "internal_expanded_panel_screen.csv")
    cmh = pd.read_csv(RES_DIR / "internal_convergent_epistasis_deconfounded.csv")
    loc_tl = pd.read_csv(RES_DIR / "merged_local_wgs_locked_traffic_light.csv")

    fig, axes = plt.subplots(
        1, 3, figsize=(16.8, 5.2), dpi=300,
        gridspec_kw={"width_ratios": [1.05, 1.15, 0.92], "wspace": 0.42}
    )

    # Panel A: 2026 CRISPRi Essential Targets vs BDQ Core Rare Prevalence
    ax = axes[0]
    focus = [
        "pks13", "mmpL3", "mmpL5", "Rv1979c", "ndhA", "fbiC", "glpK",
        "kasA", "ndh", "cydA", "cydB", "pptT", "pepQ", "Rv0678", "atpE"
    ]
    sub_p = panel[panel["gene"].isin(focus)].sort_values("rare_pct", ascending=True)
    y_a = np.arange(len(sub_p))
    crispri_set = {"pks13", "mmpL3", "ndh", "ndhA", "kasA", "pptT", "cydA", "cydB"}
    cols = [
        "#0f766e" if g in crispri_set else ("#7c3aed" if g == "fbiC" else "#2563eb")
        for g in sub_p["gene"]
    ]
    ax.barh(y_a, sub_p["rare_pct"], color=cols)
    for idx, r in enumerate(sub_p.itertuples()):
        ax.text(r.rare_pct + 0.16, idx, f"{r.rare_pct:.1f}% ({int(r.rare_carriers_AFlt5pct)})",
                va="center", fontsize=7.4)
    ax.set_yticks(y_a)
    ax.set_yticklabels([it_gene(g) for g in sub_p["gene"]], fontsize=8.6)
    ax.set_xlim(0, 12.6)
    ax.set_xlabel("Rare variant prevalence (AF < 5%, %)", fontsize=9.0)
    add_panel_label(ax, "A", r"Rare variant prevalence ($\it{n}$ = 1,170)", x_offset=-0.16)
    # Clean color legend
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#0f766e", label="CRISPRi BDQ-linked targets"),
        Patch(facecolor="#2563eb", label="BDQ core loci"),
        Patch(facecolor="#7c3aed", label=rf"DLM/CFZ control ({it_gene('fbiC')})"),
    ]
    ax.legend(handles=handles, fontsize=7.4, loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Top Known-Panel Convergent Co-Mutation Pairs (20-Subclade CMH)
    ax = axes[1]
    known_cmh = cmh[
        (cmh["is_known_panel"] == 1)
        & (cmh["fdr_q"] < 0.05)
        & np.isfinite(cmh["cmh_odds_ratio"])
        & (cmh["cmh_odds_ratio"] < 1e4)
    ].copy()
    known_cmh["pair_key"] = known_cmh.apply(
        lambda r: tuple(sorted([str(r["seed_gene"]), str(r["partner_gene"])])), axis=1
    )
    known_cmh = (
        known_cmh.sort_values("cmh_p_value")
        .drop_duplicates("pair_key")
        .head(10)
        .sort_values("cmh_odds_ratio", ascending=True)
    )
    plbls = [
        f"{it_gene(r.seed_gene)} × {it_gene(r.partner_gene)}\n({int(r.co_carriers)} iso, {int(r.n_independent_clades)} clades)"
        for r in known_cmh.itertuples()
    ]
    yp = np.arange(len(known_cmh))
    ax.barh(yp, np.log10(known_cmh["cmh_odds_ratio"]), color="#0284c7", height=0.62)
    for idx, r in enumerate(known_cmh.itertuples()):
        q_str = fmt_sci_p(r.fdr_q)
        ax.text(
            np.log10(r.cmh_odds_ratio) + 0.04, idx,
            rf"OR = {r.cmh_odds_ratio:.1f} ($\it{{q}} = {q_str}$)",
            va="center", fontsize=7.2
        )
    ax.set_yticks(yp)
    ax.set_yticklabels(plbls, fontsize=7.6)
    ax.set_xlim(0, max(np.log10(known_cmh["cmh_odds_ratio"])) + 1.15)
    ax.set_xlabel(r"20-subclade CMH $\log_{10}(\mathrm{Odds\ Ratio})$", fontsize=9.0)
    add_panel_label(ax, "B", "Phylogenetically deconfounded co-mutation", x_offset=-0.26)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Locked Zero-Leakage Specificity Stress Test (n = 1,170)
    ax = axes[2]
    vc = loc_tl["traffic_light"].value_counts()
    cats = ["GREEN_Susceptible", "YELLOW_GrayZone_Alert", "RED_Confirmed_R"]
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
    """Supplementary Figure S1: CONSORT-style Study Cohort, Variant Filtering, and Leakage-Isolation Diagram."""
    fig, ax = plt.subplots(figsize=(15.2, 8.2), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Column headers (3 clean tracks)
    cols_meta = [
        (0.015, 0.305, "#f0fdfa", "#0f766e", "A   BDQ-SatDB Variant Space (Zero-Shot)"),
        (0.345, 0.315, "#eff6ff", "#1d4ed8", "B   CRyPTIC Global Cohort (Discovery & LOSO)"),
        (0.685, 0.300, "#fff7ed", "#c2410c", "C   External Blind & Clinical Surveillance"),
    ]
    for x0, w0, bg, ec, hdr in cols_meta:
        bg_box = FancyBboxPatch(
            (x0, 0.025), w0, 0.94, boxstyle="round,pad=0.006,rounding_size=0.015",
            facecolor=bg, edgecolor=ec, linewidth=1.2, zorder=1
        )
        ax.add_patch(bg_box)
        ax.text(x0 + 0.014, 0.943, hdr, ha="left", va="center", fontsize=9.6, fontweight="bold", color=ec, zorder=2)

    # --- Track A: BDQ-SatDB ---
    _flow_box(
        ax, 0.035, 0.785, 0.265, 0.120,
        "Raw Saturation Mutagenesis Table",
        "49,410 raw variant records across 10 BDQ loci\n(includes overlapping flanking/intergenic spans)",
        ec="#0d9488", title_c="#115e59"
    )
    _flow_box(
        ax, 0.035, 0.610, 0.265, 0.120,
        "Genomic Deduplication",
        "45,516 unique SNVs on H37Rv\n(36,990 CDS + 8,526 flanking regulatory)",
        ec="#0d9488", title_c="#115e59"
    )
    _flow_box(
        ax, 0.035, 0.435, 0.265, 0.120,
        "Exclude Unmodeled Regulatory Windows",
        rf"Removed 6,360 non-{it_gene('Rv0678')} flanking SNVs" + "\n(not used in feature extraction or scoring)",
        fc="#f8fafc", ec="#94a3b8", title_c="#475569"
    )
    _flow_box(
        ax, 0.035, 0.210, 0.265, 0.170,
        "Core Modeled BDQ-SatDB (n = 39,156)",
        rf"• 36,990 CDS SNVs (10 loci) + 2,166 {it_gene('Rv0678')} reg." + "\n"
        + "• 100% Evo 2 (7B) sequence-constraint scored\n"
        + "• 9,580 CDS Boltz-2 structures predicted\n"
        + rf"  (100% eligible missense in {it_gene('atpE')}, {it_gene('Rv0678')}, {it_gene('pepQ')})",
        fc="#ffffff", ec="#0f766e", title_c="#0f766e", lw=1.8
    )
    _flow_box(
        ax, 0.035, 0.055, 0.265, 0.110,
        "Phenotype-Blind Feature Folding",
        r"Continuous disruption $\in$ [0, 1] per rare variant" + "\nAF ≥ 5% split into 8 lineage background covariates",
        fc="#ffffff", ec="#0d9488", title_c="#115e59"
    )
    _flow_arrow(ax, 0.167, 0.785, 0.167, 0.733, "#0f766e")
    _flow_arrow(ax, 0.167, 0.610, 0.167, 0.558, "#0f766e")
    _flow_arrow(ax, 0.167, 0.435, 0.167, 0.383, "#0f766e")
    _flow_arrow(ax, 0.167, 0.210, 0.167, 0.168, "#0f766e")

    # --- Track B: CRyPTIC Global Cohort ---
    _flow_box(
        ax, 0.365, 0.765, 0.275, 0.140,
        "CRyPTIC Global BDQ Cohort (n = 8,535)",
        "QC-passed WGS + quantitative BDQ MIC (10 sites)\n"
        + r"71 Resistant (MIC ≥ 0.5) / 8,464 Susceptible (≤ 0.25)" + "\n"
        + "Includes 154 gray-zone S isolates at 0.25 µg/mL",
        ec="#1d4ed8", title_c="#1e3a8a", lw=1.8
    )
    _flow_box(
        ax, 0.365, 0.575, 0.275, 0.135,
        "Within-Fold 5×5 CV & LOSO Protocol",
        "Fitted strictly inside training folds:\n"
        + "• Site centering, RidgeCV weight estimation\n"
        + "• Negative-class q99 (High-confidence R) & q96 (Gray-zone)",
        ec="#2563eb", title_c="#1e40af"
    )
    _flow_box(
        ax, 0.365, 0.395, 0.275, 0.125,
        "Matched-Denominator Benchmark (n = 8,375)",
        "Excluded 160 isolates missing TB-Profiler VCF runs\n"
        + "Head-to-head: WHO v2 (+LoF) & TB-Profiler v7.0.1",
        ec="#2563eb", title_c="#1e40af"
    )
    _flow_box(
        ax, 0.365, 0.225, 0.275, 0.125,
        "Non-WHO v2 (+LoF) Stratified (n = 8,427)",
        "Excluded 108 isolates with WHO v2 (+LoF) R calls\n"
        + "Evaluates 53 missed R (LOSO AUROC = 0.747)",
        ec="#2563eb", title_c="#1e40af"
    )
    _flow_box(
        ax, 0.365, 0.055, 0.275, 0.125,
        "Non-TB-Profiler v7.0.1 Stratified (n = 8,238)",
        "Excluded 137 TB-Profiler v7.0.1 R calls (from n = 8,375)\n"
        + "Evaluates 38 residual R (LOSO AUROC = 0.733)",
        ec="#2563eb", title_c="#1e40af"
    )
    _flow_arrow(ax, 0.502, 0.765, 0.502, 0.713, "#1d4ed8")
    _flow_arrow(ax, 0.502, 0.575, 0.502, 0.523, "#1d4ed8")
    _flow_arrow(ax, 0.502, 0.395, 0.502, 0.353, "#1d4ed8")
    _flow_arrow(ax, 0.502, 0.225, 0.502, 0.183, "#1d4ed8")

    # --- Track C: External Blind (Dual-Continent) & Local Clinical WGS ---
    _flow_box(
        ax, 0.705, 0.755, 0.260, 0.150,
        "External 1: Shenzhen, China (n = 99)",
        "MDR/RR-TB (Li et al., 2026; 24 R / 75 S; 89.9% L2)\n"
        + r"MIC $\it{r}$ = 0.645, AUROC = 0.796 (Direct validation)" + "\n"
        + "AMR-Hunter R & Gray: 66.7% @ 98.7% Spec (2.0× WHO v2)",
        fc="#ffffff", ec="#c2410c", title_c="#9a3412", lw=1.7
    )
    _flow_box(
        ax, 0.705, 0.560, 0.260, 0.155,
        "External 2: South Africa (n = 428)",
        "KwaZulu-Natal (Ngema 2026; PRJNA1257273)\n"
        + "88 R / 340 S | AUROC = 0.938 (Direct validation)\n"
        + "AMR-Hunter R & Gray: 93.2% @ 98.5% Spec\n"
        + r"(vs. WHO v2 $\it{p}$=0.002; vs. TB-Profiler v7.0.1 $\it{p}$=0.013)",
        fc="#fffbeb", ec="#d97706", title_c="#92400e", lw=1.7
    )
    _flow_box(
        ax, 0.705, 0.370, 0.260, 0.125,
        "Shenzhen Routine WGS Intake (n = 1,183)",
        "Institutional TB-SMART isolates (73% Beijing)\n"
        + "QC filter: excluded 13 hypermutators (>2,500 SNPs)",
        ec="#c2410c", title_c="#9a3412"
    )
    _flow_box(
        ax, 0.705, 0.205, 0.260, 0.125,
        "Clean Surveillance Cohort (n = 1,170)",
        "Clinical alert-burden evaluation (98.21% Predicted S)\n"
        + "20-subclade CMH convergent co-mutation screen",
        fc="#ffffff", ec="#c2410c", title_c="#9a3412", lw=1.6
    )
    _flow_box(
        ax, 0.705, 0.055, 0.260, 0.110,
        "CRISPRi-Linked BDQ Target Screen",
        rf"Rare variation in {it_gene('pks13')}, {it_gene('mmpL3')}, {it_gene('ndhA')}, {it_gene('kasA')}" + "\n"
        + "Prioritized for prospective MIC & surveillance",
        fc="#ffffff", ec="#ea580c", title_c="#9a3412"
    )
    _flow_arrow(ax, 0.835, 0.370, 0.835, 0.333, "#c2410c")
    _flow_arrow(ax, 0.835, 0.205, 0.835, 0.168, "#c2410c")

    # Cross-track zero-leakage handoff arrows
    _flow_arrow(ax, 0.303, 0.295, 0.362, 0.640, "#0f766e", lw=1.5)
    _flow_arrow(ax, 0.643, 0.655, 0.702, 0.830, "#b91c1c", lw=1.5)
    _flow_arrow(ax, 0.643, 0.640, 0.702, 0.638, "#b91c1c", lw=1.5)
    _flow_arrow(ax, 0.643, 0.615, 0.702, 0.270, "#b91c1c", lw=1.2)

    save_fig(fig, "FigureS1_Study_Cohort_and_Variant_Flow")


def main() -> None:
    for old in FIG_DIR.glob("Figure[2-5]_Merged_*"):
        old.unlink()
    for old in FIG_DIR.glob("FigureS1_*"):
        old.unlink()
    make_figure2()
    make_figure3()
    make_figure4()
    make_figure5()
    make_figure_s1_flow()
    print(f"\nAll publication-grade figures (Figures 2-5 + Figure S1) ready in: {FIG_DIR}")


if __name__ == "__main__":
    main()
