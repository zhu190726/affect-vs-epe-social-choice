"""Generate Figures 1-4 (vector PDF + 300 DPI PNG) from verified results and raw data."""
import os, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

BASE = str(Path(__file__).resolve().parent.parent)
REPOS = os.path.join(BASE, "repos")
RES = os.path.join(BASE, "results")
FIG = os.path.join(BASE, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 8.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
})

C_ACT  = "#0072B2"
C_EXP  = "#D55E00"
C_REW  = "#009E73"
C_ARO  = "#CC79A7"
C_FULL = "#4D4D4D"
C_GREY = "#777777"

def save_fig(fig, stem):
    fig.savefig(os.path.join(FIG, f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, f"{stem}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png")

p03 = json.load(open(os.path.join(RES, "p0_3_cv_lambda.json"), encoding="utf-8"))
p04 = json.load(open(os.path.join(RES, "p0_4_measurement_error_sim.json"), encoding="utf-8"))

cohort_order = [
    ("2021_S1_UG_keep364",      "2021 S1: UG (N=364)"),
    ("2021_S2_UG_RE_keep228",   "2021 S2: UG Rep (N=228)"),
    ("2021_S3_JG_AcceptPunish", "2021 S3: JG Acc–Pun (N=73)"),
    ("2021_S3_JG_CompRev",      "2021 S3: JG Comp–Rev (N=73)"),
    ("2021_S4_Healthy_keep",    "2021 S4: Healthy (N=205)"),
    ("2021_S4_Dep_keep",        "2021 S4: Depressed (N=146)"),
    ("2025_EEG_UG_41",          "2025: EEG UG (N=41)"),
]
keys = [k for k, _ in cohort_order][::-1]
labels = [lb for _, lb in cohort_order][::-1]
ypos = np.arange(len(keys))

# ==============================================================================
# FIGURE 1: 7-Cohort Behavioral Dissociation (clean space below row 0 for legends)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.75), sharey=True)
fig.subplots_adjust(wspace=0.14)

ax = axes[0]
ax.axvline(0, color=C_GREY, lw=1.0, ls="--", zorder=1)
off = 0.16
for i, k in enumerate(keys):
    ea = p03[k]["marg_pp_iqr"]["ap"]
    ee = p03[k]["marg_pp_iqr"]["ep"]
    ax.plot(ea["ci95"], [i + off, i + off], color=C_ACT, lw=2.1, solid_capstyle="round", zorder=2)
    ax.scatter(ea["est"], i + off, color=C_ACT, s=48, zorder=3, label="Actual valence" if i == 0 else "")
    ax.plot(ee["ci95"], [i - off, i - off], color=C_EXP, lw=2.1, solid_capstyle="round", zorder=2)
    ax.scatter(ee["est"], i - off, color=C_EXP, s=48, marker="s", zorder=3, label="Expected valence" if i == 0 else "")
ax.set_yticks(ypos)
ax.set_yticklabels(labels)
ax.set_ylim(-1.35, 6.55)
ax.set_xlim(-42, 8)
ax.set_xlabel("Choice probability shift (pp, IQR)")
ax.set_title("Marginal effect: Actual vs. Expected")
ax.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.1)
ax.grid(axis="x", color="#EEEEEE", lw=0.7, zorder=0)
ax.text(-0.08, 1.04, "a", transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom")

ax = axes[1]
ax.axvspan(-0.30, 0.30, color=C_ACT, alpha=0.08, zorder=0, label="±0.30 equiv.")
ax.axvline(0, color=C_ACT, lw=1.3, ls="--", zorder=1, label="Actual (λ=0)")
ax.axvline(1, color=C_EXP, lw=1.3, ls=":", zorder=1, label="Pure PE (λ=1)")
for i, k in enumerate(keys):
    lp = p03[k]["lambda_P"]
    ax.plot(lp["ci95"], [i, i], color="#222222", lw=1.2, solid_capstyle="round", zorder=2)
    ax.plot(lp["ci90"], [i, i], color=C_ACT if lp["equiv"] == "±0.30" else "#333333", lw=3.2, solid_capstyle="round", zorder=3)
    ax.scatter(lp["est"], i, color="white", edgecolor=C_ACT if lp["equiv"] == "±0.30" else "#222222", lw=1.8, s=52, zorder=4)
ax.set_xlim(-0.98, 1.16)
ax.set_xticks([-0.5, 0.0, 0.5, 1.0])
ax.set_xlabel(r"Expectation subtraction ratio  $\lambda_P = -b_{\mathrm{exp}} / b_{\mathrm{act}}$")
ax.set_title("Valence reference-dependence ratio")
ax.legend(loc="lower center", ncol=3, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.6, columnspacing=1.0, handletextpad=0.4)
ax.grid(axis="x", color="#EEEEEE", lw=0.7, zorder=0)
ax.text(-0.04, 1.04, "b", transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom")

ax = axes[2]
ax.axvline(0, color=C_GREY, lw=1.0, ls="--", zorder=1)
for i, k in enumerate(keys):
    d_pe = p03[k]["macro_cv"]["PE_minus_Actual"]
    d_fl = p03[k]["macro_cv"]["Full_minus_Actual"]
    ax.plot(d_pe["ci95"], [i + off, i + off], color=C_EXP, lw=2.1, solid_capstyle="round", zorder=2)
    ax.scatter(d_pe["delta"], i + off, color=C_EXP, s=48, zorder=3, label="Pure PE − Actual" if i == 0 else "")
    ax.plot(d_fl["ci95"], [i - off, i - off], color=C_FULL, lw=2.1, solid_capstyle="round", zorder=2)
    ax.scatter(d_fl["delta"], i - off, color=C_FULL, s=48, marker="D", zorder=3, label="Full − Actual" if i == 0 else "")
ax.set_xlim(-0.025, 0.205)
ax.set_xlabel("Δ Out-of-sample Log-Loss (nats/trial)")
ax.set_title("New-participant CV (positive = worse)")
ax.legend(loc="lower center", ncol=2, frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0)
ax.grid(axis="x", color="#EEEEEE", lw=0.7, zorder=0)
ax.text(-0.04, 1.04, "c", transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom")

save_fig(fig, "fig1_behavioral_dissociation")

# ==============================================================================
# FIGURE 2: Selective Reference Dependence & Empirical 2D Decision Surface
# ==============================================================================
fig = plt.figure(figsize=(15.0, 5.0))
gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.15, 1.15], wspace=0.28)

ax = fig.add_subplot(gs[0])
dims = ["Valence\n(P)", "Reward\n(R)", "Arousal\n(A)"]
chi_vs_pe  = [403.5, 178.8, 2.30]
chi_vs_act = [0.53,  7.46,  15.50]
x = np.arange(len(dims))
w = 0.35
b1 = ax.bar(x - w/2, chi_vs_pe,  width=w, color=C_EXP, label="Joint vs. Pure PE (df=1)", zorder=3)
b2 = ax.bar(x + w/2, chi_vs_act, width=w, color=C_ACT, label="Joint vs. Pure Actual (df=1)", zorder=3)
ax.set_yscale("log")
ax.set_ylim(0.25, 1400)
ax.axhline(3.841, color=C_GREY, lw=1.0, ls="--", zorder=2, label="p = 0.05 (χ² = 3.84)")
for rect, val in list(zip(b1, chi_vs_pe)) + list(zip(b2, chi_vs_act)):
    txt = f"{val:.1f}" if val >= 10 else f"{val:.2f}"
    ax.text(rect.get_x() + rect.get_width()/2, val * 1.18, txt, ha="center", va="bottom", fontsize=8.3, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(dims)
ax.set_ylabel("Likelihood-ratio χ² (log scale)")
ax.set_title("2025 EEG UG: 1-df tests by dimension")
ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0)
ax.grid(axis="y", color="#EEEEEE", lw=0.7, zorder=0)
ax.text(-0.14, 1.05, "a", transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom")

ax = fig.add_subplot(gs[1])
stages = ["Trial 1\n(Novel)", "Trials 2–5\n(Base)", "+ Partner &\nRound", "+ Full\nHistory"]
ep_b  = np.array([-0.099128, -0.040274, -0.325162, -0.131232])
ep_se = np.array([ 0.380274,  0.232311,  0.241955,  0.225148])
rp_b  = np.array([-0.573251,  3.516712,  2.549321,  1.687681])
rp_se = np.array([ 0.880877,  0.786231,  0.800936,  0.731544])
ea_b  = np.array([ 0.243260,  0.847221,  0.850836,  0.763293])
ea_se = np.array([ 0.470174,  0.258866,  0.263804,  0.231704])

xs = np.arange(len(stages))
ax.axhline(0, color=C_GREY, lw=1.0, ls="--", zorder=1)
ax.errorbar(xs - 0.16, rp_b, yerr=1.96*rp_se, fmt="o-", color=C_REW, lw=1.8, ms=6.2, capsize=3.5, label="Expected Reward (rp)", zorder=4)
ax.errorbar(xs + 0.00, ea_b, yerr=1.96*ea_se, fmt="^--", color=C_ARO, lw=1.5, ms=5.8, capsize=3.5, label="Expected Arousal (ea)", zorder=3)
ax.errorbar(xs + 0.16, ep_b, yerr=1.96*ep_se, fmt="s-", color=C_EXP, lw=1.8, ms=5.8, capsize=3.5, label="Expected Valence (ep)", zorder=4)
ax.annotate("rp×learned\np = 0.0026", xy=(1 - 0.16, rp_b[1] + 1.96*rp_se[1]), xytext=(0.08, 4.95),
            arrowprops=dict(arrowstyle="->", color=C_REW, lw=1.0), fontsize=8.0, color=C_REW, fontweight="bold")
ax.text(2.12, -1.65, "ep×learned\np = 0.341 (n.s.)", fontsize=8.0, color=C_EXP, fontweight="bold")
ax.set_xticks(xs)
ax.set_xticklabels(stages, fontsize=8.6)
ax.set_ylim(-2.6, 6.2)
ax.set_ylabel("Expectation slope (log-odds, 95% CI)")
ax.set_title("Learned vs. novel expectations (2025)")
ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.8)
ax.grid(axis="y", color="#EEEEEE", lw=0.7, zorder=0)
ax.text(-0.14, 1.05, "b", transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom")

ax = fig.add_subplot(gs[2])
s1_raw = pd.read_csv(os.path.join(REPOS, "epe_2021/data/study1_ug/study1_ug.csv"), low_memory=False)
s1_ec  = pd.read_csv(os.path.join(REPOS, "epe_2021/data/study1_ug/study1_ec.csv"), low_memory=False)
k1 = set(s1_ec.loc[(s1_ec["emotion"]=="neutral") & s1_ec["X1"].between(-50,50) & s1_ec["Y1"].between(-50,50), "sub"])
s1 = s1_raw[s1_raw["sub"].isin(k1)].dropna(subset=["EP_X1","feedback_X1","choice"])
ep1 = s1["EP_X1"].values / 250.0
ap1 = s1["feedback_X1"].values / 250.0
y1  = s1["choice"].values.astype(float)

nb = 10
edges = np.linspace(-1.0, 1.0, nb + 1)
grid_p = np.full((nb, nb), np.nan)
for ix in range(nb):
    for iy in range(nb):
        m = (ep1 >= edges[ix]) & (ep1 <= edges[ix+1] if ix==nb-1 else ep1 < edges[ix+1]) & \
            (ap1 >= edges[iy]) & (ap1 <= edges[iy+1] if iy==nb-1 else ap1 < edges[iy+1])
        if int(m.sum()) >= 15:
            grid_p[iy, ix] = y1[m].mean()

cmap = plt.cm.RdYlBu_r.copy()
cmap.set_bad("#F3F3F3")
im = ax.imshow(grid_p, origin="lower", extent=[-1, 1, -1, 1], cmap=cmap, vmin=0.0, vmax=0.95, aspect="equal", interpolation="nearest")
for c_line in (-0.8, -0.4, 0.0, 0.4, 0.8):
    xx = np.linspace(-1, 1, 50)
    yy = xx + c_line
    mask = (yy >= -1) & (yy <= 1)
    ax.plot(xx[mask], yy[mask], color="black", ls="--", lw=0.85, alpha=0.55)
ax.text(-0.92, 0.72, "Pure PE\niso-lines (45°)", fontsize=7.6, color="#222222",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.88, edgecolor="none"))
ax.text(0.10, -0.88, "Observed bands\nare horizontal", fontsize=7.6, color="white", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#222222", alpha=0.68, edgecolor="none"))
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("Observed P(Punish / Reject)", fontsize=9.2)
ax.set_xlabel("Expected valence (ep)")
ax.set_ylabel("Actual experienced valence (ap)")
ax.set_title("2021 S1 decision surface (N=7,280)")
ax.set_xticks([-1, -0.5, 0, 0.5, 1])
ax.set_yticks([-1, -0.5, 0, 0.5, 1])
ax.text(-0.14, 1.05, "c", transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom")

save_fig(fig, "fig2_selective_reference_dependence")

# ==============================================================================
# FIGURE 3: Brain-Behavior Dissociation in 2025 EEG UG (REML=FALSE)
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
fig.subplots_adjust(wspace=0.28)

ax = axes[0]
erps = ["FRN / N2", "P2", "P3a", "P3b\n(headline)"]
models_erp = {
    "Actual (ap, aa, rew)":     [-9.8,  +1.1, -4.4,  +1.5],
    "Expected (ep, ea, rp)":    [+4.6,  -0.4, +4.1,  -3.6],
    "Signed PE (dp, da, rpe)":  [-6.2,  +4.9, -5.9, -13.8],
    "Unsigned |PE| (uPE)":      [-4.5,  +4.6, -5.2, -28.9],
    "uPE + Mean baseline (M)":  [-7.3,  +4.8, -2.6, -25.7],
}
colors_erp = [C_ACT, C_GREY, C_EXP, C_ARO, C_REW]
xe = np.arange(len(erps))
bw = 0.16
ax.axhline(0, color="#222222", lw=0.9)
for idx, (mname, vals) in enumerate(models_erp.items()):
    pos = xe + (idx - 2) * bw
    ax.bar(pos, vals, width=bw, color=colors_erp[idx], label=mname, zorder=3)
    if idx in (0, 3):
        v = vals[-1]
        ax.text(pos[-1], v - 1.1 if v < 0 else v + 0.8, f"{v:+.1f}",
                ha="center", va="top" if v < 0 else "bottom", fontsize=7.9, fontweight="bold", color=colors_erp[idx])
ax.annotate("uPE+M vs. uPE:\np = 0.434 (n.s.)", xy=(3 + 2*bw, -25.7), xytext=(1.55, -24.5),
            arrowprops=dict(arrowstyle="->", color=C_REW, lw=1.0), fontsize=8.0, color=C_REW, fontweight="bold")
ax.set_xticks(xe)
ax.set_xticklabels(erps)
ax.set_ylim(-35, 9.5)
ax.set_ylabel("ΔAIC vs. Null ERP model (lower = better)")
ax.set_title("2025 EEG ERPs (REML=FALSE, N=6,288)")
ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.7)
ax.grid(axis="y", color="#EEEEEE", lw=0.7, zorder=0)
ax.text(-0.12, 1.05, "a", transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom")

ax = axes[1]
cats = ["P3b ERP\n(350–550 ms)", "Social Choice\n(Decision)"]
vals_b = [30.4, -2252.0]
yb = np.array([1, 0])
ax.barh(yb, vals_b, height=0.48, color=[C_ARO, C_ACT], zorder=3)
ax.axvline(0, color="#222222", lw=1.0, zorder=2)
ax.set_xscale("symlog", linthresh=50)
ax.set_xlim(-6000, 220)
ax.set_xticks([-3000, -500, -50, 0, 50])
ax.set_xticklabels(["−3000", "−500", "−50", "0", "+50"])
ax.text(36.0, 1, "uPE beats Actual\nΔAIC = +30.4", va="center", ha="left", fontsize=8.3, fontweight="bold", color=C_ARO)
ax.text(-190.0, 0, "Actual beats Pure PE\nΔAIC = −2,252.0", va="center", ha="center", fontsize=8.4, fontweight="bold", color="white")
ax.set_yticks(yb)
ax.set_yticklabels(cats)
ax.set_ylim(-0.6, 1.6)
ax.set_xlabel("AIC(Actual) − AIC(PE)  [symlog scale]\n← Actual wins   |   PE wins →")
ax.set_title("Same task (2025 EEG UG): brain vs. behavior")
ax.grid(axis="x", color="#EEEEEE", lw=0.7, zorder=0)
ax.text(-0.14, 1.05, "b", transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom")

save_fig(fig, "fig3_brain_behavior_dissociation")

# ==============================================================================
# FIGURE 4: Measurement Error Recovery Simulation Heatmaps (2x2)
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.9), sharex=True, sharey=True)
fig.subplots_adjust(wspace=0.09, hspace=0.30, right=0.885)

panels = [
    (0, 0, "S1_364_rerr0.0",  r"$\mathbf{a}$  2021 S1 UG ($r_{\mathrm{err}}=0.0$, $\rho_{\mathrm{obs}}=0.14$)", 0.453),
    (0, 1, "S1_364_rerr0.3",  r"$\mathbf{b}$  2021 S1 UG ($r_{\mathrm{err}}=0.3$, $\rho_{\mathrm{obs}}=0.14$)", 0.453),
    (1, 0, "EEG2025_rerr0.0", r"$\mathbf{c}$  2025 EEG UG ($r_{\mathrm{err}}=0.0$, $\rho_{\mathrm{obs}}=0.56$)", 0.432),
    (1, 1, "EEG2025_rerr0.3", r"$\mathbf{d}$  2025 EEG UG ($r_{\mathrm{err}}=0.3$, $\rho_{\mathrm{obs}}=0.56$)", 0.432),
]

norm = TwoSlopeNorm(vmin=-0.25, vcenter=0.5, vmax=1.95)
cmap_hm = plt.cm.RdBu_r
rel_e_vals = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
rel_x_vals = [0.5, 0.7, 0.9]

for r, c, key, title, bound in panels:
    ax = axes[r, c]
    grid_data = p04[key]["grid"]
    mat_lam = np.zeros((len(rel_x_vals), len(rel_e_vals)))
    mat_mim = np.zeros((len(rel_x_vals), len(rel_e_vals)))
    for g in grid_data:
        ix = rel_e_vals.index(round(g["rel_e"], 1))
        iy = rel_x_vals.index(round(g["rel_x"], 1))
        mat_lam[iy, ix] = g["mean_lam"]
        mat_mim[iy, ix] = g["p_mimics_obs"]
    im = ax.imshow(mat_lam, origin="lower", cmap=cmap_hm, norm=norm, aspect="auto")
    for iy in range(len(rel_x_vals)):
        for ix in range(len(rel_e_vals)):
            lv = mat_lam[iy, ix]
            mv = mat_mim[iy, ix]
            txt_col = "white" if (lv < 0.05 or lv > 1.45) else "#111111"
            label_s = f"{lv:.2f}" if mv < 0.05 else f"{lv:.2f}\n({int(round(mv*100))}%)"
            ax.text(ix, iy, label_s, ha="center", va="center", fontsize=6.9,
                    fontweight="bold" if mv >= 0.05 else "normal", color=txt_col)
    bx = (bound - 0.1) / 0.1
    ax.axvline(bx, color="#111111", ls="--", lw=2.0, zorder=5)
    ax.text(bx, 2.54, f"Rel(E) ≥ {bound:.2f}", fontsize=7.6, fontweight="bold", color="#111111",
            ha="center", va="bottom", bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.85))
    ax.set_title(title, loc="left", fontsize=10.4, pad=22)
    ax.set_xticks(range(len(rel_e_vals)))
    ax.set_xticklabels([f"{v:.1f}" for v in rel_e_vals])
    ax.set_yticks(range(len(rel_x_vals)))
    ax.set_yticklabels([f"{v:.1f}" for v in rel_x_vals])
    if r == 1:
        ax.set_xlabel("Expected valence reliability  Rel(E)")
    if c == 0:
        ax.set_ylabel("Actual valence reliability  Rel(X)")

cbar_ax = fig.add_axes([0.905, 0.16, 0.019, 0.68])
cb = fig.colorbar(im, cax=cbar_ax)
cb.set_label(r"Recovered $\hat{\lambda}_P$ under True Pure PE ($\lambda^* = 1.0$)" + "\n" + r"[ (%) = P($\hat{\lambda}_P \leq 0.15$ & Actual beats PE) ]", fontsize=9.8)

save_fig(fig, "fig4_measurement_error_recovery")
print("ALL 4 POLISHED FIGURES COMPLETE!")
