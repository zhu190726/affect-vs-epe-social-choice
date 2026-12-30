"""P0-4: Measurement-error model-recovery simulation under True Pure PE (lambda* = 1.0)."""
import os, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore")
BASE = str(Path(__file__).resolve().parent.parent)
REPOS = os.path.join(BASE, "repos")

def fit_logit_b(X, y):
    n, p = X.shape
    Xd = np.column_stack([np.ones(n), X])
    def nll_g(b):
        z = np.clip(Xd @ b, -30, 30)
        pr = 1.0 / (1.0 + np.exp(-z))
        ll = np.sum(y * np.log(np.clip(pr, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - pr, 1e-12, 1)))
        g = Xd.T @ (pr - y)
        return -ll, g
    res = minimize(nll_g, np.zeros(p + 1), jac=True, method="BFGS", options={"gtol": 1e-6, "maxiter": 150})
    return res.x, -res.fun

def sim_cohort(label, ep_obs, ap_obs, rp_obs, rew_obs, y_obs, n_reps=40, rel_e_grid=None, rel_x_grid=None, r_err=0.0, seed=42):
    rng = np.random.default_rng(seed)
    n = len(ep_obs)
    mu_ex = np.array([ep_obs.mean(), ap_obs.mean()])
    cov_ex = np.cov(np.vstack([ep_obs, ap_obs]))
    rpe_obs = rew_obs - rp_obs
    b_true, _ = fit_logit_b(np.column_stack([ap_obs - ep_obs, rpe_obs]), y_obs)
    a0, b_pe, b_r = b_true[0], b_true[1], b_true[2]
    b_pe_lat = -3.5

    out = []
    for rel_x in rel_x_grid:
        for rel_e in rel_e_grid:
            var_e_obs, var_x_obs = cov_ex[0, 0], cov_ex[1, 1]
            rho_obs = cov_ex[0, 1] / np.sqrt(var_e_obs * var_x_obs)
            rho_lat = np.clip(rho_obs / np.sqrt(max(rel_e * rel_x, 0.05)), -0.90, 0.90)
            s_e_lat = np.sqrt(rel_e * var_e_obs)
            s_x_lat = np.sqrt(rel_x * var_x_obs)
            cov_lat = np.array([[s_e_lat**2, rho_lat*s_e_lat*s_x_lat], [rho_lat*s_e_lat*s_x_lat, s_x_lat**2]])
            s_e_err = np.sqrt(max(1.0 - rel_e, 0.0) * var_e_obs)
            s_x_err = np.sqrt(max(1.0 - rel_x, 0.0) * var_x_obs)
            cov_err = np.array([[s_e_err**2, r_err*s_e_err*s_x_err], [r_err*s_e_err*s_x_err, s_x_err**2]])

            lams = []
            act_wins = 0
            mimics_obs = 0
            for _ in range(n_reps):
                EX_lat = rng.multivariate_normal(mu_ex, cov_lat, size=n)
                E_lat, X_lat = EX_lat[:, 0], EX_lat[:, 1]
                eta = a0 + b_pe_lat * (X_lat - E_lat) + b_r * rpe_obs
                p = 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))
                ys = (rng.random(n) < p).astype(float)
                ERR = rng.multivariate_normal([0, 0], cov_err, size=n)
                E_o = E_lat + ERR[:, 0]
                X_o = X_lat + ERR[:, 1]
                bj, _ = fit_logit_b(np.column_stack([X_o, E_o, rew_obs, rp_obs]), ys)
                _, ll_act = fit_logit_b(np.column_stack([X_o, rew_obs, rp_obs]), ys)
                _, ll_pe  = fit_logit_b(np.column_stack([X_o - E_o, rew_obs, rp_obs]), ys)
                lam = -bj[2] / bj[1] if abs(bj[1]) > 1e-6 else np.nan
                lams.append(lam)
                if ll_act > ll_pe:
                    act_wins += 1
                    if lam <= 0.15:
                        mimics_obs += 1
            out.append({
                "rel_e": float(rel_e), "rel_x": float(rel_x), "r_err": float(r_err),
                "mean_lam": float(np.nanmean(lams)), "sd_lam": float(np.nanstd(lams)),
                "p_act_beats_pe": float(act_wins / n_reps),
                "p_mimics_obs": float(mimics_obs / n_reps),
            })
    return {"label": label, "n": int(n), "rho_obs": float(rho_obs), "b_pe_lat": b_pe_lat, "grid": out}

s1_raw = pd.read_csv(os.path.join(REPOS, "epe_2021/data/study1_ug/study1_ug.csv"), low_memory=False)
s1_ec  = pd.read_csv(os.path.join(REPOS, "epe_2021/data/study1_ug/study1_ec.csv"), low_memory=False)
keep1 = set(s1_ec.loc[(s1_ec["emotion"]=="neutral") & (s1_ec["X1"].between(-50,50)) & (s1_ec["Y1"].between(-50,50)), "sub"])
s1 = s1_raw[s1_raw["sub"].isin(keep1)].dropna(subset=["EP_X1","feedback_X1","RP","reward","choice"])

b25 = pd.read_csv(os.path.join(REPOS, "epe_2025/data/clean/BEH_ug.csv"), low_memory=False)
b25 = b25[(b25["epResponded"]==1) & (b25["expResponded"]==1)].dropna(subset=["ep_valence","exp_valence","rp","offer","choice_num"])

rel_e_grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
rel_x_grid = [0.5, 0.7, 0.9]

all_sims = {}
for r_err in (0.0, 0.3):
    k1 = f"S1_364_rerr{r_err}"
    k2 = f"EEG2025_rerr{r_err}"
    all_sims[k1] = sim_cohort(k1, s1["EP_X1"].values/250, s1["feedback_X1"].values/250, s1["RP"].values/0.5, s1["reward"].values/0.5, s1["choice"].values.astype(float), n_reps=30, rel_e_grid=rel_e_grid, rel_x_grid=rel_x_grid, r_err=r_err, seed=101)
    all_sims[k2] = sim_cohort(k2, b25["ep_valence"].values/250, b25["exp_valence"].values/250, b25["rp"].values/10, b25["offer"].values/10, b25["choice_num"].values.astype(float), n_reps=30, rel_e_grid=rel_e_grid, rel_x_grid=rel_x_grid, r_err=r_err, seed=202)

os.makedirs(os.path.join(BASE, "results"), exist_ok=True)
with open(os.path.join(BASE, "results", "p0_4_measurement_error_sim.json"), "w", encoding="utf-8") as f:
    json.dump(all_sims, f, indent=2)

print("=== P0-4: MEASUREMENT ERROR MODEL RECOVERY (TRUE PURE PE: lambda* = 1.0) ===")
for k, sim in all_sims.items():
    print(f"\n[{k}] n={sim['n']}, rho_obs={sim['rho_obs']:.3f}, latent b_pe={sim['b_pe_lat']}")
    print("  rel_x \\ rel_e | " + " ".join(f"{re:>6.1f}" for re in rel_e_grid))
    print("  " + "-" * (14 + 7 * len(rel_e_grid)))
    for rx in rel_x_grid:
        row = [g for g in sim["grid"] if g["rel_x"] == rx]
        print(f"    mean_lam {rx:.1f}| " + " ".join(f"{g['mean_lam']:>6.2f}" for g in row))
        print(f"    P(mimic) {rx:.1f}| " + " ".join(f"{g['p_mimics_obs']:>6.2f}" for g in row))
