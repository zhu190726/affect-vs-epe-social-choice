"""P0-3: Macro-averaged grouped CV, lambda_P/lambda_R bootstrap CIs, equivalence bounds, and IQR marginal shifts."""
import os, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from scipy.optimize import minimize

warnings.filterwarnings("ignore")
BASE = str(Path(__file__).resolve().parent.parent)
REPOS = os.path.join(BASE, "repos")

def fit_logit(X, y):
    n, p = X.shape
    Xd = np.column_stack([np.ones(n), X])
    def nll_g(b):
        z = np.clip(Xd @ b, -30, 30)
        pr = 1.0 / (1.0 + np.exp(-z))
        ll = np.sum(y * np.log(np.clip(pr, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - pr, 1e-12, 1)))
        g = Xd.T @ (pr - y)
        return -ll, g
    res = minimize(nll_g, np.zeros(p + 1), jac=True, method="BFGS", options={"gtol": 1e-7, "maxiter": 300})
    return res.x

def pred_logit(b, X):
    Xd = np.column_stack([np.ones(X.shape[0]), X])
    return np.clip(1.0 / (1.0 + np.exp(-np.clip(Xd @ b, -30, 30))), 1e-12, 1 - 1e-12)

def load_cohorts():
    s1_raw = pd.read_csv(os.path.join(REPOS, "epe_2021/data/study1_ug/study1_ug.csv"), low_memory=False)
    s1_ec  = pd.read_csv(os.path.join(REPOS, "epe_2021/data/study1_ug/study1_ec.csv"), low_memory=False)
    k1 = set(s1_ec.loc[(s1_ec["emotion"]=="neutral") & s1_ec["X1"].between(-50,50) & s1_ec["Y1"].between(-50,50), "sub"])
    s1 = s1_raw[s1_raw["sub"].isin(k1)]

    s2_raw = pd.read_csv(os.path.join(REPOS, "epe_2021/data/study2_rep/study2_ug_reward_emotion.csv"), low_memory=False)
    s2_ec  = pd.read_csv(os.path.join(REPOS, "epe_2021/data/study2_rep/study2_ec.csv"), low_memory=False)
    k2 = set(s2_ec.loc[(s2_ec["emotion"]=="neutral") & s2_ec["valence"].between(-50,50) & s2_ec["arousal"].between(-50,50), "sub"])
    s2 = s2_raw[s2_raw["sub"].isin(k2)]

    s3_raw = pd.read_csv(os.path.join(REPOS, "epe_2021/data/study3_jg/study3_jg_all_static.csv"), low_memory=False)
    s3_ec  = pd.read_csv(os.path.join(REPOS, "epe_2021/data/study3_jg/study3_ec_static.csv"), low_memory=False)
    k3 = set(s3_ec.loc[(s3_ec["word"]=="Neutral") & s3_ec["end_X"].between(-50,50) & s3_ec["end_Y"].between(-50,50), "sub"])
    s3 = s3_raw[s3_raw["sub"].isin(k3)]
    s3_ap = s3[s3["choice"].isin(["ACCEPT","PUNISH"])]
    s3_cr = s3[s3["choice"].isin(["COMPENSATE","REVERSE"])]

    s4_raw = pd.read_csv(os.path.join(REPOS, "epe_2021/data/study4_mdd/study4_ug.csv"), low_memory=False)
    s4_ec  = pd.read_csv(os.path.join(REPOS, "epe_2021/data/study4_mdd/study4_ec.csv"), low_memory=False)
    k4 = set(s4_ec.loc[(s4_ec["emotion"]=="neutral") & s4_ec["X1"].between(-50,50) & s4_ec["Y1"].between(-50,50), "sub"])
    s4 = s4_raw[s4_raw["sub"].isin(k4)]
    s4_h = s4[s4["cesDepress"]=="Healthy_Controls"]
    s4_d = s4[s4["cesDepress"]=="Clinically_Depressed"]

    b25 = pd.read_csv(os.path.join(REPOS, "epe_2025/data/clean/BEH_ug.csv"), low_memory=False)
    b25 = b25[(b25["epResponded"]==1) & (b25["expResponded"]==1)]

    def mk(df, y, ap, ep, aa, ea, rew, rp):
        d = pd.DataFrame({"sub": df["sub"].values, "y": np.asarray(y, float),
                          "ap": np.asarray(ap, float), "ep": np.asarray(ep, float),
                          "aa": np.asarray(aa, float), "ea": np.asarray(ea, float),
                          "rew": np.asarray(rew, float), "rp": np.asarray(rp, float)}).dropna()
        d["dp"] = d["ap"] - d["ep"]; d["da"] = d["aa"] - d["ea"]; d["rpe"] = d["rew"] - d["rp"]
        return d

    return [
        ("2021_S1_UG_keep364", mk(s1, s1["choice"], s1["feedback_X1"]/250, s1["EP_X1"]/250, s1["feedback_Y1"]/250, s1["EP_Y1"]/250, s1["reward"]/0.5, s1["RP"]/0.5)),
        ("2021_S2_UG_RE_keep228", mk(s2, s2["choice"], s2["feedback_X1"]/250, s2["EP_X1"]/250, s2["feedback_Y1"]/250, s2["EP_Y1"]/250, ((100-s2["offer"])/100)/0.5, s2["RP"]/0.5)),
        ("2021_S3_JG_AcceptPunish", mk(s3_ap, (s3_ap["choice"]=="PUNISH").astype(float), s3_ap["EmoFeedback_X"]/250, s3_ap["EmoPredict_X"]/250, s3_ap["EmoFeedback_Y"]/250, s3_ap["EmoPredict_Y"]/250, s3_ap["moneyB"]/10, s3_ap["rp"]/10)),
        ("2021_S3_JG_CompRev", mk(s3_cr, (s3_cr["choice"]=="REVERSE").astype(float), s3_cr["EmoFeedback_X"]/250, s3_cr["EmoPredict_X"]/250, s3_cr["EmoFeedback_Y"]/250, s3_cr["EmoPredict_Y"]/250, s3_cr["moneyB"]/10, s3_cr["rp"]/10)),
        ("2021_S4_Healthy_keep", mk(s4_h, s4_h["choice"], s4_h["feedback_X1"]/250, s4_h["EP_X1"]/250, s4_h["feedback_Y1"]/250, s4_h["EP_Y1"]/250, s4_h["reward"]/0.5, s4_h["RP"]/0.5)),
        ("2021_S4_Dep_keep", mk(s4_d, s4_d["choice"], s4_d["feedback_X1"]/250, s4_d["EP_X1"]/250, s4_d["feedback_Y1"]/250, s4_d["EP_Y1"]/250, s4_d["reward"]/0.5, s4_d["RP"]/0.5)),
        ("2025_EEG_UG_41", mk(b25, b25["choice_num"], b25["exp_valence"]/250, b25["ep_valence"]/250, b25["exp_arousal"]/250, b25["ep_arousal"]/250, b25["offer"]/10, b25["rp"]/10)),
    ]

rng = np.random.default_rng(2026)
out = {}
print("=== P0-3: MACRO-AVERAGED GROUP CV (TRUE PURE ACTUAL vs PURE PE vs FULL) + LAMBDA 90%/95% CIs + MARGINAL PP SHIFTS ===")

for nm, d in load_cohorts():
    y = d["y"].values; subs = d["sub"].values
    uniq = np.unique(subs)
    n_sub = len(uniq)
    X_full = d[["ap","ep","aa","ea","rew","rp"]].values
    X_act  = d[["ap","aa","rew"]].values
    X_pe   = d[["dp","da","rpe"]].values
    X_vx   = d[["ap","aa","ea","rew","rp"]].values
    X_vd   = d[["dp","aa","ea","rew","rp"]].values
    models = {"PE_all": X_pe, "Actual_all": X_act, "Full_all": X_full, "Val_MX": X_vx, "Val_MD": X_vd}

    splitter = LeaveOneGroupOut() if n_sub <= 80 else GroupKFold(n_splits=10)
    oof = {k: np.zeros(len(y)) for k in models}
    for tr, te in splitter.split(y, y, subs):
        for k, Xm in models.items():
            b = fit_logit(Xm[tr], y[tr])
            oof[k][te] = pred_logit(b, Xm[te])

    sub_ll = {}
    for k, pr in oof.items():
        lpo = -(y * np.log(pr) + (1 - y) * np.log(1 - pr))
        sub_ll[k] = np.array([lpo[subs == g].mean() for g in uniq])

    def boot_diff(a, b):
        diff = sub_ll[a] - sub_ll[b]
        idx = rng.integers(0, n_sub, size=(2000, n_sub))
        bm = diff[idx].mean(axis=1)
        return {"delta": float(diff.mean()), "ci95": [float(np.percentile(bm,2.5)), float(np.percentile(bm,97.5))]}

    iqr_ep = float(np.percentile(d["ep"] - d.groupby("sub")["ep"].transform("mean"), 75) - np.percentile(d["ep"] - d.groupby("sub")["ep"].transform("mean"), 25))
    iqr_ap = float(np.percentile(d["ap"] - d.groupby("sub")["ap"].transform("mean"), 75) - np.percentile(d["ap"] - d.groupby("sub")["ap"].transform("mean"), 25))
    sub_rows = {g: np.where(subs == g)[0] for g in uniq}

    b0 = fit_logit(X_full, y)
    lp_pt = float(-b0[2]/b0[1]); lr_pt = float(-b0[6]/b0[5])
    X_ep_hi = X_full.copy(); X_ep_hi[:,1] = np.clip(X_ep_hi[:,1] + iqr_ep/2, -1, 1)
    X_ep_lo = X_full.copy(); X_ep_lo[:,1] = np.clip(X_ep_lo[:,1] - iqr_ep/2, -1, 1)
    X_ap_hi = X_full.copy(); X_ap_hi[:,0] = np.clip(X_ap_hi[:,0] + iqr_ap/2, -1, 1)
    X_ap_lo = X_full.copy(); X_ap_lo[:,0] = np.clip(X_ap_lo[:,0] - iqr_ap/2, -1, 1)
    dpp_ep_pt = float(100 * np.mean(pred_logit(b0, X_ep_hi) - pred_logit(b0, X_ep_lo)))
    dpp_ap_pt = float(100 * np.mean(pred_logit(b0, X_ap_hi) - pred_logit(b0, X_ap_lo)))

    lps, lrs, dpps_ep, dpps_ap = [], [], [], []
    for _ in range(400):
        pick = rng.integers(0, n_sub, size=n_sub)
        ridx = np.concatenate([sub_rows[uniq[i]] for i in pick])
        bb = fit_logit(X_full[ridx], y[ridx])
        if abs(bb[1]) > 1e-4: lps.append(-bb[2]/bb[1])
        if abs(bb[5]) > 1e-4: lrs.append(-bb[6]/bb[5])
        xh = X_full[ridx].copy(); xl = X_full[ridx].copy()
        xh[:,1] = np.clip(xh[:,1] + iqr_ep/2, -1, 1); xl[:,1] = np.clip(xl[:,1] - iqr_ep/2, -1, 1)
        dpps_ep.append(100 * np.mean(pred_logit(bb, xh) - pred_logit(bb, xl)))
        xh2 = X_full[ridx].copy(); xl2 = X_full[ridx].copy()
        xh2[:,0] = np.clip(xh2[:,0] + iqr_ap/2, -1, 1); xl2[:,0] = np.clip(xl2[:,0] - iqr_ap/2, -1, 1)
        dpps_ap.append(100 * np.mean(pred_logit(bb, xh2) - pred_logit(bb, xl2)))

    lp_ci90 = [float(np.percentile(lps, 5)), float(np.percentile(lps, 95))]
    lp_ci95 = [float(np.percentile(lps, 2.5)), float(np.percentile(lps, 97.5))]
    lr_ci90 = [float(np.percentile(lrs, 5)), float(np.percentile(lrs, 95))]
    dpp_ep_ci95 = [float(np.percentile(dpps_ep, 2.5)), float(np.percentile(dpps_ep, 97.5))]
    dpp_ap_ci95 = [float(np.percentile(dpps_ap, 2.5)), float(np.percentile(dpps_ap, 97.5))]

    d_pe_act = boot_diff("PE_all", "Actual_all")
    d_full_act = boot_diff("Full_all", "Actual_all")
    d_vd_vx = boot_diff("Val_MD", "Val_MX")

    eq_10 = abs(lp_ci90[0]) < 0.10 and abs(lp_ci90[1]) < 0.10
    eq_20 = abs(lp_ci90[0]) < 0.20 and abs(lp_ci90[1]) < 0.20
    eq_30 = abs(lp_ci90[0]) < 0.30 and abs(lp_ci90[1]) < 0.30
    eq_str = "±0.10" if eq_10 else ("±0.20" if eq_20 else ("±0.30" if eq_30 else ">0.30"))

    print(f"\n[{nm}] N={len(y)}, subs={n_sub}, mean(y)={y.mean():.3f}")
    print(f"  lambda_P = {lp_pt:+.3f} CI90=[{lp_ci90[0]:+.3f},{lp_ci90[1]:+.3f}] CI95=[{lp_ci95[0]:+.3f},{lp_ci95[1]:+.3f}] (equiv {eq_str})")
    print(f"  lambda_R = {lr_pt:+.3f} CI90=[{lr_ci90[0]:+.3f},{lr_ci90[1]:+.3f}]")
    print(f"  IQR shift: dP(ep)= {dpp_ep_pt:+.2f}pp [{dpp_ep_ci95[0]:+.2f},{dpp_ep_ci95[1]:+.2f}] | dP(ap)= {dpp_ap_pt:+.2f}pp [{dpp_ap_ci95[0]:+.2f},{dpp_ap_ci95[1]:+.2f}]")
    print(f"  Macro CV LL: PE_all={sub_ll['PE_all'].mean():.4f} | Actual_all={sub_ll['Actual_all'].mean():.4f} | Full_all={sub_ll['Full_all'].mean():.4f}")
    print(f"    PE-Actual  = {d_pe_act['delta']:+.5f} CI95=[{d_pe_act['ci95'][0]:+.5f},{d_pe_act['ci95'][1]:+.5f}]")
    print(f"    Full-Actual= {d_full_act['delta']:+.5f} CI95=[{d_full_act['ci95'][0]:+.5f},{d_full_act['ci95'][1]:+.5f}]")
    print(f"    Val MD-MX  = {d_vd_vx['delta']:+.5f} CI95=[{d_vd_vx['ci95'][0]:+.5f},{d_vd_vx['ci95'][1]:+.5f}]")

    out[nm] = {
        "n": int(len(y)), "subs": int(n_sub), "y_mean": float(y.mean()),
        "lambda_P": {"est": lp_pt, "ci90": lp_ci90, "ci95": lp_ci95, "equiv": eq_str},
        "lambda_R": {"est": lr_pt, "ci90": lr_ci90},
        "marg_pp_iqr": {"ep": {"est": dpp_ep_pt, "ci95": dpp_ep_ci95, "iqr": iqr_ep}, "ap": {"est": dpp_ap_pt, "ci95": dpp_ap_ci95, "iqr": iqr_ap}},
        "macro_cv": {"PE_all": float(sub_ll["PE_all"].mean()), "Actual_all": float(sub_ll["Actual_all"].mean()), "Full_all": float(sub_ll["Full_all"].mean()),
                     "PE_minus_Actual": d_pe_act, "Full_minus_Actual": d_full_act, "Val_MD_minus_MX": d_vd_vx},
    }

os.makedirs(os.path.join(BASE, "results"), exist_ok=True)
with open(os.path.join(BASE, "results", "p0_3_cv_lambda.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print("\nSaved results/p0_3_cv_lambda.json")
