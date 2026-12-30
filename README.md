# Experienced Affect vs. Affective Prediction Errors in Social Decision-Making

Reproducible analysis code, SHA-256 verification manifest, derived summary outputs, and publication figures accompanying:

- **Full manuscript (target: *Emotion* / *Cognition & Emotion*):** *Distinguishing Experienced Affect from Affective Prediction Errors in Social Decision-Making*
- **Commentary (target: *Nature Communications* — *Matters Arising*):** *Experienced affect, not affective prediction error, dominates social choices despite P3b surprise signals* (arising from Heffner, Frömer, Nassar, & FeldmanHall, 2025, *Nat. Commun.* **16**, 7849, [`10.1038/s41467-025-63135-5`](https://doi.org/10.1038/s41467-025-63135-5))

## Key Findings at a Glance

Re-analysing two open multi-study archives (**5 studies, 7 clean cohorts, *N* = 1,057 retained participants, 29,965 choices, 6,288 complete ERP trials**) without imposing the collinear difference-score constraint ($\mathrm{PE} \equiv X - E$):

1. **Experienced valence dominates choices across all 7 cohorts:** IQR shifts in actual valence shift rejection/punishment probability by −8.45 to −29.69 pp, whereas expected valence IQR shifts span −2.96 to +1.38 pp (all 7/7 95% CIs include 0). Under subject-grouped out-of-sample cross-validation, pure PE performs significantly worse than pure Actual in 7/7 cohorts (+0.0071 to +0.1219 nats/trial).
2. **Selective reference dependence after learning (2025 EEG UG):** Expected reward acquires a positive subtraction weight only on repeated rounds (`rp × learned = +3.730`, *p* = .0026; survives full observable history controls at `+1.688`, *p* = .0211), whereas expected valence stays null (`ep × learned = −0.440`, *p* = .341).
3. **Within-task brain–behaviour dissociation (2025 EEG UG):** On identical trials, parietal P3b strongly favours unsigned prediction errors (`uPE` vs. `Actual`: ΔAIC = +30.4), whereas social choice overwhelmingly favours actual outcomes (`Actual` vs. `PE`: ΔAIC = −2,252.0).
4. **Measurement-error robustness:** Empirical attenuation bounds prove $\mathrm{Rel}(E_P) \ge 0.453$ (2021 S1) and $\ge 0.432$ (2025 EEG); Monte Carlo recovery under a true pure-PE generator ($\lambda^* = 1.0$) shows zero mimicry once reliability exceeds these thresholds.

## Data Licensing & Non-Redistribution Notice

This repository contains **analysis code, SHA-256 checksums, derived summary outputs, and figures only**. **No raw participant-level CSV files from upstream repositories are redistributed here.**

| Archive | Upstream Source | Upstream License | Handling Here |
|---|---|---|---|
| **2021 Behavioural** (Heffner, Son, & FeldmanHall, 2021, *NHB*) | [`jpheffne/epe`](https://github.com/jpheffne/epe) | No explicit `LICENSE` file | **Not redistributed.** Downloaded directly by `scripts/00_fetch_and_verify_data.py` and verified against `results/data_manifest.json` (SHA-256). |
| **2025 EEG UG** (Heffner et al., 2025, *Nat. Commun.*) | [`jpheffne/2025_epe_eeg`](https://github.com/jpheffne/2025_epe_eeg) · Zenodo [`10.5281/zenodo.15739721`](https://doi.org/10.5281/zenodo.15739721) | MIT License | **Not redistributed.** Downloaded directly by `scripts/00_fetch_and_verify_data.py` and verified against `results/data_manifest.json` (SHA-256). |

The MIT `LICENSE` in this repository applies **solely to the code authored in this repository**.

## Repository Structure

```text
affect-vs-epe-social-choice/
├── LICENSE
├── README.md
├── .gitignore
├── scripts/
│   ├── 00_fetch_and_verify_data.py        # Fetch upstream archives & write SHA-256 manifest
│   ├── 01_prior_art_code_audit.py         # Code-level audit of epe_ms_analyses.Rmd & eeg_epe_ms.Rmd
│   ├── 02_p0_1_2_replication_glmer.R      # Exact Table S5 replication + 7-cohort lme4::glmer tests
│   ├── 03_p0_3_cv_lambda_bootstrap.py     # Grouped CV, lambda_P/R CIs, equivalence & IQR pp shifts
│   ├── 04_p0_3b_learning_gamm_erp.R       # 2025 learning interaction, history controls, GAMMs & ERPs
│   ├── 05_p0_4_measurement_error_sim.py   # Measurement-error model-recovery simulation (lambda* = 1)
│   └── 06_make_figures.py                 # Generate Figures 1–4 (vector PDF + 300 DPI PNG)
├── results/
│   ├── data_manifest.json                 # File inventory & SHA-256 hashes of upstream archives
│   ├── prior_art_code_audit.md            # Complete Rmd model-call audit report
│   ├── p0_3_cv_lambda.json                # Verified CV, lambda_P/R, and IQR bootstrap outputs
│   ├── p0_4_measurement_error_sim.json    # Verified measurement-error recovery grids
│   └── route_a_p0_summary.md              # Consolidated numerical verification summary
└── figures/
    ├── fig1_behavioral_dissociation.{pdf,png}
    ├── fig2_selective_reference_dependence.{pdf,png}
    ├── fig3_brain_behavior_dissociation.{pdf,png}
    └── fig4_measurement_error_recovery.{pdf,png}
```

## Software Requirements

- **Python 3.12+** with `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`
- **R 4.3+** with `lme4`, `mgcv`, `car`

All scripts resolve paths relative to the repository root automatically (R scripts also honour the optional environment variable `PADT_EPE_ROOT`).

## Full Reproduction Pipeline

Run from the repository root:

```bash
# 1. Download upstream public datasets into repos/ and generate/verify SHA-256 manifest
python scripts/00_fetch_and_verify_data.py

# 2. Reproduce the code-level audit of published R Markdown scripts
python scripts/01_prior_art_code_audit.py

# 3. Exact Table S5 replication (2021 S1) and clean 7-cohort lme4::glmer tests
Rscript scripts/02_p0_1_2_replication_glmer.R

# 4. Macro-averaged grouped CV, lambda_P / lambda_R bootstrap CIs & IQR marginal shifts
python scripts/03_p0_3_cv_lambda_bootstrap.py

# 5. 2025 learning interaction, stepped history controls, GAMMs & REML=FALSE ERP models
Rscript scripts/04_p0_3b_learning_gamm_erp.R

# 6. Measurement-error model-recovery simulations (True Pure PE: lambda* = 1.0)
python scripts/05_p0_4_measurement_error_sim.py

# 7. Regenerate all four publication figures (PDF + 300 DPI PNG)
python scripts/06_make_figures.py
```

## Citation

If you use these scripts or derived summaries, please cite both original data papers alongside this repository:

- Heffner, J., Son, J.-Y., & FeldmanHall, O. (2021). Emotion prediction errors guide socially adaptive behaviour. *Nature Human Behaviour*, *5*(10), 1391–1401. https://doi.org/10.1038/s41562-021-01213-6
- Heffner, J., Frömer, R., Nassar, M. R., & FeldmanHall, O. (2025). Separable neural signals for reward and emotion prediction errors. *Nature Communications*, *16*(1), Article 7849. https://doi.org/10.1038/s41467-025-63135-5
