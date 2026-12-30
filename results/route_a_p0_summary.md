# Route A — P0 Verification Summary (Verified on `gywkt@10.66.0.4`)

**Working Title**: *Distinguishing experienced affect from affective prediction errors in social decision-making*  
**Primary Target**: *Emotion* (APA) / *Nature Human Behaviour* (*Matters Arising*) / *Cognition & Emotion*  
**Remote Directory**: `C:\Users\gywkt\padt_epe_research`  
**Status**: **ALL 4 P0 GATES PASSED** (0 new participants, \$0 recruitment cost)

## P0-1: Exact Sample-Flow & `tableS5.html` Replication
- Exact exclusion rule recovered from `epe_ms_analyses.Rmd` L106–116: preregistered 100×100 px neutral-anchor box (`[-50, 50] × [-50, 50]`).
  - `2021 S1 UG`: 398 raw → **364 keep (7,280 obs)** [published `tableS5`: 364 / 7,280]
  - `2021 S2 UG_RE`: 244 raw → **228 keep (4,560 obs)** [published Exp 2: 228]
  - `2021 S3 JG`: 75 raw → **73 keep (3,874 obs)**, split cleanly into:
    - `ACCEPT vs PUNISH`: **1,044 obs** (`459 PUNISH`, `585 ACCEPT`)
    - `COMPENSATE vs REVERSE`: **2,830 obs** (`1,219 REVERSE`, `1,611 COMPENSATE`)
  - `2021 S4 MDD`: 508 raw → **351 keep (7,020 obs)** → **Healthy 205 (4,100 obs)** [published `tableS22`: 205 / 4,100] + **Depressed 146 (2,920 obs)**
  - `2025 EEG UG`: 41 raw (7,380 obs) → **41 keep (7,376 non-missing EPE; 7,231 both `epResponded==1 & expResponded==1`)**
- Exact scaling rule recovered (`L160–162`): `scale(x, center = FALSE)` (RMS divisors: `EP_X1=116.402`, `EPE_X1=176.692`, `RP=0.3148`, `RPE=0.2014`).
- Exact replication of `tableS5.html`:
  - Published: `Intercept=1.25, EP_X=-2.26, EP_Y=-0.10, RP=-6.92, EPE_X=-2.97, EPE_Y=0.01, RPE=-4.74`
  - Replicated: `Intercept=1.247, EP_X=-2.265, EP_Y=-0.102, RP=-6.916, EPE_X=-2.970, EPE_Y=0.007, RPE=-4.740`
- Exact covariance-corrected raw-unit expected slopes implied by `tableS5`:
  - Valence: `P_act = -0.01681/px`, `P_exp = -0.00265/px` (SE `0.00133`, `z = -1.99, p = 0.0465`), **`lambda_P = -0.157`**
  - Reward: `R_act = -23.536/$`, `R_exp = +1.569/$` (SE `1.097`, `z = +1.43, p = 0.153`), **`lambda_R = +0.067`**

## P0-2: Clean 7-Cohort Exact-Nested `lme4::glmer` Results (`(1|sub)`, `df(Full-PE)=3`, `df(Full-Act)=3`)
- Algebraic identity `Joint(X,E) ≡ Joint(D,E) ≡ Joint(X,D)` verified on ALL 7 cohorts: `max|ΔlogLik| <= 6.43e-09`.
- `max VIF = 2.04–3.82` across all 7 cohorts.
- **TRUE All-Dimension AIC**: `PE_all` (`dp+da+rpe`) vs `TRUE_Actual` (`ap+aa+rew`) vs `Full` (`ap+ep+aa+ea+rew+rp`):
  - `S1_UG_364`: `5135.5` | **`3217.5`** | `3221.8` (`Full vs PE χ²=1919.7`, `Full vs Act χ²=1.66, p=0.645`)
  - `S2_UG_228`: `2874.9` | `1625.9` | **`1624.7`** (`Full vs PE χ²=1256.2`, `Full vs Act χ²=7.20, p=0.066`)
  - `S3_JG_AP`: `1019.2` | **`895.6`** | `896.7` (`Full vs PE χ²=128.5`, `Full vs Act χ²=4.86, p=0.182`)
  - `S3_JG_CR`: `3815.4` | **`3782.9`** | `3788.4` (`Full vs PE χ²=33.0`, `Full vs Act χ²=0.50, p=0.920`)
  - `S4_Healthy_205`: `2634.8` | **`1658.1`** | `1660.9` (`Full vs PE χ²=979.9`, `Full vs Act χ²=3.23, p=0.358`)
  - `S4_Dep_146`: `2337.8` | **`1905.8`** | `1910.4` (`Full vs PE χ²=433.5`, `Full vs Act χ²=1.44, p=0.697`)
  - `2025_EEG_41`: `6186.9` | `3934.9` | **`3912.1`** (`Full vs PE χ²=2280.8`, `Full vs Act χ²=28.85, p=2.4e-06`)
- **Single-Dimension 1-df tests in `2025_EEG_41`**:
  - Valence: `J vs MD χ²=403.5 (p=9.5e-90)` | `J vs MX χ²=0.53 (p=0.465)` → **Pure Actual**
  - Reward: `J vs MD χ²=178.8 (p=8.9e-41)` | `J vs MX χ²=7.46 (p=0.0063)` → **Partial Reference Dependence**
  - Arousal: `J vs MD χ²=2.3 (p=0.128)` | `J vs MX χ²=15.50 (p=8.2e-05)` → **Expectation / PE-driven**
- **S2 drop-one audit (`bobyqa`)**: `drop(-ep)=2.31 (p=0.129)`, `drop(-rp)=5.68 (p=0.0172)`, `drop(-ea)=0.48 (p=0.490)`, `drop(-ep-rp)=5.68 (p=0.0584)`, `drop(-ep-ea-rp)=5.95 (p=0.114)` — strictly monotone, tension resolved.

## P0-3: Macro CV, `λ_P / λ_R` Equivalence, Marginal Probability Shifts, Learning Interaction & GAMM
- **All 7/7 cohorts macro-averaged grouped CV**:
  - `PE_all − Actual_all`: ALL 7/7 95% CIs strictly positive (`+0.0071` to `+0.1219` nats/trial).
  - `Full_all − Actual_all`: 0/7 significantly negative (`+0.0007` to `+0.0068`).
  - `Val MD − MX`: 6/7 95% CIs strictly positive (`S4_Dep` same sign `+0.0123`).
- **IQR Marginal Probability Shift (pp, subject bootstrap 95% CI)**:
  - `ap`: `-8.45` to `-29.69 pp` (all CIs exclude 0)
  - `ep`: `-2.96` to `+1.38 pp` (ALL 7/7 95% CIs include 0!)
- **`λ_P` 90% CI equivalence**: `S1`, `S2`, `S4_Healthy` strictly within `±0.30` (`S1: [-0.254, +0.026]`, `S2: [-0.119, +0.275]`, `S4_H: [-0.286, +0.133]`).
- **`2025_EEG_41` `λ_R` vs `λ_P` 90% CIs do not overlap**: `λ_R = +0.557 [+0.235, +1.198]` vs `λ_P = -0.182 [-0.368, +0.041]`.
- **Formal `2025` learning interaction (`glmer + (1|sub) + (1|sub:partnerID)`)**:
  - `rp:learned = +3.730 (SE 1.238, z = +3.01, p = 0.0026)`
  - `ep:learned = -0.440 (SE 0.462, z = -0.95, p = 0.341)`
- **Stepped history controls (`trial >= 2, N = 5,755`, adding `partnerType + trialGlobal + cum_prev_offer + prev_offer + prev_choice`)**:
  - `R_exp = +1.688 (p = 0.0211)`, `A_exp = +0.763 (p = 0.00099)`, `P_exp = -0.131 (p = 0.560)`.
- **Shift-invariance GAMM (`s(D)` vs `s(D) + s(M) + ti(D, M)`)**:
  - `S1_Valence ΔAIC = -150.6`, `S1_Reward ΔAIC = -357.9`, `EEG25_Valence ΔAIC = -415.3`, `EEG25_Reward ΔAIC = -196.9` (all `s(M)` `p < 1e-16`).
- **2025 ERP `REML=FALSE` (`ΔAIC` vs Null, `N=6,288`)**:
  - `FRN_N2`: `Act = -9.8`, `sPE = -6.2`, `uPE = -4.5`, `uPE+M = -7.3` (`LRT uPE+M vs uPE: χ²=8.87, p=0.031`)
  - `P2`: `Exp = -0.4`, `Act = +1.1`, `sPE = +4.9`, `uPE = +4.6`
  - `P3a`: `sPE = -5.9`, `uPE = -5.2`, `Act = -4.4`
  - `P3b`: **`uPE = -28.9`**, `sPE = -13.8`, `Act = +1.5`, `uPE+M = -25.7` (`LRT uPE+M vs uPE: χ²=2.73, p=0.434`)

## P0-4: Measurement Error Recovery Simulation (True Pure PE `λ* = 1.0`)
- **`S1_364` (`rho_obs = 0.139`)**: for ANY `Rel(E) >= 0.20`, `P(mimic: λ ≤ 0.15 & Actual beats PE) = 0.00` (with `r_err = 0.3`, even `Rel(E) = 0.10` gives `0.00–0.07`). Attenuation bound from `corr(EP_X1, RP) = 0.673` proves `Rel(EP_X1) >= 0.453`.
- **`EEG2025` (`rho_obs = 0.564`)**: `P(mimic) = 0.00` at `Rel(E) >= 0.60` (`r_err = 0.0`) or `>= 0.50` (`r_err = 0.3`, `Rel(X) >= 0.70`); attenuation bound from `corr(ep_valence, rp) = 0.657` proves `Rel(ep_valence) >= 0.432`.
