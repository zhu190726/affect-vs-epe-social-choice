# P0-1 & P0-2: Exact tableS5 replication + clean 7-cohort lme4::glmer tests
suppressPackageStartupMessages({
  library(lme4)
  library(car)
})

resolve_root <- function() {
  env <- Sys.getenv("PADT_EPE_ROOT", unset = "")
  if (nzchar(env)) return(normalizePath(env, mustWork = TRUE))
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) > 0) {
    script_dir <- dirname(normalizePath(sub("^--file=", "", file_arg[1]), mustWork = TRUE))
    return(dirname(script_dir))
  }
  normalizePath(".", mustWork = TRUE)
}

root_dir <- resolve_root()
base <- file.path(root_dir, "repos")
out_dir <- file.path(root_dir, "results")

# ---------- P0-1: EXACT PREREGISTERED EXCLUSIONS & SAMPLE FLOW ----------
s1_raw <- read.csv(file.path(base, "epe_2021/data/study1_ug/study1_ug.csv"), stringsAsFactors=FALSE)
s1_ec  <- read.csv(file.path(base, "epe_2021/data/study1_ug/study1_ec.csv"), stringsAsFactors=FALSE)
s1_keep <- unique(s1_ec$sub[s1_ec$emotion == "neutral" & s1_ec$X1 >= -50 & s1_ec$X1 <= 50 & s1_ec$Y1 >= -50 & s1_ec$Y1 <= 50])
s1 <- s1_raw[s1_raw$sub %in% s1_keep, ]

s2_raw <- read.csv(file.path(base, "epe_2021/data/study2_rep/study2_ug_reward_emotion.csv"), stringsAsFactors=FALSE)
s2_ec  <- read.csv(file.path(base, "epe_2021/data/study2_rep/study2_ec.csv"), stringsAsFactors=FALSE)
s2_keep <- unique(s2_ec$sub[s2_ec$emotion == "neutral" & s2_ec$valence >= -50 & s2_ec$valence <= 50 & s2_ec$arousal >= -50 & s2_ec$arousal <= 50])
s2 <- s2_raw[s2_raw$sub %in% s2_keep, ]

s3_raw <- read.csv(file.path(base, "epe_2021/data/study3_jg/study3_jg_all_static.csv"), stringsAsFactors=FALSE)
s3_ec  <- read.csv(file.path(base, "epe_2021/data/study3_jg/study3_ec_static.csv"), stringsAsFactors=FALSE)
s3_keep <- unique(s3_ec$sub[s3_ec$word == "Neutral" & s3_ec$end_X >= -50 & s3_ec$end_X <= 50 & s3_ec$end_Y >= -50 & s3_ec$end_Y <= 50])
s3 <- s3_raw[s3_raw$sub %in% s3_keep, ]

s4_raw <- read.csv(file.path(base, "epe_2021/data/study4_mdd/study4_ug.csv"), stringsAsFactors=FALSE)
s4_ec  <- read.csv(file.path(base, "epe_2021/data/study4_mdd/study4_ec.csv"), stringsAsFactors=FALSE)
s4_keep <- unique(s4_ec$sub[s4_ec$emotion == "neutral" & s4_ec$X1 >= -50 & s4_ec$X1 <= 50 & s4_ec$Y1 >= -50 & s4_ec$Y1 <= 50])
s4 <- s4_raw[s4_raw$sub %in% s4_keep, ]

b25_raw <- read.csv(file.path(base, "epe_2025/data/clean/BEH_ug.csv"), stringsAsFactors=FALSE)
b25 <- b25_raw[!is.na(b25_raw$epe_valence_s), ]

cat("=== P0-1: EXACT SAMPLE FLOW (Preregistered 100x100 neutral check) ===\n")
cat(sprintf("  S1 UG   : raw=%d subs (%d rows) -> keep=%d subs (%d rows) [published tableS5: 364 / 7280]\n",
    length(unique(s1_raw$sub)), nrow(s1_raw), length(unique(s1$sub)), nrow(s1)))
cat(sprintf("  S2 UG_RE: raw=%d subs (%d rows) -> keep=%d subs (%d rows) [published Exp2: 228]\n",
    length(unique(s2_raw$sub)), nrow(s2_raw), length(unique(s2$sub)), nrow(s2)))
cat(sprintf("  S3 JG   : raw=%d subs (%d rows) -> keep=%d subs (%d rows)\n",
    length(unique(s3_raw$sub)), nrow(s3_raw), length(unique(s3$sub)), nrow(s3)))
cat("    S3 choice table (after excl):\n"); print(table(s3$choice, useNA="ifany"))
cat("    S3 optionType x choice:\n"); print(table(s3$optionType, s3$choice, useNA="ifany"))
s4_h <- s4[s4$cesDepress == "Healthy_Controls", ]
s4_d <- s4[s4$cesDepress == "Clinically_Depressed", ]
cat(sprintf("  S4 MDD  : raw=%d subs (%d rows) -> keep=%d subs (%d rows) | Healthy=%d (%d rows) [tableS22: 205/4100] | Dep=%d (%d rows)\n",
    length(unique(s4_raw$sub)), nrow(s4_raw), length(unique(s4$sub)), nrow(s4),
    length(unique(s4_h$sub)), nrow(s4_h), length(unique(s4_d$sub)), nrow(s4_d)))
cat(sprintf("  2025 EEG: raw=%d subs (%d rows) -> !is.na(epe_valence_s)=%d subs (%d rows) [published fig2a: 41 / 7376]\n",
    length(unique(b25_raw$sub)), nrow(b25_raw), length(unique(b25$sub)), nrow(b25)))

# Replicate exact tableS5 (Exp 1) with authors' center=FALSE scaling!
s1_rep <- s1
s1_rep$EP_X1_s  <- as.numeric(scale(s1_rep$EP_X1, center=FALSE))
s1_rep$EP_Y1_s  <- as.numeric(scale(s1_rep$EP_Y1, center=FALSE))
s1_rep$RP_s     <- as.numeric(scale(s1_rep$RP, center=FALSE))
s1_rep$EPE_X1_s <- as.numeric(scale(s1_rep$EPE_X1, center=FALSE))
s1_rep$EPE_Y1_s <- as.numeric(scale(s1_rep$EPE_Y1, center=FALSE))
s1_rep$RPE_s    <- as.numeric(scale(s1_rep$RPE, center=FALSE))
m_s5 <- glmer(choice ~ EP_X1_s + EP_Y1_s + RP_s + EPE_X1_s + EPE_Y1_s + RPE_s + (1 + EPE_X1_s + EPE_Y1_s + RPE_s | sub),
              data=s1_rep, family=binomial, control=glmerControl(optimizer="bobyqa", optCtrl=list(maxfun=2e5)))
cat("\n=== P0-1: EXACT REPLICATION OF tableS5.html (published: EP=-2.26, EA=-0.10, RP=-6.92, EPE_X=-2.97, EPE_Y=0.01, RPE=-4.74) ===\n")
print(round(summary(m_s5)$coefficients, 3))
cat("  exact RMS divisors: EP_X1=", sqrt(mean(s1_rep$EP_X1^2)), "EPE_X1=", sqrt(mean(s1_rep$EPE_X1^2)),
    "RP=", sqrt(mean(s1_rep$RP^2)), "RPE=", sqrt(mean(s1_rep$RPE^2)), "\n")
# Exact delta-method test on published tableS5 parameterization!
rms_ep <- sqrt(mean(s1_rep$EP_X1^2)); rms_epe <- sqrt(mean(s1_rep$EPE_X1^2))
rms_rp <- sqrt(mean(s1_rep$RP^2));   rms_rpe <- sqrt(mean(s1_rep$RPE^2))
vc <- vcov(m_s5); cf <- fixef(m_s5)
v_p <- c(0, 1/rms_ep, 0, 0, -1/rms_epe, 0, 0)
v_r <- c(0, 0, 0, 1/rms_rp, 0, 0, -1/rms_rpe)
est_p <- sum(v_p * cf); se_p <- sqrt(as.numeric(t(v_p) %*% vc %*% v_p))
est_r <- sum(v_r * cf); se_r <- sqrt(as.numeric(t(v_r) %*% vc %*% v_r))
cat(sprintf("  EXACT covariance-corrected tableS5 raw-unit TRUE expected slopes:\n"))
cat(sprintf("    P_exp (per px) = %+.5f (SE=%.5f, z=%+.2f, p=%.3g) | P_act = %+.5f | lambda_P = %+.3f\n",
    est_p, se_p, est_p/se_p, 2*pnorm(-abs(est_p/se_p)), cf["EPE_X1_s"]/rms_epe, -est_p/(cf["EPE_X1_s"]/rms_epe)))
cat(sprintf("    R_exp (per $)  = %+.3f (SE=%.3f, z=%+.2f, p=%.3g) | R_act = %+.3f | lambda_R = %+.3f\n",
    est_r, se_r, est_r/se_r, 2*pnorm(-abs(est_r/se_r)), cf["RPE_s"]/rms_rpe, -est_r/(cf["RPE_s"]/rms_rpe)))

# ---------- P0-2: ALL 7 CLEAN COHORTS, TRUE PURE ACTUAL, IDENTITY CHECK, ISOLATED 1-DF ----------
cat("\n=== P0-2: CLEAN SHARED-RANDOM-INTERCEPT MODELS (7 COHORTS, EXACT PUBLISHED EXCLUSIONS) ===\n")

build_cohort <- function(df, y, ap, ep, aa, ea, rew, rp) {
  d <- data.frame(
    sub = as.factor(df$sub),
    y = as.numeric(y),
    ap = as.numeric(ap), ep = as.numeric(ep),
    aa = as.numeric(aa), ea = as.numeric(ea),
    rew = as.numeric(rew), rp = as.numeric(rp)
  )
  d <- na.omit(d)
  d$dp <- d$ap - d$ep; d$da <- d$aa - d$ea; d$rpe <- d$rew - d$rp
  d
}

s3_ap <- s3[s3$choice %in% c("ACCEPT", "PUNISH"), ]
s3_cr <- s3[s3$choice %in% c("COMPENSATE", "REVERSE"), ]
b25_c <- b25[!is.na(b25$epResponded) & b25$epResponded == 1 & !is.na(b25$expResponded) & b25$expResponded == 1, ]

cohorts <- list(
  "2021_S1_UG_keep364"      = build_cohort(s1, s1$choice, s1$feedback_X1/250, s1$EP_X1/250, s1$feedback_Y1/250, s1$EP_Y1/250, s1$reward/0.5, s1$RP/0.5),
  "2021_S2_UG_RE_keep228"   = build_cohort(s2, s2$choice, s2$feedback_X1/250, s2$EP_X1/250, s2$feedback_Y1/250, s2$EP_Y1/250, ((100-s2$offer)/100)/0.5, s2$RP/0.5),
  "2021_S3_JG_AcceptPunish" = build_cohort(s3_ap, as.numeric(s3_ap$choice=="PUNISH"), s3_ap$EmoFeedback_X/250, s3_ap$EmoPredict_X/250, s3_ap$EmoFeedback_Y/250, s3_ap$EmoPredict_Y/250, s3_ap$moneyB/10, s3_ap$rp/10),
  "2021_S3_JG_CompRev"      = build_cohort(s3_cr, as.numeric(s3_cr$choice=="REVERSE"), s3_cr$EmoFeedback_X/250, s3_cr$EmoPredict_X/250, s3_cr$EmoFeedback_Y/250, s3_cr$EmoPredict_Y/250, s3_cr$moneyB/10, s3_cr$rp/10),
  "2021_S4_Healthy_keep"    = build_cohort(s4_h, s4_h$choice, s4_h$feedback_X1/250, s4_h$EP_X1/250, s4_h$feedback_Y1/250, s4_h$EP_Y1/250, s4_h$reward/0.5, s4_h$RP/0.5),
  "2021_S4_Dep_keep"        = build_cohort(s4_d, s4_d$choice, s4_d$feedback_X1/250, s4_d$EP_X1/250, s4_d$feedback_Y1/250, s4_d$EP_Y1/250, s4_d$reward/0.5, s4_d$RP/0.5),
  "2025_EEG_UG_41"          = build_cohort(b25_c, b25_c$choice_num, b25_c$exp_valence/250, b25_c$ep_valence/250, b25_c$exp_arousal/250, b25_c$ep_arousal/250, b25_c$offer/10, b25_c$rp/10)
)

ctrl <- glmerControl(optimizer="bobyqa", optCtrl=list(maxfun=2e5))
summary_list <- list()

for (nm in names(cohorts)) {
  d <- cohorts[[nm]]
  # Verify exact parameterization identity: Joint(X,E) == Joint(D,E) == Joint(X,D)
  m_xe <- glmer(y ~ ap + ep + aa + ea + rew + rp + (1 | sub), data=d, family=binomial, control=ctrl)
  m_de <- glmer(y ~ dp + ep + da + ea + rpe + rp + (1 | sub), data=d, family=binomial, control=ctrl)
  m_xd <- glmer(y ~ ap + dp + aa + da + rew + rpe + (1 | sub), data=d, family=binomial, control=ctrl)
  id_err <- max(abs(as.numeric(logLik(m_xe)) - as.numeric(logLik(m_de))),
                abs(as.numeric(logLik(m_xe)) - as.numeric(logLik(m_xd))))

  # TRUE all-dimension models (exact 3 df difference!)
  m_pe_all  <- glmer(y ~ dp + da + rpe + (1 | sub), data=d, family=binomial, control=ctrl)
  m_act_all <- glmer(y ~ ap + aa + rew + (1 | sub), data=d, family=binomial, control=ctrl)
  df_pe  <- attr(logLik(m_xe), "df") - attr(logLik(m_pe_all), "df")
  df_act <- attr(logLik(m_xe), "df") - attr(logLik(m_act_all), "df")
  lrt_pe  <- anova(m_pe_all, m_xe)
  lrt_act <- anova(m_act_all, m_xe)

  # Single-dimension isolated models (Valence, Reward, Arousal)
  m_v_0 <- glmer(y ~ aa + ea + rew + rp + (1 | sub), data=d, family=binomial, control=ctrl)
  m_v_x <- glmer(y ~ ap + aa + ea + rew + rp + (1 | sub), data=d, family=binomial, control=ctrl)
  m_v_d <- glmer(y ~ dp + aa + ea + rew + rp + (1 | sub), data=d, family=binomial, control=ctrl)
  m_r_x <- glmer(y ~ rew + ap + ep + aa + ea + (1 | sub), data=d, family=binomial, control=ctrl)
  m_r_d <- glmer(y ~ rpe + ap + ep + aa + ea + (1 | sub), data=d, family=binomial, control=ctrl)
  m_a_x <- glmer(y ~ aa + ap + ep + rew + rp + (1 | sub), data=d, family=binomial, control=ctrl)
  m_a_d <- glmer(y ~ da + ap + ep + rew + rp + (1 | sub), data=d, family=binomial, control=ctrl)

  cf <- fixef(m_xe); se <- sqrt(diag(vcov(m_xe)))
  lp <- -cf["ep"]/cf["ap"]; lr <- -cf["rp"]/cf["rew"]; la <- -cf["ea"]/cf["aa"]
  vif_vals <- vif(lm(y ~ ap + ep + aa + ea + rew + rp, data=d))

  cat(sprintf("\n[%s] N=%d subs=%d y_mean=%.3f | id_err=%.2e | df(Full-PE)=%d df(Full-Act)=%d | maxVIF=%.2f\n",
      nm, nrow(d), nlevels(d$sub), mean(d$y), id_err, df_pe, df_act, max(vif_vals)))
  cat(sprintf("  P: act=%+.3f(%.3f) exp=%+.3f(%.3f) lam=%+.3f | R: act=%+.3f(%.3f) exp=%+.3f(%.3f) lam=%+.3f | A: act=%+.3f(%.3f) exp=%+.3f(%.3f)\n",
      cf["ap"], se["ap"], cf["ep"], se["ep"], lp,
      cf["rew"], se["rew"], cf["rp"], se["rp"], lr,
      cf["aa"], se["aa"], cf["ea"], se["ea"]))
  cat(sprintf("  ALL-DIM AIC: PE=%.1f | TRUE_Actual=%.1f | Full=%.1f | LRT(Full vs PE)=%.1f (p=%.2e, df=%d) | LRT(Full vs Act)=%.2f (p=%.3g, df=%d)\n",
      AIC(m_pe_all), AIC(m_act_all), AIC(m_xe), lrt_pe$Chisq[2], lrt_pe$`Pr(>Chisq)`[2], df_pe, lrt_act$Chisq[2], lrt_act$`Pr(>Chisq)`[2], df_act))
  cat(sprintf("  1-DF VALENCE: LRT(J vs MD)=%.1f(p=%.2e) | LRT(J vs MX)=%.2f(p=%.3g)\n",
      anova(m_v_d, m_xe)$Chisq[2], anova(m_v_d, m_xe)$`Pr(>Chisq)`[2],
      anova(m_v_x, m_xe)$Chisq[2], anova(m_v_x, m_xe)$`Pr(>Chisq)`[2]))
  cat(sprintf("  1-DF REWARD : LRT(J vs MD)=%.1f(p=%.2e) | LRT(J vs MX)=%.2f(p=%.3g)\n",
      anova(m_r_d, m_xe)$Chisq[2], anova(m_r_d, m_xe)$`Pr(>Chisq)`[2],
      anova(m_r_x, m_xe)$Chisq[2], anova(m_r_x, m_xe)$`Pr(>Chisq)`[2]))
  cat(sprintf("  1-DF AROUSAL: LRT(J vs MD)=%.1f(p=%.2e) | LRT(J vs MX)=%.2f(p=%.3g)\n",
      anova(m_a_d, m_xe)$Chisq[2], anova(m_a_d, m_xe)$`Pr(>Chisq)`[2],
      anova(m_a_x, m_xe)$Chisq[2], anova(m_a_x, m_xe)$`Pr(>Chisq)`[2]))

  summary_list[[nm]] <- list(
    n=nrow(d), subs=nlevels(d$sub), y_mean=mean(d$y), id_err=id_err, max_vif=max(vif_vals),
    coefs=as.list(cf), ses=as.list(se),
    lambda_P=lp, lambda_R=lr,
    aic_pe=AIC(m_pe_all), aic_act=AIC(m_act_all), aic_full=AIC(m_xe),
    lrt_full_vs_pe=c(chi2=lrt_pe$Chisq[2], p=lrt_pe$`Pr(>Chisq)`[2], df=df_pe),
    lrt_full_vs_act=c(chi2=lrt_act$Chisq[2], p=lrt_act$`Pr(>Chisq)`[2], df=df_act)
  )
}

# ---------- P0-2b: S2 DROP-ONE AUDIT (bobyqa; optional Nelder_Mead cross-check) ----------
cat("\n=== P0-2b: S2 DROP-ONE AUDIT (bobyqa) ===\n")
d2 <- cohorts[["2021_S2_UG_RE_keep228"]]
for (opt in c("bobyqa")) {  # Add "Nelder_Mead" here if you want the slower secondary optimizer check
  ct <- glmerControl(optimizer=opt, optCtrl=list(maxfun=2e5))
  m_f  <- glmer(y ~ ap + ep + aa + ea + rew + rp + (1 + ap + ep + rew + rp || sub), data=d2, family=binomial, control=ct)
  m_np <- update(m_f, . ~ . - ep)
  m_nr <- update(m_f, . ~ . - rp)
  m_na <- update(m_f, . ~ . - ea)
  m_npr <- update(m_f, . ~ . - ep - rp)
  m_n3 <- update(m_f, . ~ . - ep - ea - rp)
  cf <- fixef(m_f); se <- sqrt(diag(vcov(m_f)))
  cat(sprintf("  [opt=%s, sing=%s] rp=%+.3f(%.3f, z=%.2f), ep=%+.3f(%.3f, z=%.2f)\n",
      opt, isSingular(m_f), cf["rp"], se["rp"], cf["rp"]/se["rp"], cf["ep"], se["ep"], cf["ep"]/se["ep"]))
  cat(sprintf("    LRT drop(-ep)=%.2f(p=%.3g) | drop(-rp)=%.2f(p=%.3g) | drop(-ea)=%.2f(p=%.3g) | drop(-ep-rp)=%.2f(p=%.3g) | drop(-ep-ea-rp)=%.2f(p=%.3g)\n",
      anova(m_np,m_f)$Chisq[2], anova(m_np,m_f)$`Pr(>Chisq)`[2],
      anova(m_nr,m_f)$Chisq[2], anova(m_nr,m_f)$`Pr(>Chisq)`[2],
      anova(m_na,m_f)$Chisq[2], anova(m_na,m_f)$`Pr(>Chisq)`[2],
      anova(m_npr,m_f)$Chisq[2], anova(m_npr,m_f)$`Pr(>Chisq)`[2],
      anova(m_n3,m_f)$Chisq[2], anova(m_n3,m_f)$`Pr(>Chisq)`[2]))
}
