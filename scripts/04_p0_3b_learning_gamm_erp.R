# P0-3b: 2025 learning interaction, stepped history controls + exact SEs,
# shift-invariance GAMMs (mgcv::bam), and full 2025 ERP REML=FALSE comparison
suppressPackageStartupMessages({
  library(lme4)
  library(mgcv)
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

# Load 2025 EEG UG + ERPs
b25 <- read.csv(file.path(base, "epe_2025/data/clean/BEH_ug.csv"), stringsAsFactors=FALSE)
b25$FRN_N2 <- read.csv(file.path(base, "epe_2025/data/clean/df_FRN_N2_offer.csv"))$FRN_N2_offer_s
b25$P2     <- read.csv(file.path(base, "epe_2025/data/clean/df_P2_offer.csv"))$P2_offer_s
b25$P2_b   <- read.csv(file.path(base, "epe_2025/data/clean/df_P2_base.csv"))$P2_base_offer_s
b25$P3a    <- read.csv(file.path(base, "epe_2025/data/clean/df_P3a_offer.csv"))$P3a_offer_s
b25$P3a_b  <- read.csv(file.path(base, "epe_2025/data/clean/df_P3a_base.csv"))$P3a_base_offer_s
b25$P3b    <- read.csv(file.path(base, "epe_2025/data/clean/df_P3b_offer.csv"))$P3b_offer_s
b25$P3b_b  <- read.csv(file.path(base, "epe_2025/data/clean/df_P3b_base.csv"))$P3b_base_offer_s

b25 <- b25[!is.na(b25$epResponded) & b25$epResponded==1 & !is.na(b25$expResponded) & b25$expResponded==1, ]
b25 <- b25[order(b25$sub, b25$partnerID, b25$trialLocal), ]

# Compute exact partner history (lagged offer, cumulative mean prior offer, lagged choice)
b25$prev_offer <- NA_real_; b25$cum_prev_offer <- NA_real_; b25$prev_choice <- NA_real_
key <- paste(b25$sub, b25$partnerID, sep="__")
for (g in unique(key)) {
  idx <- which(key == g)
  o <- b25$offer[idx]; ch <- b25$choice_num[idx]
  if (length(idx) > 1) {
    for (k in 2:length(idx)) {
      b25$prev_offer[idx[k]] <- o[k-1] / 10
      b25$cum_prev_offer[idx[k]] <- mean(o[1:(k-1)]) / 10
      b25$prev_choice[idx[k]] <- ch[k-1]
    }
  }
}

d <- data.frame(
  sub = as.factor(b25$sub),
  sub_partner = as.factor(key),
  partnerType = as.factor(b25$partnerType),
  trialLocal = b25$trialLocal,
  learned = as.numeric(b25$trialLocal >= 2),
  trialGlobal = as.numeric(scale(b25$trialGlobal)),
  y = as.numeric(b25$choice_num),
  ap = b25$exp_valence/250, ep = b25$ep_valence/250,
  aa = b25$exp_arousal/250, ea = b25$ep_arousal/250,
  rew = b25$offer/10, rp = b25$rp/10,
  prev_offer = b25$prev_offer, cum_prev_offer = b25$cum_prev_offer, prev_choice = b25$prev_choice
)
d$dp <- d$ap - d$ep; d$mp <- (d$ap + d$ep)/2
d$dr <- d$rew - d$rp; d$mr <- (d$rew + d$rp)/2

cat("=== P0-3b.1: FORMAL 2025 LEARNING INTERACTION (glmer + nested partner random intercept) ===\n")
ctrl <- glmerControl(optimizer="bobyqa", optCtrl=list(maxfun=2e5))
m_int <- glmer(y ~ (ap + ep + aa + ea + rew + rp) * learned + partnerType + trialGlobal + (1 | sub) + (1 | sub_partner),
               data=d, family=binomial, control=ctrl)
co <- summary(m_int)$coefficients
for (rn in c("ep", "rp", "ep:learned", "rp:learned", "ap:learned", "rew:learned", "ea", "ea:learned")) {
  cat(sprintf("  %-14s: b=%+.3f (SE=%.3f, z=%+.2f, p=%.3g)\n", rn, co[rn,1], co[rn,2], co[rn,3], co[rn,4]))
}

# Trial 1 (Novel) & Trials 2-5 stepped history controls (with exact SEs)
cat("\n=== P0-3b.2: 2025 NOVEL (trial==1) vs LEARNED (trial>=2) STEPPED HISTORY CONTROLS ===\n")
d1 <- na.omit(d[d$trialLocal == 1, c("sub","sub_partner","y","ap","ep","aa","ea","rew","rp")])
dl <- na.omit(d[d$trialLocal >= 2, ])
m_t1 <- glmer(y ~ ap + ep + aa + ea + rew + rp + (1|sub), data=d1, family=binomial, control=ctrl)
m_h0 <- glmer(y ~ ap + ep + aa + ea + rew + rp + (1|sub) + (1|sub_partner), data=dl, family=binomial, control=ctrl)
m_h1 <- glmer(y ~ ap + ep + aa + ea + rew + rp + partnerType + trialGlobal + (1|sub) + (1|sub_partner), data=dl, family=binomial, control=ctrl)
m_h2 <- glmer(y ~ ap + ep + aa + ea + rew + rp + partnerType + trialGlobal + cum_prev_offer + prev_offer + prev_choice + (1|sub) + (1|sub_partner), data=dl, family=binomial, control=ctrl)
for (nm in c("m_h0","m_h1","m_h2")) {
  m <- get(nm); cf <- fixef(m); se <- sqrt(diag(vcov(m)))
  cat(sprintf("  [%s] N=%d | P_act=%+.3f P_exp=%+.3f(p=%.3g) | R_act=%+.3f R_exp=%+.3f(p=%.3g) | A_exp=%+.3f(p=%.3g)\n",
      nm, nrow(dl), cf["ap"], cf["ep"], 2*pnorm(-abs(cf["ep"]/se["ep"])),
      cf["rew"], cf["rp"], 2*pnorm(-abs(cf["rp"]/se["rp"])),
      cf["ea"], 2*pnorm(-abs(cf["ea"]/se["ea"]))))
}
cat("\n  Exact coefficients & SEs (JSON lines for plotting Fig. 2b):\n")
grab <- function(m, label) {
  cf <- fixef(m); se <- sqrt(diag(vcov(m)))
  cat(sprintf('  {"label":"%s","ep":%.6f,"ep_se":%.6f,"rp":%.6f,"rp_se":%.6f,"ea":%.6f,"ea_se":%.6f}\n',
      label, cf["ep"], se["ep"], cf["rp"], se["rp"], cf["ea"], se["ea"]))
}
grab(m_t1, "Trial 1 (Novel)")
grab(m_h0, "Trials 2-5 (Base)")
grab(m_h1, "+ Partner & Round")
grab(m_h2, "+ Full History")

# Shift-Invariance GAMM (D, M) on 2021 S1 (keep 364) and 2025 EEG (41)
cat("\n=== P0-3b.3: SHIFT-INVARIANCE GAMM (D=X-E vs D + M=(X+E)/2) ===\n")
s1_raw <- read.csv(file.path(base, "epe_2021/data/study1_ug/study1_ug.csv"), stringsAsFactors=FALSE)
s1_ec  <- read.csv(file.path(base, "epe_2021/data/study1_ug/study1_ec.csv"), stringsAsFactors=FALSE)
k1 <- unique(s1_ec$sub[s1_ec$emotion=="neutral" & s1_ec$X1>=-50 & s1_ec$X1<=50 & s1_ec$Y1>=-50 & s1_ec$Y1<=50])
s1 <- s1_raw[s1_raw$sub %in% k1, ]
g1 <- data.frame(sub=as.factor(s1$sub), y=s1$choice, ap=s1$feedback_X1/250, ep=s1$EP_X1/250, aa=s1$feedback_Y1/250, ea=s1$EP_Y1/250, rew=s1$reward/0.5, rp=s1$RP/0.5)
g1$dp <- g1$ap - g1$ep; g1$mp <- (g1$ap + g1$ep)/2; g1$dr <- g1$rew - g1$rp; g1$mr <- (g1$rew + g1$rp)/2

for (pair in list(list("S1_Valence", g1, "dp", "mp", "aa+ea+rew+rp"),
                  list("S1_Reward",  g1, "dr", "mr", "ap+ep+aa+ea"),
                  list("EEG25_Valence", d, "dp", "mp", "aa+ea+rew+rp"),
                  list("EEG25_Reward",  d, "dr", "mr", "ap+ep+aa+ea"))) {
  nm <- pair[[1]]; dfg <- pair[[2]]; dc <- pair[[3]]; mc <- pair[[4]]; cc <- pair[[5]]
  f0 <- as.formula(sprintf("y ~ s(%s, k=6) + %s + s(sub, bs='re')", dc, cc))
  f1 <- as.formula(sprintf("y ~ s(%s, k=6) + s(%s, k=6) + ti(%s, %s, k=4) + %s + s(sub, bs='re')", dc, mc, dc, mc, cc))
  m0 <- bam(f0, data=dfg, family=binomial, method="fREML", discrete=TRUE)
  m1 <- bam(f1, data=dfg, family=binomial, method="fREML", discrete=TRUE)
  sm <- summary(m1)$s.table
  cat(sprintf("  [%s] dAIC(M1-M0)=%+.1f | s(%s) edf=%.2f p=%.2e | s(%s) edf=%.2f p=%.2e | ti(%s,%s) edf=%.2f p=%.2e\n",
      nm, AIC(m1)-AIC(m0), dc, sm[1,"edf"], sm[1,"p-value"], mc, sm[2,"edf"], sm[2,"p-value"], dc, mc, sm[3,"edf"], sm[3,"p-value"]))
}

# Full 2025 ERP REML=FALSE table (Null / Actual / Expected / Signed PE / Unsigned PE / Joint + D,M)
cat("\n=== P0-3b.4: 2025 ERP FULL REML=FALSE TABLE (delta AIC vs Null) ===\n")
for (cfg in list(
  list("FRN_N2", "FRN_N2", "P2_b + P2"),
  list("P2",     "P2",     "P2_b"),
  list("P3a",    "P3a",    "P3a_b"),
  list("P3b",    "P3b",    "P3b_b")
)) {
  nm <- cfg[[1]]; yc <- cfg[[2]]; bc <- cfg[[3]]
  de <- data.frame(sub=as.factor(b25$sub), y=b25[[yc]], P2_b=b25$P2_b, P2=b25$P2, P3a_b=b25$P3a_b, P3b_b=b25$P3b_b,
                   ap=b25$exp_valence/250, ep=b25$ep_valence/250, aa=b25$exp_arousal/250, ea=b25$ep_arousal/250,
                   rew=b25$offer/10, rp=b25$rp/10)
  de <- na.omit(de)
  de$dp <- de$ap-de$ep; de$da <- de$aa-de$ea; de$rpe <- de$rew-de$rp
  de$adp <- abs(de$dp); de$ada <- abs(de$da); de$arpe <- abs(de$rpe)
  de$mp <- (de$ap+de$ep)/2; de$ma <- (de$aa+de$ea)/2; de$mr <- (de$rew+de$rp)/2
  f_null <- lmer(as.formula(sprintf("y ~ %s + (1|sub)", bc)), data=de, REML=FALSE)
  f_act  <- lmer(as.formula(sprintf("y ~ ap + aa + rew + %s + (1|sub)", bc)), data=de, REML=FALSE)
  f_exp  <- lmer(as.formula(sprintf("y ~ ep + ea + rp + %s + (1|sub)", bc)), data=de, REML=FALSE)
  f_spe  <- lmer(as.formula(sprintf("y ~ dp + da + rpe + %s + (1|sub)", bc)), data=de, REML=FALSE)
  f_upe  <- lmer(as.formula(sprintf("y ~ adp + ada + arpe + %s + (1|sub)", bc)), data=de, REML=FALSE)
  f_jnt  <- lmer(as.formula(sprintf("y ~ dp + da + rpe + mp + ma + mr + %s + (1|sub)", bc)), data=de, REML=FALSE)
  f_upj  <- lmer(as.formula(sprintf("y ~ adp + ada + arpe + mp + ma + mr + %s + (1|sub)", bc)), data=de, REML=FALSE)
  a0 <- AIC(f_null)
  cat(sprintf("  [%s] N=%d NullAIC=%.1f | dAIC: Act=%+.1f | Exp=%+.1f | sPE=%+.1f | uPE=%+.1f | sPE+M=%+.1f | uPE+M=%+.1f | LRT(uPE+M vs uPE)=%.2f(p=%.3g)\n",
      nm, nrow(de), a0, AIC(f_act)-a0, AIC(f_exp)-a0, AIC(f_spe)-a0, AIC(f_upe)-a0, AIC(f_jnt)-a0, AIC(f_upj)-a0,
      anova(f_upe, f_upj)$Chisq[2], anova(f_upe, f_upj)$`Pr(>Chisq)`[2]))
}
