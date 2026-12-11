# Reference values of the diagnostics and of perm_pairwise() from R.
suppressPackageStartupMessages({library(lme4); library(jsonlite); library(lmmresample)})
d <- read.csv("../family/family.csv")
d$participant <- factor(d$participant); d$condition <- factor(d$condition)
m <- lmer(y ~ condition * time + (1 | participant), data = d)
a <- diag_acf(m, series = "trial", time = "time", lag_max = 5)
tc <- diag_timecourse(m, time = "time", by = "condition", cluster = "participant")
lo <- diag_loso(m, cluster = "participant")
mt <- lmer(y ~ condition + (1 | participant), data = d)
ag <- diag_agreement(mt, "condition", "participant")
set.seed(3); d$grp3 <- factor(c("A", "B", "C")[(as.integer(d$participant) %% 3) + 1])
d$cond3 <- factor(c("x", "y", "z")[(d$trial_index %% 3) + 1])
write.csv(d, "diag.csv", row.names = FALSE)
m3 <- lmer(y ~ cond3 + (1 | participant), data = d)
pw <- perm_pairwise(m3, "cond3", unit = "trial", exchange = exch_signflip("participant"), B = 19, seed = 1)
write_json(list(acf = a$acf$acf, phi_raw = a$phi_raw, phi = a$phi,
  tc_mean = tc$timecourse$mean, tc_z = tc$timecourse$z, threshold = tc$threshold,
  loso = unname(lo$estimates), loso_terms = colnames(lo$estimates),
  ag_estimate = ag$estimate, ag_mean_diff = ag$mean_diff, ag_se = ag$se_diff,
  pw_comparison = pw$results$comparison, pw_estimate = pw$results$estimate,
  pw_statistic = pw$results$statistic),
  "diag_reference.json", digits = NA, auto_unbox = TRUE, matrix = "rowmajor")
