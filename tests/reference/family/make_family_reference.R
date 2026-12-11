# perm_maxt() and boot_ci() reference from the R package with the draws R
# used, so that Python can be given the same ones.
#   Rscript make_family_reference.R      (from tests/reference/family)
suppressPackageStartupMessages({library(lme4); library(jsonlite); library(lmmresample)})
ns <- asNamespace("lmmresample")
out <- list()
d <- sim_blocks("within", n_participants = 12, n_trials = 8, n_time = 10, effect_condition = 0.3, seed = 4)
d$cond <- ifelse(d$condition == "B", 0.5, -0.5); d$time_c <- d$time - mean(d$time)
set.seed(9); ids <- sort(unique(as.character(d$participant))); bio <- rnorm(length(ids)); bio <- bio - mean(bio)
d$bio <- bio[match(as.character(d$participant), ids)]
d$y2 <- d$y + rnorm(nrow(d))
write.csv(d, "family.csv", row.names = FALSE)
B <- 30
# 1. relabel family: two models, several terms, min-p
m1 <- lmer(y ~ cond * time_c * bio + (1 | participant), data = d)
m2 <- lmer(y2 ~ cond * bio + (1 | participant), data = d)
r1 <- perm_maxt(a = perm_spec(m1, c("bio", "cond:bio", "cond:time_c:bio")),
                b = perm_spec(m2, "cond:bio"),
                c = perm_spec(m2, "bio", family = FALSE),
                unit = "participant", exchange = exch_free(), method = "relabel",
                combine = "min-p", B = B, seed = 2)
eng <- ns$build_engine(m1, d, "bio", ns$resolve_test(m1, d, "bio", NULL, "relabel", unit = "participant"), "participant", exch_free())
dr <- ns$with_seed(2, eng$draw(B))
out$maxt_relabel <- list(formulas = c("y ~ cond * time_c * bio + (1 | participant)", "y2 ~ cond * bio + (1 | participant)"),
  draws = matrix(as.character(eng$distinct[dr]), nrow = nrow(dr)),
  statistic = r1$results$statistic, p = r1$results$p.value, p_adj = r1$results$p.adjusted,
  null = r1$null, test = r1$results$test)
# 2. Freedman-Lane max-t with sign-flipping across two models
r2 <- perm_maxt(a = perm_spec(m1, "cond:time_c"), b = perm_spec(m2, "cond"),
                unit = "trial", exchange = exch_signflip("participant"),
                method = "freedman-lane", B = B, seed = 3)
eng2 <- ns$build_engine(m1, d, "cond:time_c", ns$resolve_test(m1, d, "cond:time_c", NULL, "freedman-lane"), "trial", exch_signflip("participant"))
out$maxt_fl <- list(draws = ns$with_seed(3, eng2$draw(B)), statistic = r2$results$statistic,
  p = r2$results$p.value, p_adj = r2$results$p.adjusted, null = r2$null)
# 3. bootstrap: case (expanded, bca) and wild
mb <- lmer(y ~ cond * time_c + (1 + cond | participant), data = d)
for (kind in c("case_expanded", "case_bca", "wild_percentile")) {
  parts <- strsplit(kind, "_")[[1]]
  bt <- boot_ci(mb, cluster = "participant", resample = parts[1], ci = parts[2], B = B, seed = 5)
  rs <- if (parts[1] == "case") ns$case_resampler(d, "participant", character(0)) else ns$wild_resampler(mb, d, "participant")
  out[[paste0("boot_", kind)]] <- list(resample = parts[1], ci = parts[2],
    draws = ns$with_seed(5, rs$draw(B)), boot = bt$boot, terms = colnames(bt$boot),
    low = bt$intervals$conf.low, high = bt$intervals$conf.high)
}
write_json(out, "family_reference.json", digits = NA, auto_unbox = TRUE, matrix = "rowmajor")
