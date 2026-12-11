# Permutation reference from the R package: data, the permutations drawn by
# R and the null statistics R computes from them. Python is given the same
# permutations and must reproduce the statistics.
#   Rscript make_perm_reference.R      (from tests/reference/perm)
suppressPackageStartupMessages({library(lme4); library(jsonlite); library(lmmresample)})
ns <- asNamespace("lmmresample")
out <- list()
B <- 30
add <- function(name, model, data, term, unit, exchange, ..., method = "auto",
                time = NULL, covariates = NULL) {
  data <- as.data.frame(data)
  write.csv(data, paste0(name, ".csv"), row.names = FALSE)
  res <- perm_test(model, term, unit = unit, exchange = exchange, method = method,
                   time = time, covariates = covariates, B = B, seed = 1, data = data, ...)
  # Recreate the same draws R used
  test <- ns$resolve_test(model, data, term, NULL, method, unit = unit, covariates = covariates)
  m2 <- model; d2 <- data
  if (!is.null(covariates)) { sa <- ns$smith_adjust(model, data, test$variable, covariates, unit); m2 <- sa$model; d2 <- sa$data }
  eng <- ns$build_engine(m2, d2, term, test, unit, exchange, time)
  draws <- ns$with_seed(1, eng$draw(B))
  if (test$method == "relabel") draws <- matrix(as.character(eng$distinct[draws]), nrow = nrow(draws))
  out[[name]] <<- list(formula = paste(deparse(formula(model), width.cutoff = 500), collapse = ""),
    term = term, unit = unit, exchange = unclass(exchange), method = res$method,
    variable = test$variable, time = time,
    covariates = if (is.null(covariates)) NULL else all.vars(covariates),
    statistic = res$statistic, null = res$null, p = res$p.value,
    draws = draws, draw_kind = if (res$method == "relabel") "values" else if (exchange$type == "signflip") "signs" else "units")
}
d <- sim_blocks("within", n_participants = 10, n_trials = 8, n_time = 12, effect_condition = 0.3, seed = 3)
d$cond <- ifelse(d$condition == "B", 0.5, -0.5); d$time_c <- d$time - mean(d$time)
m <- lmer(y ~ condition * time + (1 | participant), data = d)
add("fl_signflip", m, d, "condition:time", "trial", exch_signflip("participant"))
add("fl_within_time", m, d, "condition:time", "trial", exch_within("participant"), time = "time")
m_s <- lmer(y ~ cond * time_c + (1 + cond | participant), data = d)
add("fl_lower_order_slopes", m_s, d, "cond", "trial", exch_signflip("participant"))
db <- sim_blocks("between", level = "trial", n_participants = 16, n_trials = 6, effect_group = 0.5, seed = 5)
mb <- lmer(y ~ group + (1 | participant), data = db)
add("relabel_between", mb, db, "group", "participant", exch_free())
set.seed(7); ids <- sort(unique(as.character(d$participant))); age <- rnorm(length(ids)); bio <- 0.6 * age + rnorm(length(ids), sd = .8)
d$age <- age[match(as.character(d$participant), ids)]; d$bio <- bio[match(as.character(d$participant), ids)]
d$grp3 <- c("A", "B", "C")[(match(as.character(d$participant), ids) %% 3) + 1]
mi <- lmer(y ~ cond * bio + (1 | participant), data = d)
add("relabel_interaction", mi, d, "cond:bio", "participant", exch_free(), method = "relabel")
msm <- lmer(y ~ cond * bio + cond * age + (1 | participant), data = d)
add("relabel_smith", msm, d, "cond:bio", "participant", exch_free(), covariates = ~ age)
m3 <- lmer(y ~ grp3 + cond + (1 | participant), data = d)
add("relabel_chi2", m3, d, "grp3", "participant", exch_free(), method = "relabel")
write_json(out, "perm_reference.json", digits = NA, auto_unbox = TRUE, matrix = "rowmajor")
