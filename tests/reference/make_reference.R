# Reference fits from lme4 for the Python fitter. Run from tests/reference:
#   Rscript make_reference.R
suppressPackageStartupMessages({library(lme4); library(jsonlite); library(lmmresample)})
out <- list()
add <- function(name, formula, data, REML = TRUE) {
  data <- as.data.frame(data)
  write.csv(data, paste0(name, ".csv"), row.names = FALSE)
  m <- lmer(as.formula(formula), data = data, REML = REML,
            control = lmerControl(optimizer = "bobyqa",
                                  optCtrl = list(rhobeg = 2e-4, rhoend = 2e-11, maxfun = 1e5)))
  out[[name]] <<- list(formula = formula, REML = REML,
    beta = unname(fixef(m)), names = names(fixef(m)),
    se = unname(sqrt(diag(as.matrix(vcov(m))))),
    theta = unname(getME(m, "theta")), sigma = sigma(m),
    criterion = if (REML) unname(REMLcrit(m)) else unname(deviance(m)),
    singular = isSingular(m))
}
add("sleep", "Reaction ~ Days + (Days | Subject)", sleepstudy)
add("sleep_ml", "Reaction ~ Days + (Days | Subject)", sleepstudy, REML = FALSE)
add("sleep_uncor", "Reaction ~ Days + (Days || Subject)", sleepstudy)
d <- sim_blocks("within", n_participants = 20, n_trials = 12, n_time = 25, effect_condition = 0.4, seed = 3)
add("timecourse", "y ~ condition * time + (1 + condition | participant)", d)
set.seed(1); dc <- expand.grid(participant = paste0("p", 1:25), item = paste0("i", 1:16), rep = 1:2)
dc$x <- rnorm(nrow(dc)); u <- rnorm(25, sd = .8); v <- rnorm(16, sd = .5)
dc$y <- 0.3 * dc$x + u[as.integer(dc$participant)] + v[as.integer(dc$item)] + rnorm(nrow(dc))
add("crossed", "y ~ x + (1 | participant) + (1 | item)", dc)
set.seed(2); dn <- expand.grid(participant = paste0("p", 1:15), block = paste0("b", 1:4), rep = 1:6)
dn$cond <- rep(c(-.5, .5), length.out = nrow(dn))
dn$y <- dn$cond * .4 + rnorm(15)[as.integer(dn$participant)] + rnorm(60, sd = .5)[as.integer(interaction(dn$participant, dn$block))] + rnorm(nrow(dn))
add("nested", "y ~ cond + (1 | participant/block)", dn)
set.seed(3); ds <- data.frame(g = rep(paste0("g", 1:10), each = 8), x = rnorm(80)); ds$y <- ds$x + rnorm(80)
add("singular", "y ~ x + (1 | g)", ds)
write_json(out, "reference.json", digits = NA, auto_unbox = TRUE)
# Large number of random effects (sparse path): trials nested in participants
set.seed(4); P <- 40; Tn <- 60; S <- 15
dl <- data.frame(participant = rep(paste0("p", 1:P), each = Tn * S), trial = rep(paste0("t", 1:(P * Tn)), each = S), time = rep(seq(0, 1, length.out = S), P * Tn))
dl$cond <- ifelse(as.integer(sub("t", "", dl$trial)) %% 2 == 0, -.5, .5)
dl$y <- .3 * dl$cond + rnorm(P, sd = .7)[as.integer(factor(dl$participant))] + rnorm(P * Tn, sd = .5)[as.integer(factor(dl$trial))] + rnorm(nrow(dl))
t0 <- Sys.time(); add("large_q", "y ~ cond * time + (1 | participant) + (1 | trial)", dl); cat("lme4 large_q:", round(as.numeric(Sys.time() - t0, units = "secs"), 2), "s\n")
write_json(out, "reference.json", digits = NA, auto_unbox = TRUE)
