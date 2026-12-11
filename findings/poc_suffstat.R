# Proof of concept: compare mmrm's current per-subject TMB template with a
# sufficient-statistics TMB template (findings/poc_suffstat.cpp) and with the
# pure-R prototype from findings_bench/fast_us.R.
# Usage: Rscript findings/poc_suffstat.R <n_per_arm>
suppressMessages({ library(mmrm); library(TMB) })
source("findings/sim_data.R")
has_pure_r <- file.exists("findings_bench/fast_us.R") # optional pure-R comparison
if (has_pure_r) source("findings_bench/fast_us.R")
dir.create("/tmp/opencode/poc", showWarnings = FALSE)
file.copy("findings/poc_suffstat.cpp", "/tmp/opencode/poc/poc_suffstat.cpp", overwrite = TRUE)
if (!file.exists(dynlib("/tmp/opencode/poc/poc_suffstat"))) {
  invisible(capture.output(compile("/tmp/opencode/poc/poc_suffstat.cpp", framework = "TMBad")))
}
dyn.load(dynlib("/tmp/opencode/poc/poc_suffstat"))

n <- as.integer(commandArgs(TRUE)[1]); if (is.na(n)) n <- 500
d <- make_data(n)
cov <- mmrm:::h_reconcile_cov_struct(frm, NULL)
fp <- mmrm:::h_mmrm_tmb_formula_parts(frm, cov)

# Sufficient statistics per missingness pattern (in the TMB data layout).
pattern_stats <- function(td) {
  X <- td$x_matrix; y <- td$y_vector; p <- ncol(X)
  vis <- as.integer(td$coordinates[, 1])
  sid <- rep(seq_along(td$subject_n_visits), td$subject_n_visits)
  key <- vapply(split(vis, sid), paste, "", collapse = ".")
  keys <- unique(key)
  out <- list(pat_k = integer(), pat_n = integer(), pat_visits = integer(),
              cmat = NULL, xymat = NULL, yy = numeric())
  cm <- list(); xm <- list()
  for (kk in keys) {
    subj <- which(key == kk)
    rows <- which(sid %in% subj)
    v <- vis[rows[seq_len(td$subject_n_visits[subj[1]])]]
    k <- length(v)
    pos <- rep(seq_len(k), length(subj))
    Xl <- lapply(seq_len(k), function(j) X[rows[pos == j], , drop = FALSE])
    Yl <- lapply(seq_len(k), function(j) y[rows[pos == j]])
    C <- matrix(0, p * p, k * k); XY <- matrix(0, p, k * k); YY <- numeric(k * k)
    for (l in seq_len(k)) for (j in seq_len(k)) {
      c <- (l - 1) * k + j
      C[, c] <- crossprod(Xl[[j]], Xl[[l]])
      XY[, c] <- crossprod(Xl[[j]], Yl[[l]])
      YY[c] <- sum(Yl[[j]] * Yl[[l]])
    }
    out$pat_k <- c(out$pat_k, k); out$pat_n <- c(out$pat_n, length(subj))
    out$pat_visits <- c(out$pat_visits, v)
    cm[[length(cm) + 1]] <- C; xm[[length(xm) + 1]] <- XY; out$yy <- c(out$yy, YY)
  }
  out$cmat <- do.call(cbind, cm); out$xymat <- do.call(cbind, xm)
  out
}

fit_poc <- function(td, start, hess = TRUE) {
  ps <- pattern_stats(td)
  ob <- MakeADFun(c(list(n_visits = td$n_visits, n_obs = nrow(td$x_matrix), reml = td$reml), ps),
                  list(theta = start), DLL = "poc_suffstat", silent = TRUE)
  op <- optim(ob$par, ob$fn, ob$gr, method = "L-BFGS-B")
  rep <- ob$report(op$par)
  list(op = op, beta = rep$beta, theta_vcov = if (hess) solve(ob$he(op$par)), npat = length(ps$pat_k))
}

R <- 5
tt <- function(expr) { e <- substitute(expr); system.time(for (i in 1:R) eval(e, parent.frame()))[[3]] / R * 1000 }
for (reml in c(TRUE, FALSE)) {
  td <- mmrm:::h_mmrm_tmb_data(fp, d, rep(1, nrow(d)), reml, singular = "drop", drop_visit_levels = TRUE)
  start <- mmrm:::h_mmrm_tmb_parameters(fp, td, NULL, 1)$theta
  t_mmrm <- tt(f_mmrm <- fit_mmrm(frm, d, rep(1, nrow(d)), reml = reml, control = mmrm_control(n_cores = 1)))
  t_core <- tt({
    ob <- MakeADFun({x <- td; x$emmeans_gcomp_vars <- NULL; x}, list(theta = start), hessian = TRUE, DLL = "mmrm", silent = TRUE)
    op <- optim(ob$par, ob$fn, ob$gr, method = "L-BFGS-B"); solve(ob$he(op$par))
  })
  t_ss <- tt(pattern_stats(td))
  t_poc <- tt(f_poc <- fit_poc(td, start))
  t_poc_nh <- tt(fit_poc(td, start, hess = FALSE))
  # pure-R prototype from the review
  t_r <- NA
  if (has_pure_r) {
  ssR <- suff_stats(td$x_matrix, td$y_vector, factor(td$coordinates[, 1] + 1), rep(seq_along(td$subject_n_visits), td$subject_n_visits), td$n_visits)
  t_r <- tt({
    fn <- function(th) tryCatch(as.numeric(us_obj(th, ssR, 6, ncol(td$x_matrix), reml)), error = function(e) Inf)
    gr <- function(th) attr(us_obj(th, ssR, 6, ncol(td$x_matrix), reml, grad = TRUE), "gradient")
    L0 <- diag(log(sd(td$y_vector)), 6)
    opR <- optim(L0[lower.tri(L0, TRUE)], fn, gr, method = "BFGS", control = list(maxit = 500, reltol = 1e-12))
  })
  }
  cat(sprintf(paste0("N=%d REML=%s patterns=%d\n",
                     "  mmrm fit_mmrm()                       %7.1f ms\n",
                     "  mmrm core (MakeADFun+optim+he)        %7.1f ms\n",
                     "  POC suff-stat TMB (incl. stats + he)  %7.1f ms   (stats alone %.1f ms, without he %.1f ms)\n",
                     "  pure-R prototype (BFGS, no he)        %7.1f ms\n",
                     "  |nll diff| = %.2e  max|dbeta| = %.2e  max|d theta_vcov| = %.2e\n"),
              2 * n, reml, f_poc$npat, t_mmrm, t_core, t_poc, t_ss, t_poc_nh, t_r,
              abs(f_poc$op$value - f_mmrm$neg_log_lik),
              max(abs(f_poc$beta - f_mmrm$beta_est)),
              max(abs(f_poc$theta_vcov - f_mmrm$theta_vcov))))
}
