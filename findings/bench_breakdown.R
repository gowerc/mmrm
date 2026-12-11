# Breaks down where time goes inside mmrm::mmrm() for an unstructured fit.
# Usage: Rscript findings/bench_breakdown.R <n_per_arm>
suppressMessages(library(mmrm))
source("findings/sim_data.R")
n <- as.integer(commandArgs(TRUE)[1]); if (is.na(n)) n <- 500
d <- make_data(n)
R <- 5
tt <- function(label, expr) {
  e <- substitute(expr)
  x <- system.time(for (i in 1:R) eval(e, globalenv()))[[3]] / R
  cat(sprintf("%-45s %8.1f ms\n", label, x * 1000))
  invisible(x)
}
cat("N subjects:", 2 * n, " rows:", nrow(d), "\n")
ctrl <- mmrm_control(n_cores = 1)
cov <- mmrm:::h_reconcile_cov_struct(frm, NULL)
fp <- mmrm:::h_mmrm_tmb_formula_parts(frm, cov)
tt("h_mmrm_tmb_data", td <- mmrm:::h_mmrm_tmb_data(fp, d, rep(1, nrow(d)), TRUE, singular = "drop", drop_visit_levels = TRUE))
pars <- mmrm:::h_mmrm_tmb_parameters(fp, td, start = ctrl$start, n_groups = td$n_groups)
td2 <- td; td2$emmeans_gcomp_vars <- NULL
cat("p =", ncol(td$x_matrix), " ntheta =", length(pars$theta), "\n")
tt("MakeADFun(hessian = TRUE)  [mmrm default]", ob <- TMB::MakeADFun(td2, pars, hessian = TRUE, DLL = "mmrm", silent = TRUE))
tt("MakeADFun(hessian = FALSE)", ob2 <- TMB::MakeADFun(td2, pars, hessian = FALSE, DLL = "mmrm", silent = TRUE))
tt("optim L-BFGS-B (default 1st optimizer)", op <- optim(ob$par, ob$fn, ob$gr, method = "L-BFGS-B"))
cat("   fn/gr evaluations:", op$counts, "\n")
tt("single fn()", ob$fn(op$par))
tt("single gr()", ob$gr(op$par))
tt("he()  (theta_vcov)", ob$he(op$par))
tt("report()", ob$report(op$par))
tt("h_jac_list (Satterthwaite jacobian)", mmrm:::h_jac_list(td, op$par, ob$report(op$par)$beta_vcov))
tt("full mmrm()", fit <- mmrm(frm, d, n_cores = 1))
tt("mmrm(method='Residual') no jacobian", mmrm(frm, d, n_cores = 1, method = "Residual"))
tt("fit_mmrm() (low level, no df)", fit_mmrm(frm, d, rep(1, nrow(d)), control = ctrl))
tt("fit_mmrm() disable_theta_vcov", fit_mmrm(frm, d, rep(1, nrow(d)), control = mmrm_control(n_cores = 1, disable_theta_vcov = TRUE, optimizer = c("L-BFGS-B", "BFGS", "CG"))))
cat("optimizer used:", fit$optimizer, " iterations:", fit$opt_details$counts, "\n")
