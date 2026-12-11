# Self-contained simulator mimicking the rbmi review setup (6 visits, ~22 fixed
# effects: outcome_bl*visit + group*visit + sex + region + age, us covariance,
# monotone dropout + sporadic missingness).
make_data <- function(n_per_arm = 500, seed = 122, k = 6) {
  set.seed(seed)
  n <- 2 * n_per_arm
  time <- seq(2, 12, length.out = k)
  covRE <- rbind(c(25, 6.25), c(6.25, 25))
  Z <- cbind(1, time / 12)
  Sigma <- Z %*% covRE %*% t(Z) + diag(2.5^2, k)
  id <- factor(sprintf("id%05d", seq_len(n)))
  group <- factor(rep(c("C", "T"), each = n_per_arm))
  bl <- rnorm(n, 50, 5)
  sex <- factor(sample(c("F", "M"), n, TRUE))
  region <- factor(sample(c("EU", "US", "ASIA"), n, TRUE))
  age <- sample(40:69, n, TRUE)
  mu <- outer(rep(1, n), 50 + 10 * time / 12) - outer(group == "T", 3 * time / 12)
  E <- matrix(rnorm(n * k), n) %*% chol(Sigma)
  Y <- mu + 0.3 * (bl - 50) + E
  # dropout: ~10% of subjects drop at a random visit, plus 5% sporadic missing
  drop_at <- ifelse(runif(n) < 0.10, sample(2:k, n, TRUE), k + 1)
  M <- outer(seq_len(n), seq_len(k), function(i, j) j >= drop_at[i])
  M <- M | matrix(runif(n * k) < 0.05, n)
  d <- data.frame(
    id = rep(id, each = k),
    visit = factor(rep(seq_len(k), n)),
    group = rep(group, each = k),
    outcome_bl = rep(bl, each = k),
    sex = rep(sex, each = k),
    region = rep(region, each = k),
    age = rep(age, each = k),
    outcome = as.vector(t(Y))
  )
  d$outcome[as.vector(t(M))] <- NA
  d[!is.na(d$outcome), ]
}

frm <- outcome ~ outcome_bl * visit + group * visit + sex + region + age + us(visit | id)
