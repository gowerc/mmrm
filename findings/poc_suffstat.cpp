// Proof of concept: mmrm objective for non-spatial covariance using
// per-missingness-pattern sufficient statistics instead of per-subject loops.
// Same "us" parametrisation and same negative log-likelihood as src/mmrm.cpp,
// but the AD tape size depends on the number of patterns, not on N.
#include <TMB.hpp>

template <class T>
matrix<T> get_unstructured(const vector<T>& theta, int n_visits) {
  vector<T> sd_values = exp(theta.head(n_visits));
  vector<T> lt = theta.tail(theta.size() - n_visits);
  matrix<T> L = matrix<T>::Zero(n_visits, n_visits);
  int k = 0;
  for (int i = 0; i < n_visits; i++) {
    L(i, i) = sd_values(i);
    for (int j = 0; j < i; j++) L(i, j) = sd_values(i) * lt(k++);
  }
  return L;
}

template <class Type>
Type objective_function<Type>::operator()() {
  DATA_INTEGER(n_visits);
  DATA_INTEGER(n_obs);
  DATA_INTEGER(reml);
  DATA_IVECTOR(pat_k);        // visits observed in each pattern
  DATA_IVECTOR(pat_n);        // subjects in each pattern
  DATA_IVECTOR(pat_visits);   // concatenated 0-based visit indices
  DATA_MATRIX(cmat);          // p*p x sum(k^2): vec(X_j' X_l)
  DATA_MATRIX(xymat);         // p   x sum(k^2): X_j' y_l
  DATA_VECTOR(yy);            // sum(k^2): y_j' y_l
  PARAMETER_VECTOR(theta);

  int p = xymat.rows();
  matrix<Type> Lfull = get_unstructured(theta, n_visits);
  matrix<Type> Sfull = Lfull * Lfull.transpose();
  vector<Type> A_vec = vector<Type>::Zero(p * p);
  vector<Type> b = vector<Type>::Zero(p);
  Type yWy = 0, sum_log_det = 0;
  int vpos = 0, cpos = 0;
  for (int g = 0; g < pat_k.size(); g++) {
    int k = pat_k(g);
    matrix<Type> S(k, k);
    for (int i = 0; i < k; i++)
      for (int j = 0; j < k; j++)
        S(i, j) = Sfull(pat_visits(vpos + i), pat_visits(vpos + j));
    Eigen::LLT<Eigen::Matrix<Type, Eigen::Dynamic, Eigen::Dynamic> > llt(S);
    matrix<Type> Lg = llt.matrixL();
    matrix<Type> I = matrix<Type>::Identity(k, k);
    matrix<Type> W = llt.solve(I);
    for (int i = 0; i < k; i++) sum_log_det += Type(pat_n(g)) * log(Lg(i, i));
    for (int l = 0; l < k; l++) {
      for (int j = 0; j < k; j++) {
        int c = cpos + l * k + j;
        Type w = W(j, l);
        for (int r = 0; r < p * p; r++) A_vec(r) += cmat(r, c) * w;
        for (int r = 0; r < p; r++) b(r) += xymat(r, c) * w;
        yWy += yy(c) * w;
      }
    }
    vpos += k;
    cpos += k * k;
  }
  matrix<Type> XtWX(p, p);
  for (int j = 0; j < p; j++)
    for (int i = 0; i < p; i++) XtWX(i, j) = A_vec(j * p + i);
  Eigen::LDLT<Eigen::Matrix<Type, Eigen::Dynamic, Eigen::Dynamic> > dec(XtWX);
  vector<Type> beta = dec.solve(matrix<Type>(b.matrix())).col(0);
  Type quad = yWy - (b * beta).sum();
  vector<Type> D = dec.vectorD();
  Type nll;
  if (reml == 1) {
    nll = (n_obs - p) / 2.0 * log(2.0 * M_PI) + sum_log_det + D.log().sum() / 2.0 + 0.5 * quad;
  } else {
    nll = n_obs / 2.0 * log(2.0 * M_PI) + sum_log_det + 0.5 * quad;
  }
  matrix<Type> beta_vcov = dec.solve(matrix<Type>::Identity(p, p));
  REPORT(beta);
  REPORT(beta_vcov);
  return nll;
}
