"""Paired mixed-effects logistic model for two methods scored on the same records (notebook 32).

For record r and method m, the number of "S" calls k_rm out of n_r beats is
    k_rm ~ Binomial(n_r, p_rm),   logit(p_rm) = mu_m + u_rm,   (u_rA, u_rB) ~ Normal(0, Sigma)
Sigma is a free 2 x 2 matrix, so records may differ, may differ per method, and the two methods may be correlated.
Records with many beats give a more precise p_rm, but every record is still one draw from the population of records:
a record with 1 S beat adds little, and a record with 1,382 S beats cannot decide the result alone.

Marginal likelihood by adaptive Gauss-Hermite quadrature. Test of mu_A = mu_B: likelihood ratio, referred to
F(1, records - 1) instead of chi-square because there are few records.
"""
import numpy as np
from scipy import stats
from scipy.optimize import minimize

_z, _w = np.polynomial.hermite.hermgauss(9)
_Z = np.array(np.meshgrid(_z, _z)).reshape(2, -1)                                # 2 x 81 nodes
_LW = (np.log(_w)[:, None] + np.log(_w)[None, :]).ravel() + (_Z ** 2).sum(0)


def _loglik(theta, k, n):
    """theta = mu_A, mu_B, log sd_A, log sd_B, atanh(rho); k (records, 2); n (records,)."""
    mu, sd, rho = theta[:2], np.exp(theta[2:4]), np.tanh(theta[4])
    n = n[:, None]
    det = (sd[0] * sd[1]) ** 2 * (1 - rho ** 2)
    P = np.array([[sd[1] ** 2, -rho * sd[0] * sd[1]], [-rho * sd[0] * sd[1], sd[0] ** 2]]) / det

    def f(u, kk, nn):                                                            # log integrand, last axis = 2
        eta = mu + u
        q = P[0, 0] * u[..., 0] ** 2 + 2 * P[0, 1] * u[..., 0] * u[..., 1] + P[1, 1] * u[..., 1] ** 2
        return (kk * eta - nn * np.logaddexp(0, eta)).sum(-1) - q / 2

    u = np.zeros(k.shape)
    cur = f(u, k, n)
    for _ in range(60):                                                          # Newton with step halving (log-concave)
        p = 1 / (1 + np.exp(-(mu + u)))
        g = k - n * p - u @ P
        w = n * p * (1 - p)
        a, b, d = P[0, 0] + w[:, 0], P[0, 1], P[1, 1] + w[:, 1]
        D = a * d - b * b
        step = np.column_stack([d * g[:, 0] - b * g[:, 1], a * g[:, 1] - b * g[:, 0]]) / D[:, None]
        t = np.ones(len(u))
        for _ in range(30):
            new = f(u + t[:, None] * step, k, n)
            bad = new < cur - 1e-10
            if not bad.any():
                break
            t[bad] /= 2
        u, cur = u + t[:, None] * step, np.maximum(new, cur)
        if np.abs(step).max() < 1e-7:
            break
    p = 1 / (1 + np.exp(-(mu + u)))
    w = n * p * (1 - p)
    a, b, d = P[0, 0] + w[:, 0], P[0, 1], P[1, 1] + w[:, 1]
    D = a * d - b * b
    c11, c12, c22 = d / D, -b / D, a / D                                         # covariance at the mode
    l11 = np.sqrt(c11)
    l21 = c12 / l11
    l22 = np.sqrt(np.maximum(c22 - l21 ** 2, 1e-300))
    U = np.stack([u[:, :1] + np.sqrt(2) * l11[:, None] * _Z[0],
                  u[:, 1:] + np.sqrt(2) * (l21[:, None] * _Z[0] + l22[:, None] * _Z[1])], -1)
    v = f(U, k[:, None, :], n[:, None, :]) + _LW
    m = v.max(1, keepdims=True)
    return np.sum(m[:, 0] + np.log(np.exp(v - m).sum(1)) + np.log(2 * l11 * l22)) - len(k) * (np.log(2 * np.pi) + 0.5 * np.log(det))


def _fit(k, n, equal):
    e = np.log((k + 0.5) / (n[:, None] - k + 0.5))
    m, s = e.mean(0), np.log(np.maximum(e.std(0), 0.3))
    r = np.arctanh(np.clip(np.corrcoef(e.T)[0, 1], -0.9, 0.9)) if e.std(0).min() > 0 else 0.0
    if equal:
        obj, x0 = (lambda x: -_loglik(np.r_[x[0], x], k, n)), np.r_[m.mean(), s, r]
    else:
        obj, x0 = (lambda x: -_loglik(x, k, n)), np.r_[m, s, r]
    bounds = [(-20, 20)] * (len(x0) - 3) + [(-3, 2.5)] * 2 + [(-3, 3)]
    best = None
    for start in (x0, np.r_[x0[:-3], x0[-3:-1] + 0.4, 0.0]):
        o = minimize(obj, start, method="L-BFGS-B", bounds=bounds)
        best = o if best is None or o.fun < best.fun else best
    return best


def paired_test(k_a, k_b, n):
    """Returns dict: typical rate of each method, log odds ratio A/B with 95% CI, p-value."""
    k, n = np.column_stack([k_a, k_b]).astype(float), np.asarray(n, float)
    k, n = k[n > 0], n[n > 0]
    full, null = _fit(k, n, False), _fit(k, n, True)
    lr = max(0.0, 2 * (null.fun - full.fun))
    mu, d = full.x[:2], full.x[0] - full.x[1]
    p = stats.f.sf(lr, 1, len(n) - 1)
    se = abs(d) / np.sqrt(lr) if lr > 1e-6 else np.nan                            # SE that matches the test
    h = stats.t.ppf(0.975, len(n) - 1) * se
    return {"records": len(n), "rate_A": 1 / (1 + np.exp(-mu[0])), "rate_B": 1 / (1 + np.exp(-mu[1])), "log_or": d,
            "or": np.exp(d), "or_lo": np.exp(d - h), "or_hi": np.exp(d + h), "lr": lr, "p": p,
            "sd_A": np.exp(full.x[2]), "sd_B": np.exp(full.x[3]), "rho": np.tanh(full.x[4])}
