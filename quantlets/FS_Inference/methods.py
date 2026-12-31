"""Confidence interval methods for g(theta) = sum_k c_k |theta_k|, where theta is a vector of signed errors with an estimate theta_hat and
Gaussian replicate deviations Z (replicates x coordinates, mean zero). One absolute error: c = (1). A gain over K years:
c = +1/K on the errors of the reference forecast and -1/K on those of the model.

percentile  quantiles of g(theta_hat + Z): the procedure of the scoring
derivative  Fang and Santos (2019): g(theta_hat) less the quantiles of the estimated directional derivative applied to Z;
            the derivative of |.| is taken as sign(theta_hat) z if |theta_hat| > kappa se, and |z| otherwise
numerical   Hong and Li (2018): the derivative replaced by [g(theta_hat + s Z) - g(theta_hat)] / s, step s > 1 in units of Z
two_step    simultaneous band of level 1 - a1 for the signed errors fixes the signs it can; for every pattern of the
            remaining signs g is linear, with a normal confidence interval of level 1 - a2; the union over patterns (a1 + a2 = 0.05)
two_step_bound  the same band; the deviation of g is bounded by a known function of Z for every value of the open coordinates
two_step_sup  the method with a complete proof (PROOF.md): the same band; the limits use, coordinate by coordinate, the largest and
            the smallest deviation |a + z| - |a| over the values a of the band
projection  simultaneous 95% band for the signed errors (sup-t), projected on g
All take TH (cases x coordinates), Z (replicates x coordinates), c (coordinates) and return (lo, hi) per case."""
import itertools
import numpy as np
from scipy.stats import norm


def g(x, c): return np.abs(x) @ c
def _q(D): return np.quantile(D, [.025, .975], axis=1)


def percentile(TH, Z, c):
    lo, hi = _q(g(TH[:, None, :] + Z[None], c)); return lo, hi


def derivative(TH, Z, c, kappa=3.0):
    se = Z.std(0); far = np.abs(TH) > kappa * se
    D = np.where(far[:, None, :], np.sign(TH)[:, None, :] * Z[None], np.abs(Z)[None]) @ c; lo, hi = _q(D); return g(TH, c) - hi, g(TH, c) - lo


def numerical(TH, Z, c, step=4.84):
    D = (g(TH[:, None, :] + step * Z[None], c) - g(TH, c)[:, None]) / step; lo, hi = _q(D); return g(TH, c) - hi, g(TH, c) - lo


def sup_t(Z, level): return float(np.quantile(np.abs(Z / Z.std(0)).max(1), level))


def projection(TH, Z, c, crit=None):
    se = Z.std(0); crit = sup_t(Z, .95) if crit is None else crit; a, b = TH - crit * se, TH + crit * se
    mn = np.where((a <= 0) & (b >= 0), 0., np.minimum(np.abs(a), np.abs(b))); mx = np.maximum(np.abs(a), np.abs(b)); pos, neg = np.clip(c, 0, None), np.clip(c, None, 0)
    return mn @ pos + mx @ neg, mx @ pos + mn @ neg


def two_step(TH, Z, c, a1=.01, a2=.04, limit=18):
    se = Z.std(0); V = np.cov(Z.T).reshape(len(c), len(c)); crit = sup_t(Z, 1 - a1); z = norm.ppf(1 - a2 / 2); lo = np.empty(len(TH)); hi = np.empty(len(TH)); cache = {}
    for r, th in enumerate(TH):
        open_ = np.flatnonzero(np.abs(th) <= crit * se); assert len(open_) <= limit, "too many undetermined signs"
        if len(open_) not in cache: cache[len(open_)] = np.array(list(itertools.product((-1., 1.), repeat=len(open_)))) if len(open_) else np.ones((1, 0))
        P = cache[len(open_)]; s = np.tile(np.sign(th), (len(P), 1)); s[:, open_] = P; a = s * c
        L = a @ th; sd = np.sqrt(np.einsum("ij,jk,ik->i", a, V, a)); lo[r] = (L - z * sd).min(); hi[r] = (L + z * sd).max()
    if (c >= 0).all(): lo = np.clip(lo, 0, None)
    return lo, hi


def two_step_bound(TH, Z, c, a1=.01, a2=.04):
    """On the event that the simultaneous band of level 1 - a1 covers the signed errors, the signs of the coordinates whose band
    excludes zero are known, and for every value of the others
      g(theta_hat) - g(theta) <= sum_known c_k s_k Z_k + sum_open |c_k| |Z_k|   and   >= sum_known c_k s_k Z_k - sum_open |c_k| |Z_k|,
    because | |a + z| - |a| | <= |z|. The limits take the 1 - a2/2 quantile of the upper bound and the a2/2 quantile of the lower."""
    se = Z.std(0); crit = sup_t(Z, 1 - a1); open_ = np.abs(TH) <= crit * se; aZ = np.abs(Z) @ np.diag(np.abs(c)); lo = np.empty(len(TH)); hi = np.empty(len(TH))
    for r, th in enumerate(TH):
        o = open_[r]; lin = Z[:, ~o] @ (c[~o] * np.sign(th[~o])); slack = aZ[:, o].sum(1); gh = float(np.abs(th) @ c)
        lo[r] = gh - np.quantile(lin + slack, 1 - a2 / 2); hi[r] = gh - np.quantile(lin - slack, a2 / 2)
    if (c >= 0).all(): lo = np.clip(lo, 0, None)
    return lo, hi


def _d(a, z): return np.abs(a + z) - np.abs(a)


def gaussian_draws(Z, n=200000, seed=20261229):
    """More normal draws with the covariance of the replicates, for quantiles far in the tail."""
    V = np.atleast_2d(np.cov(Z.T)); L = np.linalg.cholesky(V + 1e-10 * np.trace(V) / len(V) * np.eye(len(V))); return np.random.default_rng(seed).standard_normal((n, len(V))) @ L.T


def two_step_sup(TH, Z, c, a1=.01, a2=.04):
    """Band B_k = theta_hat_k -+ kappa se_k, kappa the 1 - a1 quantile of max_k |Z_k| / se_k. For a in B_k the deviation
    d(a, z) = |a + z| - |a| is largest at the point of B_k closest to zero and smallest at one of its ends. With
    up_k(z) = max_{a in B_k} c_k d(a, z) and low_k(z) = min_{a in B_k} c_k d(a, z), the limits are
    g(theta_hat) - q_{1 - a2/2}(sum_k up_k(Z)) and g(theta_hat) - q_{a2/2}(sum_k low_k(Z))."""
    se = Z.std(0); kappa = sup_t(Z, 1 - a1); lo = np.empty(len(TH)); hi = np.empty(len(TH)); pos = c > 0
    for r, th in enumerate(TH):
        a, b = th - kappa * se, th + kappa * se; near = np.where((a <= 0) & (b >= 0), 0., np.where(np.abs(a) < np.abs(b), a, b))
        most = _d(near, Z); least = np.minimum(_d(a, Z), _d(b, Z)); up = np.where(pos, most, least) @ c; low = np.where(pos, least, most) @ c; gh = float(np.abs(th) @ c)
        lo[r] = gh - np.quantile(up, 1 - a2 / 2); hi[r] = gh - np.quantile(low, a2 / 2)
    if (c >= 0).all(): lo = np.clip(lo, 0, None)
    return lo, hi


METHODS = dict(percentile=percentile, derivative=derivative, numerical=numerical, two_step=two_step, two_step_bound=two_step_bound, two_step_sup=two_step_sup, projection=projection)
