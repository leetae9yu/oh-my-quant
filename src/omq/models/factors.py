"""Regime-switching daily factor model for simulating joint market paths.

Factors (daily, US sessions): SPY log total return, QQQ minus SPY log return
(growth spread), 3M and 20Y Treasury yield changes (decimal), gold log return,
USD/KRW log change. A Gaussian hidden Markov model on weekly (5-session) sums
labels regimes. Simulation draws a weekly regime chain, then fills each week
either by bootstrapping historical weeks of that regime (keeping consecutive
weeks while the regime persists) or by Student-t draws with the regime's mean
and covariance. Yield levels add Vasicek mean reversion to simulated changes.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaln, logsumexp
from sklearn.cluster import KMeans

Array = NDArray[np.float64]
FACTORS = ("spy", "growth", "d3m", "d20y", "gold", "fx")
WEEK = 5


@dataclass(frozen=True, slots=True)
class HMM:
    start: Array
    transition: Array
    means: Array
    covs: Array
    loglik: float


@dataclass(frozen=True, slots=True)
class FactorModel:
    daily: Array
    week_labels: NDArray[np.int64]
    hmm: HMM
    t_df: Array
    kappa: Array
    theta: Array
    # Slow stock-bond era: 1 when the trailing 52-week SPY vs 20Y-yield-change
    # correlation is negative (stocks fall as yields rise, as in 2022).
    week_eras: NDArray[np.int64]
    era_transition: Array


ERA_WEEKS = 52


def stock_bond_eras(x: Array) -> NDArray[np.int64]:
    """Trailing 52-week SPY/20Y-change correlation sign; warm-up weeks are era 0."""
    eras = np.zeros(len(x), dtype=np.int64)
    for t in range(ERA_WEEKS - 1, len(x)):
        window = x[t - ERA_WEEKS + 1:t + 1]
        eras[t] = int(np.corrcoef(window[:, 0], window[:, 3])[0, 1] < 0)
    return eras


def _markov(labels: NDArray[np.int64], states: int) -> Array:
    counts = np.ones((states, states))
    np.add.at(counts, (labels[:-1], labels[1:]), 1)
    return counts / counts.sum(axis=1, keepdims=True)


def weekly(daily: Array) -> Array:
    """Sum complete 5-session blocks; a trailing partial block is dropped."""
    weeks = len(daily) // WEEK
    return daily[: weeks * WEEK].reshape(weeks, WEEK, -1).sum(axis=1)


def _log_gauss(x: Array, means: Array, covs: Array) -> Array:
    out = np.empty((len(x), len(means)))
    for k, (mu, cov) in enumerate(zip(means, covs, strict=True)):
        chol = np.linalg.cholesky(cov)
        z = np.linalg.solve(chol, (x - mu).T)
        logdet = 2 * np.log(np.diag(chol)).sum()
        out[:, k] = -0.5 * ((z ** 2).sum(axis=0) + logdet + x.shape[1] * np.log(2 * np.pi))
    return out


def _forward_backward(
    log_b: Array, start: Array, transition: Array,
) -> tuple[Array, Array, float]:
    n, k = log_b.shape
    log_a = np.log(transition)
    alpha = np.empty((n, k))
    alpha[0] = np.log(start) + log_b[0]
    for t in range(1, n):
        alpha[t] = logsumexp(alpha[t - 1][:, None] + log_a, axis=0) + log_b[t]
    beta = np.zeros((n, k))
    for t in range(n - 2, -1, -1):
        beta[t] = logsumexp(log_a + log_b[t + 1] + beta[t + 1], axis=1)
    loglik = float(np.asarray(logsumexp(alpha[-1])))
    gamma = np.exp(alpha + beta - loglik)
    xi = np.zeros((k, k))
    for t in range(n - 1):
        xi += np.exp(
            alpha[t][:, None] + log_a + log_b[t + 1] + beta[t + 1] - loglik
        )
    return gamma, xi, loglik


def fit_hmm(x: Array, states: int, seed: int, iterations: int = 300) -> HMM:
    """EM for a full-covariance Gaussian HMM, initialized by k-means."""
    labels = KMeans(states, n_init="auto", random_state=seed).fit_predict(x)
    ridge = 1e-6 * np.eye(x.shape[1]) * np.var(x, axis=0).mean()
    means = np.array([x[labels == k].mean(axis=0) for k in range(states)])
    covs = np.array([np.cov(x[labels == k].T) + ridge for k in range(states)])
    transition = np.full((states, states), 0.1 / (states - 1))
    np.fill_diagonal(transition, 0.9)
    start = np.full(states, 1 / states)
    previous = -np.inf
    loglik = previous
    for _ in range(iterations):
        gamma, xi, loglik = _forward_backward(_log_gauss(x, means, covs), start, transition)
        start = gamma[0] + 1e-9
        start /= start.sum()
        transition = xi / xi.sum(axis=1, keepdims=True)
        weight = gamma.sum(axis=0)
        means = (gamma.T @ x) / weight[:, None]
        covs = np.array([
            ((gamma[:, k][:, None] * (x - means[k])).T @ (x - means[k])) / weight[k] + ridge
            for k in range(states)
        ])
        if loglik - previous < 1e-6:
            break
        previous = loglik
    order = np.argsort([np.trace(cov) for cov in covs])
    return HMM(
        start[order], transition[np.ix_(order, order)], means[order], covs[order], loglik,
    )


def filter_probabilities(x: Array, hmm: HMM) -> Array:
    """Causal P(regime at week t | weeks 0..t), the forward recursion only."""
    log_b = _log_gauss(x, hmm.means, hmm.covs)
    log_a = np.log(hmm.transition)
    alpha = np.empty_like(log_b)
    alpha[0] = np.log(hmm.start) + log_b[0]
    alpha[0] -= logsumexp(alpha[0])
    for t in range(1, len(x)):
        alpha[t] = logsumexp(alpha[t - 1][:, None] + log_a, axis=0) + log_b[t]
        alpha[t] -= logsumexp(alpha[t])
    return np.exp(alpha)


def viterbi(x: Array, hmm: HMM) -> NDArray[np.int64]:
    log_b = _log_gauss(x, hmm.means, hmm.covs)
    log_a = np.log(hmm.transition)
    score = np.log(hmm.start) + log_b[0]
    back = np.zeros(log_b.shape, dtype=np.int64)
    for t in range(1, len(x)):
        candidates = score[:, None] + log_a
        back[t] = candidates.argmax(axis=0)
        score = candidates.max(axis=0) + log_b[t]
    path = np.empty(len(x), dtype=np.int64)
    path[-1] = int(score.argmax())
    for t in range(len(x) - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def _t_df(z: Array) -> float:
    """Degrees of freedom maximizing a standardized univariate t likelihood."""
    grid = np.arange(3.0, 60.0, 0.5)
    best, best_ll = 60.0, -np.inf
    for nu in grid:
        scale = np.sqrt((nu - 2) / nu)
        ll = (
            gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi) - np.log(scale)
            - (nu + 1) / 2 * np.log1p((z / scale) ** 2 / nu)
        ).sum()
        if ll > best_ll:
            best, best_ll = float(nu), float(ll)
    return best


def fit_factor_model(
    daily: Array, yields: Array, states: int = 3, seed: int = 0,
) -> FactorModel:
    """Fit regimes on weekly sums and mean reversion on monthly yield levels.

    `yields` holds the 3M and 20Y levels (decimal) at each daily close.
    """
    x = weekly(daily)
    scale = x.std(axis=0)
    fits = [fit_hmm(x / scale, states, seed + restart) for restart in range(4)]
    best = max(fits, key=lambda fit: fit.loglik)
    hmm = HMM(
        best.start, best.transition, best.means * scale,
        best.covs * np.outer(scale, scale), best.loglik,
    )
    labels = viterbi(x, hmm)
    day_labels = np.repeat(labels, WEEK)
    t_df = np.empty(states)
    for k in range(states):
        days = daily[: len(day_labels)][day_labels == k]
        z = (days - days.mean(axis=0)) / days.std(axis=0)
        t_df[k] = np.median([_t_df(z[:, j]) for j in range(z.shape[1])])
    monthly = yields[::21]
    kappa = np.empty(2)
    theta = np.empty(2)
    for j in range(2):
        slope, intercept = np.polyfit(monthly[:-1, j], monthly[1:, j], 1)
        kappa[j] = max(0.0, -np.log(slope) * 12)
        theta[j] = intercept / (1 - slope) if slope < 1 else float(monthly[:, j].mean())
    eras = stock_bond_eras(x)
    return FactorModel(
        daily, labels, hmm, t_df, kappa, theta, eras, _markov(eras, 2),
    )


def simulate_eras(
    model: FactorModel, weeks: int, rng: np.random.Generator, first: int | None = None,
) -> NDArray[np.int64]:
    share = float(model.week_eras.mean())
    path = np.empty(weeks, dtype=np.int64)
    path[0] = int(rng.random() < share) if first is None else first
    for t in range(1, weeks):
        path[t] = int(rng.random() < model.era_transition[path[t - 1], 1])
    return path


def simulate_regimes(
    model: FactorModel, weeks: int, rng: np.random.Generator, first: int | None = None,
) -> NDArray[np.int64]:
    states = len(model.hmm.start)
    path = np.empty(weeks, dtype=np.int64)
    path[0] = rng.choice(states, p=model.hmm.start) if first is None else first
    for t in range(1, weeks):
        path[t] = rng.choice(states, p=model.hmm.transition[path[t - 1]])
    return path


def simulate_factors(
    model: FactorModel, regimes: NDArray[np.int64], rng: np.random.Generator,
    method: str = "bootstrap", eras: NDArray[np.int64] | None = None,
) -> Array:
    """Daily factor draws (weeks * 5 rows) for a given weekly regime path.

    With `eras`, bootstrap weeks come from the matching regime AND era, falling
    back to the regime alone when that combination was never observed.
    """
    labels = model.week_labels
    blocks = model.daily[: len(labels) * WEEK].reshape(len(labels), WEEK, -1)
    states = len(model.hmm.start)
    pools = {
        (k, e): np.flatnonzero((labels == k) & (model.week_eras == e))
        for k in range(states) for e in (0, 1)
    }
    regime_pools = [np.flatnonzero(labels == k) for k in range(states)]
    out = np.empty((len(regimes), WEEK, blocks.shape[2]))
    cursor = -1
    for t, state in enumerate(regimes):
        era = None if eras is None else int(eras[t])
        if method == "bootstrap":
            continuing = (
                t > 0 and state == regimes[t - 1] and cursor + 1 < len(labels)
                and labels[cursor + 1] == state
                and (era is None or model.week_eras[cursor + 1] == era)
            )
            if continuing:
                cursor += 1
            else:
                pool = regime_pools[state] if era is None else pools[(state, era)]
                if len(pool) == 0:
                    pool = regime_pools[state]
                cursor = int(rng.choice(pool))
            out[t] = blocks[cursor]
        elif method == "student_t":
            nu = model.t_df[state]
            mean = model.hmm.means[state] / WEEK
            cov = model.hmm.covs[state] / WEEK
            chol = np.linalg.cholesky(cov * (nu - 2) / nu)
            normal = rng.standard_normal((WEEK, len(mean))) @ chol.T
            mix = np.sqrt(nu / rng.chisquare(nu, (WEEK, 1)))
            out[t] = mean + normal * mix
        else:
            raise ValueError(f"Unknown method {method}")
    return out.reshape(-1, blocks.shape[2])


def yield_paths(
    model: FactorModel, changes: Array, start: Array, floor: float = 0.0,
) -> Array:
    """Integrate simulated 3M/20Y changes with mean reversion and a floor."""
    levels = np.empty((len(changes) + 1, 2))
    levels[0] = start
    pull = model.kappa / 252
    for t, change in enumerate(changes):
        step = levels[t] + change + pull * (model.theta - levels[t])
        levels[t + 1] = np.maximum(step, floor)
    return levels[1:]
