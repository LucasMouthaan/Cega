"""CVC (Call versus Call) dispersion product."""

import numpy as np


def cvc_payoff(S1: float, S2: float, K: float) -> float:
    """
    CVC payoff on two underlyings with a common strike K.

    payoff = 0.5*(S1-K)+ + 0.5*(S2-K)+ - (0.5*(S1+S2) - K)+
    """
    c1 = max(S1 - K, 0.0)
    c2 = max(S2 - K, 0.0)
    basket = 0.5 * (S1 + S2)
    return 0.5 * c1 + 0.5 * c2 - max(basket - K, 0.0)


def price_cvc_mc(
    S0_1: float,
    S0_2: float,
    K: float,
    r: float,
    sigma1: float,
    sigma2: float,
    rho: float,
    T: float,
    n_sims: int = 100_000,
    seed: int = 42,
) -> float:
    """
    Price a CVC via Monte Carlo under the Black-Scholes risk-neutral measure.

    Parameters
    ----------
    S0_1, S0_2 : initial spot prices
    K          : common strike
    r          : risk-free rate (continuously compounded)
    sigma1, sigma2 : implied volatilities
    rho        : instantaneous correlation between the two Brownian motions
    T          : time to maturity in years
    n_sims     : number of Monte Carlo paths
    seed       : RNG seed for reproducibility
    """
    rng = np.random.default_rng(seed)

    L = np.linalg.cholesky([[1.0, rho], [rho, 1.0]])
    Z = rng.standard_normal((2, n_sims))
    W = L @ Z  # correlated increments, shape (2, n_sims)

    S1 = S0_1 * np.exp((r - 0.5 * sigma1 ** 2) * T + sigma1 * np.sqrt(T) * W[0])
    S2 = S0_2 * np.exp((r - 0.5 * sigma2 ** 2) * T + sigma2 * np.sqrt(T) * W[1])

    payoffs = (
        0.5 * np.maximum(S1 - K, 0.0)
        + 0.5 * np.maximum(S2 - K, 0.0)
        - np.maximum(0.5 * (S1 + S2) - K, 0.0)
    )

    return float(np.exp(-r * T) * np.mean(payoffs))
