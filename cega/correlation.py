"""Correlation matrix shock (lambda shift) and Cega computation."""

import numpy as np


def lambda_shift(rho: float, lam: float) -> float:
    """
    Shift a single correlation entry toward 1.

    rho_shift = rho * (1 - lam) + lam

    Properties:
      lam=0  → identity (no shift)
      lam=1  → perfect correlation
      fixed point at rho=1 for any lam
    """
    return rho * (1.0 - lam) + lam


def shift_correlation_matrix(corr: np.ndarray, lam: float) -> np.ndarray:
    """
    Apply a lambda shift to every off-diagonal entry of a correlation matrix.

    The diagonal (self-correlations) is left unchanged at 1.
    """
    shifted = corr.astype(float).copy()
    n = shifted.shape[0]
    for i in range(n):
        for j in range(n):
            if i != j:
                shifted[i, j] = lambda_shift(corr[i, j], lam)
    return shifted


def compute_cega(price_shifted: float, price_base: float) -> float:
    """
    Cega = price revalued under shifted correlation - price at base correlation.

    A CVC is short correlation, so increasing rho lowers the price → Cega < 0.
    """
    return price_shifted - price_base
