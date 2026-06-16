"""
Correlation backtesting: lambda_mid and implied broker correlation.

The core idea: any price gap between a broker quote and the CACIB model price
is attributed entirely to a difference in implied correlation.  The two key
quantities are:

  lambda_mid  – normalised correlation shift explaining the price gap
  rho_broker  – the correlation that, fed into the CACIB model, would reproduce
                the broker price exactly (first-order approximation)
"""


def compute_lambda_mid(
    price_broker: float,
    price_cacib: float,
    cega: float,
    lam: float = 0.20,
) -> float:
    """
    Normalised backtesting parameter.

    lambda_mid = (P_broker - P_CACIB) / (Cega / lam)
               = (P_broker - P_CACIB) * lam / Cega

    where ``cega`` is computed with a lambda shock of ``lam`` (default 20 %).

    This quantity equals (rho_broker - rho_CACIB) / (1 - rho_CACIB), i.e. the
    normalised correlation gap expressed in the same units as the lambda shift.
    """
    return (price_broker - price_cacib) * lam / cega


def implied_broker_correlation(rho_cacib: float, lambda_mid: float) -> float:
    """
    Implied broker correlation from the observed price gap.

    rho_broker = rho_CACIB + (1 - rho_CACIB) * lambda_mid

    This is the first-order approximation of the correlation that reconciles
    the broker price with the CACIB model.  It has the same functional form as
    the lambda shift (equation 2 of the specification).
    """
    return rho_cacib + (1.0 - rho_cacib) * lambda_mid
