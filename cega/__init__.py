"""
Cega – correlation sensitivity toolkit for CVC dispersion products.

Public API
----------
cvc_payoff                  CVC payoff at expiry
price_cvc_mc                Monte Carlo pricer under Black-Scholes
lambda_shift                Single correlation shock
shift_correlation_matrix    Apply shock to a full correlation matrix
compute_cega                Price difference under shifted vs base correlation
compute_lambda_mid          Normalised backtesting parameter
implied_broker_correlation  First-order implied broker correlation
"""

from .cvc import cvc_payoff, price_cvc_mc
from .correlation import lambda_shift, shift_correlation_matrix, compute_cega
from .backtesting import compute_lambda_mid, implied_broker_correlation

__all__ = [
    "cvc_payoff",
    "price_cvc_mc",
    "lambda_shift",
    "shift_correlation_matrix",
    "compute_cega",
    "compute_lambda_mid",
    "implied_broker_correlation",
]
