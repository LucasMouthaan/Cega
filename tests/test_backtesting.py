"""Tests for lambda_mid and implied broker correlation — Sections 3-5."""

import pytest
from cega.backtesting import compute_lambda_mid, implied_broker_correlation


class TestComputeLambdaMid:
    """
    Section 3 example values:
      P_broker = 0.0081, P_CACIB = 0.0070, Cega_20% = -0.0012174, lam = 0.20
    Formula: lambda_mid = (P_broker - P_CACIB) * lam / Cega
    """

    PRICE_BROKER = 0.0081
    PRICE_CACIB = 0.0070
    CEGA = -0.0012174
    LAM = 0.20

    def test_formula(self):
        result = compute_lambda_mid(
            self.PRICE_BROKER, self.PRICE_CACIB, self.CEGA, self.LAM
        )
        expected = (self.PRICE_BROKER - self.PRICE_CACIB) * self.LAM / self.CEGA
        assert result == pytest.approx(expected, rel=1e-6)

    def test_negative_lambda_mid_for_lower_broker_correlation(self):
        # Broker quotes lower correlation → negative lambda_mid for a short-corr product
        result = compute_lambda_mid(
            self.PRICE_BROKER, self.PRICE_CACIB, self.CEGA, self.LAM
        )
        assert result < 0.0

    def test_zero_price_gap(self):
        assert compute_lambda_mid(0.01, 0.01, -0.001, 0.20) == pytest.approx(0.0)

    def test_sign_convention(self):
        # Positive price gap with negative Cega → negative lambda_mid
        assert compute_lambda_mid(1.1, 1.0, -0.5, 0.2) < 0.0
        # Negative price gap with negative Cega → positive lambda_mid
        assert compute_lambda_mid(0.9, 1.0, -0.5, 0.2) > 0.0


class TestImpliedBrokerCorrelation:
    """
    Section 5 numerical examples (λ_mid = -0.1669):
      CT: rho_CACIB = 0.8135  → formula gives rho_broker = 0.8135 + 0.1865*(-0.1669)
      LT: rho_CACIB = 0.8757  → rho_broker = 0.8757 + 0.1243*(-0.1669) ≈ 0.8549 ✓
    """

    LAM_MID = -0.1669

    def test_long_term_example(self):
        # LT case from Section 5 — matches the PDF to 4 decimal places
        rho_cacib = 0.8757
        result = implied_broker_correlation(rho_cacib, self.LAM_MID)
        assert result == pytest.approx(0.8549, abs=1e-4)

    def test_formula_identity(self):
        # Verify the algebraic form directly
        rho = 0.70
        lam = -0.15
        expected = rho + (1.0 - rho) * lam
        assert implied_broker_correlation(rho, lam) == pytest.approx(expected)

    def test_no_adjustment(self):
        # lambda_mid = 0 → broker correlation equals CACIB correlation
        assert implied_broker_correlation(0.7, 0.0) == pytest.approx(0.7)

    def test_full_positive_shift(self):
        # lambda_mid = 1 → rho_broker = 1 regardless of rho_CACIB
        assert implied_broker_correlation(0.5, 1.0) == pytest.approx(1.0)
        assert implied_broker_correlation(0.9, 1.0) == pytest.approx(1.0)

    def test_lambda_mid_as_lambda_shift(self):
        # rho_broker = rho_CACIB*(1-lam_mid) + lam_mid — same form as equation (2)
        rho = 0.6
        lam = 0.3
        assert implied_broker_correlation(rho, lam) == pytest.approx(
            rho * (1.0 - lam) + lam
        )

    def test_negative_lambda_mid_lowers_correlation(self):
        result = implied_broker_correlation(0.8, -0.2)
        assert result < 0.8

    def test_positive_lambda_mid_raises_correlation(self):
        result = implied_broker_correlation(0.5, 0.3)
        assert result > 0.5
