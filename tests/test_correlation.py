"""Tests for lambda shift and Cega — Section 2 examples."""

import numpy as np
import pytest
from cega.correlation import compute_cega, lambda_shift, shift_correlation_matrix


class TestLambdaShift:
    """Verify the shift table from Section 2 (λ=0.2)."""

    LAM = 0.2

    @pytest.mark.parametrize("rho, expected", [
        (0.10, 0.28),
        (0.30, 0.44),
        (0.50, 0.60),
        (0.70, 0.76),
        (0.90, 0.92),
    ])
    def test_shift_table(self, rho, expected):
        assert lambda_shift(rho, self.LAM) == pytest.approx(expected, abs=1e-10)

    def test_no_shift(self):
        assert lambda_shift(0.5, 0.0) == pytest.approx(0.5)

    def test_full_shift_to_one(self):
        assert lambda_shift(0.5, 1.0) == pytest.approx(1.0)

    def test_fixed_point_at_one(self):
        # ρ=1 is invariant under any λ
        for lam in (0.0, 0.2, 0.5, 1.0):
            assert lambda_shift(1.0, lam) == pytest.approx(1.0)

    def test_result_bounded(self):
        # rho_shift ∈ [λ, 1] for rho ∈ [0, 1]
        lam = 0.3
        for rho in np.linspace(0, 1, 11):
            shifted = lambda_shift(rho, lam)
            assert lam <= shifted <= 1.0 + 1e-12


class TestShiftCorrelationMatrix:

    def test_diagonal_unchanged(self):
        corr = np.array([[1.0, 0.5], [0.5, 1.0]])
        shifted = shift_correlation_matrix(corr, 0.2)
        assert shifted[0, 0] == pytest.approx(1.0)
        assert shifted[1, 1] == pytest.approx(1.0)

    def test_off_diagonal_shifted(self):
        corr = np.array([[1.0, 0.5], [0.5, 1.0]])
        shifted = shift_correlation_matrix(corr, 0.2)
        expected = 0.5 * 0.8 + 0.2  # = 0.60
        assert shifted[0, 1] == pytest.approx(expected)
        assert shifted[1, 0] == pytest.approx(expected)

    def test_symmetry_preserved(self):
        corr = np.array([[1.0, 0.3], [0.3, 1.0]])
        shifted = shift_correlation_matrix(corr, 0.4)
        np.testing.assert_array_almost_equal(shifted, shifted.T)

    def test_3x3_diagonal_unchanged(self):
        corr = np.array([
            [1.0, 0.4, 0.6],
            [0.4, 1.0, 0.5],
            [0.6, 0.5, 1.0],
        ])
        shifted = shift_correlation_matrix(corr, 0.2)
        for i in range(3):
            assert shifted[i, i] == pytest.approx(1.0)

    def test_original_not_mutated(self):
        corr = np.array([[1.0, 0.5], [0.5, 1.0]])
        original = corr.copy()
        shift_correlation_matrix(corr, 0.3)
        np.testing.assert_array_equal(corr, original)


class TestComputeCega:

    def test_positive_cega(self):
        assert compute_cega(10.0, 8.0) == pytest.approx(2.0)

    def test_negative_cega(self):
        # CVC is short correlation: raising ρ lowers price → Cega < 0
        assert compute_cega(8.0, 10.0) == pytest.approx(-2.0)

    def test_zero_cega(self):
        assert compute_cega(5.0, 5.0) == pytest.approx(0.0)
