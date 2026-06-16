"""Tests for CVC payoff — Section 1 payoff table (K=100)."""

import pytest
from cega.cvc import cvc_payoff


K = 100.0


class TestCVCPayoff:

    def test_at_the_money(self):
        # C1=0, C2=0, basket=100, basket_call=0 → payoff=0
        assert cvc_payoff(100.0, 100.0, K) == pytest.approx(0.0)

    def test_max_dispersion(self):
        # S1=50, S2=150: C1=0, C2=50, basket=100, basket_call=0
        # payoff = 0.5*0 + 0.5*50 - 0 = 25
        assert cvc_payoff(50.0, 150.0, K) == pytest.approx(25.0)

    def test_partial_dispersion(self):
        # S1=60, S2=130: C1=0, C2=30, basket=95, basket_call=0
        # payoff = 0.5*0 + 0.5*30 - 0 = 15
        assert cvc_payoff(60.0, 130.0, K) == pytest.approx(15.0)

    def test_both_otm_close_to_strike(self):
        # S1=80, S2=90: C1=0, C2=0, basket=85, basket_call=0 → payoff=0
        assert cvc_payoff(80.0, 90.0, K) == pytest.approx(0.0)

    def test_both_far_otm(self):
        # S1=70, S2=70: all below K → payoff=0
        assert cvc_payoff(70.0, 70.0, K) == pytest.approx(0.0)

    def test_slight_dispersion_otm(self):
        # S1=70, S2=90: both below K → payoff=0
        assert cvc_payoff(70.0, 90.0, K) == pytest.approx(0.0)

    def test_long_dispersion_short_correlation(self):
        # High dispersion yields higher payoff (long dispersion ⟺ short correlation)
        low_disp = cvc_payoff(95.0, 105.0, K)
        high_disp = cvc_payoff(80.0, 120.0, K)
        assert high_disp > low_disp

    def test_symmetry(self):
        # Payoff is symmetric in S1 and S2
        assert cvc_payoff(60.0, 130.0, K) == pytest.approx(cvc_payoff(130.0, 60.0, K))

    def test_both_itm_with_dispersion(self):
        # S1=110, S2=130: C1=10, C2=30, basket=120, basket_call=20
        # payoff = 0.5*10 + 0.5*30 - 20 = 5+15-20 = 0
        assert cvc_payoff(110.0, 130.0, K) == pytest.approx(0.0)

    def test_both_itm_max_dispersion(self):
        # S1=80, S2=160: C1=0, C2=60, basket=120, basket_call=20
        # payoff = 0 + 30 - 20 = 10
        assert cvc_payoff(80.0, 160.0, K) == pytest.approx(10.0)
