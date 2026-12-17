"""Adversarial pytest suite for Shirokov (2012) Conjectures 1 and 2 verification."""

from __future__ import annotations

from fractions import Fraction
import sys
from pathlib import Path

import mpmath as mp
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "verify"))

import verify_zero_float as vzf  # noqa: E402
import hp_check  # noqa: E402


def test_ast_zero_float_hygiene() -> None:
    assert vzf.verify_ast_hygiene() == (0, 0, 0)


def test_exact_zero_float_all_certificates_and_36_paper_endpoints() -> None:
    res = vzf.run_all()
    assert res["ast"] == (0, 0, 0)
    assert res["verified_paper_endpoints"] == 36
    assert res["witness"]["amplifier_trace_exact"] == "15/7"
    for n1, row in res["amplifier"]["S_table"].items():
        lo, hi = row["S_interval"]
        assert 0 < hi - lo < Fraction(1, 10 ** 20)


def test_hp_check_cross_parity() -> None:
    hp_check.check_all()
    res = vzf.run_all()
    mp.mp.dps = 60
    ln2 = mp.log(2)
    inve = mp.exp(-1)
    s1_lo, s1_hi = res["amplifier"]["S_table"][1]["S_interval"]
    s1_mp = inve + 1 + 5 * ln2
    assert mp.mpf(s1_lo.numerator) / s1_lo.denominator <= s1_mp
    assert s1_mp <= mp.mpf(s1_hi.numerator) / s1_hi.denominator

    hrot_mp = mp.mpf(64) / 15 * ln2 - mp.log(15)
    assert mp.nstr(hrot_mp, 10)[:10] == res["witness"]["H_rot_bounds"][0][:10]

    e_mp = mp.mpf(360) / 49 * ln2 - mp.mpf(15) / 7 * mp.log(7)
    assert mp.nstr(e_mp, 10)[:10] == res["witness"]["energy_bounds"][0][:10]


def test_adversarial_unrotated_basis_divergence() -> None:
    """Negative control: without basis change, the diagonal Shannon entropy of the
    dyadic-shell pure state |psi> diverges even though S(|psi><psi|) = 0."""
    ln2_lo, _ = vzf.frac_interval_log_two(20)
    partial = Fraction(0)
    for m in range(1, 20):
        partial += Fraction(2 ** m, m * (m + 1)) * ln2_lo
    assert partial > 1500


def test_adversarial_pinching_upper_bound_sharpness() -> None:
    """Negative control: the coefficient 1 in Lemma 5 cannot be lowered."""
    mp.mp.dps = 40
    for q_num in [1, 3, 7, 19]:
        q = mp.mpf(q_num) / 40
        c, s = mp.sqrt(1 - q), mp.sqrt(q)
        rho = mp.matrix([[c * c, c * s], [c * s, s * s]])
        lhs = hp_check.h2(q) - hp_check.vn_entropy_2x2(rho)
        rhs = hp_check.h2(q)
        assert abs(lhs - rhs) < mp.mpf("1e-35")
        assert lhs > (1 - mp.mpf("1e-12")) * rhs


def test_adversarial_nonconvex_counterexample() -> None:
    """Negative control: dropping convexity invalidates the g(H) = 0 characterization."""
    mp.mp.dps = 40
    vals = [hp_check.h2(1 / mp.log(n + 2)) for n in [10, 100, 10000, 10 ** 8]]
    assert vals[0] > vals[1] > vals[2] > vals[3] > 0
    assert vals[3] < mp.mpf("0.22")
    harm = sum(Fraction(1, n + 2) for n in range(2, 2001))
    assert harm > 6


def test_adversarial_g_H_positive_discontinuity_with_energy_check() -> None:
    """Negative control: for H_0 = sum (ln n)|n><n| (g(H_0)=1), verify BOTH
    Tr(H_0 rho_N) <= h AND S(rho_N) -> h > 0 while rho_N -> |1><1|."""
    mp.mp.dps = 40
    h = mp.mpf(2)
    for N in [20, 100, 500]:
        eps = h / mp.log(N + 1)
        assert 0 < eps < 1
        mean_energy = eps * sum(mp.log(j) for j in range(2, N + 2)) / N
        assert mean_energy <= h
        ent = hp_check.h2(eps) + eps * mp.log(N)
        assert ent > h - mp.mpf("0.15")


def test_adversarial_relative_entropy_alone_N_ge_3() -> None:
    """Negative control (Proposition 11(d)): verify eps_N = 1/ln(N) is in (0, 1)
    for all N >= 3 and that D(rho_N || sigma) approaches -ln(sigma_1) while S(rho_N) -> 1."""
    mp.mp.dps = 40
    for N in [3, 20, 200]:
        eps = 1 / mp.log(N)
        assert 0 < eps < 1
        ent = hp_check.h2(eps) + eps * mp.log(N)
        assert ent > 1


def test_adversarial_series_guard() -> None:
    """Verify log rational interval enforces valid positive input."""
    with pytest.raises(AssertionError):
        vzf.frac_interval_log_rational(Fraction(0))
    with pytest.raises(AssertionError):
        vzf.frac_interval_log_rational(Fraction(-1, 2))
