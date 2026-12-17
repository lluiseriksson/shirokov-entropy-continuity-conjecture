"""Adversarial pytest suite for Shirokov (2012) Conjectures 1 and 2 verification."""

from __future__ import annotations

from fractions import Fraction
import subprocess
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


def test_exact_zero_float_all_certificates() -> None:
    res = vzf.run_all()
    assert res["ast"] == (0, 0, 0)
    assert res["witness"]["amplifier_trace_exact"] == "15/7"
    # Check interval widths are strictly tiny (< 10^-20)
    for n1, row in res["amplifier"]["S_table"].items():
        lo, hi = row["S_interval"]
        assert 0 < hi - lo < Fraction(1, 10 ** 20)


def test_hp_check_cross_parity() -> None:
    hp_check.check_all()
    res = vzf.run_all()
    mp.mp.dps = 50
    ln2 = mp.log(2)
    inve = mp.exp(-1)
    # Cross-check S(1), H_rot, Energy between exact rational intervals and 50-digit mpmath
    s1_lo, s1_hi = res["amplifier"]["S_table"][1]["S_interval"]
    s1_mp = inve + 1 + 5 * ln2
    assert mp.mpf(s1_lo.numerator) / s1_lo.denominator <= s1_mp
    assert s1_mp <= mp.mpf(s1_hi.numerator) / s1_hi.denominator

    hrot_mp = mp.mpf(64) / 15 * ln2 - mp.log(15)
    assert mp.nstr(hrot_mp, 10)[:10] == res["witness"]["H_rot_bounds"][0][:10]

    e_mp = mp.mpf(360) / 49 * ln2 - mp.mpf(15) / 7 * mp.log(7)
    assert mp.nstr(e_mp, 10)[:10] == res["witness"]["energy_bounds"][0][:10]


def test_adversarial_unrotated_basis_divergence() -> None:
    """Negative control: without block-local unitary rotation, the diagonal Shannon
    entropy of the dyadic-shell pure state |psi> diverges even though H(|psi><psi|) = 0."""
    ln2_lo, _ = vzf.frac_interval_log_two(20)
    partial = Fraction(0)
    for m in range(1, 20):
        partial += Fraction(2 ** m, m * (m + 1)) * ln2_lo
    # After 19 shells, unrotated diagonal entropy already exceeds 1500 nats!
    assert partial > 1500


def test_adversarial_pinching_upper_bound_sharpness() -> None:
    """Negative control: the constant 1 in H(P rho P + Q rho Q) - H(rho) <= h_2(Tr Q rho)
    cannot be replaced by any factor (1 - delta) < 1."""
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
    """Negative control: dropping convexity invalidates the theorem.
    For A_nc = {rho_n = (1-1/n)|1><1| + (1/n)|n><n| : n >= 2} union {|1><1|},
    H(rho_n) = h_2(1/n) -> 0 so H is continuous on the compact non-convex set A_nc,
    yet any positive Hamiltonian H with sup Tr(H rho_n) <= h satisfies h_n <= h * n,
    hence sum exp(-lambda h_n) >= sum exp(-lambda h n) ... wait:
    Take slower decay lambda_n = 1 / (ln(n+2))^2!
    Then H(rho_n) = h_2(lambda_n) -> 0 (continuous on compact non-convex A_nc),
    yet Tr(H rho_n) <= h forces h_n <= h * (ln(n+2))^2, so for lambda = 1/(2h):
    wait: exp(-lambda h_n) >= exp(-(1/2) (ln(n+2))^2) still converges!
    To force g(H) > 0, take lambda_n = 1 / ln(n+2):
    H(rho_n) = h_2(1/ln(n+2)) -> 0 (still continuous on compact non-convex A_nc!),
    while Tr(H rho_n) <= h forces h_n <= h * ln(n+2), so for lambda = 1/h:
    exp(-lambda h_n) >= 1 / (n + 2), whose sum DIVERGES, forcing g(H) >= 1/h > 0!
    """
    mp.mp.dps = 40
    # Verify H(rho_n) -> 0 while sum_{n=2}^N exp(-(1/h) * h * ln(n+2)) = sum 1/(n+2) diverges
    vals = [hp_check.h2(1 / mp.log(n + 2)) for n in [10, 100, 10000, 10 ** 8]]
    assert vals[0] > vals[1] > vals[2] > vals[3] > 0
    assert vals[3] < mp.mpf("0.22")
    # Harmonic tail diverges: sum_{n=2}^{2000} 1/(n+2) > 6
    harm = sum(Fraction(1, n + 2) for n in range(2, 2001))
    assert harm > 6


def test_adversarial_g_H_positive_discontinuity() -> None:
    """Negative control: if g(H) > 0 (e.g. h_n = ln(n+1), so g(H) = 1), then K_{H, h}
    contains states rho_N = (1 - eps_N)|1><1| + eps_N * (I_N / N) with eps_N = h / ln(N+1) -> 0
    converging to |1><1| while H(rho_N) >= eps_N * ln(N) -> h > 0 = H(|1><1|)."""
    mp.mp.dps = 40
    h = mp.mpf(2)
    for N in [100, 10000, 10 ** 8]:
        eps = h / mp.log(N + 1)
        # Entropy of (1 - eps)|1><1| + eps * (1/N) sum_{j=2}^{N+1} |j><j|
        ent = hp_check.h2(eps) + eps * mp.log(N)
        assert ent > h - mp.mpf("0.05")
    # Even as trace distance 2*eps -> 0, entropy stays >= h = 2 > 0!


def test_adversarial_series_guard() -> None:
    """Verify log rational interval enforces valid positive input."""
    with pytest.raises(AssertionError):
        vzf.frac_interval_log_rational(Fraction(0))
    with pytest.raises(AssertionError):
        vzf.frac_interval_log_rational(Fraction(-1, 2))
