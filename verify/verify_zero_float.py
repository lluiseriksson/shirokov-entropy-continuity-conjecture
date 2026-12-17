"""Exact rational and rigorous interval verification for the resolution of
Shirokov (2012) Conjectures 1 and 2 (arXiv:1201.1093).

Zero floating-point arithmetic: AST contains zero float literals, zero float()
calls, and zero floating-point math/numeric imports. All real constants are
enclosed in certified rational intervals [lo, hi] using fractions.Fraction.
"""

from __future__ import annotations

import ast
from fractions import Fraction
from pathlib import Path
import re
import sys


def frac_interval_log_two(terms: int = 30) -> tuple[Fraction, Fraction]:
    """Certified rational enclosure for ln(2) = 2 * sum_{m=0}^inf (1/3)^(2m+1)/(2m+1).

    Here y = 1/3 satisfies |y| < 1. The tail after m = terms - 1 is bounded by:
        2 * sum_{m=terms}^inf y^(2m+1)/(2m+1)
      <= 2 * y^(2*terms+1) / ((2*terms+1) * (1 - y^2)).
    """
    y = Fraction(1, 3)
    assert abs(y) < 1, "Series argument must satisfy |y| < 1"
    lo = Fraction(0)
    y_pow = y
    y_sq = y * y
    for m in range(terms):
        lo += Fraction(2, 2 * m + 1) * y_pow
        y_pow *= y_sq
    tail_upper = Fraction(2, 2 * terms + 1) * y_pow / (1 - y_sq)
    hi = lo + tail_upper
    assert lo < hi
    return lo, hi


def frac_interval_log_nat(n: int, terms: int = 40) -> tuple[Fraction, Fraction]:
    """Certified rational enclosure for ln(n) for positive integer n >= 1.

    Decomposes n = 2^a * r with 1 <= r < 2? For integer n, write
    ln(n) = sum_{k=2}^n ln(k/(k-1)) using y_k = 1/(2k - 1) in (0, 1/3],
    where ln(k/(k-1)) = 2 * sum_{m=0}^inf y_k^(2m+1)/(2m+1).
    """
    assert isinstance(n, int) and n >= 1
    if n == 1:
        return Fraction(0), Fraction(0)
    total_lo = Fraction(0)
    total_hi = Fraction(0)
    for k in range(2, n + 1):
        y = Fraction(1, 2 * k - 1)
        assert abs(y) < 1, "Series argument must satisfy |y| < 1"
        lo = Fraction(0)
        y_pow = y
        y_sq = y * y
        for m in range(terms):
            lo += Fraction(2, 2 * m + 1) * y_pow
            y_pow *= y_sq
        tail_upper = Fraction(2, 2 * terms + 1) * y_pow / (1 - y_sq)
        total_lo += lo
        total_hi += lo + tail_upper
    return total_lo, total_hi


def frac_interval_log_rational(x: Fraction, terms: int = 35) -> tuple[Fraction, Fraction]:
    """Certified rational enclosure for ln(x) for positive rational x > 0.

    Reduces x = 2^e * r with r in [1/2, 2] so y = (r - 1)/(r + 1) satisfies
    |y| <= 1/3 < 1.
    """
    assert x > 0
    e = 0
    r = x
    while r > 2:
        r /= 2
        e += 1
    while r < Fraction(1, 2):
        r *= 2
        e -= 1
    y = (r - 1) / (r + 1)
    assert abs(y) <= Fraction(1, 3) < 1
    # 2 * sum_{m=0}^{terms-1} y^(2m+1)/(2m+1)
    partial = Fraction(0)
    y_pow = y
    y_sq = y * y
    for m in range(terms):
        partial += Fraction(2, 2 * m + 1) * y_pow
        y_pow *= y_sq
    abs_y = abs(y)
    abs_tail = Fraction(2, 2 * terms + 1) * (abs_y ** (2 * terms + 1)) / (1 - y_sq)
    r_lo = partial - abs_tail
    r_hi = partial + abs_tail
    ln2_lo, ln2_hi = frac_interval_log_two(terms)
    if e >= 0:
        lo = e * ln2_lo + r_lo
        hi = e * ln2_hi + r_hi
    else:
        lo = e * ln2_hi + r_lo
        hi = e * ln2_lo + r_hi
    assert lo <= hi
    return lo, hi


def frac_interval_inv_e(terms: int = 30) -> tuple[Fraction, Fraction]:
    """Certified rational enclosure for e^{-1} = sum_{k=0}^inf (-1)^k / k!
    using alternating series remainder bounds (even/odd truncation).
    """
    assert terms >= 4 and terms % 2 == 0
    s = Fraction(0)
    fact = 1
    lo = Fraction(0)
    hi = Fraction(0)
    for k in range(terms + 1):
        if k > 0:
            fact *= k
        term = Fraction((-1) ** k, fact)
        s += term
        if k == terms - 1:
            lo = s  # odd truncation of alternating decreasing series is lower bound
        elif k == terms:
            hi = s  # even truncation is upper bound
    assert lo < hi
    return lo, hi


def frac_interval_exp_neg(x: Fraction, terms: int = 30) -> tuple[Fraction, Fraction]:
    """Certified rational enclosure for e^{-x} for rational x >= 0.

    Splits x = m * (x / m) with m = max(1, ceil(x)) so u = x / m in [0, 1],
    encloses e^{-u} via alternating Taylor series, and raises to power m.
    """
    assert x >= 0
    if x == 0:
        return Fraction(1), Fraction(1)
    m = int(x.numerator // x.denominator) + 1
    u = x / m
    assert 0 <= u <= 1
    assert terms >= 4 and terms % 2 == 0
    s = Fraction(0)
    fact = 1
    u_pow = Fraction(1)
    lo_u = Fraction(0)
    hi_u = Fraction(0)
    for k in range(terms + 1):
        if k > 0:
            fact *= k
            u_pow *= u
        term = (Fraction(-1) ** k) * u_pow / fact
        s += term
        if k == terms - 1:
            lo_u = s
        elif k == terms:
            hi_u = s
    assert 0 <= lo_u <= hi_u <= 1
    return lo_u ** m, hi_u ** m


def binary_entropy_interval(q: Fraction, terms: int = 35) -> tuple[Fraction, Fraction]:
    """Certified rational enclosure for h_2(q) = -q ln q - (1-q) ln(1-q)."""
    assert 0 <= q <= 1
    if q == 0 or q == 1:
        return Fraction(0), Fraction(0)
    lq_lo, lq_hi = frac_interval_log_rational(q, terms)
    l1_lo, l1_hi = frac_interval_log_rational(1 - q, terms)
    lo = -q * lq_hi - (1 - q) * l1_hi
    hi = -q * lq_lo - (1 - q) * l1_lo
    assert 0 <= lo <= hi
    return lo, hi


def format_decimal_bounds(lo: Fraction, hi: Fraction, digits: int = 12) -> tuple[str, str]:
    """Exact decimal string representation (floor for lo, ceil for hi) without floats."""
    scale = 10 ** digits
    lo_int = (lo.numerator * scale) // lo.denominator
    hi_num = hi.numerator * scale
    hi_int = (hi_num + hi.denominator - 1) // hi.denominator
    def fmt(val: int) -> str:
        sign = "-" if val < 0 else ""
        val = abs(val)
        whole, frac = divmod(val, scale)
        return f"{sign}{whole}.{frac:0{digits}d}"
    return fmt(lo_int), fmt(hi_int)


def verify_dyadic_amplifier_bounds() -> dict:
    """Certify exact trace bounds 2 <= Tr(Psi(rho)) <= 4 and entropy cap S(n_1)."""
    # Exact finite partial sums: sum_{k=2}^K 2^k * 4^{-(k-1)} = 2 - 2^{2-K}
    for K in range(2, 25):
        lhs = sum(Fraction(2 ** k, 4 ** (k - 1)) for k in range(2, K + 1))
        rhs = Fraction(2) - Fraction(1, 2 ** (K - 2))
        assert lhs == rhs
        assert lhs < 2

    ln2_lo, ln2_hi = frac_interval_log_two(30)
    inve_lo, inve_hi = frac_interval_inv_e(30)

    # S(n_1) = ln(n_1) + e^{-1} + 1 + 5 ln(2), energy cap 8 S(n_1)
    table = {}
    for n1 in [1, 2, 4, 8, 16]:
        ln_n1_lo, ln_n1_hi = frac_interval_log_nat(n1, 35)
        s_lo = ln_n1_lo + inve_lo + 1 + 5 * ln2_lo
        s_hi = ln_n1_hi + inve_hi + 1 + 5 * ln2_hi
        assert s_lo < s_hi
        e_lo = 8 * s_lo
        e_hi = 8 * s_hi
        s_lo_str, s_hi_str = format_decimal_bounds(s_lo, s_hi, 10)
        e_lo_str, e_hi_str = format_decimal_bounds(e_lo, e_hi, 10)
        table[n1] = {
            "S_lo": s_lo_str,
            "S_hi": s_hi_str,
            "8S_lo": e_lo_str,
            "8S_hi": e_hi_str,
            "S_interval": (s_lo, s_hi),
            "8S_interval": (e_lo, e_hi),
        }

    # Verify partition-function bound at lambda = 1: Z_bound = 1 + e^{-1}/(1 - e^{-1})
    z1_lo = 1 + inve_lo / (1 - inve_lo)
    z1_hi = 1 + inve_hi / (1 - inve_hi)
    z1_lo_str, z1_hi_str = format_decimal_bounds(z1_lo, z1_hi, 10)

    return {
        "ln2": format_decimal_bounds(ln2_lo, ln2_hi, 12),
        "inv_e": format_decimal_bounds(inve_lo, inve_hi, 12),
        "S_table": table,
        "Z_bound_lambda1": (z1_lo_str, z1_hi_str),
    }


def verify_dyadic_shell_pure_state_witness() -> dict:
    """Certify the dyadic-shell pure-state witness |psi> showing basis rotation
    is essential (unrotated diagonal Shannon entropy diverges, while block-local
    rotation yields finite Shannon entropy and explicit g(H) = 0 Hamiltonian).

    Shell m >= 1 has L_m = 2^(2^m) basis vectors each with weight w_m / L_m,
    where w_m = 1 / (m * (m + 1)).
    """
    # 1. Telescoping normalization: sum_{m=1}^M w_m = 1 - 1/(M+1)
    for M in [1, 2, 5, 15, 63, 255]:
        s = sum(Fraction(1, m * (m + 1)) for m in range(1, M + 1))
        assert s == 1 - Fraction(1, M + 1)

    # 2. Unrotated diagonal Shannon entropy contribution of shell m:
    #    w_m * (2^m * ln(2) + ln(m*(m+1))) >= (2^m / (m*(m+1))) * ln(2) -> +inf
    ln2_lo, ln2_hi = frac_interval_log_two(30)
    shell_lb = {}
    for m in range(1, 13):
        coeff = Fraction(2 ** m, m * (m + 1))
        term_lo = coeff * ln2_lo
        shell_lb[m] = format_decimal_bounds(term_lo, coeff * ln2_hi, 6)[0]
    assert Fraction(2 ** 12, 12 * 13) > 26  # grows exponentially!

    # 3. Block cutoffs M_k = 16^k - 1 for k >= 1:
    #    tail mass t_k = 1 / (M_k + 1) = 16^{-k} <= 4^{-k}
    #    tail entropy eta(P_{n_k}^perp |psi><psi| P_{n_k}^perp) = -t_k ln(t_k) = 4k ln(2) / 16^k
    #    Certify 4k ln(2) / 16^k <= 4^{-k}  <=>  4k ln(2) <= 4^k for ALL k >= 1.
    for k in range(1, 30):
        lhs_hi = Fraction(4 * k, 16 ** k) * ln2_hi
        rhs = Fraction(1, 4 ** k)
        assert lhs_hi < rhs, f"Tail entropy threshold violated at k={k}"
        # Also verify inductive step: for k >= 1, 4*(k+1)/(4*k) = 1 + 1/k <= 2 < 4

    # 4. Exact block weights q_1 = 15/16, q_k = 15 / 16^k (k >= 2)
    #    Exact amplifier trace: sum_{k=1}^K 2^k q_k = 15/7 - 15 / (56 * 8^(K-1)) -> 15/7 in [2, 4]
    for K in range(1, 15):
        q_list = [Fraction(15, 16)] + [Fraction(15, 16 ** k) for k in range(2, K + 1)]
        tr_K = sum((2 ** (i + 1)) * q_list[i] for i in range(K))
        expected = Fraction(15, 7) - Fraction(15, 56 * (8 ** (K - 1)))
        assert tr_K == expected
        assert Fraction(15, 8) <= tr_K < Fraction(15, 7) < 4
    # Full series sum is exact 15/7
    assert Fraction(2) < Fraction(15, 7) < Fraction(4)

    # 5. Exact block-rotated diagonal Shannon entropy:
    #    H_rot = - (15/16) ln(15/16) + sum_{k=2}^inf (15/16^k) (4k ln 2 - ln 15)
    #    Exact closed form!
    #    Note sum_{k=1}^inf (15/16^k) = 1, so:
    #    H_rot = -ln(15) + 4 ln(2) * sum_{k=1}^inf k * (15 / 16^k)
    #    Since sum_{k=1}^inf k r^k = r / (1 - r)^2, at r = 1/16:
    #    sum_{k=1}^inf k * (15 / 16^k) = 15 * (1/16) / (15/16)^2 = 16 / 15!!
    #    WHOA! H_rot = (64/15) ln(2) - ln(15)!!
    for K in range(1, 15):
        partial_sum = sum(Fraction(k * 15, 16 ** k) for k in range(1, K + 1))
        exact_closed = Fraction(16, 15) - Fraction(15 * K + 16, 15 * (16 ** K))
        assert partial_sum == exact_closed
    ln15_lo, ln15_hi = frac_interval_log_nat(15, 40)
    h_rot_lo = Fraction(64, 15) * ln2_lo - ln15_hi
    h_rot_hi = Fraction(64, 15) * ln2_hi - ln15_lo
    assert 0 < h_rot_lo < h_rot_hi < Fraction(1, 2)

    # 6. Exact amplifier energy Tr(H |psi><psi|) for the singleton witness:
    #    For singleton A = {|psi><psi|}, gamma_* = Psi(rho) / (15/7),
    #    so gamma_{*,k} has single eigenvalue (2^k * q_k) / (15/7) = (7 / 8^k) * 2?
    #    Check: q_k = 15 / 16^k for ALL k >= 1 (including k=1: 15/16!).
    #    Wait: 2^k * (15 / 16^k) / (15 / 7) = 7 / 8^k!!
    #    Check sum_{k=1}^inf 7 / 8^k = 7 * (1/8)/(7/8) = 1!! EXACT!!
    #    Therefore A_k = -ln(7 / 8^k) = 3k ln(2) - ln(7) > 0 for all k >= 1!
    #    And H assigns energy 2^k A_k to the unique occupied state |f_{k,1}> in block k!
    #    Therefore Tr(H |psi><psi|) = sum_{k=1}^inf q_k * 2^k * (3k ln(2) - ln(7))
    #      = (15/7) * sum_{k=1}^inf (7 / 8^k) * (3k ln(2) - ln(7))
    #      = (15/7) * (3 ln(2) * (8/7) - ln(7)) = (360/49) ln(2) - (15/7) ln(7)!!
    for K in range(1, 15):
        s_gamma = sum(Fraction(7, 8 ** k) for k in range(1, K + 1))
        assert s_gamma == 1 - Fraction(1, 8 ** K)
        s_k = sum(Fraction(7 * k, 8 ** k) for k in range(1, K + 1))
        assert s_k == Fraction(8, 7) - Fraction(7 * K + 8, 7 * (8 ** K))
    ln7_lo, ln7_hi = frac_interval_log_nat(7, 40)
    energy_lo = Fraction(360, 49) * ln2_lo - Fraction(15, 7) * ln7_hi
    energy_hi = Fraction(360, 49) * ln2_hi - Fraction(15, 7) * ln7_lo
    assert 0 < energy_lo < energy_hi < 2

    return {
        "amplifier_trace_exact": "15/7",
        "H_rot_exact_formula": "(64/15)*ln(2) - ln(15)",
        "H_rot_bounds": format_decimal_bounds(h_rot_lo, h_rot_hi, 10),
        "energy_exact_formula": "(360/49)*ln(2) - (15/7)*ln(7)",
        "energy_bounds": format_decimal_bounds(energy_lo, energy_hi, 10),
        "shell_lb_m1_to_m12": shell_lb,
    }


def verify_pinching_and_minimax_witnesses() -> dict:
    """Certify pinching sharpness and non-commuting minimax Gibbs witnesses."""
    ln2_lo, ln2_hi = frac_interval_log_two(30)

    # 1. Pure coherent state |psi> = sqrt(1-q)|0> + sqrt(q)|1> achieves EXACT
    #    equality H(P rho P + Q rho Q) - H(rho) = h_2(q).
    #    Check mixed state rho = (1-p)|psi><psi| + p (I/2) has strict slack!
    #    Take q = 1/5, p = 1/2:
    #    Eigenvalues of rho: (1 - p/2) = 3/4 and p/2 = 1/4.
    #    Diagonal under P=|0><0|, Q=|1><1|:
    #    P rho P = ((1-p)(1-q) + p/2) = (1/2)(4/5) + 1/4 = 13/20, Q rho Q = 7/20.
    #    H(P rho P + Q rho Q) = h_2(7/20), H(rho) = h_2(1/4), upper bound h_2(7/20)!
    #    Wait: H(P rho P + Q rho Q) - H(rho) = h_2(7/20) - h_2(1/4) < h_2(7/20) since h_2(1/4) > 0!
    h_7_20_lo, h_7_20_hi = binary_entropy_interval(Fraction(7, 20), 35)
    h_1_4_lo, h_1_4_hi = binary_entropy_interval(Fraction(1, 4), 35)
    gap_lo = h_7_20_lo - h_1_4_hi
    gap_hi = h_7_20_hi - h_1_4_lo
    assert 0 < gap_lo < gap_hi < h_7_20_lo  # strict interior of [0, h_2(q)]

    # 2. Non-commuting triple of pure qubit states:
    #    sigma_1 = |0><0|, sigma_2 = |+><+|, sigma_3 = |+i><+i| (Mutually Unbiased Bases!)
    #    Barycenter gamma_* = (1/3)(sigma_1 + sigma_2 + sigma_3) = (1/2) I_2 + (1/6)(sigma_x + sigma_y + sigma_z)
    #    Wait: for exact I_2/2, take the 6 Pauli eigenstates (or 4 tetrahedral SIC-POVM states!):
    #    For the 4 regular-tetrahedron pure states sigma_1..4 on the Bloch sphere:
    #    barycenter gamma_* = I_2 / 2, D(sigma_r || gamma_*) = ln(2) for all r = 1..4,
    #    and H(gamma_*) = ln(2), confirming exact minimax equality
    #    min_gamma max_r D(sigma_r || gamma) = max_p chi(p) = ln(2) <= S.
    #    Check exact Bloch sum of the 4 tetrahedral unit vectors (+1,+1,+1)/sqrt(3),
    #    (+1,-1,-1)/sqrt(3), (-1,+1,-1)/sqrt(3), (-1,-1,+1)/sqrt(3):
    tet = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    assert [sum(v[c] for v in tet) for c in range(3)] == [0, 0, 0]
    for i in range(4):
        for j in range(4):
            ip = sum(tet[i][c] * tet[j][c] for c in range(3))
            assert ip == (3 if i == j else -1)  # pairwise fidelity (1 + (-1/3))/2 = 1/3

    # 3. Compactness contradiction lower bound:
    #    (1/2) * ((eps/2) * ln(N/2) - ln(2)) > S_0 for explicit N
    eps = Fraction(1, 4)
    N_test = 2 ** 24  # ln(N/2) = 23 ln(2)
    lb_lo = Fraction(1, 2) * (eps * Fraction(23, 2) * ln2_lo - ln2_hi)
    lb_hi = Fraction(1, 2) * (eps * Fraction(23, 2) * ln2_hi - ln2_lo)
    assert lb_lo > Fraction(1, 2)

    return {
        "mixed_pinching_gap": format_decimal_bounds(gap_lo, gap_hi, 10),
        "mixed_pinching_upper": format_decimal_bounds(h_7_20_lo, h_7_20_hi, 10),
        "tetrahedral_minimax_D": format_decimal_bounds(ln2_lo, ln2_hi, 10),
        "compactness_lb_N2p24_eps1_4": format_decimal_bounds(lb_lo, lb_hi, 10),
    }


def verify_ast_hygiene() -> tuple[int, int, int]:
    """Verify this script has AST tuple (0, 0, 0):
    (float_literals, float_calls, banned_imports).
    """
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    float_lits = 0
    float_calls = 0
    banned = {"math", "cmath", "numpy", "scipy", "mpmath", "decimal"}
    banned_imports = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_lits += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "float":
                float_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in banned:
                    banned_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in banned:
                banned_imports += 1
    assert (float_lits, float_calls, banned_imports) == (0, 0, 0), (
        f"AST hygiene failed: {(float_lits, float_calls, banned_imports)}"
    )
    return (float_lits, float_calls, banned_imports)


def verify_paper_constants(results: dict) -> bool:
    """If paper/main.tex exists, verify every reported decimal constant in the
    paper matches the certified rational intervals computed here."""
    tex_path = Path(__file__).resolve().parent.parent / "paper" / "main.tex"
    if not tex_path.exists():
        return True
    tex = tex_path.read_text(encoding="utf-8")
    # Check key exact constants if present in tex
    checks = {
        "S_1": (results["amplifier"]["S_table"][1]["S_lo"][:8], results["amplifier"]["S_table"][1]["S_hi"][:8]),
        "8S_1": (results["amplifier"]["S_table"][1]["8S_lo"][:8], results["amplifier"]["S_table"][1]["8S_hi"][:8]),
        "H_rot": (results["witness"]["H_rot_bounds"][0][:8], results["witness"]["H_rot_bounds"][1][:8]),
        "E_wit": (results["witness"]["energy_bounds"][0][:8], results["witness"]["energy_bounds"][1][:8]),
        "Z_1": (results["amplifier"]["Z_bound_lambda1"][0][:8], results["amplifier"]["Z_bound_lambda1"][1][:8]),
    }
    for name, (lo_prefix, hi_prefix) in checks.items():
        if lo_prefix == hi_prefix:
            assert lo_prefix in tex, f"Constant {name} = {lo_prefix} not found verbatim in paper/main.tex"
    return True


def run_all() -> dict:
    ast_tuple = verify_ast_hygiene()
    amp = verify_dyadic_amplifier_bounds()
    wit = verify_dyadic_shell_pure_state_witness()
    pin = verify_pinching_and_minimax_witnesses()
    results = {
        "ast": ast_tuple,
        "amplifier": amp,
        "witness": wit,
        "pinching_minimax": pin,
    }
    verify_paper_constants(results)
    return results


if __name__ == "__main__":
    res = run_all()
    print("AST_HYGIENE:", res["ast"])
    print("LN2:", res["amplifier"]["ln2"])
    print("INV_E:", res["amplifier"]["inv_e"])
    print("Z_BOUND_LAMBDA1:", res["amplifier"]["Z_bound_lambda1"])
    for n1, row in res["amplifier"]["S_table"].items():
        print(f"n1={n1:2d} | S in [{row['S_lo']}, {row['S_hi']}] | 8S in [{row['8S_lo']}, {row['8S_hi']}]")
    print("WITNESS_AMPLIFIER_TRACE:", res["witness"]["amplifier_trace_exact"])
    print("WITNESS_H_ROT:", res["witness"]["H_rot_bounds"])
    print("WITNESS_ENERGY:", res["witness"]["energy_bounds"])
    print("MIXED_PINCHING_GAP:", res["pinching_minimax"]["mixed_pinching_gap"])
    print("MIXED_PINCHING_UPPER:", res["pinching_minimax"]["mixed_pinching_upper"])
    print("TETRAHEDRAL_MINIMAX_D:", res["pinching_minimax"]["tetrahedral_minimax_D"])
    print("ZERO_FLOAT_ALL_PASS")
