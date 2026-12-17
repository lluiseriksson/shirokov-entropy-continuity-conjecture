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
    """Certified rational enclosure for ln(n) for positive integer n >= 1."""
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
    """Certified rational enclosure for ln(x) for positive rational x > 0."""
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
    """Certified rational enclosure for e^{-1} = sum_{k=0}^inf (-1)^k / k!."""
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
            lo = s
        elif k == terms:
            hi = s
    assert lo < hi
    return lo, hi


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


def format_decimal_bounds(lo: Fraction, hi: Fraction, digits: int = 10) -> tuple[str, str]:
    """Outward decimal string enclosure (floor for lo, ceil for hi) without floats."""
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
    """Spot-check finite geometric partial sums and certify exact rational enclosures
    for ln(2), e^{-1}, S_*(n_1), 8 S_*(n_1), and Z_bound(1)."""
    for K in range(2, 25):
        lhs = sum(Fraction(2 ** k, 4 ** (k - 1)) for k in range(2, K + 1))
        rhs = Fraction(2) - Fraction(1, 2 ** (K - 2))
        assert lhs == rhs and lhs < 2

    ln2_lo, ln2_hi = frac_interval_log_two(30)
    inve_lo, inve_hi = frac_interval_inv_e(30)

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
    """Certify rational enclosures and finite-index spot checks for the dyadic-shell
    pure-state witness |psi>."""
    for M in [1, 2, 5, 15, 63, 255]:
        s = sum(Fraction(1, m * (m + 1)) for m in range(1, M + 1))
        assert s == 1 - Fraction(1, M + 1)

    ln2_lo, ln2_hi = frac_interval_log_two(30)
    shell_lb = {}
    for m in range(1, 13):
        coeff = Fraction(2 ** m, m * (m + 1))
        shell_lb[m] = format_decimal_bounds(coeff * ln2_lo, coeff * ln2_hi, 6)[0]
    assert Fraction(2 ** 12, 12 * 13) > 26

    for k in range(1, 30):
        lhs_hi = Fraction(4 * k, 16 ** k) * ln2_hi
        assert lhs_hi < Fraction(1, 4 ** k)

    for K in range(1, 15):
        q_list = [Fraction(15, 16 ** k) for k in range(1, K + 1)]
        tr_K = sum((2 ** (i + 1)) * q_list[i] for i in range(K))
        expected = Fraction(15, 7) - Fraction(15, 56 * (8 ** (K - 1)))
        assert tr_K == expected
        assert Fraction(15, 8) <= tr_K < Fraction(15, 7) < 4

    for K in range(1, 15):
        partial_sum = sum(Fraction(k * 15, 16 ** k) for k in range(1, K + 1))
        exact_closed = Fraction(16, 15) - Fraction(15 * K + 16, 15 * (16 ** K))
        assert partial_sum == exact_closed

    ln15_lo, ln15_hi = frac_interval_log_nat(15, 40)
    h_rot_lo = Fraction(64, 15) * ln2_lo - ln15_hi
    h_rot_hi = Fraction(64, 15) * ln2_hi - ln15_lo
    assert 0 < h_rot_lo < h_rot_hi < Fraction(1, 2)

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
        "H_rot_bounds": format_decimal_bounds(h_rot_lo, h_rot_hi, 10),
        "energy_bounds": format_decimal_bounds(energy_lo, energy_hi, 10),
        "shell_lb_m1_to_m12": shell_lb,
    }


def verify_pinching_and_minimax_witnesses() -> dict:
    """Certify pinching mixed-state witness, tetrahedral Bloch-vector orthogonality,
    and compactness contradiction threshold."""
    ln2_lo, ln2_hi = frac_interval_log_two(30)

    h_7_20_lo, h_7_20_hi = binary_entropy_interval(Fraction(7, 20), 35)
    h_1_4_lo, h_1_4_hi = binary_entropy_interval(Fraction(1, 4), 35)
    gap_lo = h_7_20_lo - h_1_4_hi
    gap_hi = h_7_20_hi - h_1_4_lo
    assert 0 < gap_lo < gap_hi < h_7_20_lo

    tet = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    assert [sum(v[c] for v in tet) for c in range(3)] == [0, 0, 0]
    for i in range(4):
        for j in range(4):
            ip = sum(tet[i][c] * tet[j][c] for c in range(3))
            assert ip == (3 if i == j else -1)

    eps = Fraction(1, 4)
    # N = 2^24 => ln(N/2) = 23 ln(2) > (2/eps) ln(2) = 8 ln(2)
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
    """Verify AST tuple (0, 0, 0): (float_literals, float_calls, banned_imports)."""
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
    assert (float_lits, float_calls, banned_imports) == (0, 0, 0)
    return (float_lits, float_calls, banned_imports)


def verify_paper_constants(results: dict) -> int:
    """Require paper/main.tex to exist and verify ALL 18 rows (all 36 lower and
    upper decimal endpoints) digit-for-digit against paper/main.tex."""
    tex_path = Path(__file__).resolve().parent.parent / "paper" / "main.tex"
    assert tex_path.exists(), f"Required manuscript file not found: {tex_path}"
    tex = tex_path.read_text(encoding="utf-8")

    all_18_pairs = [
        ("ln2", results["amplifier"]["ln2"]),
        ("inv_e", results["amplifier"]["inv_e"]),
        ("S_1", (results["amplifier"]["S_table"][1]["S_lo"], results["amplifier"]["S_table"][1]["S_hi"])),
        ("8S_1", (results["amplifier"]["S_table"][1]["8S_lo"], results["amplifier"]["S_table"][1]["8S_hi"])),
        ("S_2", (results["amplifier"]["S_table"][2]["S_lo"], results["amplifier"]["S_table"][2]["S_hi"])),
        ("8S_2", (results["amplifier"]["S_table"][2]["8S_lo"], results["amplifier"]["S_table"][2]["8S_hi"])),
        ("S_4", (results["amplifier"]["S_table"][4]["S_lo"], results["amplifier"]["S_table"][4]["S_hi"])),
        ("8S_4", (results["amplifier"]["S_table"][4]["8S_lo"], results["amplifier"]["S_table"][4]["8S_hi"])),
        ("S_8", (results["amplifier"]["S_table"][8]["S_lo"], results["amplifier"]["S_table"][8]["S_hi"])),
        ("8S_8", (results["amplifier"]["S_table"][8]["8S_lo"], results["amplifier"]["S_table"][8]["8S_hi"])),
        ("S_16", (results["amplifier"]["S_table"][16]["S_lo"], results["amplifier"]["S_table"][16]["S_hi"])),
        ("8S_16", (results["amplifier"]["S_table"][16]["8S_lo"], results["amplifier"]["S_table"][16]["8S_hi"])),
        ("Z_bound_1", results["amplifier"]["Z_bound_lambda1"]),
        ("witness_H_rot", results["witness"]["H_rot_bounds"]),
        ("witness_energy", results["witness"]["energy_bounds"]),
        ("mixed_pinching_gap", results["pinching_minimax"]["mixed_pinching_gap"]),
        ("mixed_pinching_upper", results["pinching_minimax"]["mixed_pinching_upper"]),
        ("tetrahedral_minimax_D", results["pinching_minimax"]["tetrahedral_minimax_D"]),
    ]
    assert len(all_18_pairs) == 18
    verified_endpoints = 0
    for name, (lo_str, hi_str) in all_18_pairs:
        assert lo_str in tex, f"Lower endpoint {name}={lo_str} missing from paper/main.tex"
        assert hi_str in tex, f"Upper endpoint {name}={hi_str} missing from paper/main.tex"
        verified_endpoints += 2
    assert verified_endpoints == 36
    return verified_endpoints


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
    results["verified_paper_endpoints"] = verify_paper_constants(results)
    return results


if __name__ == "__main__":
    res = run_all()
    print("AST_HYGIENE:", res["ast"])
    print("VERIFIED_PAPER_ENDPOINTS:", res["verified_paper_endpoints"])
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
