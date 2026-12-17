"""High-precision mpmath verification (60-digit working precision) for Shirokov (2012)
Conjectures 1 and 2, including rigorous tail bounds for the active witness partition
function and an assembled finite-block non-commuting convex family test."""

from __future__ import annotations

import mpmath as mp

mp.mp.dps = 60


def h2(q: mp.mpf) -> mp.mpf:
    if q <= 0 or q >= 1:
        return mp.mpf(0)
    return -q * mp.log(q) - (1 - q) * mp.log(1 - q)


def eigs_2x2(rho: mp.matrix) -> tuple[mp.mpf, mp.mpf]:
    tr = rho[0, 0] + rho[1, 1]
    det = rho[0, 0] * rho[1, 1] - rho[0, 1] * rho[1, 0]
    disc = mp.sqrt(max(mp.mpf(0), tr * tr - 4 * det))
    return (tr + disc) / 2, (tr - disc) / 2


def vn_entropy_2x2(rho: mp.matrix) -> mp.mpf:
    res = mp.mpf(0)
    for l in eigs_2x2(rho):
        if l > 0:
            res -= l * mp.log(l)
    return res


def rel_entropy_2x2(sigma: mp.matrix, gamma: mp.matrix) -> mp.mpf:
    """Compute unnormalized block relative entropy Tr(sigma(ln sigma - ln gamma) - sigma + gamma)
    for 2x2 real symmetric positive semidefinite matrices (gamma > 0)."""
    # Diagonalize symmetric 2x2 matrices explicitly
    def diag_2x2(M: mp.matrix):
        l1, l2 = eigs_2x2(M)
        if abs(M[0, 1]) < mp.mpf("1e-55"):
            if M[0, 0] >= M[1, 1]:
                return [M[0, 0], M[1, 1]], [mp.matrix([1, 0]), mp.matrix([0, 1])]
            return [M[1, 1], M[0, 0]], [mp.matrix([0, 1]), mp.matrix([1, 0])]
        v1 = mp.matrix([M[0, 1], l1 - M[0, 0]])
        v1 = v1 / mp.sqrt(v1[0] ** 2 + v1[1] ** 2)
        v2 = mp.matrix([-v1[1], v1[0]])
        return [l1, l2], [v1, v2]

    s_vals, s_vecs = diag_2x2(sigma)
    g_vals, g_vecs = diag_2x2(gamma)
    total = mp.mpf(0)
    for a in range(2):
        sa = s_vals[a]
        for b in range(2):
            gb = g_vals[b]
            ov = (s_vecs[a][0] * g_vecs[b][0] + s_vecs[a][1] * g_vecs[b][1]) ** 2
            if sa > 0:
                total += ov * (sa * (mp.log(sa) - mp.log(gb)) - sa + gb)
            else:
                total += ov * gb
    return total


def check_all() -> None:
    ln2 = mp.log(2)
    inve = mp.exp(-1)

    # 1. Amplifier entropy cap S_*(n1) and 8 S_*(n1)
    for n1 in [1, 2, 4, 8, 16]:
        S = mp.log(n1) + inve + 1 + 5 * ln2
        E = 8 * S
        print(f"HP n1={n1:2d}: S={mp.nstr(S, 20)}, 8S={mp.nstr(E, 20)}")
        assert S > 4.8 and E > 38.6

    # 2. Partition function bound at lambda = 1
    z1 = 1 + inve / (1 - inve)
    print("HP Z_bound(lambda=1):", mp.nstr(z1, 20))
    assert abs(z1 - (1 + 1 / (mp.e - 1))) < mp.mpf("1e-50")

    # 3. Dyadic-shell pure-state witness exact closed forms
    tr_psi_series = mp.nsum(lambda k: (2 ** k) * mp.mpf(15) / (16 ** k), [1, mp.inf])
    assert abs(tr_psi_series - mp.mpf(15) / 7) < mp.mpf("1e-50")

    h_rot_series = mp.nsum(
        lambda k: -(mp.mpf(15) / (16 ** k)) * mp.log(mp.mpf(15) / (16 ** k)),
        [1, mp.inf],
    )
    h_rot_closed = mp.mpf(64) / 15 * ln2 - mp.log(15)
    assert abs(h_rot_series - h_rot_closed) < mp.mpf("1e-48")
    print("HP witness H_rot:", mp.nstr(h_rot_closed, 25))

    energy_series = mp.nsum(
        lambda k: (mp.mpf(15) / (16 ** k)) * (2 ** k) * (3 * k * ln2 - mp.log(7)),
        [1, mp.inf],
    )
    energy_closed = mp.mpf(360) / 49 * ln2 - mp.mpf(15) / 7 * mp.log(7)
    assert abs(energy_series - energy_closed) < mp.mpf("1e-48")
    print("HP witness Energy:", mp.nstr(energy_closed, 25))

    # 4. Active-sector witness partition function Z_active(lam) = sum_{k>=1} (7 / 8^k)^(lam * 2^k)
    #    with explicit rigorous tail bound for k >= 9 (where lam * 2^k >= 51 for all tested lam >= 0.1).
    for lam in [mp.mpf(1), mp.mpf("0.5"), mp.mpf("0.25"), mp.mpf("0.1")]:
        partial_8 = sum((mp.mpf(7) / (8 ** k)) ** (lam * (2 ** k)) for k in range(1, 9))
        assert lam * (2 ** 9) >= 51
        tail_upper = ((mp.mpf(7) / (8 ** 9)) ** 51) / (1 - mp.mpf(8) ** (-51))
        assert tail_upper < mp.mpf("1e-300")
        print(
            f"HP witness Z_active(lam={mp.nstr(lam, 5)}): "
            f"{mp.nstr(partial_8, 18)} (tail <= {mp.nstr(tail_upper, 4)})"
        )

    # 5. Assembled 4-block non-commuting convex family test (8-dimensional space = direct sum of four 2x2 blocks):
    #    Two non-commuting extreme states rho^(0), rho^(1) with block weights q_k = 15/16^k (normalized on 4 blocks)
    #    and distinct block rotation angles theta_k^(0) = pi/(k+2), theta_k^(1) = pi/(k+2) + pi/3.
    K_blocks = 4
    raw_w = [mp.mpf(15) / (16 ** k) for k in range(1, K_blocks + 1)]
    norm_w = sum(raw_w)
    w = [x / norm_w for x in raw_w]  # exact sum = 1, tail weights <= 4^{-(k-1)}

    def make_state(alpha: mp.mpf) -> list[mp.matrix]:
        blocks = []
        for idx in range(K_blocks):
            k = idx + 1
            t0 = mp.pi / (k + 2)
            t1 = t0 + mp.pi / 3
            p0 = mp.matrix([[mp.cos(t0) ** 2, mp.cos(t0) * mp.sin(t0)],
                            [mp.cos(t0) * mp.sin(t0), mp.sin(t0) ** 2]])
            p1 = mp.matrix([[mp.cos(t1) ** 2, mp.cos(t1) * mp.sin(t1)],
                            [mp.cos(t1) * mp.sin(t1), mp.sin(t1) ** 2]])
            blocks.append(w[idx] * ((1 - alpha) * p0 + alpha * p1))
        return blocks

    # Build amplified normalized states sigma(alpha) for grid alpha in [0, 1]
    def amp_norm(blocks: list[mp.matrix]) -> tuple[mp.mpf, list[mp.matrix]]:
        amp = [(2 ** (idx + 1)) * blocks[idx] for idx in range(K_blocks)]
        tr = sum(M[0, 0] + M[1, 1] for M in amp)
        return tr, [M / tr for M in amp]

    # Reference state gamma_* = midpoint sigma(1/2) in B_hat
    _, gamma_star = amp_norm(make_state(mp.mpf("0.5")))
    S_cap = mp.log(2) + inve + 1 + 5 * ln2  # n1 = 2 (first block is 2x2)
    max_D = mp.mpf(0)
    for num in range(11):
        alpha = mp.mpf(num) / 10
        tr_psi, sig = amp_norm(make_state(alpha))
        assert 2 <= tr_psi <= 3 <= 4
        ent_sig = sum(vn_entropy_2x2(M) for M in sig)
        assert ent_sig <= S_cap
        D_val = sum(rel_entropy_2x2(sig[i], gamma_star[i]) for i in range(K_blocks))
        assert D_val <= S_cap
        if D_val > max_D:
            max_D = D_val
    print(f"HP assembled 4-block non-commuting family: max D(sigma||gamma_*)={mp.nstr(max_D, 12)} <= S_*(2)={mp.nstr(S_cap, 12)}")

    # 6. Exact mixed pinching witness (q = 1/5, p = 1/2)
    gap_mix = h2(mp.mpf(7) / 20) - h2(mp.mpf(1) / 4)
    print("HP mixed pinching gap:", mp.nstr(gap_mix, 20))
    print("HP mixed pinching upper h2(7/20):", mp.nstr(h2(mp.mpf(7) / 20), 20))

    # 7. Compactness contradiction lower bound at eps=1/4, N=2^24
    lb = mp.mpf("0.5") * (mp.mpf(1) / 8 * 23 * ln2 - ln2)
    print("HP compactness LB (eps=1/4, N=2^24):", mp.nstr(lb, 20))
    assert lb > mp.mpf("0.64")

    print("HP_ALL_PASS")


if __name__ == "__main__":
    check_all()
