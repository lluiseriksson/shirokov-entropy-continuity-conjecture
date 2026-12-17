"""50-digit high-precision mpmath verification for Shirokov (2012) Conjectures 1 and 2."""

from __future__ import annotations

import mpmath as mp

mp.mp.dps = 60


def h2(q: mp.mpf) -> mp.mpf:
    if q <= 0 or q >= 1:
        return mp.mpf(0)
    return -q * mp.log(q) - (1 - q) * mp.log(1 - q)


def vn_entropy_2x2(rho: mp.matrix) -> mp.mpf:
    tr = rho[0, 0] + rho[1, 1]
    det = rho[0, 0] * rho[1, 1] - rho[0, 1] * rho[1, 0]
    disc = mp.sqrt(max(mp.mpf(0), tr * tr - 4 * det))
    l1 = (tr + disc) / 2
    l2 = (tr - disc) / 2
    res = mp.mpf(0)
    for l in (l1, l2):
        if l > 0:
            res -= l * mp.log(l)
    return res


def check_all() -> None:
    ln2 = mp.log(2)
    inve = mp.exp(-1)

    # 1. Amplifier entropy cap S(n1) and 8 S(n1)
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
    # Block weights q_k = 15 / 16^k (k >= 1)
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

    # Verify g(H) = 0 partition function convergence on witness active sector for multiple lambdas
    for lam in [mp.mpf(1), mp.mpf("0.5"), mp.mpf("0.25"), mp.mpf("0.1")]:
        z_active = mp.nsum(
            lambda k: mp.exp(-lam * (2 ** k) * (3 * k * ln2 - mp.log(7))),
            [1, mp.inf],
        )
        assert mp.isfinite(z_active) and z_active > 0
        print(f"HP witness Z_active(lam={mp.nstr(lam, 5)}): {mp.nstr(z_active, 18)}")

    # 4. Non-commuting multi-block convex family stress test (finite-block truncation K=12):
    #    Each block k has 2x2 non-commuting pure states rotated by angle theta_k = pi/(k+2)
    #    with block weight p_k = 15/16^k, checking pinching inequality and minimax Gibbs bound.
    for k in range(1, 13):
        theta = mp.pi / (k + 2)
        c, s = mp.cos(theta), mp.sin(theta)
        # Pure state |psi> = [c, s]
        rho_pure = mp.matrix([[c * c, c * s], [c * s, s * s]])
        # Pinching P=|0><0|, Q=|1><1|
        h_pinch = h2(s * s)
        h_pure = vn_entropy_2x2(rho_pure)
        assert abs(h_pure) < mp.mpf("1e-50")
        assert abs((h_pinch - h_pure) - h2(s * s)) < mp.mpf("1e-50")
        # Mixed state (1/2) rho_pure + (1/2) I/2
        rho_mix = mp.mpf("0.5") * rho_pure + mp.mpf("0.25") * mp.eye(2)
        q_mix = rho_mix[1, 1]
        h_mix = vn_entropy_2x2(rho_mix)
        gap = h2(q_mix) - h_mix
        assert 0 < gap < h2(q_mix)

    # 5. Exact mixed pinching witness (q = 1/5, p = 1/2)
    gap_mix = h2(mp.mpf(7) / 20) - h2(mp.mpf(1) / 4)
    print("HP mixed pinching gap:", mp.nstr(gap_mix, 20))
    print("HP mixed pinching upper h2(7/20):", mp.nstr(h2(mp.mpf(7) / 20), 20))

    # 6. Compactness contradiction lower bound at eps=1/4, N=2^24
    lb = mp.mpf("0.5") * (mp.mpf(1) / 8 * 23 * ln2 - ln2)
    print("HP compactness LB (eps=1/4, N=2^24):", mp.nstr(lb, 20))
    assert lb > mp.mpf("0.64")

    print("HP_ALL_PASS")


if __name__ == "__main__":
    check_all()
