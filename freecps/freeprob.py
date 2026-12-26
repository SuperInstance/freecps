"""
freecps.freeprob — free-probability numerics (Iterations 1-2)
===========================================================
ROUTE C (cumulants / power series) — exact moment algebra:
    M(z) = 1 + z M(z) R(z M(z)),   R(w) = sum r_n w^{n-1}
    free additive convolution: cumulants add
    S-transforms: S(z) = (1+z)/z chi(z), chi = psi^{-1}; product laws
                   have S_A * S_B

Phi* estimator for SYMMETRIC laws (support [-h, h], mean 0):
    moments from cumulants (no cancellation), A-functional
        A_j = sum_{k=0}^{j-1} m_k m_{j-1-k}
    Chebyshev starting basis T_n(x/h) -> Gram-Schmidt -> orthonormal q_n,
        Phi*(X) = sum_n A(q_n)^2   (partial sums reveal (non)existence)

Known anchors reproduced by the self-test:
    Phi*(semicircle(v)) = 1/v (exactly, at every order)
    arcsine-centered: A(p) = p(1/2)-p(-1/2)  -> unbounded -> no c.v.
    two-point(+-1): Gram degenerates (atomic) -> no c.v.
    S(MP(lambda)) = 1/(1+lambda z)

One identity of this header was wrong and is corrected in 1.2.0 (it
used to sit in the anchor list above, and no self-test asserted it):
    S(Bernoulli(p))(z) = (1+z)/(p+z) -- only its constant term is 1/p
    The free multiplicative convolution of two Bernoulli laws is NOT a
    Bernoulli law: Bern(p) (x) Bern(q) != Bern(pq).  The self-test
    below prints the two moment vectors side by side.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray


# ======================================================================
# power-series machinery
# ======================================================================
def ser_mul(a: NDArray[np.float64], b: NDArray[np.float64],
            D: int) -> NDArray[np.float64]:
    out = np.zeros(D + 1)
    for i in range(min(len(a), D + 1)):
        hi = min(len(b), D + 1 - i)
        if hi <= 0:
            break
        out[i:i + hi] += a[i] * b[:hi]
    return out


def ser_compose(a: NDArray[np.float64], b: NDArray[np.float64],
                D: int) -> NDArray[np.float64]:
    """a(b(z)) with b[0] = 0 (Horner)."""
    K = min(len(a) - 1, D)
    acc = np.zeros(D + 1)
    acc[0] = a[K]
    for k in range(K - 1, -1, -1):
        acc = ser_mul(b, acc, D)
        acc[0] += a[k]
    return acc


def ser_revert(b: NDArray[np.float64], D: int) -> NDArray[np.float64]:
    """Inverse of b (b[0]=0, b[1]!=0)."""
    if not np.all(np.isfinite(b)):
        raise ValueError("ser_revert: b must contain only finite coefficients")
    if abs(b[0]) > 1e-14 or abs(b[1]) < 1e-14:
        raise ValueError(
            "ser_revert: needs b[0]=0 and b[1]!=0 (S-transforms "
            "require a nonzero first moment)")
    chi = np.zeros(D + 1)
    if D >= 1:
        chi[1] = 1.0 / b[1]
    for n in range(2, D + 1):
        comp = ser_compose(chi, b, D)
        chi[n] = -comp[n] / (b[1] ** n)
    return chi


def moments_from_cumulants(r: Sequence[float] | NDArray[np.float64],
                            D: int) -> NDArray[np.float64]:
    """M(z) = 1 + z M(z) R(z M(z)); r ORDER-indexed (r[n] = r_n)."""
    R = np.zeros(D + 1)
    for n in range(1, min(len(r), D + 2)):
        if n - 1 <= D:
            R[n - 1] = r[n]
    M = np.ones(D + 1)
    if D == 0:
        return M
    zser = np.zeros(D + 1)
    zser[1] = 1.0
    for _ in range(4 * D + 10):
        zM = ser_mul(zser, M, D)
        MR = ser_compose(R, zM, D)
        prod = ser_mul(M, MR, D)
        newM = np.ones(D + 1)
        newM[1:] = prod[:D]
        if np.allclose(newM, M, atol=1e-14, rtol=0):
            return newM
        M = newM
    raise RuntimeError("moments_from_cumulants: fixed-point iteration did not converge")


def cumulants_from_moments(m: Sequence[float] | NDArray[np.float64],
                            D: int) -> NDArray[np.float64]:
    """R from M: R(zM(z)) = (M-1)/(zM); revert w = zM(z). r ORDER-indexed."""
    src = np.asarray(m, dtype=float)
    if src.ndim != 1 or len(src) == 0:
        raise ValueError("m must be a nonempty one-dimensional sequence")
    if not np.isfinite(src[0]) or abs(src[0] - 1.0) > 1e-12:
        raise ValueError("m[0] must equal 1 for a normalized law")
    if D == 0:
        return np.zeros(1)
    M = np.zeros(D + 2)
    M[:min(len(src), D + 2)] = src[:min(len(src), D + 2)]
    num = np.zeros(D + 1)
    for i in range(D + 1):
        num[i] = M[i + 1]
    F = np.zeros(D + 1)
    for i in range(D + 1):
        acc = num[i]
        for j in range(1, i + 1):
            acc -= M[j] * F[i - j]
        F[i] = acc
    zser = np.zeros(D + 1)
    zser[1] = 1.0
    zM = ser_mul(zser, M[:D + 1], D)
    chi = ser_revert(zM, D)
    R = ser_compose(F, chi, D)
    r = np.zeros(D + 1)
    r[1:D + 1] = R[:D]
    return r


def A_functional_monos(m: NDArray[np.float64],
                       D: int) -> NDArray[np.float64]:
    """A_j = sum_{k=0}^{j-1} m_k m_{j-1-k} (A_0 = 0)."""
    A = np.zeros(D + 1)
    for j in range(1, D + 1):
        A[j] = np.dot(m[:j], m[j - 1::-1])
    return A


# ======================================================================
# Phi* estimator for symmetric laws
# ======================================================================
def _shift_mul(a: NDArray[np.float64]) -> NDArray[np.float64]:
    out = np.zeros(len(a) + 1)
    out[1:] = a
    return out


def _inner(p: NDArray[np.float64], q: NDArray[np.float64],
           ms: NDArray[np.float64], D: int) -> float:
    s = 0.0
    for i in range(len(p)):
        if abs(p[i]) < 1e-300:
            continue
        for j in range(len(q)):
            if abs(q[j]) < 1e-300:
                continue
            s += p[i] * q[j] * ms[i + j]
    return s


def chebyshev_phi_star(m: Sequence[float] | NDArray[np.float64],
                       halfwidth: float, D: int,
                       n_init: int | None = None) -> dict[str, Any]:
    """Phi* partial sums for a symmetric law with moments m (m[0]=1).

    Basis: Chebyshev polynomials T_n(x/halfwidth) (well conditioned on the
    support window), Gram-Schmidt w.r.t. the Hankel form, then
    Phi*_d = sum_{n<=d} A(q_n)^2.
    """
    h = float(halfwidth)
    if not np.isfinite(h) or h <= 0.0:
        raise ValueError("halfwidth must be finite and positive")
    if D < 0:
        raise ValueError("D must be nonnegative")
    m = np.asarray(m, dtype=float)
    if m.ndim != 1 or len(m) < 2 * D + 1:
        raise ValueError("m must contain moments m[0] through m[2*D]")
    if not np.all(np.isfinite(m)):
        raise ValueError("m must contain only finite moments")
    if abs(m[0] - 1.0) > 1e-12:
        raise ValueError("m[0] must equal 1 for a normalized law")
    # Chebyshev basis in x (ascending coefficients), support-scaled
    T = [np.zeros(D + 1)]
    T[0][0] = 1.0
    if D >= 1:
        T.append(np.zeros(D + 1))
        T[1][1] = 1.0 / h
    for n in range(2, D + 1):
        t = 2.0 * _shift_mul(T[n - 1])[:D + 1] / h - T[n - 2]
        T.append(t)
    A = A_functional_monos(m, D)
    Q = []
    degenerate = False
    for n in range(D + 1):
        v = T[n].copy()
        for _ in range(2):
            for q in Q:
                v = v - _inner(v, q, m, D) * q
        nrm2 = _inner(v, v, m, D)
        if nrm2 < 1e-13:
            degenerate = True
            break
        Q.append(v / np.sqrt(nrm2))
    partial = np.zeros(len(Q))
    hcoef = np.zeros(len(Q))
    for n, q in enumerate(Q):
        aq = 0.0
        for j in range(1, min(len(q), len(A))):
            aq += q[j] * A[j]
        hcoef[n] = aq
        partial[n] = (partial[n - 1] if n > 0 else 0.0) + aq * aq
    return dict(partial=partial, hcoef=hcoef, Q=Q, degenerate=degenerate,
                D=D, n_ops=len(Q))


def phi_star_estimate(partial, tail: int = 8, rel_tol: float = 1e-2):
    """The E1 tail convention, guarded against a truncated run.

    The convention of E1 reads the 8th-from-last partial sum: the last
    few directions of the Gram-Schmidt are unreliable, so their
    contribution is trimmed as burn-in.

    The convention presupposes that the run reached its plateau.  When
    the orthonormalisation degenerates early -- the law is nearly
    atomic, so the Gram-Schmidt runs out of usable directions -- the
    partial-sum list can be short, and the 8th-from-last entry may
    then sit far BELOW the plateau: for the softened two-point law at
    a budget of 1e-3 it sits on the free Cramer-Rao floor while the
    plateau is two orders of magnitude higher.  Applying the
    convention to such a list returns a number that is wrong by
    orders of magnitude, and it is wrong *silently*.

    This helper therefore checks that the trimmed value and the final
    value agree to within ``rel_tol`` (relative).  When they do, the
    convention is applied and the value is exactly the one the
    unguarded convention would have given.  When they do not, the run
    never reached its plateau inside the trimmed window, so the LAST
    partial sum -- the plateaued estimate -- is returned instead, and
    the second return value says the convention was not applied.

    The threshold is measured, not guessed: over the laws and budgets
    the program exercises, the largest legitimate creep between the
    trimmed and the final partial sum is 1.8e-3 (the softened
    two-point law at a budget of 0.5), while the truncated runs sit
    at a relative distance of about 1.  ``rel_tol = 1e-2`` separates
    the two populations with more than a factor of five on either
    side.

    Parameters
    ----------
    partial : sequence of float
        The partial sums of Phi*, in order.
    tail : int
        The E1 burn-in width: the ``tail``-th partial sum from the
        end is the estimate (8 in E1).
    rel_tol : float
        The relative agreement required between the trimmed value and
        the final value for the convention to be applied.

    Returns
    -------
    (value, tail_convention_applied) : (float, bool)
    """
    partial = np.asarray(partial, dtype=float)
    if partial.size == 0:
        return float("nan"), False
    last = float(partial[-1])
    if partial.size <= tail:
        return last, False
    trimmed = float(partial[-tail])
    if last == 0.0:
        return trimmed, True
    if abs(trimmed - last) / abs(last) > rel_tol:
        return last, False
    return trimmed, True


def h_curve_from_phi(phi: dict[str, Any],
                     xs: Sequence[float] | NDArray[np.float64]
                     ) -> NDArray[np.float64]:
    """Free score function h(x) = sum_n A(q_n) q_n(x)."""
    h = np.zeros_like(np.asarray(xs, dtype=float))
    for n, q in enumerate(phi['Q']):
        val = np.zeros_like(h)
        for k in range(len(q) - 1, -1, -1):
            val = val * xs + q[k]
        h += phi['hcoef'][n] * val
    return h


# ======================================================================
# laws (symmetric ones with analytic support halfwidths)
# ======================================================================
def semicircle_cumulants(v: float, D: int) -> NDArray[np.float64]:
    v = float(v)
    if not np.isfinite(v) or v < 0.0:
        raise ValueError("v must be finite and nonnegative")
    r = np.zeros(D + 1)
    if D >= 2:
        r[2] = v
    return r


def two_point_halfwidth(a: float) -> float:
    return abs(a)


def two_point_moments(a: float, D: int) -> NDArray[np.float64]:
    m = np.zeros(D + 1)
    m[0] = 1.0
    for n in range(2, D + 1, 2):
        m[n] = a ** n
    return m


def arcsine_centered_moments(c: float, D: int) -> NDArray[np.float64]:
    """arcsine on (-c, c): mu_{2n} = C(2n,n) (c^2/4)^n, odd = 0.

    (CENTRAL binomial — NOT Catalan; Catalan gives the semicircle.)
    """
    m = np.zeros(D + 1)
    m[0] = 1.0
    cc = c * c / 4.0
    binom = 1.0
    for k in range(1, D // 2 + 1):
        binom = binom * (4 * k - 2) / k   # C(2k,k) recurrence
        if 2 * k <= D:
            m[2 * k] = binom * cc ** k
    return m


def law_semicircle_moments(v: float, D: int) -> NDArray[np.float64]:
    v = float(v)
    if not np.isfinite(v) or v < 0.0:
        raise ValueError("v must be finite and nonnegative")
    m = np.zeros(D + 1)
    m[0] = 1.0
    c = 1.0
    for k in range(1, D // 2 + 1):
        c = c * (4 * k - 2) / (k + 1)
        if 2 * k <= D:
            m[2 * k] = c * v ** k
    return m


def boxplus_cumulants(*rs: NDArray[np.float64]) -> NDArray[np.float64]:
    D = max(len(r) for r in rs) - 1
    out = np.zeros(D + 1)
    for r in rs:
        out[:len(r)] += r[:len(r)]
    return out


def mp_cumulants(lam: float, D: int,
                alpha: float = 1.0) -> NDArray[np.float64]:
    r = np.zeros(D + 1)
    for n in range(1, D + 1):
        r[n] = lam * alpha ** (n - 1)
    return r


# ======================================================================
# S-transform machinery
# ======================================================================
def S_from_moments(m: Sequence[float] | NDArray[np.float64],
                   D: int) -> NDArray[np.float64]:
    """S-transform of the law with moments m, up to coefficient D.

    The definition used here is S(z) = (1+z)/z * chi(z) with
    chi = psi^{-1} and psi(z) = sum_{n>=1} m_n z^n, so coefficient
    S[k] needs the moments through m[k+1].  Computing S up to D
    therefore needs the moments through m[D+1]: a shorter moment list
    is rejected rather than padded with zeros, which would silently
    return a wrong highest coefficient.
    """
    m = np.asarray(m, dtype=float)
    if m.ndim != 1 or len(m) == 0:
        raise ValueError("m must be a nonempty one-dimensional sequence")
    if not np.isfinite(m[0]) or abs(m[0] - 1.0) > 1e-12:
        raise ValueError("m[0] must equal 1 for a normalized law")
    if len(m) < D + 2:
        raise ValueError(
            f"computing S up to coefficient {D} needs the moments "
            f"through m[{D + 1}], i.e. {D + 2} of them; got {len(m)}")
    psi = np.zeros(D + 2)
    psi[1:D + 2] = m[1:D + 2]
    chi = ser_revert(psi, D + 1)
    S = np.zeros(D + 1)
    for k in range(0, D + 1):
        S[k] = (chi[k + 1] if k + 1 <= D + 1 else 0.0) + chi[k]
    return S


def moments_from_S(S: Sequence[float] | NDArray[np.float64],
                   D: int) -> NDArray[np.float64]:
    inv = np.zeros(D + 2)
    for k in range(D + 2):
        inv[k] = (-1.0) ** k
    zS = np.zeros(D + 2)
    zS[1:D + 2] = S[:D + 1]
    w = ser_mul(zS, inv, D + 1)
    psi = ser_revert(w, D + 1)
    m = np.zeros(D + 1)
    m[0] = 1.0
    m[1:D + 1] = psi[1:D + 1]
    return m


def boxtimes_S(S1: Sequence[float] | NDArray[np.float64],
               S2: Sequence[float] | NDArray[np.float64],
               D: int) -> NDArray[np.float64]:
    """Multiplicative free convolution: S-transforms multiply as POWER SERIES
    (Cauchy product), not elementwise."""
    return ser_mul(np.asarray(S1, dtype=float), np.asarray(S2, dtype=float), D)


# ======================================================================
# Cauchy transforms & Biane subordination (for density curves only)
# ======================================================================
def _sqrt_zbranch(z: complex, c: float) -> complex:
    """sqrt(z^2 - c) with the branch ~ +z at infinity (correct Stieltjes
    boundary values from the upper half plane)."""
    z = complex(z)
    s = np.sqrt(z * z - c + 0j)
    if (np.conj(z) * s).real < 0:
        s = -s
    return s


def G_semicircle(v: float) -> Callable[[complex], complex]:
    v = float(v)
    if not np.isfinite(v) or v < 0.0:
        raise ValueError("v must be finite and nonnegative")
    if v == 0.0:
        return lambda z: 1.0 / complex(z)

    def G(z: complex) -> complex:
        return (complex(z) - _sqrt_zbranch(z, 4.0 * v)) / (2.0 * v)
    return G


def G_two_point(a: float) -> Callable[[complex], complex]:
    def G(z: complex) -> complex:
        return complex(z) / (complex(z) ** 2 - a * a)
    return G


def biane_compose(G_mu: Callable[[complex], complex],
                  w: float) -> Callable[[complex], complex]:
    """G of mu (boxplus) semicircle(w): G(z) = G_mu(z - w G(z))."""
    w = float(w)
    if not np.isfinite(w) or w < 0.0:
        raise ValueError("w must be finite and nonnegative")

    def G(z: complex) -> complex:
        z = complex(z)
        g = G_mu(z)
        for _ in range(800):
            gnew = 0.5 * g + 0.5 * G_mu(z - w * g)
            if not (np.isfinite(gnew.real) and np.isfinite(gnew.imag)):
                raise RuntimeError(
                    "biane_compose: fixed-point iteration produced a "
                    "non-finite value and did not converge")
            if abs(gnew - g) < 1e-15:
                return gnew
            g = gnew
        raise RuntimeError(
            "biane_compose: fixed-point iteration did not converge")
    return G


def density_curve(G: Callable[[complex], complex],
                  xs: NDArray[np.float64],
                  eps: float) -> NDArray[np.float64]:
    eps = float(eps)
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be finite and positive")
    Z = xs + 1j * eps
    GZ = np.array([G(z) for z in Z], dtype=complex)
    return np.maximum(-GZ.imag / np.pi, 0.0)


# ======================================================================
# self-test
# ======================================================================
if __name__ == "__main__":
    print("=== freecps.freeprob self-test ===")
    D = 40

    # 1. semicircle moments = Catalan
    m = moments_from_cumulants(semicircle_cumulants(1.0, D), D)
    cat = [1, 1, 2, 5, 14, 42]
    ok = all(abs(m[2 * k] - cat[k]) < 1e-10 for k in range(6)) and abs(m[3]) < 1e-12
    print("[C] semicircle moments:", "OK" if ok else "FAIL", " m4 =", m[4])

    # 2. MP cumulants round trip
    r_mp = mp_cumulants(0.5, D)
    m_mp = moments_from_cumulants(r_mp, D)
    r_rt = cumulants_from_moments(m_mp, D)
    print("[C] MP(0.5) cumulant round-trip:",
          "OK" if np.allclose(r_rt[1:8], r_mp[1:8], atol=1e-10) else "FAIL",
          " m2 =", round(m_mp[2], 6), "(expect 0.75)")

    # 3. Phi* of semicircle(v) = 1/v exactly at all orders
    for v in (0.5, 1.0, 2.0):
        ph = chebyshev_phi_star(law_semicircle_moments(v, 2 * D),
                                2.0 * np.sqrt(v), D)
        val = ph['partial'][-1]
        print(f"[C] Phi*(semicircle v={v}) = {val:.10f} (exact {1 / v})",
              "OK" if abs(val - 1 / v) < 1e-8 else "FAIL")

    # 4. two-point(+-1): atomic -> Gram degenerates
    ph = chebyshev_phi_star(two_point_moments(1.0, 2 * D), 1.0, D)
    print("[C] two-point law: degenerate =", ph['degenerate'],
          " n_ops =", ph['n_ops'])

    # 5. arcsine centered on (-1/2,1/2): partial sums should GROW
    #    (A(p) = p(1/2)-p(-1/2) is unbounded on L^2).
    #    Exact prediction: A(T_n(2x)) = T_n(1)-T_n(-1) = 1-(-1)^n,
    #    ||T_n(2x)||^2 = 1/2  =>  A(q_n)^2 = 8 for odd n,
    #    so Phi*_d = 8 * #{odd n <= d}  (linear growth 8,16,24,...)
    m_arc = arcsine_centered_moments(0.5, 2 * D)
    ph = chebyshev_phi_star(m_arc, 0.5, D)
    idxs = [i for i in [4, 8, 16, 24, 32] if i < len(ph['partial'])]
    pred = {i: 8 * ((i + 1) // 2) for i in idxs}
    print("[C] arcsine Phi* partials:", np.round(ph['partial'][idxs], 3),
          " prediction:", [pred[i] for i in idxs],
          " var =", round(m_arc[2], 6), "; 1/var =", round(1 / m_arc[2], 3))

    # 6. heat flow two-point(+-1) (boxplus) S(w): finite, monotone in w
    prev = None
    for w in [0.1, 0.25, 0.6, 1.5]:
        r = boxplus_cumulants(
            cumulants_from_moments(two_point_moments(1.0, 34), 34)[:D + 1],
            semicircle_cumulants(w, D))
        mm = moments_from_cumulants(r, 2 * 32)
        ph = chebyshev_phi_star(mm, 1.0 + 2 * np.sqrt(w), 32)
        val = ph['partial'][-1]
        bl = 1 / val - 1 / prev if prev is not None else float('nan')
        print(f"[C] w={w}: Phi* = {val:.5f}  1/Phi*-1/Phi*(prev) = {bl:.4f}"
              f"  (free-Stam prediction >= w-diff)",
              "monotone" if prev is None or val < prev else "UP!!")
        prev = val

    # 7. S-transform anchors (definition: S(z) = (1+z)/z * chi(z),
    #    chi = psi^{-1}, psi = sum_{n>=1} m_n z^n).
    #    (a) mean-1 Marchenko-Pastur (r_n = lam^{n-1}): S = 1/(1+lam z)
    r_m1 = np.zeros(D + 2)
    for n in range(1, D + 2):
        r_m1[n] = 0.5 ** (n - 1)
    m_m1 = moments_from_cumulants(r_m1, D + 1)
    S_m1 = S_from_moments(m_m1, D)
    exp = np.array([(-0.5) ** k for k in range(8)])
    print("[C] S(mean-1 MP, lam=0.5) = 1/(1+0.5z):",
          "OK" if np.allclose(S_m1[:8], exp, atol=1e-10) else "FAIL",
          np.round(S_m1[:4], 6))
    #    (b) round trip: moments -> S -> moments on a two-block law
    m_b = np.zeros(D + 2)
    m_b[0] = 1.0
    for n in range(1, D + 2):
        m_b[n] = 0.5 * 1.0 + 0.5 * 2.5 ** n
    S_b = S_from_moments(m_b, D)
    m_rt = moments_from_S(S_b, D)
    print("[C] S round-trip (two-block law):",
          "OK" if np.allclose(m_rt[:12], m_b[:12], atol=1e-10) else "FAIL")
    #    (c) Bernoulli(p): S = (1+z)/(p+z)  (derived from the definition;
    #        the chi-series has radius p, so evaluate well inside)
    mb = np.ones(D + 2) * 0.5
    mb[0] = 1.0
    S_b = S_from_moments(mb, D)
    zc = np.array([0.0, 0.02, 0.05, 0.1])
    pred = (1 + zc) / (0.5 + zc)
    got = np.array([sum(S_b[k] * zc[i] ** k for k in range(10)) for i in range(4)])
    print("[C] S(Bern 0.5) = (1+z)/(0.5+z):",
          "OK" if np.allclose(got, pred, atol=1e-8) else "FAIL")
    #    (c2) the free multiplicative convolution of two Bernoulli laws
    #         is NOT a Bernoulli law (the corrected 1.2.0 identity):
    #         Bern(p) (x) Bern(q) != Bern(pq).  The moments agree only
    #         in their first order.
    m_p = np.ones(D + 2) * 0.3
    m_p[0] = 1.0
    m_q = np.ones(D + 2) * 0.7
    m_q[0] = 1.0
    m_pq = np.ones(D + 2) * 0.21
    m_pq[0] = 1.0
    m_prod = moments_from_S(
        boxtimes_S(S_from_moments(m_p, D), S_from_moments(m_q, D), D), D)
    print("[C] Bern(0.3) (x) Bern(0.7) is not Bern(0.21):",
          "OK" if not np.allclose(m_prod[1:6], m_pq[1:6], atol=1e-8)
          else "FAIL",
          np.round(m_prod[1:5], 6), "vs", np.round(m_pq[1:5], 6))

    # 8. Biane density: two-point(+-1) boxplus S(0.5): mass + moment check
    #    against cumulant route (low orders, tight analytic window)
    w = 0.5
    hh = 1.0 + 2 * np.sqrt(w)
    xs = np.linspace(-hh, hh, 20001)
    rho = density_curve(biane_compose(G_two_point(1.0), w), xs, 1e-4)
    mass = np.trapezoid(rho, xs)
    m2q = np.trapezoid(xs ** 2 * rho, xs)
    m4q = np.trapezoid(xs ** 4 * rho, xs)
    r = boxplus_cumulants(
        cumulants_from_moments(two_point_moments(1.0, 34), 34)[:D + 1],
        semicircle_cumulants(w, D))
    mC = moments_from_cumulants(r, 6)
    print(f"[Q] 2pt+S({w}) density: mass={mass:.5f}  m2={m2q:.5f} (C: {mC[2]:.5f})"
          f"  m4={m4q:.4f} (C: {mC[4]:.4f})")

    # 9. free compression anchor: mu_MP(lam) (x) Bern(q) = (1-q) d0 + q MP(q*lam)
    #     (q-compression of a Wishart: P G G^T P / M with P of rank qN)
    Dc = 20
    rA = np.zeros(Dc + 2)
    for nn in range(1, Dc + 2):
        rA[nn] = 0.5 ** (nn - 1)
    mA = moments_from_cumulants(rA, Dc + 1)
    mB = np.ones(Dc + 2) * 0.5   # projection, trace 0.5
    mB[0] = 1.0
    S_prod = boxtimes_S(S_from_moments(mA, Dc), S_from_moments(mB, Dc), Dc)
    mP = moments_from_S(S_prod, Dc)
    # ground truth: (1-q) d0 + q * MP(q*lam);  moments m_k = q * nu_k
    q, lam = 0.5, 0.5
    rnu = np.zeros(Dc + 1)
    for nn in range(1, Dc + 1):
        rnu[nn] = (q * lam) ** (nn - 1)
    mnu = moments_from_cumulants(rnu, Dc)
    mtrue = q * mnu
    ok = np.allclose(mP[1:10], mtrue[1:10], rtol=1e-8)
    print("[C] compression anchor MP(0.5)(x)Bern(0.5) = 0.5 MP(0.25)+0.5 d0:",
          "OK" if ok else "FAIL",
          " m1..m4 =", np.round(mP[1:5], 5), " expect ", np.round(mtrue[1:5], 5))

    print("=== done ===")
