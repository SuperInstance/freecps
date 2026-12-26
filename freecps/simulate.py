"""simulate.py — finite-N random-matrix simulation layer (E10).

Free-probability predictions are asymptotic statements about large random
matrices.  This module is the Monte-Carlo counterpart of the exact
power-series algebra in ``freecps.freeprob``: it samples finite-N
Hermitian ensembles and compares their empirical spectral moments with
the free-probabilistic prediction (Route C), giving a completely
independent computational route.

Why the cross-check must work
-----------------------------
Independent Haar-conjugated ensembles are asymptotically free (N -> inf,
Voiculescu): if
    A = U D U^H        (U Haar, D deterministic, law mu)
    B = V G V^H        (V an INDEPENDENT Haar unitary, law nu)
with U, V independent, then almost surely the empirical spectral moments
(1/N) tr (A+B)^k converge to the moments of the free additive
convolution mu boxplus nu.  Sampling A + B at finite N therefore
confirms the boxplus prediction (cumulants add) with a route that
shares no code and no mathematics with the series machinery:
random sampling + numpy eigenvalues vs. exact formal power series.
This is the second route required by the program's two-route rule
(charter S3), and it upgrades boxplus-based claims from
"series-consistent" to "verified" in the sense of R1.

Conventions (pitfalls encoded here on purpose)
----------------------------------------------
* gue(N, rng, variance): A has iid entries with real and imaginary parts
  each N(0, 1/2) (so E|A_ij|^2 = 1), H = (A + A^H)/2, then scaled by
  sqrt(2*variance/N) so that E[m_2] -> variance, i.e. the empirical law
  -> semicircle(variance).
* Marchenko-Pastur: the freecps convention mp_cumulants(lam) with
  r_n = lam (mean m_1 = lam, atom (1-lam) d_0) is realized by the
  (1/M)-normalized COMPANION Wishart  W = (1/M) X^H X  (M x M, X: N x M
  complex with E|x_ij|^2 = 1, M = round(N/lam)); equivalently the M x M
  Gram matrix (1/M) X~ X~^H of the M x N data matrix X~.  The N x N
  sample covariance (1/M) X X^H instead converges to the MEAN-1 MP law
  (moments 1, 1+lam, 1+3lam+lam^2, ...), which matches mp_cumulants(lam)
  only at m_1 and must NOT be used with that theory.
* rel_err guards vanishing theory moments (odd moments of symmetric
  laws are exactly 0): when |theory| <= 1e-12 the ABSOLUTE error is
  reported instead of a division by ~0.
* Determinism: every experiment creates rng =
  np.random.default_rng(seed) exactly once and threads it through all
  draws; the global numpy random state is never touched, so same seed
  -> bit-identical output.
* JSON-serializability: experiment dicts contain only str / plain
  Python float / list of plain Python float (numpy scalars are
  converted with float()/.tolist()).

Expected accuracy: Haar freeness error is O(1/N); at N >= 512,
trials >= 8 the relative error of moments 2..6 of the boxplus experiment
is well under 3% (measured ~5e-4 at N=512, trials=10).
"""

from __future__ import annotations

import numpy as np

from . import freeprob as fp

__all__ = [
    "boxplus_moments_mc",
    "gue",
    "haar_unitary",
    "mp_moments_mc",
    "spectral_moments",
    "two_point_matrix",
]

#: theory moments with |m| <= this are treated as exact zeros in rel_err
_ZERO_TOL = 1e-12


def _rel_err(theory, mc, tol=_ZERO_TOL):
    """abs(theory-mc)/abs(theory), guarding vanishing theory values."""
    t = float(theory)
    x = float(mc)
    if abs(t) > tol:
        return abs(t - x) / abs(t)
    return abs(t - x)          # theory ~ 0 (e.g. odd moments): absolute err


def _cplx_standard(shape, rng):
    """ iid complex entries, real and imag each N(0, 1/2): E|z|^2 = 1."""
    return ((rng.standard_normal(shape)
             + 1j * rng.standard_normal(shape)) * np.sqrt(0.5))


def _integer_at_least(value, name, minimum=1):
    """Return an exact integer at least ``minimum``, or raise ValueError."""
    try:
        result = int(value)
        if result != value:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be an integer >= {minimum}") from None
    if result < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return result


# ======================================================================
# ensemble primitives
# ======================================================================
def haar_unitary(N, rng):
    """Haar-distributed U(N).

    QR factorization of a complex standard Gaussian (Ginibre) matrix,
    with the standard phase fix Q -> Q * diag(conj(diag(R))/|diag(R)|)
    (Mezzadri's recipe) so the distribution is exactly Haar: numpy's QR
    does not normalize the phases of R's diagonal, and without the fix
    the columns of Q have non-uniform phases.
    """
    N = _integer_at_least(N, "N")
    Z = (rng.standard_normal((N, N))
         + 1j * rng.standard_normal((N, N)))
    Q, R = np.linalg.qr(Z)
    d = np.diag(R)
    ph = np.conj(d) / np.abs(d)          # unit phases from R's diagonal
    return Q * ph                        # scales column j by ph[j]


def gue(N, rng, variance=1.0):
    """GUE(N) scaled so the empirical spectral law -> semicircle(variance).

    A has iid entries with real and imag parts each N(0, 1/2)
    (E|A_ij|^2 = 1); H = (A + A^H)/2; the Wigner scale sqrt(2 v / N)
    makes E[m_2] = v exactly in expectation (unscaled H has E[m_2]=N/2).
    """
    N = _integer_at_least(N, "N")
    variance = float(variance)
    if not np.isfinite(variance) or variance < 0.0:
        raise ValueError("variance must be finite and nonnegative")
    A = _cplx_standard((N, N), rng)
    H = (A + A.conj().T) / 2.0
    return H * np.sqrt(2.0 * variance / float(N))


def two_point_matrix(N, rng, a=1.0):
    """U diag(+a,-a,+a,-a,...) U^H with U = haar_unitary.

    Empirical spectral law -> symmetric two-point law on {-a, +a}
    (for odd N the extra +a perturbs moments only by O(1/N)).
    """
    N = _integer_at_least(N, "N")
    a = float(a)
    if not np.isfinite(a):
        raise ValueError("a must be finite")
    d = np.full(N, a)
    d[1::2] = -a
    U = haar_unitary(N, rng)
    return U @ np.diag(d) @ U.conj().T


def spectral_moments(H, kmax):
    """Raw spectral moments m_1..m_kmax of the Hermitian matrix H.

    m_k = (1/N) sum_i lambda_i^k via numpy.linalg.eigvalsh.
    Returns a list of plain floats (length kmax).
    """
    kmax = _integer_at_least(kmax, "kmax", 0)
    H = np.asarray(H)
    if H.ndim != 2 or H.shape[0] != H.shape[1] or H.shape[0] == 0:
        raise ValueError("H must be a non-empty square matrix")
    ev = np.linalg.eigvalsh(H)
    return [float(np.mean(ev ** k)) for k in range(1, kmax + 1)]


# ======================================================================
# experiments (E10: finite-N confirmation)
# ======================================================================
def boxplus_moments_mc(a=1.0, w=0.2, N=512, trials=10, seed=0, kmax=6):
    """THE main experiment: two-point(a) boxplus semicircle(w) at finite N.

    Each trial draws A = U diag(+-a) U^H (two_point_matrix, Haar U) and
    B = V gue(N, w) V^H with an INDEPENDENT Haar V, forms H = A + B and
    records its spectral moments; 'mc' averages over trials.  By
    asymptotic freeness of independently Haar-conjugated ensembles the
    mc moments converge (N -> inf) to the boxplus prediction computed
    by the exact series route:
        r = boxplus_cumulants(
                cumulants_from_moments(two_point_moments(a, 2*kmax+4),
                                      2*kmax+4),
                semicircle_cumulants(w, 2*kmax+4))
        theory = moments_from_cumulants(r, kmax)
    (the even headroom 2*kmax+4 keeps the series conversion exact: all
    odd moments of the symmetric two-point law vanish, so the trailing
    zero the conversion assumes is genuinely correct).

    Returns a JSON-serializable dict (all numbers plain floats):
        {'law': 'two_point_boxplus', 'a', 'w', 'N', 'trials', 'kmax',
         'theory': [m_1..m_kmax], 'mc': [m_1..m_kmax],
         'rel_err': [per moment], 'max_rel_err': float}
    """
    a = float(a)
    w = float(w)
    N = _integer_at_least(N, "N")
    trials = _integer_at_least(trials, "trials")
    kmax = _integer_at_least(kmax, "kmax", 0)
    if not np.isfinite(w) or w <= 0:
        raise ValueError("w must be finite and positive")
    if not np.isfinite(a) or a == 0:
        raise ValueError("a must be finite and nonzero")
    rng = np.random.default_rng(seed)
    acc = np.zeros(kmax)
    for _ in range(trials):
        A = two_point_matrix(N, rng, a)          # Haar-conjugated by U
        V = haar_unitary(N, rng)                  # INDEPENDENT Haar
        B = V @ gue(N, rng, w) @ V.conj().T
        acc += np.asarray(spectral_moments(A + B, kmax))
    mc = (acc / float(trials)).tolist()

    D = 2 * kmax + 4
    r = fp.boxplus_cumulants(
        fp.cumulants_from_moments(fp.two_point_moments(a, D), D),
        fp.semicircle_cumulants(w, D))
    theory = fp.moments_from_cumulants(r, kmax)[1:kmax + 1].tolist()

    rel = [_rel_err(t, x) for t, x in zip(theory, mc, strict=True)]
    return {"law": "two_point_boxplus",
            "a": a, "w": w,
            "N": float(N), "trials": float(trials), "kmax": float(kmax),
            "theory": theory, "mc": mc, "rel_err": rel,
            "max_rel_err": float(max(rel)) if rel else 0.0}


def mp_moments_mc(lam=0.5, N=256, trials=8, seed=0, kmax=4):
    """Wishart cross-check of the freecps Marchenko-Pastur convention.

    X is an N x M complex Gaussian (real and imag each N(0, 1/2),
    E|x|^2 = 1) with M = round(N/lam), and W = (1/M) X^H X is the M x M
    companion Wishart: its empirical spectral law converges to the
    freecps MP law (mp_cumulants(lam): r_n = lam, mean m_1 = lam, atom
    (1-lam) d_0).  NB: the N x N sample covariance (1/M) X X^H realizes
    the MEAN-1 convention instead and would disagree with the theory
    beyond m_1 (see module docstring).

    theory = moments_from_cumulants(mp_cumulants(lam, 2*kmax+4), kmax).

    Same dict shape as boxplus_moments_mc, with 'law':
    'marchenko_pastur' and parameter key 'lam'.
    """
    lam = float(lam)
    N = _integer_at_least(N, "N")
    trials = _integer_at_least(trials, "trials")
    kmax = _integer_at_least(kmax, "kmax", 0)
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError("lam must be finite and positive")
    try:
        M = round(float(N) / lam)
    except (OverflowError, ValueError):
        raise ValueError("N / lam must be finite") from None
    if M < 1:
        raise ValueError("M = round(N / lam) must be at least 1")
    rng = np.random.default_rng(seed)
    acc = np.zeros(kmax)
    for _ in range(trials):
        X = _cplx_standard((N, M), rng)
        W = X.conj().T @ X / float(M)      # M x M companion Wishart
        acc += np.asarray(spectral_moments(W, kmax))
    mc = (acc / float(trials)).tolist()

    D = 2 * kmax + 4
    r = fp.mp_cumulants(lam, D)
    theory = fp.moments_from_cumulants(r, kmax)[1:kmax + 1].tolist()

    rel = [_rel_err(t, x) for t, x in zip(theory, mc, strict=True)]
    return {"law": "marchenko_pastur",
            "lam": lam,
            "N": float(N), "trials": float(trials), "kmax": float(kmax),
            "theory": theory, "mc": mc, "rel_err": rel,
            "max_rel_err": float(max(rel)) if rel else 0.0}


# ======================================================================
# self-demo
# ======================================================================
if __name__ == "__main__":
    print("=== simulate.py finite-N demo ===")
    out = boxplus_moments_mc(a=1.0, w=0.2, N=512, trials=10, seed=0, kmax=6)
    print(f"two_point(1.0) boxplus S(0.2), N={out['N']:.0f}, "
          f"trials={out['trials']:.0f}")
    print(f"{'k':>2} {'theory':>14} {'mc':>14} {'rel_err':>10}")
    for k, (t, x, e) in enumerate(zip(out["theory"], out["mc"],
                                      out["rel_err"], strict=True), start=1):
        print(f"{k:2d} {t:14.6f} {x:14.6f} {e:10.6f}")
    print(f"max rel err = {out['max_rel_err']:.6f}")

    out = mp_moments_mc(lam=0.5, N=256, trials=8, seed=0, kmax=4)
    print(f"\nMarchenko-Pastur lam=0.5 (companion Wishart), "
          f"N={out['N']:.0f}, M={round(256 / 0.5)}, "
          f"trials={out['trials']:.0f}")
    print(f"{'k':>2} {'theory':>14} {'mc':>14} {'rel_err':>10}")
    for k, (t, x, e) in enumerate(zip(out["theory"], out["mc"],
                                      out["rel_err"], strict=True), start=1):
        print(f"{k:2d} {t:14.6f} {x:14.6f} {e:10.6f}")
    print(f"max rel err = {out['max_rel_err']:.6f}")
    print("=== done ===")
