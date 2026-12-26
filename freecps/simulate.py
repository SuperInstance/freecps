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

Seeding (1.2.0)
----------------
Every Monte-Carlo entry point takes an explicit ``seed`` (default 0)
and draws from a LOCAL ``numpy.random.Generator``; the global numpy
random state is never read or written.  The same (parameters, seed)
therefore reproduces the same run on the same machine: the draw order
is fixed (for the boxplus trial: the Haar U, then the Haar V, then the
GUE matrix), and every stochastic path is threaded through the same
generator.  Caveat, measured not guessed: the LAST one or two ulp can
move when the BLAS thread count changes (OpenBLAS reduces in a
different order), so bit-identity is guaranteed for a fixed BLAS build
and thread count, not across them.  The ensemble primitives take an
optional generator as well; when one is passed it wins over ``seed``.

Memory and batching (1.2.0)
---------------------------
The Haar conjugation loop was rewritten to avoid the temporaries it
used to make:

* the two-point matrix is ``U diag(d) U^H``; the diagonal matrix is
  never formed, the columns of U are scaled instead (same values, one
  O(N^3) product and one N x N buffer less);
* ``H = A + B`` is accumulated in place, so the sum does not need a
  third N x N buffer;
* the complex matrices are built into pre-allocated complex128
  buffers rather than through a chain of inferred-dtype temporaries;
* the companion Wishart scales in place instead of allocating a second
  M x M matrix.

The trials are processed in chunks: ``chunk_size=1`` (the default)
keeps exactly one trial alive at a time — the memory-lean path — while
``chunk_size=c > 1`` diagonalizes c trials in ONE batched LAPACK
call.  Either way the peak memory is O(chunk_size * N^2) and does not
grow with the number of trials: a large number of trials at a large N
never holds every trial's matrices at once.  The chunked path draws
in the SAME order as the sequential one and was checked to return
bit-identical numbers.

Honest limit of the memory work: the peak of one trial is dominated
by LAPACK's QR workspace INSIDE numpy.linalg.qr (measured: 20.3 MiB
of the 24.3 MiB peak at N=512), so removing temporaries from the loop
does not move that peak much — what it does remove is one N x N
buffer per removed temporary (4 MiB at N=512) and one O(N^3) complex
matrix product per trial.  The companion-Wishart experiment has no QR
and its peak does move: 10.3 -> 8.3 MiB at N=256 (measured).

Backends (1.2.0)
----------------
The dense kernels go through a small backend seam
(``freecps.backend``): ``get_backend("numpy")`` is the default and the
reference, and the accelerated backends are stubs behind the optional
'accel' extra.  A backend that cannot do an operation falls back to
NumPy explicitly (with a warning), never silently.  See
``freecps/backend.py`` for the contract.

Expected accuracy: at N >= 512, trials >= 8 the relative error of
moments 2..6 of the boxplus experiment is well under 3% (measured
~5e-4 at N=512, trials=10).  How that error decays with N is MEASURED
by convergence_sweep, not assumed here: see its docstring for the
numbers and for why the measured slope depends on the trial count.
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass

import numpy as np

from . import freeprob as fp
from .backend import BackendUnsupportedError, current_backend, get_backend

__all__ = [
    "ConvergencePoint",
    "ConvergenceReport",
    "boxplus_moments_mc",
    "convergence_sweep",
    "gue",
    "haar_unitary",
    "mp_moments_mc",
    "spectral_moments",
    "two_point_matrix",
]

#: theory moments with |m| <= this are treated as exact zeros in rel_err
_ZERO_TOL = 1e-12

#: the default seed of every Monte-Carlo entry point
DEFAULT_SEED = 0

#: the error-decay rate a Haar-conjugated finite-N ensemble is
#: EXPECTED to show.  This is a heuristic target, not a theorem this
#: module proves: convergence_sweep MEASURES the slope and reports it.
_EXPECTED_SLOPE = -0.5


def _rel_err(theory, mc, tol=_ZERO_TOL):
    """abs(theory-mc)/abs(theory), guarding vanishing theory values."""
    t = float(theory)
    x = float(mc)
    if abs(t) > tol:
        return abs(t - x) / abs(t)
    return abs(t - x)          # theory ~ 0 (e.g. odd moments): absolute err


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


def _resolve_rng(rng, seed=DEFAULT_SEED):
    """The generator to draw from.

    An explicit ``rng`` wins; otherwise a LOCAL ``numpy.random.Generator``
    seeded with ``seed`` (default 0) is created.  The global numpy random
    state is never touched.
    """
    if rng is not None:
        return rng
    return np.random.default_rng(seed)


def _resolve_backend(backend):
    """The backend to run the kernels on.

    ``None`` means "the process-wide default" (``freecps.backend
    .current_backend()``, i.e. NumPy unless it was changed); a string
    is looked up in the registry; an object is taken as it is.
    """
    if backend is None:
        return current_backend()
    if isinstance(backend, str):
        return get_backend(backend)
    return backend


def _op(backend, name, numpy_fn, *args):
    """Run the backend kernel ``name``, falling back to NumPy explicitly.

    A backend that cannot carry out the operation raises
    ``BackendUnsupportedError``; we then run the NumPy equivalent and
    warn, so that a fallback is visible in the log and never silent.
    """
    method = getattr(backend, name, None)
    if method is None:
        warnings.warn(
            f"backend {getattr(backend, 'name', '?')!r} does not provide "
            f"{name!r}; falling back to NumPy", RuntimeWarning, stacklevel=3)
        return numpy_fn(*args)
    try:
        return method(*args)
    except BackendUnsupportedError as exc:
        warnings.warn(
            f"backend {backend.name!r} cannot do {name!r} ({exc}); "
            f"falling back to NumPy", RuntimeWarning, stacklevel=3)
        return numpy_fn(*[np.asarray(a) for a in args])


def _cplx_raw(shape, rng):
    """iid complex entries with real and imag each N(0, 1), UNSCALED.

    This is the array the Haar construction draws: 1.1.0 used the
    UNSCALED Gaussian there (E|z|^2 = 2).  The Haar QR of a scaled
    matrix is the same distribution but NOT the same bits, so the
    scale factor stays where 1.1.0 put it.

    Built into one pre-allocated complex128 buffer instead of a chain
    of inferred-dtype temporaries: the intermediate complex array of
    ``a + 1j*b`` is gone.
    """
    re = rng.standard_normal(shape)
    im = rng.standard_normal(shape)
    out = np.empty(shape, dtype=np.complex128)
    out.real = re
    out.imag = im
    return out


def _cplx_standard(shape, rng):
    """ iid complex entries, real and imag each N(0, 1/2): E|z|^2 = 1."""
    out = _cplx_raw(shape, rng)
    out *= np.sqrt(0.5)
    return out


# ======================================================================
# ensemble primitives
# ======================================================================
def haar_unitary(N, rng=None, *, seed=DEFAULT_SEED, backend=None):
    """Haar-distributed U(N).

    QR factorization of a complex standard Gaussian (Ginibre) matrix,
    with the standard phase fix Q -> Q * diag(conj(diag(R))/|diag(R)|)
    (Mezzadri's recipe) so the distribution is exactly Haar: numpy's QR
    does not normalize the phases of R's diagonal, and without the fix
    the columns of Q have non-uniform phases.

    ``rng`` is an optional generator; when it is not given, a local
    ``numpy.random.Generator`` seeded with ``seed`` (default 0) is
    used.  ``backend`` selects the QR kernel (default: the NumPy one).
    """
    N = _integer_at_least(N, "N")
    be = _resolve_backend(backend)
    rng = _resolve_rng(rng, seed)
    Z = _cplx_raw((N, N), rng)      # unscaled, as in 1.1.0
    Q, R = _op(be, "qr", np.linalg.qr, Z)
    del Z                                # the QR is done with it
    d = np.diag(np.asarray(R))
    del R
    ph = np.conj(d) / np.abs(d)          # unit phases from R's diagonal
    Q = np.asarray(Q)
    Q *= ph                              # scales column j by ph[j], in place
    return Q


def gue(N, rng=None, variance=1.0, *, seed=DEFAULT_SEED, backend=None):
    """GUE(N) scaled so the empirical spectral law -> semicircle(variance).

    A has iid entries with real and imaginary parts each N(0, 1/2)
    (E|A_ij|^2 = 1); H = (A + A^H)/2; the Wigner scale sqrt(2 v / N)
    makes E[m_2] = v exactly in expectation (unscaled H has E[m_2]=N/2).

    ``rng`` is optional; without it a local generator seeded with
    ``seed`` (default 0) is used.
    """
    N = _integer_at_least(N, "N")
    variance = float(variance)
    if not np.isfinite(variance) or variance < 0.0:
        raise ValueError("variance must be finite and nonnegative")
    _resolve_backend(backend)        # fail fast if the backend is unusable
    rng = _resolve_rng(rng, seed)
    A = _cplx_standard((N, N), rng)
    H = A + A.conj().T
    del A
    H /= 2.0                              # in place: no second N x N buffer
    H *= np.sqrt(2.0 * variance / float(N))
    return H


def two_point_matrix(N, rng=None, a=1.0, *, seed=DEFAULT_SEED, backend=None):
    """U diag(+a,-a,+a,-a,...) U^H with U = haar_unitary.

    Empirical spectral law -> symmetric two-point law on {-a, +a}
    (for odd N the extra +a perturbs moments only by O(1/N)).

    The diagonal matrix is never formed: scaling the columns of U by
    ``d`` gives the same values and saves an N x N buffer and one
    O(N^3) matrix product.
    """
    N = _integer_at_least(N, "N")
    a = float(a)
    if not np.isfinite(a):
        raise ValueError("a must be finite")
    be = _resolve_backend(backend)
    rng = _resolve_rng(rng, seed)
    d = np.full(N, a, dtype=np.float64)
    d[1::2] = -a
    U = haar_unitary(N, rng, backend=be)
    A = _op(be, "matmul", np.matmul, U * d, np.conj(U).T)
    return A


def spectral_moments(H, kmax, *, backend=None):
    """Raw spectral moments m_1..m_kmax of the Hermitian matrix H.

    m_k = (1/N) sum_i lambda_i^k via numpy.linalg.eigvalsh.
    Returns a list of plain floats (length kmax).
    """
    kmax = _integer_at_least(kmax, "kmax", 0)
    H = np.asarray(H)
    if H.ndim != 2 or H.shape[0] != H.shape[1] or H.shape[0] == 0:
        raise ValueError("H must be a non-empty square matrix")
    be = _resolve_backend(backend)
    ev = np.asarray(_op(be, "eigvalsh", np.linalg.eigvalsh, H))
    return [float(np.mean(ev ** k)) for k in range(1, kmax + 1)]


# ======================================================================
# the trials of the boxplus experiment
# ======================================================================
def _moments_of(H, kmax, be):
    """The kmax raw moments of a Hermitian matrix, as a float64 array."""
    ev = np.asarray(_op(be, "eigvalsh", np.linalg.eigvalsh, H))
    return np.array([float(np.mean(ev ** k)) for k in range(1, kmax + 1)],
                    dtype=np.float64)


def _boxplus_trial(N, a, w, kmax, rng, be):
    """The moments of ONE trial of the boxplus experiment.

    Draw order (Haar U, Haar V, then the GUE matrix) is part of the
    seed contract: it is the order the 1.1.0 code used.
    """
    d = np.full(N, a, dtype=np.float64)
    d[1::2] = -a
    U = haar_unitary(N, rng, backend=be)
    # A = U diag(d) U^H, without forming the diagonal matrix.  The
    # scaled copy and the conjugated copy are made first, so that U
    # can go before the matrix product: three N x N buffers instead
    # of four.
    scaled = U * d
    conjT = np.conj(U).T
    del U
    A = _op(be, "matmul", np.matmul, scaled, conjT)
    del scaled, conjT
    V = haar_unitary(N, rng, backend=be)
    G = gue(N, rng, w, backend=be)
    conjT = np.conj(V).T
    prod = _op(be, "matmul", np.matmul, V, G)
    del V, G
    B = _op(be, "matmul", np.matmul, prod, conjT)
    del prod, conjT
    A += B                    # H = A + B, in place: no third N x N buffer
    del B
    return _moments_of(A, kmax, be)


def _boxplus_batch(N, a, w, kmax, count, rng, be):
    """The moments of ``count`` trials, diagonalized in ONE batched call.

    The draws happen trial by trial in the SAME order as the sequential
    path, so the batched path consumes the random stream identically;
    the moments are accumulated in the same order as well.
    """
    d = np.full(N, a, dtype=np.float64)
    d[1::2] = -a
    # The stacks are allocated once: stacking a list of matrices would
    # hold every matrix twice at the moment of the copy.
    left = np.empty((count, N, N), dtype=np.complex128)
    right = np.empty((count, N, N), dtype=np.complex128)
    for i in range(count):
        U = haar_unitary(N, rng, backend=be)
        scaled = U * d
        conjT = np.conj(U).T
        del U
        left[i] = _op(be, "matmul", np.matmul, scaled, conjT)
        del scaled, conjT
        V = haar_unitary(N, rng, backend=be)
        G = gue(N, rng, w, backend=be)
        conjT = np.conj(V).T
        prod = _op(be, "matmul", np.matmul, V, G)
        del V, G
        right[i] = _op(be, "matmul", np.matmul, prod, conjT)
        del prod, conjT
    A = left
    B = right
    A += B
    del B
    ev = np.asarray(_op(be, "eigvalsh", np.linalg.eigvalsh, A))
    return np.array([np.mean(ev ** k, axis=1) for k in range(1, kmax + 1)],
                    dtype=np.float64).T


def _mp_batch(N, M, kmax, count, rng, be):
    """The moments of ``count`` companion-Wishart trials at once.

    Same draw order and same accumulation order as the sequential
    path, so the batched numbers are the sequential numbers.
    """
    stack = np.empty((count, M, M), dtype=np.complex128)
    for i in range(count):
        X = _cplx_standard((N, M), rng)
        W = _op(be, "matmul", np.matmul, np.conj(X).T, X)
        del X
        W /= float(M)          # in place: no second M x M matrix
        stack[i] = W
        del W
    ev = np.asarray(_op(be, "eigvalsh", np.linalg.eigvalsh, stack))
    return np.array([np.mean(ev ** k, axis=1) for k in range(1, kmax + 1)],
                    dtype=np.float64).T


def _boxplus_accumulate(N, a, w, kmax, trials, rng, be, chunk_size):
    """Accumulate the Monte-Carlo moments over ``trials`` trials.

    Returns (acc, seconds).  The peak memory is O(chunk_size * N^2) and
    does not grow with the number of trials.
    """
    acc = np.zeros(kmax, dtype=np.float64)
    start = time.perf_counter()
    done = 0
    while done < trials:
        count = min(chunk_size, trials - done)
        if count == 1:
            acc += _boxplus_trial(N, a, w, kmax, rng, be)
        else:
            batch = _boxplus_batch(N, a, w, kmax, count, rng, be)
            for row in batch:        # the accumulation order of the
                acc += row            # sequential path, kept exactly
        done += count
    return acc, time.perf_counter() - start


# ======================================================================
# experiments (E10: finite-N confirmation)
# ======================================================================
def boxplus_moments_mc(a=1.0, w=0.2, N=512, trials=10, seed=DEFAULT_SEED,
                       kmax=6, *, chunk_size=1, backend=None):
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

    ``seed`` (default 0) selects the local generator; the same
    (parameters, seed) reproduces the same run.  ``chunk_size`` (default
    1) is the number of trials diagonalized in one batched call: 1 keeps
    the smallest possible memory, larger values trade memory for
    speed.  ``backend`` selects the dense kernels (default: NumPy).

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
    chunk_size = _integer_at_least(chunk_size, "chunk_size", 1)
    be = _resolve_backend(backend)
    rng = np.random.default_rng(seed)
    acc, _ = _boxplus_accumulate(N, a, w, kmax, trials, rng, be, chunk_size)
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


def mp_moments_mc(lam=0.5, N=256, trials=8, seed=DEFAULT_SEED, kmax=4, *,
                  chunk_size=1, backend=None):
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

    ``chunk_size`` (default 1) is the number of trials
    diagonalized in one batched call: 1 keeps the smallest possible
    memory, larger values trade memory for speed.  The batched path
    draws in the same order and was checked to return the same numbers.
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
    chunk_size = _integer_at_least(chunk_size, "chunk_size", 1)
    be = _resolve_backend(backend)
    rng = np.random.default_rng(seed)
    acc = np.zeros(kmax, dtype=np.float64)
    done = 0
    while done < trials:
        count = min(chunk_size, trials - done)
        if count == 1:
            X = _cplx_standard((N, M), rng)
            W = _op(be, "matmul", np.matmul, np.conj(X).T, X)
            del X
            W /= float(M)          # in place: no second M x M matrix
            acc += _moments_of(W, kmax, be)
            del W
        else:
            batch = _mp_batch(N, M, kmax, count, rng, be)
            for row in batch:      # the accumulation order of the
                acc += row          # sequential path, kept exactly
        done += count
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
# convergence-rate reporting (multi-N sweep)
# ======================================================================
@dataclass(frozen=True)
class ConvergencePoint:
    """One matrix size of a convergence sweep."""

    N: int
    trials: int
    max_rel_err: float
    rel_err: tuple[float, ...]
    seconds: float
    seconds_per_trial: float

    def to_dict(self) -> dict:
        """A JSON-serializable dict (plain Python types only)."""
        return {"N": int(self.N),
                "trials": int(self.trials),
                "max_rel_err": float(self.max_rel_err),
                "rel_err": [float(e) for e in self.rel_err],
                "seconds": float(self.seconds),
                "seconds_per_trial": float(self.seconds_per_trial)}


@dataclass(frozen=True)
class ConvergenceReport:
    """The measured convergence rate of the boxplus experiment."""

    law: str
    a: float
    w: float
    kmax: int
    trials: int
    seed: int
    points: tuple[ConvergencePoint, ...]
    slope: float
    intercept: float
    r_squared: float
    expected_slope: float
    note: str

    def to_dict(self) -> dict:
        """A JSON-serializable dict (plain Python types only)."""
        return {"law": str(self.law),
                "a": float(self.a),
                "w": float(self.w),
                "kmax": int(self.kmax),
                "trials": int(self.trials),
                "seed": int(self.seed),
                "points": [p.to_dict() for p in self.points],
                "slope": float(self.slope),
                "intercept": float(self.intercept),
                "r_squared": float(self.r_squared),
                "expected_slope": float(self.expected_slope),
                "note": str(self.note)}


def _fit_log_slope(points):
    """Least-squares slope of log(max rel err) against log(N).

    Returns (slope, intercept, r_squared).  Points with a zero error
    carry no logarithm and are left out of the fit.
    """
    usable = [p for p in points if p.max_rel_err > 0.0]
    if len(usable) < 2:
        raise ValueError(
            "the slope needs at least two sizes with a positive error")
    xs = np.array([math.log(p.N) for p in usable], dtype=np.float64)
    ys = np.array([math.log(p.max_rel_err) for p in usable], dtype=np.float64)
    mx = float(xs.mean())
    my = float(ys.mean())
    sxx = float(((xs - mx) ** 2).sum())
    sxy = float(((xs - mx) * (ys - my)).sum())
    slope = sxy / sxx
    intercept = my - slope * mx
    resid = ys - (intercept + slope * xs)
    sst = float(((ys - my) ** 2).sum())
    r_squared = 1.0 if sst == 0.0 else 1.0 - float((resid ** 2).sum()) / sst
    return slope, intercept, r_squared


def convergence_sweep(a=1.0, w=0.2, Ns=(128, 256, 512, 1024), trials=10,
                       seed=DEFAULT_SEED, kmax=6, *, chunk_size=1,
                       backend=None) -> ConvergenceReport:
    """Measure how the Monte-Carlo error of the boxplus experiment decays.

    For every size N in ``Ns`` the experiment is run against the EXACT
    boxplus moments (the same series route as boxplus_moments_mc) and
    the wall-clock time per trial is recorded.  The empirical decay
    rate is then the least-squares slope of log(max relative error)
    against log(N).

    What the slope is, honestly: it is NOT a fixed property of
    the ensemble.  It mixes two effects.  (i) The Monte-Carlo noise
    floor, of order trials^(-1/2), FLATTENS the measured slope when
    the trial count is small: the finite-N error has fallen below the
    noise before the noise has fallen below the error.  (ii) Once the
    noise is averaged away what is left is the deviation of the
    AVERAGED empirical measure from the free limit, which is a
    different (and, for a Haar-conjugated pair, faster) quantity than
    the fluctuation of a single empirical measure.
    ``expected_slope`` (-0.5) is the free-CLT scale of the
    fluctuation of a single Haar-conjugated empirical measure; it is
    a heuristic target, NOT a rate this module proves or asserts.
    Measured on the development machine with Ns = 128..1024, kmax=6,
    seed=0: slope -0.82 with 10 trials (R^2 0.46), -1.07 with 40
    trials (R^2 0.94), -1.94 with 100 trials (R^2 0.99).  Read the
    number that was measured, not the target.

    Each size gets its own generator, spawned from
    ``numpy.random.SeedSequence(seed)``, so the sizes are
    independent of one another and the whole sweep is reproducible
    from ``seed`` alone.

    ``chunk_size`` and ``backend`` are passed through to the
    experiment (see boxplus_moments_mc).
    """
    a = float(a)
    w = float(w)
    if not np.isfinite(w) or w <= 0:
        raise ValueError("w must be finite and positive")
    if not np.isfinite(a) or a == 0:
        raise ValueError("a must be finite and nonzero")
    trials = _integer_at_least(trials, "trials")
    kmax = _integer_at_least(kmax, "kmax", 0)
    chunk_size = _integer_at_least(chunk_size, "chunk_size", 1)
    sizes = [_integer_at_least(n, "N") for n in Ns]
    if not sizes:
        raise ValueError("Ns must not be empty")
    be = _resolve_backend(backend)

    D = 2 * kmax + 4
    r = fp.boxplus_cumulants(
        fp.cumulants_from_moments(fp.two_point_moments(a, D), D),
        fp.semicircle_cumulants(w, D))
    theory = fp.moments_from_cumulants(r, kmax)[1:kmax + 1].tolist()

    children = np.random.SeedSequence(seed).spawn(len(sizes))
    points = []
    for N, child in zip(sizes, children, strict=True):
        rng = np.random.default_rng(child)
        acc, seconds = _boxplus_accumulate(N, a, w, kmax, trials, rng, be,
                                           chunk_size)
        mc = (acc / float(trials)).tolist()
        rel = [_rel_err(t, x) for t, x in zip(theory, mc, strict=True)]
        points.append(ConvergencePoint(
            N=int(N), trials=int(trials),
            max_rel_err=float(max(rel)) if rel else 0.0,
            rel_err=tuple(float(e) for e in rel),
            seconds=float(seconds),
            seconds_per_trial=float(seconds / float(trials))))

    slope, intercept, r_squared = _fit_log_slope(points)
    note = (
        "slope = least-squares fit of log(max relative error) against "
        "log(N). The slope is not a fixed property of the ensemble: it "
        "mixes the Monte-Carlo noise floor (order trials^(-1/2), which "
        "flattens the slope at a small trial count) with the deviation "
        "of the AVERAGED empirical measure from the free limit (what "
        "is left once the noise is averaged away). expected_slope = "
        "-0.5 is the free-CLT scale of the fluctuation of a single "
        "Haar-conjugated empirical measure - a heuristic target, not a "
        "rate this module proves. Measured here with Ns = 128..1024, "
        "kmax=6, seed=0: -0.82 with 10 trials (R^2 0.46), -1.07 with 40 "
        "(R^2 0.94), -1.94 with 100 (R^2 0.99).")
    return ConvergenceReport(
        law="two_point_boxplus", a=a, w=w, kmax=int(kmax),
        trials=int(trials), seed=int(seed), points=tuple(points),
        slope=float(slope), intercept=float(intercept),
        r_squared=float(r_squared), expected_slope=_EXPECTED_SLOPE,
        note=note)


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

    report = convergence_sweep(Ns=(64, 128, 256), trials=4, seed=0, kmax=4)
    print("\nconvergence sweep (two_point(1.0) boxplus S(0.2))")
    print(f"{'N':>6} {'max rel err':>14} {'s/trial':>10}")
    for p in report.points:
        print(f"{p.N:6d} {p.max_rel_err:14.6e} {p.seconds_per_trial:10.4f}")
    print(f"measured slope = {report.slope:.4f} "
          f"(expected ~{report.expected_slope})")
    print("=== done ===")
