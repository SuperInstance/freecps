"""
freecps.freepair — word-basis machinery for FREE PAIRS and the observation
channel (Iteration 2)
============================================================================
Computes, exactly (up to series precision), mixed moments
    tau( word in X, S )
for (X, S) FREE, X with free cumulants rX[n], S a standard semicircle
(r2 = 1), via the non-crossing partition recursion with vanishing mixed
cumulants:

    tau(w[i..j]) = sum over monochrome blocks B = {i = b1 < ... < bk}
                   kappa^color(b1)_k * prod_t tau(w[b_t+1 .. b_{t+1}-1])
                                * tau(w[b_k+1 .. j])

Words in the OBSERVATION pair (X, Y = X + sqrt(w) S) are expanded by
y -> x + sqrt(w) * s (2^#y terms).

Conjugate-variable candidates for the pair (Theorem B of Iteration 2):
    eta_X = h(X) - (Y - X)/w = h(X) - s/sqrt(w)
    eta_Y = (Y - X)/w        = s/sqrt(w)
where h(X) = sum_n A(q_n) q_n(X) is the one-variable conjugate variable.

The verifier checks the DEFINING identities
    tau(eta_i * W(X,Y)) == (tau (x) tau)( d_i W )   for all words W
up to a given degree, where
    (tau (x) tau)(d_i W) = sum_{k: W[k]=i} tau(W[..k-1]) * tau(rev(W[k+1..])).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .freeprob import chebyshev_phi_star, moments_from_cumulants

# rS for a STANDARD semicircle (variance 1): r2 = 1
R_S: dict[int, float] = {2: 1.0}


# ----------------------------------------------------------------------
# free-pair word moments
# ----------------------------------------------------------------------
def tau_word(word: Sequence[str],
             rX: dict[int, float] | Sequence[float] | NDArray[np.float64],
             max_deg: int = 24) -> float:
    """tau(word) for word = tuple of 'x'/'s'; (X, S) free; S standard.

    rX: dict/array of free cumulants of X (rX[n]); mixed cumulants vanish.
    Recursion on the non-crossing block containing the first element.

    Fast paths: pure-'x' / pure-'s' segments use precomputed one-variable
    moments (exponential subset enumeration only occurs on MIXED segments,
    whose length is bounded in all our uses).
    """
    if any(c not in ('x', 's') for c in word):
        raise ValueError("word letters must be 'x' or 's'")
    rX = _as_dict(rX)
    m = len(word)
    if m == 0:
        return 1.0
    # one-variable moments for pure runs (up to full word length)
    D1 = m + 2
    arr = _dict_to_arr(rX, D1)
    mx = moments_from_cumulants(arr, D1)
    ms = _semicircle_moments(D1)
    memo: dict[tuple[int, int], float] = {}

    def tau_seg(i: int, j: int) -> float:
        if j < i:
            return 1.0
        key = (i, j)
        if key in memo:
            return memo[key]
        # fast path: pure segment
        c0 = word[i]
        if all(c == c0 for c in word[i:j + 1]):
            res = mx[j - i + 1] if c0 == 'x' else ms[j - i + 1]
            memo[key] = res
            return res
        c = c0
        rk = rX if c == 'x' else R_S
        total = 0.0
        same = [p for p in range(i + 1, j + 1) if word[p] == c]
        nsub = 1 << len(same)
        for mask in range(nsub):
            block = [i]
            for t in range(len(same)):
                if mask >> t & 1:
                    block.append(same[t])
            k = len(block)
            kap = rk.get(k, 0.0)
            if kap == 0.0:
                continue
            prod = kap
            for t in range(k - 1):
                prod *= tau_seg(block[t] + 1, block[t + 1] - 1)
            prod *= tau_seg(block[-1] + 1, j)
            total += prod
        memo[key] = total
        return total

    return tau_seg(0, m - 1)


def _semicircle_moments(D: int) -> NDArray[np.float64]:
    """moments of the standard semicircle (variance 1)."""
    m = np.zeros(D + 1)
    m[0] = 1.0
    c = 1.0
    for k in range(1, D // 2 + 1):
        c = c * (4 * k - 2) / (k + 1)
        if 2 * k <= D:
            m[2 * k] = c
    return m


def _as_dict(r: dict[int, float] | Sequence[float]
             | NDArray[np.float64]) -> dict[int, float]:
    if isinstance(r, dict):
        return r
    return {n: float(r[n]) for n in range(1, len(r)) if r[n] != 0.0}


# ----------------------------------------------------------------------
# observation-pair words: letters 'x', 'y'  with  Y = X + sqrt(w) S
# ----------------------------------------------------------------------
def expand_xy(word: Sequence[str], w: float
              ) -> Iterator[tuple[float, tuple[str, ...]]]:
    """Yield (coeff, xs-word) over the 2^{#y} expansions of y-letters."""
    if any(c not in ('x', 'y') for c in word):
        raise ValueError("observation word letters must be 'x' or 'y'")
    w = float(w)
    if not np.isfinite(w) or w < 0.0:
        raise ValueError("w must be finite and nonnegative")
    n_y = sum(1 for c in word if c == 'y')
    if n_y == 0:
        yield 1.0, tuple(word)
        return
    idx = [k for k, c in enumerate(word) if c == 'y']
    for mask in range(1 << n_y):
        coeff = 1.0
        out = list(word)
        for t, k in enumerate(idx):
            if mask >> t & 1:
                out[k] = 's'
                coeff *= np.sqrt(w)
            else:
                out[k] = 'x'
        yield coeff, tuple(out)


def tau_word_xy(word_xy: Sequence[str], w: float,
                rX: dict[int, float] | Sequence[float]
                | NDArray[np.float64]) -> float:
    """tau of a word in (X, Y = X + sqrt(w) S)."""
    return sum(c * tau_word(ws, rX) for c, ws in expand_xy(word_xy, w))


# ----------------------------------------------------------------------
# one-variable conjugate variable h(X) as monomial coefficients
# ----------------------------------------------------------------------
def h_monomial_coefficients(
        rX: dict[int, float] | Sequence[float] | NDArray[np.float64],
        halfwidth: float, D: int = 24, DVAL: int = 20,
        h_deg: int | None = None,
) -> tuple[NDArray[np.float64], float, float, dict[str, Any], float]:
    """h(x) = sum_j H[j] x^j from the one-variable Phi* machinery.

    If h_deg is given, H is truncated to degree h_deg; the dropped Phi*
    mass  ||h - h_trunc||^2  is returned as `dropped`.

    Returns (H, phi_star_value, var, ph, dropped)."""
    m = moments_from_cumulants(np.array(_dict_to_arr(rX, 2 * D + 2)),
                               2 * D + 2)
    ph = chebyshev_phi_star(m, halfwidth, D)
    if ph['degenerate']:
        raise ValueError(
            "atomic law has a degenerate Gram matrix and no conjugate variable")
    # Fisher-relative filter: drop basis elements whose squared contribution
    # to Phi* is < 1e-14 of the total (removes numerical noise that would
    # otherwise leave spurious high-degree terms in h and blow up the
    # word-moment recursion).
    total_phi = ph['partial'][-1] if len(ph['partial']) else 1.0

    def _deg(q: NDArray[np.float64]) -> int:
        nz = np.nonzero(q)[0]
        return int(nz[-1]) if len(nz) else 0

    H = np.zeros(D + 1)
    dropped = 0.0
    for n, q in enumerate(ph['Q']):
        aq = ph['hcoef'][n]
        if aq == 0.0 or aq * aq < 1e-14 * total_phi:
            continue
        if h_deg is not None and _deg(q) > h_deg:
            dropped += aq * aq        # true tail mass, projected out
            continue
        for j in range(len(q)):
            H[j] += aq * q[j]
    scale = np.max(np.abs(H)) if len(H) else 0.0
    if scale > 0.0:
        H[np.abs(H) < 1e-12 * scale] = 0.0
    val = ph['partial'][DVAL] if len(ph['partial']) > DVAL else ph['partial'][-1]
    var = m[2] - m[1] ** 2
    return H, val, var, ph, dropped


def _dict_to_arr(r: dict[int, float] | Sequence[float]
                 | NDArray[np.float64], D: int) -> NDArray[np.float64]:
    if not isinstance(r, dict):
        r = {n: float(r[n]) for n in range(len(r)) if r[n] != 0.0}
    arr = np.zeros(D + 1)
    for n, v in r.items():
        if n <= D:
            arr[n] = v
    return arr


def tau_h_times_word(H: NDArray[np.float64], word_xs: Sequence[str],
                     rX: dict[int, float] | Sequence[float]
                     | NDArray[np.float64]) -> float:
    """tau( h(X) * word ) with h(X)=sum_j H[j] x^j, word over {x,s}."""
    total = 0.0
    for j in range(len(H)):
        if H[j] != 0.0:
            total += H[j] * tau_word(('x',) * j + tuple(word_xs), rX)
    return total
# ----------------------------------------------------------------------
# the (tau (x) tau)( d_i W ) functional on (x,y)-words
# ----------------------------------------------------------------------
def A_pair(word_xy: Sequence[str], w: float,
           rX: dict[int, float] | Sequence[float] | NDArray[np.float64],
           letter: str) -> float:
    """(tau (x) tau)( d_letter W ) for W a word in (x, y).

    d_i W = sum_{k: W[k]=i}  W[..k-1] (x) reverse(W[k+1..])
    =>  value = sum_k tau(W[..k-1]) * tau(reversed(W[k+1..]))
    where the taus are (X,Y)-moments.
    """
    if letter not in ('x', 'y'):
        raise ValueError("letter must be 'x' or 'y'")
    m = len(word_xy)
    total = 0.0
    for k in range(m):
        if word_xy[k] != letter:
            continue
        left = word_xy[:k]
        right = tuple(reversed(word_xy[k + 1:]))
        total += (tau_word_xy(left, w, rX)
                  * tau_word_xy(right, w, rX))
    return total


# ----------------------------------------------------------------------
# Theorem B verifier
# ----------------------------------------------------------------------
def verify_observation_theorem(
        rX: dict[int, float] | Sequence[float] | NDArray[np.float64],
        halfwidth: float, w: float, max_deg: int = 6, D: int = 24,
        h_deg: int | None = None) -> dict[str, Any]:
    """Check for all words W in (x,y) with 1 <= #x, #y, |W| <= max_deg:

        tau(eta_X * W)  ==  A_pair(W, 'x')
        tau(eta_Y * W)  ==  A_pair(W, 'y')
    with eta_X = h(X) - s/sqrt(w), eta_Y = s/sqrt(w).

    h_deg truncates the polynomial h (None = full degree D; the dropped
    Phi* mass is reported, and pair residuals are then expected at the
    level of the one-variable truncation).

    Returns dict with max residuals and Phi* checks.
    """
    w = float(w)
    if not np.isfinite(w) or w <= 0.0:
        raise ValueError("w must be finite and positive")
    H, phi_star_X, var, _ph, dropped = h_monomial_coefficients(
        rX, halfwidth, D=D, h_deg=h_deg)
    Hn = np.array(H)
    sw = np.sqrt(w)
    words = []
    for mlen in range(2, max_deg + 1):
        for bits in range(1 << mlen):
            word = tuple('x' if bits >> t & 1 else 'y'
                         for t in range(mlen))
            if 'x' in word and 'y' in word:
                words.append(word)
    resX, resY = 0.0, 0.0
    worst = None
    for word in words:
        lhsX = sum(c * (tau_h_times_word(Hn, ws, rX)
                        - tau_word(('s', *ws), rX) / sw)
                   for c, ws in expand_xy(word, w))
        lhsY = sum(c * tau_word(('s', *ws), rX) / sw
                   for c, ws in expand_xy(word, w))
        rhsX = A_pair(word, w, rX, 'x')
        rhsY = A_pair(word, w, rX, 'y')
        dX, dY = abs(lhsX - rhsX), abs(lhsY - rhsY)
        if max(dX, dY) > max(resX, resY):
            worst = (''.join(word), dX, dY)
        resX = max(resX, dX)
        resY = max(resY, dY)

    # Phi* of the pair:  ||eta_X||^2 + ||eta_Y||^2
    tau_h2 = sum(Hn[i] * Hn[j] * tau_word(('x',) * (i + j), rX)
                 for i in range(len(Hn)) for j in range(len(Hn))
                 if Hn[i] != 0 and Hn[j] != 0)
    tau_hs = tau_h_times_word(Hn, ('s',), rX)
    tau_etaX2 = tau_h2 - 2 * tau_hs / sw + 1.0 / w
    tau_etaY2 = 1.0 / w
    phi_pair_formula = phi_star_X + 2.0 / w
    return dict(resX=resX, resY=resY, worst=worst, n_words=len(words),
                phi_star_X=phi_star_X, var=var, dropped=dropped,
                tau_hs=tau_hs,
                tau_etaX2=tau_etaX2, tau_etaY2=tau_etaY2,
                phi_pair_direct=tau_etaX2 + tau_etaY2,
                phi_pair_formula=phi_pair_formula)


# ----------------------------------------------------------------------
# self-test
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("=== freecps.freepair self-test ===")
    D = 24

    # 1. semicircle X = S(0.5): free pair (X, S) with S standard.
    #    Moments of x/s words must match free Wick for the free pair.
    rX = {2: 0.5}          # semicircle variance 0.5
    # tau(x^2) = 0.5 ; tau(s^2) = 1 ; tau(xs) = 0 ; tau(x s x s) = ?
    print("tau(xx)      =", tau_word(('x', 'x'), rX), "(expect 0.5)")
    print("tau(ss)      =", tau_word(('s', 's'), rX), "(expect 1.0)")
    print("tau(xs)      =", tau_word(('x', 's'), rX), "(expect 0)")
    # tau(x s x s): alternating free centered: 0
    print("tau(xsxs)    =", tau_word(('x', 's', 'x', 's'), rX), "(expect 0)")
    # tau(x x s s): = tau(x^2) tau(s^2) = 0.5
    print("tau(xxss)    =", tau_word(('x', 'x', 's', 's'), rX), "(expect 0.5)")
    # tau(s x s x s^2 ... ) sandwich: tau(s x^2 s) = tau(x^2)tau(s^2)
    print("tau(sxxs)    =", tau_word(('s', 'x', 'x', 's'), rX),
          "(expect 0.5)")

    # 2. observation pair anchor: X = S(0.5), h(X) = X/0.5 = 2X (exact,
    #    degree 1 -> fast).  Residuals must be at machine precision.
    for w in (0.25, 0.6, 1.5):
        out = verify_observation_theorem(rX, 2 * np.sqrt(0.5), w,
                                         max_deg=6, D=D, h_deg=None)
        print(f"w={w}: resX={out['resX']:.2e} resY={out['resY']:.2e} "
              f"n_words={out['n_words']} | Phi*(X)={out['phi_star_X']:.6f} "
              f"(exact 2.0) | pair direct={out['phi_pair_direct']:.6f} "
              f"formula={out['phi_pair_formula']:.6f} "
              f"tau(hs)={out['tau_hs']:.2e}")

    # 3. joint (X,Y) moment cross-check for the free Gaussian case:
    #    tau(y^2) must equal Var(Y) = 0.5 + w
    for w in (0.6,):
        t_y2 = tau_word_xy(('y', 'y'), w, rX)
        print(f"tau(y^2) = {t_y2:.6f} (expect {0.5 + w})")
        # tau(x y) = Var(X) = 0.5
        t_xy = tau_word_xy(('x', 'y'), w, rX)
        print(f"tau(xy)  = {t_xy:.6f} (expect 0.5)")
        # regression coefficients: E[X|Y] = c Y with c = 0.5/(0.5+w)
        c = 0.5 / (0.5 + w)
        # check tau((X - cY) Y^k) = 0 for k = 1,2,3
        for k in (1, 2, 3):
            lhs = (tau_word_xy(('x',) + ('y',) * k, w, rX)
                   - c * tau_word_xy(('y',) * (k + 1), w, rX))
            print(f"  tau((X-cY)Y^{k}) = {lhs:.2e} (expect 0)")

    print("=== done ===")
