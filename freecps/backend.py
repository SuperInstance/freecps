"""backend.py — the optional array-backend seam of the Monte-Carlo layer.

Why this module exists
----------------------
The Monte-Carlo layer in ``freecps.simulate`` is written against plain
NumPy.  Two dense kernels dominate its cost: the Haar QR and the
Hermitian eigensolve.  A GPU or a JIT runtime could in principle carry
them, but those two kernels also carry the *numerical contract*: the
Haar phase fix and the LAPACK eigensolver decide the digits.  This
module fixes the seam — a very small protocol, a NumPy implementation,
and explicit failure modes — so that an accelerated backend can be
added later without touching the experiments.

The contract (1.2.0)
--------------------
* ``numpy`` is the default and is the ONLY implementation whose
  numbers are validated in this release.  Through it every result is
  bit-identical to the plain-NumPy code path of 1.1.0.
* The accelerated backends (``jax``, ``cupy``) are STUBS.  They are
  imported lazily — never at package import time — and they raise a
  clear, actionable error when the optional package is missing:
  "install the 'accel' extra".
* A backend that cannot carry out an operation raises
  ``BackendUnsupportedError``; ``freecps.simulate`` catches that and
  falls back to NumPy EXPLICITLY (with a warning), never silently.
* Randomness is deliberately NOT part of this interface.  The seed
  contract lives in ``freecps.simulate`` and always uses a local
  ``numpy.random.Generator``, so no backend can change the numbers a
  seed produces.

Honest limits
-------------
The stubs exist to settle the interface and the failure modes, not to
deliver a speed-up: no accelerated kernel is implemented yet, and
freecps does not claim one.  The NumPy path is the reference.
"""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = [
    "ArrayBackend",
    "BackendError",
    "BackendUnavailableError",
    "BackendUnsupportedError",
    "NumpyBackend",
    "available_backends",
    "current_backend",
    "get_backend",
    "register_backend",
    "reset_backend",
    "set_backend",
]


# ======================================================================
# errors
# ======================================================================
class BackendError(RuntimeError):
    """Base class for every backend problem."""


class BackendUnavailableError(BackendError):
    """The optional package behind an accelerated backend is missing.

    The message names the extra to install; the error is raised when
    the backend is REQUESTED, never at package import time.
    """


class BackendUnsupportedError(BackendError):
    """The backend cannot carry out the requested operation.

    The Monte-Carlo layer catches this and falls back to NumPy, saying
    so in a warning: a fallback is never silent.
    """


# ======================================================================
# the protocol
# ======================================================================
@runtime_checkable
class ArrayBackend(Protocol):
    """The (small) surface the Monte-Carlo layer needs from a backend.

    Deliberately tiny: the three dense kernels the layer spends its
    time in, plus the array constructor.  Everything else — the random
    draws, the elementwise bookkeeping, the Haar phase fix — stays in
    NumPy, so that the digits of a seeded run do not depend on which
    backend is installed.

    Implementations must raise ``BackendUnsupportedError`` (not
    ``NotImplementedError``) for an operation they cannot honour.
    """

    name: str

    def asarray(self, x: Any, dtype: Any = None) -> Any:
        """Return ``x`` as an array of the backend's kind."""

    def matmul(self, a: Any, b: Any) -> Any:
        """Matrix product ``a @ b``."""

    def qr(self, a: Any) -> tuple[Any, Any]:
        """QR factorization of a square matrix, as (Q, R)."""

    def eigvalsh(self, a: Any) -> Any:
        """Eigenvalues of a Hermitian matrix, in ascending order."""


# ======================================================================
# the NumPy backend (default, reference)
# ======================================================================
class NumpyBackend:
    """The reference backend: plain NumPy, float64 / complex128.

    Every operation is a thin wrapper over the corresponding NumPy
    call, so results through this backend are bit-identical to the
    plain-NumPy code path.
    """

    name = "numpy"

    def asarray(self, x: Any, dtype: Any = None) -> Any:
        return np.asarray(x, dtype=dtype)

    def matmul(self, a: Any, b: Any) -> Any:
        return np.matmul(a, b)

    def qr(self, a: Any) -> tuple[Any, Any]:
        return np.linalg.qr(a)

    def eigvalsh(self, a: Any) -> Any:
        return np.linalg.eigvalsh(a)


# ======================================================================
# the optional accelerated stubs
# ======================================================================
class _StubBackend:
    """Common base of the optional accelerated stubs.

    The optional package is imported lazily (on the first request for
    the backend), so importing ``freecps`` never pulls in JAX or CuPy.
    When the package is missing the backend raises
    ``BackendUnavailableError`` with the extra to install; when it IS
    present the operations still raise ``BackendUnsupportedError``,
    because no accelerated kernel is implemented yet — the
    Monte-Carlo layer then falls back to NumPy, explicitly.
    """

    name = "stub"
    package = ""
    extra = "accel"

    def __init__(self) -> None:
        self._module = self._import_optional()

    def _import_optional(self) -> Any:
        try:
            return importlib.import_module(self.package)
        except ImportError as exc:
            raise BackendUnavailableError(
                f"the {self.name!r} backend needs the optional package "
                f"{self.package!r}, which is not installed: install the "
                f"{self.extra!r} extra (pip install "
                f"'freecps[{self.extra}]') or pip install "
                f"{self.package}") from exc

    def _unsupported(self, op: str) -> BackendUnsupportedError:
        return BackendUnsupportedError(
            f"the {self.name!r} backend is a stub in freecps 1.2.0: {op} "
            f"is not implemented yet; the Monte-Carlo layer falls back to "
            f"NumPy for it")

    def asarray(self, x: Any, dtype: Any = None) -> Any:
        raise self._unsupported("asarray")

    def matmul(self, a: Any, b: Any) -> Any:
        raise self._unsupported("matmul")

    def qr(self, a: Any) -> tuple[Any, Any]:
        raise self._unsupported("qr")

    def eigvalsh(self, a: Any) -> Any:
        raise self._unsupported("eigvalsh")


class JaxBackend(_StubBackend):
    """Stub for the JAX backend (optional 'accel' extra)."""

    name = "jax"
    package = "jax"


class CupyBackend(_StubBackend):
    """Stub for the CuPy backend (optional 'accel-cuda' extra).

    CuPy needs a CUDA-capable platform, so it has its own extra:
    ``pip install 'freecps[accel-cuda]'``.
    """

    name = "cupy"
    package = "cupy"
    extra = "accel-cuda"


# ======================================================================
# registry
# ======================================================================
#: name -> factory
_FACTORIES: dict[str, Any] = {
    "numpy": NumpyBackend,
    "jax": JaxBackend,
    "cupy": CupyBackend,
}

#: name -> instance (built on first request)
_INSTANCES: dict[str, ArrayBackend] = {}

#: name -> the optional package that has to be installed for it
_OPTIONAL_PACKAGES: dict[str, str] = {
    "jax": "jax",
    "cupy": "cupy",
}

#: the process-wide default backend
_CURRENT: ArrayBackend | None = None


def register_backend(name: str, factory: Any) -> None:
    """Register a backend factory under ``name``.

    ``factory`` is called with no arguments and must return an object
    satisfying ``ArrayBackend``.  Registering a name twice replaces
    the factory.
    """
    key = str(name).strip().lower()
    if not key:
        raise ValueError("backend name must not be empty")
    _FACTORIES[key] = factory
    _INSTANCES.pop(key, None)


def get_backend(name: str = "numpy") -> ArrayBackend:
    """Return the backend registered under ``name`` (built on demand).

    Raises ``KeyError`` for an unknown name and
    ``BackendUnavailableError`` when the optional package behind an
    accelerated backend is not installed.
    """
    key = str(name).strip().lower()
    if key not in _FACTORIES:
        raise KeyError(
            f"unknown backend {name!r}; registered backends: "
            f"{', '.join(sorted(_FACTORIES))}")
    if key not in _INSTANCES:
        _INSTANCES[key] = _FACTORIES[key]()
    return _INSTANCES[key]


def set_backend(name: Any) -> ArrayBackend:
    """Install ``name`` as the process-wide default backend.

    ``name`` is either the name of a registered backend or an object
    that satisfies ``ArrayBackend`` (which is then registered under
    its own ``name`` attribute).  Returns the backend that is now the
    default.
    """
    global _CURRENT
    if isinstance(name, str):
        backend = get_backend(name)
    else:
        backend = name
        key = str(getattr(backend, "name", "")).strip().lower()
        if not key:
            raise ValueError("a backend object needs a non-empty 'name'")
        _FACTORIES[key] = lambda backend=backend: backend
        _INSTANCES[key] = backend
    _CURRENT = backend
    return backend


def current_backend() -> ArrayBackend:
    """The process-wide default backend (NumPy unless it was changed)."""
    global _CURRENT
    if _CURRENT is None:
        _CURRENT = get_backend("numpy")
    return _CURRENT


def reset_backend() -> ArrayBackend:
    """Put the NumPy backend back as the process-wide default."""
    return set_backend("numpy")


def available_backends() -> list[str]:
    """The registered backends whose optional package is installed.

    The check uses ``importlib.util.find_spec``, so it does not import
    the optional package.
    """
    out = []
    for name in sorted(_FACTORIES):
        package = _OPTIONAL_PACKAGES.get(name)
        if package is None:
            out.append(name)
            continue
        try:
            found = importlib.util.find_spec(package) is not None
        except (ImportError, ValueError):
            found = False
        if found:
            out.append(name)
    return out
