"""results.py -- typed result records for the freecps workbench (v1.2.0).

Every public function of the workbench returns a *result*: a plain,
JSON-serializable mapping of measured quantities.  In 1.1.0 those
mappings were bare ``dict`` objects.  In 1.2.0 each of them is a
dataclass that *is* a dict, so the whole 1.1.0 calling convention
keeps working while typed attribute access becomes available.

The contract
------------
* ``result["key"]``            -- unchanged from 1.1.0: the result IS a
  dict, so every existing ``out["rows"][0]["w"]`` style access still
  works, byte for byte.
* ``result.key``               -- new: attribute access, typed by the
  dataclass declaration.  A key that the record does not declare
  raises ``AttributeError``, as an attribute access should.
* ``json.dumps(result)``       -- unchanged: the dict payload is the
  declared fields, so a 1.2.0 result serializes to the same JSON
  document the 1.1.0 dict did.  The one deliberate exception is
  spelled out per record through ``_omitted_when_none``: a field
  listed there is *absent* from the payload when it is ``None``,
  which reproduces the 1.1.0 behaviour of "no ``exact`` key for a law
  without an exact value".  Every other ``None`` stays in the payload
  as ``null``, exactly as 1.1.0 wrote it.
* ``result == {...}``          -- unchanged: the dataclasses are
  declared ``eq=False`` so ``dict.__eq__`` is inherited and a result
  still compares equal to the plain dict of the same content.
* ``result["missing"]``        -- unchanged: raises ``KeyError``.

Why this shape and not a plain dataclass
----------------------------------------
A plain dataclass would break every caller that treats a result as a
mapping (the CLI's ``json.dumps``, the iteration engine's report
renderer, the plotting layer, the test suite).  A plain ``dict``
subclass with hand-written attribute properties would duplicate the
field list twice.  The dataclass-that-is-a-dict gives both, once.

Pass-through records
--------------------
``DictResult`` carries a payload whose keys are not known at compile
time.  It exists because a wrapper around a numeric route must stay a
pass-through: if the underlying route returns keys outside the
documented shape, the wrapper preserves the payload verbatim instead
of dropping the unknown keys.

Status discipline
-----------------
Results carry the program's status strings ('verified', 'conditional',
'conjectured', 'proved') in their ``statuses`` fields; the dataclass
layer never reinterprets or promotes them.  A conjectured quantity
stays conjectured, and a result type never asserts a status of its
own.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, cast

__all__ = [
    "CascadeMomentsResult",
    "ConsensusDemoResult",
    "ConsensusMarginsResult",
    "CorridorRow",
    "DictResult",
    "DissipationCorridorResult",
    "GapRow",
    "KSensorBudgetResult",
    "KSensorRow",
    "ObservationTheoremResult",
    "PhiStarResult",
    "Result",
    "SimulateMomentsResult",
]


class Result(dict):
    """Base class: a dict payload plus attribute access.

    Subclasses are dataclasses.  The dict payload is built from the
    declared fields, so ``json.dumps(result)`` is the payload itself.
    """

    __slots__ = ()

    #: fields dropped from the payload when their value is None; a
    #: record that must reproduce a 1.1.0 payload exactly overrides
    #: this (see PhiStarResult).
    _omitted_when_none: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        payload: dict[str, Any] = {}
        omitted = type(self)._omitted_when_none
        for f in fields(cast(Any, self)):
            if not f.init:
                continue
            value = getattr(self, f.name)
            if value is None and f.name in omitted:
                continue
            payload[f.name] = value
        dict.__init__(self, payload)

    def __getattr__(self, name: str) -> Any:
        # Only reached when the normal attribute lookup fails, so the
        # declared dataclass fields always win.  A payload key is
        # reachable as an attribute; an unknown name is an
        # AttributeError, never a KeyError.
        try:
            return self[name]
        except KeyError:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute "
                f"{name!r}") from None

    def __repr__(self) -> str:
        return f"{type(self).__name__}({dict.__repr__(self)})"

    def to_dict(self) -> dict[str, Any]:
        """A plain ``dict`` copy (the 1.1.0 value, for callers that
        want a bare mapping)."""
        return dict(self)

    @classmethod
    def from_mapping(cls, mapping: dict[str, Any]) -> Result:
        """Build a result from a mapping, keeping the payload exact.

        The typed record is used when the mapping carries exactly the
        declared fields.  Otherwise the payload is preserved verbatim
        in a ``DictResult`` -- unknown keys are never dropped, and a
        key whose value is ``None`` stays in the payload.
        """
        known = {f.name for f in fields(cast(Any, cls))}
        if set(mapping) == known:
            return cls(**mapping)
        return DictResult(dict(mapping))


# ----------------------------------------------------------------------
# numerics
# ----------------------------------------------------------------------
@dataclass(eq=False, repr=False)
class PhiStarResult(Result):
    """Result of ``phi_star_of_law`` (E1).

    ``exact`` / ``error`` are ``None`` for a law with no closed-form
    value (the softened two-point and arcsine laws), and are then
    absent from the dict payload -- exactly as in 1.1.0.
    """

    law: str
    v: float
    phi_star: float
    partial: list[float]
    halfwidth: float
    exact: float | None = None
    error: float | None = None
    #: the Gram-Schmidt ran out of usable directions (the law is
    #: nearly atomic); the estimate then comes from the last partial
    #: sum rather than from the E1 tail
    degenerate: bool = False
    #: the E1 tail convention was applied (False when the run was
    #: truncated inside the burn-in window)
    tail_convention_applied: bool = True


#: 1.1.0 wrote no 'exact'/'error' key at all for a law without an
#: exact value; the payload must not grow one.
PhiStarResult._omitted_when_none = frozenset({"exact", "error"})


@dataclass(eq=False, repr=False)
class ObservationTheoremResult(Result):
    """Result of ``verify_observation_theorem`` (E6).

    ``worst`` is the ``(word, |dX|, |dY|)`` triple of the worst
    residual word, or ``None`` when there was no word to test.  The
    word count is carried as a float, exactly as the 1.1.0 payload
    wrote it.
    """

    resX: float
    resY: float
    worst: tuple[str, float, float] | None
    n_words: float
    phi_star_X: float
    var: float
    dropped: float
    tau_hs: float
    tau_etaX2: float
    tau_etaY2: float
    phi_pair_direct: float
    phi_pair_formula: float


@dataclass(eq=False, repr=False)
class GapRow(Result):
    """One row of the decentralization-gap table (E7)."""

    w: float
    phi_flow: float
    delta: float
    floor: float
    bound_ok: bool
    w_delta: float
    #: the Gram-Schmidt degenerated on this row
    degenerate: bool = False


@dataclass(eq=False, repr=False)
class CascadeMomentsResult(Result):
    """Result of ``cascade_moments`` (E3/E8)."""

    stages: list[list[Any]]
    moments: list[float]
    mean: float


@dataclass(eq=False, repr=False)
class SimulateMomentsResult(Result):
    """Result of the finite-N Monte-Carlo routes (E10)."""

    law: str
    N: int
    trials: int
    seed: int
    kmax: int
    theory: list[float]
    mc: list[float]
    rel_err: list[float]
    max_rel_err: float


# ----------------------------------------------------------------------
# control layer
# ----------------------------------------------------------------------
@dataclass(eq=False, repr=False)
class CorridorRow(Result):
    """One row of the dissipation corridor."""

    w: float
    phi_flow: float
    cr_floor: float
    blachman_ceiling: float
    w_delta: float
    in_corridor: bool


@dataclass(eq=False, repr=False)
class DissipationCorridorResult(Result):
    """Result of ``dissipation_corridor``."""

    v0: float
    rows: list[CorridorRow]
    w_delta_limit: float
    statuses: dict[str, str]


@dataclass(eq=False, repr=False)
class ConsensusMarginsResult(Result):
    """Result of ``consensus_margins``."""

    stages: list[list[Any]]
    mean: float
    variance: float
    threshold: float
    cantelli_p_ge_threshold: float
    moments_1_to_4: list[float]
    statuses: dict[str, str]


@dataclass(eq=False, repr=False)
class KSensorRow(Result):
    """One row of the k-sensor budget table (S1 CONJECTURE explorer)."""

    k: int
    w: float
    phi_star_X: float
    conjectured_phi_tuple: float
    budget: float
    candidate_floor: float
    status: str


@dataclass(eq=False, repr=False)
class KSensorBudgetResult(Result):
    """Result of ``k_sensor_budget``.

    The ``k >= 2`` tuple value is a CONJECTURE and the row status
    strings say so; this result type never relabels it.
    """

    k: int
    rows: list[KSensorRow]
    statuses: dict[str, str]
    target: str
    note: str


# ----------------------------------------------------------------------
# examples
# ----------------------------------------------------------------------
@dataclass(eq=False, repr=False)
class ConsensusDemoResult(Result):
    """Result of the K-agent consensus-loop example.

    Every field is a plain JSON-serializable mapping or list; the
    record carries the claim status of each quantity inside the
    nested sections, never in the type.
    """

    example: str
    K: int
    w: float
    v0: float
    D: int
    agents: dict[str, Any]
    gap: dict[str, Any]
    ladder: list[dict[str, Any]]
    pooled: dict[str, Any]
    loop_gain: dict[str, Any]
    routes: dict[str, Any]
    cross_validation: dict[str, Any]
    statuses: dict[str, str]
    notes: list[str]


# ----------------------------------------------------------------------
# pass-through
# ----------------------------------------------------------------------
@dataclass(eq=False, repr=False)
class DictResult(Result):
    """A result whose payload is not known at compile time.

    Used when a wrapped route returns keys outside the documented
    shape: the payload is preserved exactly, including the keys whose
    value is ``None``, and attribute access falls back to the mapping.
    """

    #: the payload itself.  The field is NOT called 'values': that name
    #: would shadow ``dict.values``, the mapping method.
    payload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        dict.__init__(self, self.payload)
