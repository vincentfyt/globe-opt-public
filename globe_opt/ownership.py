"""Standalone ownership-graph pre-processor for qualified-IIR coverage.

This module implements Stage 8 without importing or changing the optimization
core.  The rule-engine readings marked ``VERIFY-V1`` through ``VERIFY-V5``
remain provisional readings of the GloBE rules and are reported as warnings
with the outputs they affect.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
import heapq
import math
from numbers import Real
from typing import Any


WHOLE_OWNERSHIP_TOL = 1e-9
"""Article 2.1.5 whole-ownership tolerance fixed by the Stage 8 specification."""

DIVERGENCE_TOL = 1e-9
"""Gold-test tolerance used only to label true/additive divergence."""

FLOW_AUDIT_TOL = 1e-12
"""O3 roundoff tolerance for ownership-flow conservation."""

PROXY_WARNING_LOW = 0.45
"""Lower endpoint of VERIFY-V4's controlling-interest warning band."""

PROXY_WARNING_HIGH = 0.55
"""Upper endpoint of VERIFY-V4's controlling-interest warning band."""

_ONE_FIFTH = Fraction(1, 5)
_ONE_HALF = Fraction(1, 2)
_WHOLE_OWNERSHIP_THRESHOLD = Fraction(1) - Fraction(
    str(WHOLE_OWNERSHIP_TOL)
)
_DIVERGENCE_TOL_EXACT = Fraction(str(DIVERGENCE_TOL))
_PROXY_WARNING_LOW_EXACT = Fraction(str(PROXY_WARNING_LOW))
_PROXY_WARNING_HIGH_EXACT = Fraction(str(PROXY_WARNING_HIGH))


def _exact_share(value: float) -> Fraction:
    """Return the exact rational represented by a submitted decimal share."""

    return Fraction(str(value))


def _finite_number(value: object, field: str) -> float:
    """Return one finite real input or raise a stable validation error."""

    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a finite real number")
    try:
        converted = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite real number") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{field} must be a finite real number")
    return converted


def _boolean(value: object, field: str) -> bool:
    """Return one strict JSON boolean or raise a stable validation error."""

    if not isinstance(value, bool):
        raise ValueError(f"{field} must be a boolean")
    return value


def _nonempty_string(value: object, field: str) -> str:
    """Return one non-empty string identifier."""

    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _mapping(value: object, field: str) -> Mapping[str, object]:
    """Validate one JSON-object-shaped value."""

    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    return value


def _sequence(value: object, field: str) -> Sequence[object]:
    """Validate one JSON-array-shaped value."""

    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValueError(f"{field} must be an array")
    return value


def _unit_interval(value: float, field: str) -> float:
    """Canonicalize harmless O3 roundoff at zero or one."""

    if -FLOW_AUDIT_TOL <= value < 0.0:
        return 0.0
    if 1.0 < value <= 1.0 + FLOW_AUDIT_TOL:
        return 1.0
    if not 0.0 <= value <= 1.0:
        raise RuntimeError(f"{field} left the unit interval: {value}")
    return value


@dataclass(frozen=True, slots=True)
class OwnershipEntity:
    """One group entity used by the Stage 8 ownership pre-processor."""

    id: str
    jurisdiction: str
    iir_qualified: bool = False
    is_ltce: bool = False
    income_weight: float = 1.0

    def __post_init__(self) -> None:
        """Apply the JSON scalar rules to direct dataclass construction."""

        entity_id = _nonempty_string(self.id, "entity id")
        jurisdiction = _nonempty_string(
            self.jurisdiction, f"entity {entity_id} jurisdiction"
        )
        qualified = _boolean(
            self.iir_qualified,
            f"entity {entity_id} iir_qualified",
        )
        is_ltce = _boolean(
            self.is_ltce,
            f"entity {entity_id} is_ltce",
        )
        weight = _finite_number(
            self.income_weight,
            f"entity {entity_id} income_weight",
        )
        if weight < 0.0:
            raise ValueError(f"entity {entity_id} income_weight must be >= 0")
        object.__setattr__(self, "id", entity_id)
        object.__setattr__(self, "jurisdiction", jurisdiction)
        object.__setattr__(self, "iir_qualified", qualified)
        object.__setattr__(self, "is_ltce", is_ltce)
        object.__setattr__(self, "income_weight", weight)

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> OwnershipEntity:
        """Construct and validate an ownership entity from JSON-style data."""

        if "id" not in data or "jurisdiction" not in data:
            raise ValueError("each entity requires id and jurisdiction")
        entity_id = _nonempty_string(data["id"], "entity id")
        jurisdiction = _nonempty_string(
            data["jurisdiction"], f"entity {entity_id} jurisdiction"
        )
        qualified = _boolean(
            data.get("iir_qualified", False),
            f"entity {entity_id} iir_qualified",
        )
        is_ltce = _boolean(
            data.get("is_ltce", False),
            f"entity {entity_id} is_ltce",
        )
        weight = _finite_number(
            data.get("income_weight", 1.0),
            f"entity {entity_id} income_weight",
        )
        if weight < 0.0:
            raise ValueError(f"entity {entity_id} income_weight must be >= 0")
        return cls(entity_id, jurisdiction, qualified, is_ltce, weight)


@dataclass(frozen=True, slots=True)
class OwnershipEdge:
    """One directed group-internal ownership edge ``owner -> owned``."""

    owner: str
    owned: str
    share: float

    def __post_init__(self) -> None:
        """Apply the JSON edge rules to direct dataclass construction."""

        owner = _nonempty_string(self.owner, "edge owner")
        owned = _nonempty_string(self.owned, "edge owned")
        share = _finite_number(self.share, f"edge {owner}->{owned} share")
        if not 0.0 < share <= 1.0:
            raise ValueError(
                f"edge {owner}->{owned} share must satisfy 0 < share <= 1"
            )
        object.__setattr__(self, "owner", owner)
        object.__setattr__(self, "owned", owned)
        object.__setattr__(self, "share", share)

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> OwnershipEdge:
        """Construct and validate an ownership edge from JSON-style data."""

        missing = [key for key in ("owner", "owned", "share") if key not in data]
        if missing:
            raise ValueError(f"each edge requires {', '.join(missing)}")
        owner = _nonempty_string(data["owner"], "edge owner")
        owned = _nonempty_string(data["owned"], "edge owned")
        share = _finite_number(data["share"], f"edge {owner}->{owned} share")
        if not 0.0 < share <= 1.0:
            raise ValueError(f"edge {owner}->{owned} share must satisfy 0 < share <= 1")
        return cls(owner, owned, share)


@dataclass(frozen=True, slots=True)
class OwnershipGroupFlags:
    """Group-wide switches used by the Stage 8 rule engine."""

    sbs_group: bool = False

    def __post_init__(self) -> None:
        """Require the same strict boolean accepted by JSON parsing."""

        object.__setattr__(
            self,
            "sbs_group",
            _boolean(self.sbs_group, "group_flags.sbs_group"),
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> OwnershipGroupFlags:
        """Construct group flags from JSON-style data."""

        return cls(_boolean(data.get("sbs_group", False), "group_flags.sbs_group"))


@dataclass(frozen=True, slots=True)
class OwnershipJurisdictionFlags:
    """Local QDMTT and UTPR applicability for any group jurisdiction.

    The legacy request key ``utpr_backstop`` means this jurisdiction applies
    UTPR, not that its own low-taxed income has a backstop. Ownership analysis
    aggregates it over jurisdictions represented by the group's entities.
    """

    qdmtt: bool = False
    utpr_backstop: bool = False

    def __post_init__(self) -> None:
        """Require strict booleans for direct dataclass construction."""

        object.__setattr__(self, "qdmtt", _boolean(self.qdmtt, "qdmtt"))
        object.__setattr__(
            self,
            "utpr_backstop",
            _boolean(self.utpr_backstop, "utpr_backstop"),
        )

    @classmethod
    def from_mapping(
        cls,
        jurisdiction: str,
        data: Mapping[str, object],
    ) -> OwnershipJurisdictionFlags:
        """Construct one jurisdiction's flags from JSON-style data."""

        return cls(
            _boolean(data.get("qdmtt", False), f"{jurisdiction}.qdmtt"),
            _boolean(
                data.get("utpr_backstop", False),
                f"{jurisdiction}.utpr_backstop",
            ),
        )


@dataclass(frozen=True, slots=True)
class OwnershipProblem:
    """Validated Stage 8 ownership input before graph-level checks."""

    entities: tuple[OwnershipEntity, ...]
    edges: tuple[OwnershipEdge, ...]
    group_flags: OwnershipGroupFlags
    jurisdiction_flags: Mapping[str, OwnershipJurisdictionFlags]

    def __post_init__(self) -> None:
        """Normalize and validate direct construction like ``from_mapping``."""

        try:
            entities = tuple(self.entities)
        except TypeError as exc:
            raise ValueError("entities must be an array of OwnershipEntity objects") from exc
        if not entities:
            raise ValueError("entities must contain at least one entity")
        if not all(isinstance(entity, OwnershipEntity) for entity in entities):
            raise ValueError("entities must contain OwnershipEntity objects")

        try:
            edges = tuple(self.edges)
        except TypeError as exc:
            raise ValueError("edges must be an array of OwnershipEdge objects") from exc
        if not all(isinstance(edge, OwnershipEdge) for edge in edges):
            raise ValueError("edges must contain OwnershipEdge objects")
        if not isinstance(self.group_flags, OwnershipGroupFlags):
            raise ValueError("group_flags must be an OwnershipGroupFlags object")
        if not isinstance(self.jurisdiction_flags, Mapping):
            raise ValueError("jurisdiction_flags must be an object")

        jurisdiction_flags: dict[str, OwnershipJurisdictionFlags] = {}
        for jurisdiction, flags in self.jurisdiction_flags.items():
            normalized_jurisdiction = _nonempty_string(
                jurisdiction,
                "jurisdiction_flags key",
            )
            if not isinstance(flags, OwnershipJurisdictionFlags):
                raise ValueError(
                    "jurisdiction_flags values must be "
                    "OwnershipJurisdictionFlags objects"
                )
            jurisdiction_flags[normalized_jurisdiction] = flags

        object.__setattr__(self, "entities", entities)
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "jurisdiction_flags", jurisdiction_flags)

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> OwnershipProblem:
        """Parse the Stage 8 JSON input into immutable dataclasses."""

        if "entities" not in data or "edges" not in data:
            raise ValueError("ownership input requires entities and edges")
        entities = tuple(
            OwnershipEntity.from_mapping(_mapping(item, "entity"))
            for item in _sequence(data["entities"], "entities")
        )
        if not entities:
            raise ValueError("entities must contain at least one entity")
        edges = tuple(
            OwnershipEdge.from_mapping(_mapping(item, "edge"))
            for item in _sequence(data["edges"], "edges")
        )
        group_flags = OwnershipGroupFlags.from_mapping(
            _mapping(data.get("group_flags", {}), "group_flags")
        )
        raw_jurisdiction_flags = _mapping(
            data.get("jurisdiction_flags", {}),
            "jurisdiction_flags",
        )
        jurisdiction_flags = {
            _nonempty_string(jurisdiction, "jurisdiction_flags key"):
            OwnershipJurisdictionFlags.from_mapping(
                jurisdiction,
                _mapping(flags, f"jurisdiction_flags.{jurisdiction}"),
            )
            for jurisdiction, flags in raw_jurisdiction_flags.items()
        }
        return cls(entities, edges, group_flags, jurisdiction_flags)


@dataclass(frozen=True, slots=True)
class SwitchedOffEntity:
    """One qualified entity excluded from the required-IIR set."""

    id: str
    reason: str
    article: str

    def as_dict(self) -> dict[str, str]:
        """Serialize one switch-off explanation."""

        return {"id": self.id, "reason": self.reason, "article": self.article}


@dataclass(frozen=True, slots=True)
class LTCECoverage:
    """True and additive qualified-IIR coverage for one LTCE."""

    A_true: float
    A_additive: float
    diverges: bool
    charged_at: Mapping[str, float]
    external_leak: float
    R: tuple[str, ...]
    popes: tuple[str, ...]
    switched_off: tuple[SwitchedOffEntity, ...]
    warnings: tuple[str, ...]
    uncovered_at_upe: float

    def as_dict(self) -> dict[str, object]:
        """Serialize exactly the Stage 8 per-LTCE public fields."""

        return {
            "A_true": self.A_true,
            "A_additive": self.A_additive,
            "diverges": self.diverges,
            "charged_at": dict(self.charged_at),
            "external_leak": self.external_leak,
            "R": list(self.R),
            "popes": list(self.popes),
            "switched_off": [item.as_dict() for item in self.switched_off],
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class JurisdictionCoverage:
    """Income-weighted coverage and assembled phi for one jurisdiction."""

    A_true: float
    A_additive: float
    phi_true: float
    phi_additive: float

    def as_dict(self) -> dict[str, float]:
        """Serialize one jurisdiction's Stage 8 coverage output."""

        return {
            "A_true": self.A_true,
            "A_additive": self.A_additive,
            "phi_true": self.phi_true,
            "phi_additive": self.phi_additive,
        }


@dataclass(frozen=True, slots=True)
class OwnershipAnalysis:
    """Complete standalone Stage 8 ownership analysis."""

    upe: str
    ltces: Mapping[str, LTCECoverage]
    jurisdictions: Mapping[str, JurisdictionCoverage]

    def as_dict(self) -> dict[str, object]:
        """Return the JSON-ready Stage 8 output."""

        return {
            "upe": self.upe,
            "ltces": {
                entity_id: coverage.as_dict()
                for entity_id, coverage in self.ltces.items()
            },
            "jurisdictions": {
                jurisdiction: coverage.as_dict()
                for jurisdiction, coverage in self.jurisdictions.items()
            },
        }


@dataclass(slots=True)
class _OwnershipGraph:
    entities: tuple[OwnershipEntity, ...]
    entity_by_id: dict[str, OwnershipEntity]
    topological_order: tuple[str, ...]
    upe: str
    outgoing: dict[str, tuple[OwnershipEdge, ...]]
    incoming: dict[str, tuple[OwnershipEdge, ...]]
    ownership_cache: dict[str, dict[str, Fraction]]

    def own_exact(self, owner: str, owned: str) -> Fraction:
        """Return one exact positive-length path sum with a cached O(V+E) DP."""

        if owner not in self.entity_by_id or owned not in self.entity_by_id:
            raise ValueError("owner and owned must identify entities in the graph")
        if owner not in self.ownership_cache:
            mass = {
                entity_id: Fraction(0) for entity_id in self.topological_order
            }
            mass[owner] = Fraction(1)
            for entity_id in self.topological_order:
                amount = mass[entity_id]
                if amount == 0:
                    continue
                for edge in self.outgoing[entity_id]:
                    mass[edge.owned] += amount * _exact_share(edge.share)
            mass[owner] = Fraction(0)
            self.ownership_cache[owner] = mass
        return self.ownership_cache[owner][owned]

    def own(self, owner: str, owned: str) -> float:
        """Return one positive-length path sum as a JSON-compatible float."""

        return float(self.own_exact(owner, owned))


def _build_graph(problem: OwnershipProblem) -> _OwnershipGraph:
    """Validate the ownership DAG and build its topological path DP."""

    ids = [entity.id for entity in problem.entities]
    if len(set(ids)) != len(ids):
        raise ValueError("entity ids must be unique")
    entity_by_id = {entity.id: entity for entity in problem.entities}
    position = {entity_id: index for index, entity_id in enumerate(ids)}
    outgoing_lists: dict[str, list[OwnershipEdge]] = {entity_id: [] for entity_id in ids}
    incoming_lists: dict[str, list[OwnershipEdge]] = {entity_id: [] for entity_id in ids}
    for edge in problem.edges:
        if edge.owner not in entity_by_id or edge.owned not in entity_by_id:
            raise ValueError(
                f"edge {edge.owner}->{edge.owned} references an unknown entity"
            )
        outgoing_lists[edge.owner].append(edge)
        incoming_lists[edge.owned].append(edge)

    for entity_id, incoming in incoming_lists.items():
        total_share = sum(
            (_exact_share(edge.share) for edge in incoming),
            Fraction(0),
        )
        if total_share > 1:
            raise ValueError(
                "sum of group-internal shares into "
                f"{entity_id} must be <= 1; got {float(total_share)}"
            )

    indegree = {entity_id: len(incoming_lists[entity_id]) for entity_id in ids}
    ready = [position[entity_id] for entity_id in ids if indegree[entity_id] == 0]
    heapq.heapify(ready)
    ordered: list[str] = []
    while ready:
        entity_id = ids[heapq.heappop(ready)]
        ordered.append(entity_id)
        for edge in sorted(
            outgoing_lists[entity_id], key=lambda item: position[item.owned]
        ):
            indegree[edge.owned] -= 1
            if indegree[edge.owned] == 0:
                heapq.heappush(ready, position[edge.owned])
    if len(ordered) != len(ids):
        raise ValueError("ownership graph must be acyclic; cycle detected")

    roots = [entity_id for entity_id in ids if not incoming_lists[entity_id]]
    if len(roots) != 1:
        raise ValueError(
            "ownership graph must have exactly one entity with no group owner "
            "(the UPE)"
        )
    upe = roots[0]

    return _OwnershipGraph(
        problem.entities,
        entity_by_id,
        tuple(ordered),
        upe,
        {
            entity_id: tuple(
                sorted(outgoing_lists[entity_id], key=lambda item: position[item.owned])
            )
            for entity_id in ids
        },
        {
            entity_id: tuple(
                sorted(incoming_lists[entity_id], key=lambda item: position[item.owner])
            )
            for entity_id in ids
        },
        {},
    )


def _required_set(
    problem: OwnershipProblem,
    graph: _OwnershipGraph,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[SwitchedOffEntity, ...],
    tuple[str, ...],
]:
    """Apply Stage 8's top-down UPE, POPE, and IPE ordering rules."""

    external = {
        entity_id: Fraction(1) - graph.own_exact(graph.upe, entity_id)
        for entity_id in graph.topological_order
        if entity_id != graph.upe
    }
    if any(value < 0 or value > 1 for value in external.values()):
        raise RuntimeError("indirect external ownership left the unit interval")
    popes = tuple(
        entity_id
        for entity_id in graph.topological_order
        if entity_id != graph.upe and external[entity_id] > _ONE_FIFTH
    )
    pope_set = set(popes)
    qualified_ids = tuple(
        entity_id
        for entity_id in graph.topological_order
        if graph.entity_by_id[entity_id].iir_qualified
    )
    if problem.group_flags.sbs_group:
        switched = tuple(
            SwitchedOffEntity(
                entity_id,
                "SbS group treatment sets all IIR indicators to zero",
                "paper SbS assumption",
            )
            for entity_id in qualified_ids
        )
        return (), popes, switched, ()

    required: list[str] = []
    required_popes: list[str] = []
    required_ipes: list[str] = []
    switched: list[SwitchedOffEntity] = []
    warnings: list[str] = []

    upe_entity = graph.entity_by_id[graph.upe]
    if upe_entity.iir_qualified:
        required.append(graph.upe)

    has_qualified_ipe = any(
        graph.entity_by_id[entity_id].iir_qualified
        and entity_id not in pope_set
        for entity_id in graph.topological_order
        if entity_id != graph.upe
    )
    if graph.upe not in required and has_qualified_ipe:
        warnings.append(
            "VERIFY-V1: Article 2.1.3 switch-off is implemented using only "
            "an already-required controlling IPE"
        )

    for entity_id in graph.topological_order:
        if entity_id == graph.upe:
            continue
        entity = graph.entity_by_id[entity_id]
        if not entity.iir_qualified:
            continue
        if entity_id in pope_set:
            blocker = next(
                (
                    pope
                    for pope in required_popes
                    if graph.own_exact(pope, entity_id)
                    >= _WHOLE_OWNERSHIP_THRESHOLD
                ),
                None,
            )
            if blocker is None:
                required.append(entity_id)
                required_popes.append(entity_id)
            else:
                switched.append(
                    SwitchedOffEntity(
                        entity_id,
                        f"wholly owned by already-required POPE {blocker}",
                        "2.1.5",
                    )
                )
            continue

        if graph.upe in required:
            switched.append(
                SwitchedOffEntity(
                    entity_id,
                    f"qualified IIR already applies at UPE {graph.upe}",
                    "2.1.2",
                )
            )
            continue

        comparisons = tuple(
            (ipe, graph.own_exact(ipe, entity_id)) for ipe in required_ipes
        )
        blocker = next(
            ((ipe, share) for ipe, share in comparisons if share > _ONE_HALF),
            None,
        )
        if blocker is not None:
            decision_id, decision_share = blocker
        elif comparisons:
            decision_id, decision_share = max(comparisons, key=lambda item: item[1])
        else:
            decision_id, decision_share = "", 0.0
        if _PROXY_WARNING_LOW_EXACT < decision_share < _PROXY_WARNING_HIGH_EXACT:
            warnings.append(
                "VERIFY-V4: controlling-interest proxy for "
                f"{decision_id}->{entity_id} is {float(decision_share):.12g}, within "
                "the (0.45, 0.55) warning band"
            )
        if blocker is None:
            required.append(entity_id)
            required_ipes.append(entity_id)
        else:
            switched.append(
                SwitchedOffEntity(
                    entity_id,
                    f"controlled by already-required IPE {blocker[0]}",
                    "2.1.3",
                )
            )

    if any(
        graph.own_exact(upper, lower) > 0
        for upper in required_popes
        for lower in required_popes
        if upper != lower
    ):
        warnings.append(
            "VERIFY-V2: charge-at-lowest is applied to an ordered POPE chain"
        )

    if graph.upe not in required and any(
        graph.own_exact(left, right) <= _ONE_HALF
        and graph.own_exact(right, left) <= _ONE_HALF
        for index, left in enumerate(required_ipes)
        for right in required_ipes[index + 1 :]
    ):
        warnings.append(
            "VERIFY-V5: multiple non-controlling required IPEs rely on the "
            "offset to prevent double counting"
        )

    return tuple(required), popes, tuple(switched), tuple(dict.fromkeys(warnings))


def _ltce_coverage(
    ltce: OwnershipEntity,
    problem: OwnershipProblem,
    graph: _OwnershipGraph,
    required: tuple[str, ...],
    popes: tuple[str, ...],
    switched: tuple[SwitchedOffEntity, ...],
    rule_warnings: tuple[str, ...],
) -> LTCECoverage:
    """Propagate one LTCE's uncovered ownership flow upward exactly once."""

    required_set = set(required)
    flow = {
        entity_id: Fraction(0) for entity_id in graph.topological_order
    }
    flow[ltce.id] = Fraction(1)
    charged_exact: dict[str, Fraction] = {}
    external_leak_exact = Fraction(0)
    uncovered_at_upe_exact = Fraction(0)

    for entity_id in reversed(graph.topological_order):
        amount = flow[entity_id]
        if amount == 0:
            continue
        # The starting LTCE is the income source, not its own parent.  If an
        # LTCE also owns other entities it may still appear in R for their
        # analyses, but it cannot apply an IIR to itself.
        if entity_id != ltce.id and entity_id in required_set:
            charged_exact[entity_id] = charged_exact.get(
                entity_id, Fraction(0)
            ) + amount
            continue
        if entity_id == graph.upe:
            uncovered_at_upe_exact += amount
            continue

        owners = graph.incoming[entity_id]
        group_share = sum(
            (_exact_share(edge.share) for edge in owners),
            Fraction(0),
        )
        direct_external = Fraction(1) - group_share
        external_leak_exact += amount * direct_external
        for edge in owners:
            flow[edge.owner] += amount * _exact_share(edge.share)

    A_true_exact = sum(charged_exact.values(), Fraction(0))
    conservation_exact = (
        A_true_exact + external_leak_exact + uncovered_at_upe_exact
    )
    if conservation_exact != 1:
        raise RuntimeError(
            "ownership flow failed O3 conservation for "
            f"{ltce.id}: {float(conservation_exact)}"
        )
    A_true = _unit_interval(float(A_true_exact), f"A_true for {ltce.id}")
    external_leak = _unit_interval(
        float(external_leak_exact),
        f"external leak for {ltce.id}",
    )
    uncovered_at_upe = _unit_interval(
        float(uncovered_at_upe_exact),
        f"UPE-uncovered flow for {ltce.id}",
    )
    charged = {
        entity_id: float(amount)
        for entity_id, amount in charged_exact.items()
    }

    if problem.group_flags.sbs_group:
        A_additive_exact = Fraction(0)
    else:
        exact_additive = sum(
            (
                graph.own_exact(parent.id, ltce.id)
                for parent in graph.entities
                if parent.id != ltce.id and parent.iir_qualified
            ),
            Fraction(0),
        )
        A_additive_exact = min(exact_additive, Fraction(1))
    A_additive = float(A_additive_exact)
    A_additive = _unit_interval(A_additive, f"A_additive for {ltce.id}")
    warnings = tuple(
        dict.fromkeys(
            (
                *rule_warnings,
                "VERIFY-V3: allocable shares use economic-ownership products; "
                "Article 2.2 deemed-distribution details are not implemented",
            )
        )
    )
    return LTCECoverage(
        A_true,
        A_additive,
        abs(A_true_exact - A_additive_exact) > _DIVERGENCE_TOL_EXACT,
        charged,
        external_leak,
        required,
        popes,
        switched,
        warnings,
        uncovered_at_upe,
    )


def assemble_phi(A: float, *, qdmtt: bool, utpr_backstop: bool) -> float:
    """Assemble phi from IIR coverage A, local QDMTT and effective group UTPR.

    Here ``utpr_backstop`` is the already-aggregated group indicator, after
    Side-by-Side. It is not one jurisdiction's local UTPR applicability flag.
    """

    coverage = _finite_number(A, "A")
    if not 0.0 <= coverage <= 1.0:
        raise ValueError("A must satisfy 0 <= A <= 1")
    q = float(_boolean(qdmtt, "qdmtt"))
    u = float(_boolean(utpr_backstop, "utpr_backstop"))
    return q + (1.0 - q) * (coverage + (1.0 - coverage) * u)


def _weighted_coverage(
    members: tuple[OwnershipEntity, ...],
    ltces: Mapping[str, LTCECoverage],
    field: str,
    jurisdiction: str,
) -> float:
    """Blend one coverage field without overflowing on large finite weights."""

    weight_scale = max(entity.income_weight for entity in members)
    if weight_scale <= 0.0:
        raise ValueError(
            f"LTCE income_weight must sum to > 0 in jurisdiction {jurisdiction}"
        )
    scaled_weights = tuple(
        entity.income_weight / weight_scale for entity in members
    )
    scaled_total = math.fsum(scaled_weights)
    numerator = math.fsum(
        weight * getattr(ltces[entity.id], field)
        for entity, weight in zip(members, scaled_weights)
    )
    return _unit_interval(
        numerator / scaled_total,
        f"{field} blend for jurisdiction {jurisdiction}",
    )


def analyze_ownership(
    data: OwnershipProblem | Mapping[str, object],
) -> OwnershipAnalysis:
    """Compute offset-aware IIR coverage and jurisdiction-level ``phi``."""

    problem = (
        data
        if isinstance(data, OwnershipProblem)
        else OwnershipProblem.from_mapping(_mapping(data, "ownership input"))
    )
    graph = _build_graph(problem)
    required, popes, switched, rule_warnings = _required_set(problem, graph)
    ltces: dict[str, LTCECoverage] = {}
    for entity in problem.entities:
        if entity.is_ltce:
            ltces[entity.id] = _ltce_coverage(
                entity,
                problem,
                graph,
                required,
                popes,
                switched,
                rule_warnings,
            )

    # All submitted entities establish footprint membership, not just LTCEs.
    # Extra flags without an entity do not add a jurisdiction to the group.
    footprint = {entity.jurisdiction for entity in problem.entities}
    effective_utpr = not problem.group_flags.sbs_group and any(
        problem.jurisdiction_flags.get(code, OwnershipJurisdictionFlags()).utpr_backstop
        for code in footprint
    )

    jurisdictions: dict[str, JurisdictionCoverage] = {}
    for jurisdiction in dict.fromkeys(
        entity.jurisdiction for entity in problem.entities if entity.is_ltce
    ):
        members = tuple(
            entity
            for entity in problem.entities
            if entity.is_ltce and entity.jurisdiction == jurisdiction
        )
        true_blend = _weighted_coverage(
            members, ltces, "A_true", jurisdiction
        )
        additive_blend = _weighted_coverage(
            members, ltces, "A_additive", jurisdiction
        )
        flags = problem.jurisdiction_flags.get(
            jurisdiction,
            OwnershipJurisdictionFlags(),
        )
        jurisdictions[jurisdiction] = JurisdictionCoverage(
            true_blend,
            additive_blend,
            assemble_phi(
                true_blend,
                qdmtt=flags.qdmtt,
                utpr_backstop=effective_utpr,
            ),
            assemble_phi(
                additive_blend,
                qdmtt=flags.qdmtt,
                utpr_backstop=effective_utpr,
            ),
        )

    return OwnershipAnalysis(graph.upe, ltces, jurisdictions)


def compute_ownership(data: OwnershipProblem | Mapping[str, object]) -> dict[str, object]:
    """Return the JSON-ready Stage 8 ownership and ``phi`` pre-processing output."""

    return analyze_ownership(data).as_dict()


def indirect_ownership(
    data: OwnershipProblem | Mapping[str, object],
    owner: str,
    owned: str,
) -> float:
    """Return ``own(owner -> owned)`` as the sum of all directed path products."""

    problem = (
        data
        if isinstance(data, OwnershipProblem)
        else OwnershipProblem.from_mapping(_mapping(data, "ownership input"))
    )
    graph = _build_graph(problem)
    if owner not in graph.entity_by_id or owned not in graph.entity_by_id:
        raise ValueError("owner and owned must identify entities in the graph")
    return graph.own(owner, owned)


__all__ = [
    "WHOLE_OWNERSHIP_TOL",
    "DIVERGENCE_TOL",
    "FLOW_AUDIT_TOL",
    "PROXY_WARNING_LOW",
    "PROXY_WARNING_HIGH",
    "OwnershipEntity",
    "OwnershipEdge",
    "OwnershipGroupFlags",
    "OwnershipJurisdictionFlags",
    "OwnershipProblem",
    "SwitchedOffEntity",
    "LTCECoverage",
    "JurisdictionCoverage",
    "OwnershipAnalysis",
    "assemble_phi",
    "analyze_ownership",
    "compute_ownership",
    "indirect_ownership",
]
