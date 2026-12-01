"""Gold and seeded property tests for the standalone ownership pre-processor.

The O1--O3 names deliberately distinguish these ownership properties from the
earlier formulation patches bearing similar names.
"""

from __future__ import annotations

from collections import defaultdict, deque
import math
import random
from typing import Any, Iterable, Mapping

import pytest

from globe_opt.ownership import (
    WHOLE_OWNERSHIP_TOL,
    OwnershipEdge,
    OwnershipEntity,
    OwnershipGroupFlags,
    OwnershipJurisdictionFlags,
    OwnershipProblem,
    compute_ownership,
    indirect_ownership,
)


GOLD_TOL = 1e-9
PROPERTY_TOL = 1e-12


def _entity(
    entity_id: str,
    jurisdiction: str,
    qualified: bool,
    *,
    is_ltce: bool = False,
    income_weight: float = 1.0,
) -> dict[str, object]:
    result: dict[str, object] = {
        "id": entity_id,
        "jurisdiction": jurisdiction,
        "iir_qualified": qualified,
    }
    if is_ltce:
        result.update(is_ltce=True, income_weight=income_weight)
    return result


def _edge(owner: str, owned: str, share: float) -> dict[str, object]:
    return {"owner": owner, "owned": owned, "share": share}


def _payload(
    entities: list[dict[str, object]],
    edges: list[dict[str, object]],
    *,
    sbs: bool = False,
    qdmtt: bool = False,
    utpr: bool = False,
    ltce_jurisdiction: str = "Z",
) -> dict[str, object]:
    return {
        "entities": entities,
        "edges": edges,
        "group_flags": {"sbs_group": sbs},
        "jurisdiction_flags": {
            ltce_jurisdiction: {
                "qdmtt": qdmtt,
                "utpr_backstop": utpr,
            }
        },
    }


def _ltce(result: Mapping[str, Any], entity_id: str = "LTCE") -> Mapping[str, Any]:
    return result["ltces"][entity_id]


def _jurisdiction(result: Mapping[str, Any], name: str = "Z") -> Mapping[str, Any]:
    return result["jurisdictions"][name]


def _assert_number(actual: float, expected: float, *, tol: float = GOLD_TOL) -> None:
    assert actual == pytest.approx(expected, abs=tol, rel=0.0)


def _assert_float_mapping(
    actual: Mapping[str, float], expected: Mapping[str, float], *, tol: float = GOLD_TOL
) -> None:
    assert set(actual) == set(expected)
    for key, expected_value in expected.items():
        _assert_number(actual[key], expected_value, tol=tol)


def _assert_coverage(
    row: Mapping[str, Any],
    *,
    true: float,
    additive: float,
    charged_at: Mapping[str, float] | None = None,
    external_leak: float | None = None,
) -> None:
    _assert_number(row["A_true"], true)
    _assert_number(row["A_additive"], additive)
    assert row["diverges"] is (abs(true - additive) > GOLD_TOL)
    if charged_at is not None:
        _assert_float_mapping(row["charged_at"], charged_at)
    if external_leak is not None:
        _assert_number(row["external_leak"], external_leak)


def _assert_switched_off(row: Mapping[str, Any], entity_id: str, article: str) -> None:
    matches = [item for item in row["switched_off"] if item["id"] == entity_id]
    assert matches, f"no switched-off record for {entity_id}: {row['switched_off']!r}"
    assert any(article in str(item["article"]) for item in matches)
    assert all(item["reason"] for item in matches)


def _warning_has_prefix(row: Mapping[str, Any], prefix: str) -> bool:
    for warning in row["warnings"]:
        if isinstance(warning, Mapping):
            rendered = str(warning.get("code", warning.get("id", "")))
        else:
            rendered = str(warning)
        if rendered.startswith(prefix):
            return True
    return False


def _g2_payload(*, sbs: bool = False, qdmtt: bool = False, utpr: bool = False) -> dict[str, object]:
    return _payload(
        [
            _entity("UPE", "X", True),
            _entity("IPE", "Y", True),
            _entity("LTCE", "Z", False, is_ltce=True),
        ],
        [_edge("UPE", "IPE", 1.0), _edge("IPE", "LTCE", 0.5)],
        sbs=sbs,
        qdmtt=qdmtt,
        utpr=utpr,
    )


def test_g1_upe_iir_covers_wholly_owned_ltce() -> None:
    result = compute_ownership(
        _payload(
            [
                _entity("UPE", "X", True),
                _entity("M", "Y", False),
                _entity("LTCE", "Z", False, is_ltce=True),
            ],
            [_edge("UPE", "M", 1.0), _edge("M", "LTCE", 1.0)],
        )
    )
    row = _ltce(result)

    assert result["upe"] == "UPE"
    assert set(row["R"]) == {"UPE"}
    _assert_coverage(row, true=1.0, additive=1.0, charged_at={"UPE": 1.0}, external_leak=0.0)


def test_g2_upe_switches_off_ipe_and_additive_formula_overstates() -> None:
    result = compute_ownership(_g2_payload())
    row = _ltce(result)

    assert set(row["R"]) == {"UPE"}
    _assert_switched_off(row, "IPE", "2.1.2")
    _assert_coverage(row, true=0.5, additive=1.0, charged_at={"UPE": 0.5}, external_leak=0.5)
    jurisdiction = _jurisdiction(result)
    _assert_number(jurisdiction["phi_true"], 0.5)
    _assert_number(jurisdiction["phi_additive"], 1.0)


def test_g3_ipe_applies_when_upe_has_no_qualified_iir() -> None:
    result = compute_ownership(
        _payload(
            [
                _entity("UPE", "X", False),
                _entity("IPE", "Y", True),
                _entity("LTCE", "Z", False, is_ltce=True),
            ],
            [_edge("UPE", "IPE", 1.0), _edge("IPE", "LTCE", 1.0)],
        )
    )
    row = _ltce(result)

    assert set(row["R"]) == {"IPE"}
    _assert_coverage(row, true=1.0, additive=1.0, charged_at={"IPE": 1.0}, external_leak=0.0)


def test_g4_required_pope_charges_before_upe() -> None:
    result = compute_ownership(
        _payload(
            [
                _entity("UPE", "X", True),
                _entity("P", "Y", True),
                _entity("LTCE", "Z", False, is_ltce=True),
            ],
            [_edge("UPE", "P", 0.6), _edge("P", "LTCE", 1.0)],
        )
    )
    row = _ltce(result)

    assert "P" in set(row["popes"])
    assert set(row["R"]) == {"UPE", "P"}
    _assert_coverage(row, true=1.0, additive=1.0, charged_at={"P": 1.0}, external_leak=0.0)


def test_g5_parallel_popes_have_disjoint_exact_additive_shares() -> None:
    result = compute_ownership(
        _payload(
            [
                _entity("UPE", "X", False),
                _entity("P1", "Y1", True),
                _entity("P2", "Y2", True),
                _entity("LTCE", "Z", False, is_ltce=True),
            ],
            [
                _edge("UPE", "P1", 0.7),
                _edge("UPE", "P2", 0.6),
                _edge("P1", "LTCE", 0.4),
                _edge("P2", "LTCE", 0.35),
            ],
        )
    )
    row = _ltce(result)

    assert {"P1", "P2"}.issubset(set(row["popes"]))
    assert set(row["R"]) == {"P1", "P2"}
    _assert_coverage(
        row,
        true=0.75,
        additive=0.75,
        charged_at={"P1": 0.4, "P2": 0.35},
        external_leak=0.25,
    )


def test_g6_non_wholly_owned_pope_chain_charges_at_lowest_parent() -> None:
    result = compute_ownership(
        _payload(
            [
                _entity("UPE", "X", True),
                _entity("P1", "Y1", True),
                _entity("P2", "Y2", True),
                _entity("LTCE", "Z", False, is_ltce=True),
            ],
            [
                _edge("UPE", "P1", 0.75),
                _edge("P1", "P2", 0.8),
                _edge("P2", "LTCE", 1.0),
            ],
        )
    )
    row = _ltce(result)

    assert "P2" in set(row["popes"])
    assert set(row["R"]) == {"UPE", "P1", "P2"}
    _assert_coverage(row, true=1.0, additive=1.0, charged_at={"P2": 1.0}, external_leak=0.0)


def test_g6b_wholly_owned_pope_is_switched_off_under_2_1_5() -> None:
    result = compute_ownership(
        _payload(
            [
                _entity("UPE", "X", False),
                _entity("P1", "Y1", True),
                _entity("P2", "Y2", True),
                _entity("LTCE", "Z", False, is_ltce=True),
            ],
            [
                _edge("UPE", "P1", 0.7),
                _edge("P1", "P2", 1.0),
                _edge("P2", "LTCE", 1.0),
            ],
        )
    )
    row = _ltce(result)

    assert "P2" in set(row["popes"])
    assert set(row["R"]) == {"P1"}
    _assert_switched_off(row, "P2", "2.1.5")
    _assert_coverage(row, true=1.0, additive=1.0, charged_at={"P1": 1.0}, external_leak=0.0)


def test_g7_direct_and_indirect_upe_shares_are_charged_once() -> None:
    result = compute_ownership(
        _payload(
            [
                _entity("UPE", "X", True),
                _entity("IPE", "Y", True),
                _entity("LTCE", "Z", False, is_ltce=True),
            ],
            [
                _edge("UPE", "IPE", 1.0),
                _edge("IPE", "LTCE", 0.6),
                _edge("UPE", "LTCE", 0.2),
            ],
        )
    )
    row = _ltce(result)

    assert set(row["R"]) == {"UPE"}
    _assert_coverage(row, true=0.8, additive=1.0, charged_at={"UPE": 0.8}, external_leak=0.2)


@pytest.mark.parametrize(
    ("qdmtt", "utpr", "expected_phi"),
    [(True, False, 1.0), (False, False, 0.0), (False, True, 0.0)],
)
def test_g8_sbs_disapplies_iir_and_utpr(
    qdmtt: bool, utpr: bool, expected_phi: float
) -> None:
    result = compute_ownership(_g2_payload(sbs=True, qdmtt=qdmtt, utpr=utpr))
    row = _ltce(result)
    jurisdiction = _jurisdiction(result)

    assert row["R"] == []
    # Half exits at the LTCE; the other half reaches the non-required UPE.
    _assert_coverage(row, true=0.0, additive=0.0, charged_at={}, external_leak=0.5)
    _assert_number(jurisdiction["phi_true"], expected_phi)
    _assert_number(jurisdiction["phi_additive"], expected_phi)


@pytest.mark.parametrize(
    ("qdmtt", "utpr", "expected_true", "expected_additive"),
    [
        (False, True, 1.0, 1.0),
        (False, False, 0.5, 1.0),
        (True, False, 1.0, 1.0),
        (True, True, 1.0, 1.0),
    ],
)
def test_g9_phi_assembly(
    qdmtt: bool,
    utpr: bool,
    expected_true: float,
    expected_additive: float,
) -> None:
    result = compute_ownership(_g2_payload(qdmtt=qdmtt, utpr=utpr))
    jurisdiction = _jurisdiction(result)

    _assert_number(jurisdiction["A_true"], 0.5)
    _assert_number(jurisdiction["A_additive"], 1.0)
    _assert_number(jurisdiction["phi_true"], expected_true)
    _assert_number(jurisdiction["phi_additive"], expected_additive)


def _topological_order(payload: Mapping[str, Any]) -> tuple[list[str], dict[str, list[tuple[str, float]]]]:
    ids = [entity["id"] for entity in payload["entities"]]
    indegree = dict.fromkeys(ids, 0)
    children: dict[str, list[str]] = defaultdict(list)
    owners: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for edge in payload["edges"]:
        owner = edge["owner"]
        owned = edge["owned"]
        share = float(edge["share"])
        children[owner].append(owned)
        owners[owned].append((owner, share))
        indegree[owned] += 1

    queue = deque(entity_id for entity_id in ids if indegree[entity_id] == 0)
    order: list[str] = []
    while queue:
        entity_id = queue.popleft()
        order.append(entity_id)
        for child in children[entity_id]:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    assert len(order) == len(ids), "the test generator must produce a DAG"
    return order, owners


def _reference_additive(payload: Mapping[str, Any], ltce_id: str) -> float:
    if payload["group_flags"]["sbs_group"]:
        return 0.0

    order, _ = _topological_order(payload)
    children: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for edge in payload["edges"]:
        children[edge["owner"]].append((edge["owned"], float(edge["share"])))
    qualified = {
        entity["id"]
        for entity in payload["entities"]
        if entity["iir_qualified"] and entity["id"] != ltce_id
    }

    total = 0.0
    for source in qualified:
        path_weight = dict.fromkeys(order, 0.0)
        path_weight[source] = 1.0
        for entity_id in order:
            for child, share in children[entity_id]:
                path_weight[child] += path_weight[entity_id] * share
        total += path_weight[ltce_id]
    return min(total, 1.0)


def _reference_uncovered_flow(
    payload: Mapping[str, Any], ltce_id: str, required: Iterable[str]
) -> tuple[dict[str, float], float, float]:
    """Independently propagate flow upward for the O3 accounting identity."""

    order, owners = _topological_order(payload)
    upe = next(entity_id for entity_id in order if not owners[entity_id])
    required_set = set(required)
    flow = dict.fromkeys(order, 0.0)
    flow[ltce_id] = 1.0
    charged: dict[str, float] = defaultdict(float)
    external_leak = 0.0
    uncovered_at_upe = 0.0

    for entity_id in reversed(order):
        amount = flow[entity_id]
        if amount == 0.0:
            continue
        if entity_id != ltce_id and entity_id in required_set:
            charged[entity_id] += amount
        elif entity_id == upe:
            uncovered_at_upe += amount
        else:
            internal_share = sum(share for _, share in owners[entity_id])
            for owner, share in owners[entity_id]:
                flow[owner] += amount * share
            external_leak += amount * (1.0 - internal_share)

    return dict(charged), external_leak, uncovered_at_upe


def _positive_composition(rng: random.Random, total: int, count: int) -> list[int]:
    if count == 1:
        return [total]
    cuts = sorted(rng.sample(range(1, total), count - 1))
    return [right - left for left, right in zip([0, *cuts], [*cuts, total])]


def _random_dag_payload(seed: int) -> dict[str, object]:
    rng = random.Random(seed)
    count = rng.randint(2, 8)
    ids = ["UPE", *(f"E{i}" for i in range(1, count - 1)), "LTCE"]
    entities = [
        _entity(
            entity_id,
            "Z" if entity_id == "LTCE" else f"J{index}",
            bool(rng.getrandbits(1)),
            is_ltce=entity_id == "LTCE",
            income_weight=rng.uniform(0.25, 3.0),
        )
        for index, entity_id in enumerate(ids)
    ]
    edges: list[dict[str, object]] = []
    for owned_index in range(1, count):
        parent_count = rng.randint(1, min(3, owned_index))
        parent_indices = rng.sample(range(owned_index), parent_count)
        total_units = 1_000 if rng.random() < 0.2 else rng.randint(max(50, parent_count), 999)
        units = _positive_composition(rng, total_units, parent_count)
        for owner_index, share_units in zip(parent_indices, units):
            edges.append(_edge(ids[owner_index], ids[owned_index], share_units / 1_000.0))

    return _payload(entities, edges)


def test_o1_true_coverage_is_conservative_against_additive_formula() -> None:
    for seed in range(60):
        payload = _random_dag_payload(80_000 + seed)
        result = compute_ownership(payload)
        row = _ltce(result)
        reference_additive = _reference_additive(payload, "LTCE")

        assert -PROPERTY_TOL <= row["A_true"] <= 1.0 + PROPERTY_TOL, f"seed={seed}"
        assert -PROPERTY_TOL <= row["A_additive"] <= 1.0 + PROPERTY_TOL, f"seed={seed}"
        assert row["A_additive"] == pytest.approx(
            reference_additive, abs=PROPERTY_TOL, rel=0.0
        ), f"seed={seed}"
        assert row["A_true"] <= row["A_additive"] + PROPERTY_TOL, f"seed={seed}"


def test_o2_wholly_owned_chain_is_fully_covered_iff_any_parent_has_iir() -> None:
    for seed in range(40):
        rng = random.Random(90_000 + seed)
        parent_count = rng.randint(1, 7)
        ids = ["UPE", *(f"P{i}" for i in range(1, parent_count)), "LTCE"]
        flags = [bool(rng.getrandbits(1)) for _ in range(parent_count)]
        if seed % 5 == 0:
            flags = [False] * parent_count
        elif not any(flags):
            flags[rng.randrange(parent_count)] = True
        entities = [
            _entity(
                entity_id,
                "Z" if entity_id == "LTCE" else f"J{index}",
                flags[index] if index < parent_count else False,
                is_ltce=entity_id == "LTCE",
            )
            for index, entity_id in enumerate(ids)
        ]
        edges = [_edge(owner, owned, 1.0) for owner, owned in zip(ids, ids[1:])]
        result = compute_ownership(_payload(entities, edges))
        row = _ltce(result)
        expected = float(any(flags))

        _assert_number(row["A_true"], expected, tol=PROPERTY_TOL)
        _assert_number(row["A_additive"], expected, tol=PROPERTY_TOL)


def test_o3_coverage_charge_and_uncovered_flow_conserve_one() -> None:
    for seed in range(60):
        payload = _random_dag_payload(100_000 + seed)
        result = compute_ownership(payload)
        row = _ltce(result)
        charged, external_leak, uncovered_at_upe = _reference_uncovered_flow(
            payload, "LTCE", row["R"]
        )

        _assert_float_mapping(row["charged_at"], charged, tol=PROPERTY_TOL)
        _assert_number(row["A_true"], sum(charged.values()), tol=PROPERTY_TOL)
        _assert_number(row["external_leak"], external_leak, tol=PROPERTY_TOL)
        _assert_number(
            row["external_leak"] + row["A_true"] + uncovered_at_upe,
            1.0,
            tol=PROPERTY_TOL,
        )


def test_qualified_ltce_never_self_charges_its_own_income() -> None:
    result = compute_ownership(
        _payload(
            [
                _entity("UPE", "X", False),
                _entity("LTCE", "Z", True, is_ltce=True),
            ],
            [_edge("UPE", "LTCE", 0.6)],
        )
    )
    row = _ltce(result)

    assert "LTCE" in row["R"]
    _assert_coverage(
        row,
        true=0.0,
        additive=0.0,
        charged_at={},
        external_leak=0.4,
    )


def test_jurisdiction_results_are_income_weighted_across_ltces() -> None:
    result = compute_ownership(
        _payload(
            [
                _entity("UPE", "X", True),
                _entity("LT1", "Z", False, is_ltce=True, income_weight=1.0),
                _entity("LT2", "Z", False, is_ltce=True, income_weight=3.0),
            ],
            [_edge("UPE", "LT1", 1.0), _edge("UPE", "LT2", 0.5)],
        )
    )
    jurisdiction = _jurisdiction(result)

    _assert_number(_ltce(result, "LT1")["A_true"], 1.0)
    _assert_number(_ltce(result, "LT2")["A_true"], 0.5)
    _assert_number(jurisdiction["A_true"], 0.625)
    _assert_number(jurisdiction["A_additive"], 0.625)
    _assert_number(jurisdiction["phi_true"], 0.625)
    _assert_number(jurisdiction["phi_additive"], 0.625)


def test_jurisdiction_blend_scales_large_finite_income_weights() -> None:
    result = compute_ownership(
        _payload(
            [
                _entity("UPE", "X", True),
                _entity("LT1", "Z", False, is_ltce=True, income_weight=1e308),
                _entity("LT2", "Z", False, is_ltce=True, income_weight=1e308),
            ],
            [_edge("UPE", "LT1", 1.0), _edge("UPE", "LT2", 0.5)],
        )
    )
    jurisdiction = _jurisdiction(result)

    _assert_number(jurisdiction["A_true"], 0.75)
    _assert_number(jurisdiction["A_additive"], 0.75)
    _assert_number(jurisdiction["phi_true"], 0.75)
    _assert_number(jurisdiction["phi_additive"], 0.75)


def test_verify_v3_warning_is_attached_to_ltce_output() -> None:
    row = _ltce(compute_ownership(_g2_payload()))
    assert _warning_has_prefix(row, "VERIFY-V3")


def test_verify_v4_warning_when_near_threshold_proxy_switches_off_ipe() -> None:
    result = compute_ownership(
        _payload(
            [
                _entity("UPE", "X", False),
                _entity("Q", "Y1", True),
                _entity("E", "Y2", True),
                _entity("LTCE", "Z", False, is_ltce=True),
            ],
            [
                _edge("UPE", "Q", 1.0),
                _edge("UPE", "E", 0.49),
                _edge("Q", "E", 0.51),
                _edge("E", "LTCE", 1.0),
            ],
        )
    )
    row = _ltce(result)

    assert set(row["R"]) == {"Q"}
    _assert_switched_off(row, "E", "2.1.3")
    assert _warning_has_prefix(row, "VERIFY-V4")


def test_verify_v5_warning_for_parallel_required_ipes() -> None:
    result = compute_ownership(
        _payload(
            [
                _entity("UPE", "X", False),
                _entity("P1", "Y1", True),
                _entity("P2", "Y2", True),
                _entity("LTCE", "Z", False, is_ltce=True),
            ],
            [
                _edge("UPE", "P1", 1.0),
                _edge("UPE", "P2", 1.0),
                _edge("P1", "LTCE", 0.5),
                _edge("P2", "LTCE", 0.5),
            ],
        )
    )
    row = _ltce(result)

    assert set(row["R"]) == {"P1", "P2"}
    _assert_coverage(row, true=1.0, additive=1.0, charged_at={"P1": 0.5, "P2": 0.5})
    assert _warning_has_prefix(row, "VERIFY-V5")


def test_invalid_graphs_are_rejected_with_clear_errors() -> None:
    cyclic = _payload(
        [
            _entity("UPE", "X", False),
            _entity("A", "Y1", False),
            _entity("B", "Y2", False),
            _entity("LTCE", "Z", False, is_ltce=True),
        ],
        [
            _edge("A", "B", 0.5),
            _edge("B", "A", 0.5),
            _edge("UPE", "LTCE", 1.0),
        ],
    )
    with pytest.raises(ValueError, match="(?i)cycle|acyclic"):
        compute_ownership(cyclic)

    excessive_incoming = _payload(
        [
            _entity("UPE", "X", False),
            _entity("P", "Y", False),
            _entity("LTCE", "Z", False, is_ltce=True),
        ],
        [
            _edge("UPE", "P", 1.0),
            _edge("UPE", "LTCE", 0.6),
            _edge("P", "LTCE", 0.5),
        ],
    )
    with pytest.raises(ValueError, match="(?i)share|ownership"):
        compute_ownership(excessive_incoming)


def test_direct_dataclass_input_obeys_json_scalar_validation() -> None:
    with pytest.raises(ValueError, match="share"):
        OwnershipEdge("UPE", "LTCE", -0.25)
    with pytest.raises(ValueError, match="iir_qualified"):
        OwnershipEntity("UPE", "X", iir_qualified=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="income_weight"):
        OwnershipEntity("LTCE", "Z", is_ltce=True, income_weight=math.inf)
    with pytest.raises(ValueError, match="sbs_group"):
        OwnershipGroupFlags(sbs_group=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="qdmtt"):
        OwnershipJurisdictionFlags(qdmtt=1)  # type: ignore[arg-type]


def test_direct_ownership_problem_is_normalized_and_validated() -> None:
    problem = OwnershipProblem(
        entities=[
            OwnershipEntity("UPE", "X", True),
            OwnershipEntity("LTCE", "Z", False, True),
        ],  # type: ignore[arg-type]
        edges=[OwnershipEdge("UPE", "LTCE", 0.5)],  # type: ignore[arg-type]
        group_flags=OwnershipGroupFlags(),
        jurisdiction_flags={"Z": OwnershipJurisdictionFlags()},
    )
    assert isinstance(problem.entities, tuple)
    assert isinstance(problem.edges, tuple)
    _assert_number(_ltce(compute_ownership(problem))["A_true"], 0.5)

    with pytest.raises(ValueError, match="OwnershipEntity"):
        OwnershipProblem(
            entities=[{"id": "UPE"}],  # type: ignore[list-item]
            edges=(),
            group_flags=OwnershipGroupFlags(),
            jurisdiction_flags={},
        )
    with pytest.raises(ValueError, match="OwnershipJurisdictionFlags"):
        OwnershipProblem(
            entities=(OwnershipEntity("UPE", "X"),),
            edges=(),
            group_flags=OwnershipGroupFlags(),
            jurisdiction_flags={"Z": {"qdmtt": False}},  # type: ignore[dict-item]
        )


def test_indirect_ownership_sums_parallel_records_and_diamond_paths() -> None:
    payload = _payload(
        [
            _entity("UPE", "X", True),
            _entity("A", "Y1", False),
            _entity("B", "Y2", False),
            _entity("LTCE", "Z", False, is_ltce=True),
        ],
        [
            _edge("UPE", "A", 0.5),
            _edge("UPE", "A", 0.2),
            _edge("UPE", "B", 0.4),
            _edge("A", "LTCE", 0.6),
            _edge("B", "LTCE", 0.4),
        ],
    )

    _assert_number(indirect_ownership(payload, "UPE", "A"), 0.7)
    _assert_number(indirect_ownership(payload, "UPE", "LTCE"), 0.58)
    _assert_number(_ltce(compute_ownership(payload))["A_true"], 0.58)


def test_pope_threshold_is_strictly_above_twenty_percent_external() -> None:
    def popes_at(upe_share: float) -> set[str]:
        result = compute_ownership(
            _payload(
                [
                    _entity("UPE", "X", False),
                    _entity("P", "Y", True),
                    _entity("LTCE", "Z", False, is_ltce=True),
                ],
                [_edge("UPE", "P", upe_share), _edge("P", "LTCE", 1.0)],
            )
        )
        return set(_ltce(result)["popes"])

    assert "P" not in popes_at(0.8)
    assert "P" in popes_at(0.79)


def test_pope_whole_ownership_tolerance_boundary_is_inclusive() -> None:
    def required_at(share: float) -> set[str]:
        result = compute_ownership(
            _payload(
                [
                    _entity("UPE", "X", False),
                    _entity("Q", "Y1", True),
                    _entity("E", "Y2", True),
                    _entity("LTCE", "Z", False, is_ltce=True),
                ],
                [
                    _edge("UPE", "Q", 0.7),
                    _edge("Q", "E", share),
                    _edge("E", "LTCE", 1.0),
                ],
            )
        )
        return set(_ltce(result)["R"])

    threshold = 1.0 - WHOLE_OWNERSHIP_TOL
    assert required_at(threshold) == {"Q"}
    assert required_at(threshold - 1e-10) == {"Q", "E"}


def test_ipe_control_proxy_is_strictly_above_fifty_percent() -> None:
    def required_at(share: float) -> set[str]:
        # Spell out the exact submitted decimal complement. Computing
        # ``1.0 - share`` would serialize the upper case as
        # 0.49999999900000003 and make the input genuinely exceed 100%.
        direct_share = 0.5 if share == 0.5 else 0.499999999
        result = compute_ownership(
            _payload(
                [
                    _entity("UPE", "X", False),
                    _entity("Q", "Y1", True),
                    _entity("E", "Y2", True),
                    _entity("LTCE", "Z", False, is_ltce=True),
                ],
                [
                    _edge("UPE", "Q", 1.0),
                    _edge("UPE", "E", direct_share),
                    _edge("Q", "E", share),
                    _edge("E", "LTCE", 1.0),
                ],
            )
        )
        return set(_ltce(result)["R"])

    assert required_at(0.50) == {"Q", "E"}
    assert required_at(0.500000001) == {"Q"}


def test_composite_paths_do_not_round_across_pope_threshold() -> None:
    result = compute_ownership(
        _payload(
            [
                _entity("UPE", "X", True),
                _entity("Q", "Y1", False),
                _entity("E", "Y2", True),
                _entity("LTCE", "Z", False, is_ltce=True),
            ],
            [
                _edge("UPE", "Q", 1.0),
                _edge("UPE", "E", 0.7),
                _edge("Q", "E", 0.1),
                _edge("E", "LTCE", 1.0),
            ],
        )
    )
    row = _ltce(result)

    assert "E" not in row["popes"]
    assert set(row["R"]) == {"UPE"}
    _assert_coverage(row, true=0.8, additive=1.0, charged_at={"UPE": 0.8})


def test_composite_paths_do_not_round_across_ipe_control_threshold() -> None:
    result = compute_ownership(
        _payload(
            [
                _entity("UPE", "X", False),
                _entity("Q", "Y1", True),
                _entity("A", "Y2", False),
                _entity("B", "Y3", False),
                _entity("C", "Y4", False),
                _entity("E", "Y5", True),
                _entity("LTCE", "Z", False, is_ltce=True),
            ],
            [
                _edge("UPE", "Q", 1.0),
                _edge("Q", "A", 0.02),
                _edge("UPE", "A", 0.98),
                _edge("Q", "B", 0.89),
                _edge("UPE", "B", 0.11),
                _edge("UPE", "C", 1.0),
                _edge("A", "E", 0.08),
                _edge("B", "E", 0.56),
                _edge("C", "E", 0.36),
                _edge("E", "LTCE", 1.0),
            ],
        )
    )
    row = _ltce(result)

    assert set(row["R"]) == {"Q", "E"}
    _assert_coverage(row, true=1.0, additive=1.0, charged_at={"E": 1.0})


def test_composite_paths_do_not_round_below_whole_ownership_tolerance() -> None:
    result = compute_ownership(
        _payload(
            [
                _entity("UPE", "X", False),
                _entity("Q", "Y1", True),
                _entity("M", "Y2", False),
                _entity("E", "Y3", True),
                _entity("LTCE", "Z", False, is_ltce=True),
            ],
            [
                _edge("UPE", "Q", 0.7),
                _edge("Q", "M", 1.0),
                _edge("Q", "E", 0.699999999),
                _edge("M", "E", 0.3),
                _edge("E", "LTCE", 1.0),
            ],
        )
    )
    row = _ltce(result)

    assert set(row["R"]) == {"Q"}
    _assert_switched_off(row, "E", "2.1.5")
    _assert_coverage(
        row,
        true=0.999999999,
        additive=1.0,
        charged_at={"Q": 0.999999999},
        external_leak=1e-9,
    )
