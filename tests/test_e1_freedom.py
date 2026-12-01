"""Budget-reachability arithmetic and exhaustive observed top-up groups."""
import pytest
from experiments import e1_freedom as e1


def test_effective_width_matches_hand_budget_caps():
    # L=(10,20,30), U=(15,120,50), total=72 leaves movable=12.
    # Reachable U=(15,32,42), hence widths=(5,12,12) and sum=29.
    actual=e1.freedom_measures(72,[10,20,30],[15,120,50])
    assert actual == dict(movable_income=12,slack_share=12/72,effective_width=29/72)


def test_requested_measure_at_aggregate_lower_and_upper_bounds():
    assert e1.freedom_measures(60,[10,20,30],[15,120,50]) == dict(movable_income=0,slack_share=0,effective_width=0)
    # The requested measure stays positive at sum(U), though allocation is
    # unique. This documents its upper-bound limitation, not a new metric.
    assert e1.freedom_measures(185,[10,20,30],[15,120,50]) == dict(movable_income=125,slack_share=125/185,effective_width=125/185)


@pytest.mark.parametrize("before,after,tax_after,expected",[
    (0,0,8,"both_zero"),
    (2,1,8,"positive_baseline_falls"),
    (1,2,8,"positive_baseline_rises_total_falls"),
    (0,2,8,"zero_to_positive_total_falls"),
    (2,2,8,"positive_unchanged"),
    (1,2,11,"positive_baseline_rises_total_not_falling"),
    (0,2,11,"zero_to_positive_total_not_falling"),
])
def test_groups_distinguish_topup_and_total_tax(before,after,tax_after,expected):
    assert e1.topup_group(before,after,10,tax_after) == expected


def test_tiny_positive_topup_is_only_zero_in_explicit_sensitivity():
    assert e1.topup_group(0,1e-15,10,8) == "zero_to_positive_total_falls"
    assert e1.topup_group(0,1e-15,10,8,tolerance=1e-12) == "both_zero"


def test_group_distributions_account_for_every_instance():
    rows=[dict(instance=0,topup_baseline=0,topup_optimized=0,T_baseline=10,T_optimized=8,saving=.2),
          dict(instance=1,topup_baseline=1,topup_optimized=2,T_baseline=10,T_optimized=6,saving=.4)]
    groups,assignments=e1.group_distributions(rows)
    assert sum(g["n"] for g in groups.values())==2
    assert assignments=={"0":"both_zero","1":"positive_baseline_rises_total_falls"}
    assert groups["both_zero"]["median"]==.2
    assert groups["positive_baseline_rises_total_falls"]["median"]==.4
    assert groups["positive_baseline_falls"]["n"]==0
    assert groups["positive_baseline_falls"]["median"] is None
