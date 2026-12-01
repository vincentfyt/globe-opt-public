"""One-at-a-time adoption, eligibility, material movement and hand economics."""
from dataclasses import replace
import pytest
from experiments import qdmtt_adoption as q
from globe_opt.evaluate import evaluate
from globe_opt.model import GlobeProblem,Jurisdiction
from globe_opt.solver import solve
from globe_opt.enumeration import solve_enumeration


def fixture():
    return GlobeProblem((Jurisdiction('A',.05,0,0,.1,0,100),
                         Jurisdiction('B',.12,0,0,0,0,100)),80,.15)


def test_adoption_changes_only_selected_phi_and_is_not_cumulative():
    base=fixture()
    first=q.adoption_problem(base,0)
    second=q.adoption_problem(base,1)
    assert first.jurisdictions==(replace(base.jurisdictions[0],phi=1),base.jurisdictions[1])
    assert second.jurisdictions==(base.jurisdictions[0],replace(base.jurisdictions[1],phi=1))
    assert first.I_total==second.I_total==base.I_total
    assert first.t_min==second.t_min==.15
    assert base.jurisdictions[0].phi==.1


def test_eligibility_uses_etr_and_keeps_sheltered_low_taxed_rows():
    base=GlobeProblem((Jurisdiction('sheltered',.05,100,0,.2,0,100),
                       Jurisdiction('qd',.05,0,0,1,0,100),
                       Jurisdiction('at_threshold',.15,0,0,.2,0,100),
                       Jurisdiction('zero_income',.05,0,0,.2,0,100)),60,.15)
    assert q.eligible_indices(base,evaluate(base,(20,20,20,0)))==[0]
    assert evaluate(base,(20,20,20,0)).reports[0].collected_top_up==0


def test_hand_adoption_moves_income_and_doubles_total_tax():
    # Before: A costs .05+.1*(.15-.05)=.06 per income, B costs .12.
    # After A's QDMTT, A costs .15; all 80 moves to B. T:4.8 -> 9.6.
    base=fixture()
    before=solve(base)
    after=solve(q.adoption_problem(base,0))
    row=q.compute_case(base,0,before,after)
    assert row['T_before']==pytest.approx(4.8)
    assert row['T_after']==pytest.approx(9.6)
    assert row['tax_increase_fraction']==pytest.approx(1)
    assert row['topup_before']==pytest.approx(.8)
    assert row['topup_after']==0
    assert row['adopter_income_loss']==80
    assert row['state']=='collapse'
    assert row['largest_absorber']=='B'
    assert row['largest_absorber_gain']==80
    assert row['reoptimization_benefit']==pytest.approx(2.4)
    assert row['other_tau_below_t_min']==1
    audit=q.audit_pair(base,0,before,after,solve_enumeration(base))
    assert audit['collapse_classification_agrees'] is True
    assert audit['enum_delta_T']==pytest.approx(4.8)


def test_material_loss_is_strictly_above_one_percent_with_numeric_floor():
    base=fixture()
    row=q.movement(base,(80,0),(79.2,.8),0)
    assert row['state']=='stays_put'
    assert row['material_loss_threshold']==.8
    assert q.movement(base,(80,0),(79,1),0)['state']=='collapse'
    assert q.movement(base,(10,70),(11,69),0)['state']=='income_gain'


def test_net_recipient_gains_do_not_imply_bilateral_transfers():
    base=GlobeProblem(tuple(Jurisdiction(str(i),.1,0,0,.1,0,100) for i in range(3)),100)
    row=q.movement(base,(40,40,20),(30,20,50),0)
    assert row['adopter_income_loss']==10
    assert row['largest_absorber_gain']==30
    assert row['gross_income_reallocated']==30
    assert row['delta_allocation']==[-10,-20,30]


def test_verification_handles_missing_enumeration_without_counting_it():
    case={'before':{'objective_certified':False},'after':{'objective_certified':True},'enumeration':None}
    assert q.verified_pair(case) is False
    case['enumeration']={'before':{'enum_objective_agrees':True},'after':{'enum_objective_agrees':True}}
    assert q.verified_pair(case) is True


def test_old_arrangement_status_does_not_confuse_movement_with_necessity():
    case={'enumeration':None,'after':{'lower':10},'T_after':10,'T_after_at_before_allocation':10}
    assert q.unchanged_arrangement_status(case)=='still_optimal_verified'
    case['T_after_at_before_allocation']=11
    assert q.unchanged_arrangement_status(case)=='strictly_suboptimal_verified'
    case['T_after_at_before_allocation']=10
    case['after']['lower']=9.99
    assert q.unchanged_arrangement_status(case)=='unresolved_certificate_gap'
