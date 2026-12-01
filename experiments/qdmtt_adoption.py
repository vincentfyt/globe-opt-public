"""One-at-a-time QDMTT adoption experiment via public solve(), at fixed t_min.

python -m experiments.qdmtt_adoption --seed 20260917 --instances 2000 --n-min 3 --n-max 12 --K 20 --output-dir artifacts/experiments/qdmtt-adoption
"""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import platform
import random
import numpy as np
import scipy
from experiments.run_batch import generate_seeded_problem,_summary_metadata
from experiments.e1_distribution import sha,saving_summary,write_csv
from experiments.t_min_sweep import tolerance,verify_enumeration,ExperimentViolation,primitive_record
from globe_opt.enumeration import solve_enumeration
from globe_opt.evaluate import evaluate
from globe_opt.model import GlobeProblem
from globe_opt.solver import solve

T_MIN=.15
ETR_TOL=1e-10
LOSS_SHARE=.01
MOVE_TOL=1e-6
FEATURES=('adopter_tau','adopter_income_share_before','sheltered_share_before','other_tau_below_t_min')


def eligible_indices(problem,evaluation):
    return [i for i,(j,r) in enumerate(zip(problem.jurisdictions,evaluation.reports,strict=True))
            if j.phi<1 and r.rho is not None and r.rho<problem.t_min-ETR_TOL]


def adoption_problem(base,index):
    jurisdictions=tuple(replace(j,phi=1.0) if i==index else j for i,j in enumerate(base.jurisdictions))
    return GlobeProblem(jurisdictions,base.I_total,base.t_min)


def movement(problem,before,after,index):
    delta=[b-a for a,b in zip(before,after,strict=True)]
    j=problem.jurisdictions[index]
    threshold=max(LOSS_SHARE*before[index],MOVE_TOL*max(1,j.I_max-j.I_min))
    loss=before[index]-after[index]
    state='collapse' if loss>threshold else 'income_gain' if -loss>threshold else 'stays_put'
    gains=[(d,k) for k,d in enumerate(delta) if k!=index and d>MOVE_TOL*max(1,problem.jurisdictions[k].I_max-problem.jurisdictions[k].I_min)]
    largest=max(gains,key=lambda item:(item[0],-item[1])) if gains else None
    return {'delta_I_adopter':delta[index],'adopter_income_loss':max(0,loss),
            'adopter_loss_fraction':max(0,loss)/before[index] if before[index]>0 else None,
            'material_loss_threshold':threshold,'state':state,'delta_allocation':delta,
            'gross_income_reallocated':.5*math.fsum(abs(d) for d in delta),
            'any_allocation_change':any(abs(d)>MOVE_TOL*max(1,j.I_max-j.I_min) for d,j in zip(delta,problem.jurisdictions,strict=True)),
            'largest_absorber':problem.jurisdictions[largest[1]].name if largest else None,
            'largest_absorber_index':largest[1] if largest else None,'largest_absorber_gain':largest[0] if largest else 0}


def result_record(result):
    return {'T':result.achieved,'C':result.evaluation.C_total,'topup':result.evaluation.collected_top_up_total,
            'allocation':list(result.allocation),'lower':result.lower,'gamma':result.gamma,'eps_sum':result.eps_sum,
            'objective_certified':result.gamma<=tolerance(result.achieved,result.lower)}


def compute_case(base,index,before,after):
    changed=adoption_problem(base,index)
    fixed=evaluate(changed,before.allocation)
    tol=tolerance(before.achieved,after.achieved)
    # A phi increase cannot lower the true optimum. Do not silently hide a
    # numerical decrease or confuse two approximate point estimates with proof.
    if after.achieved<before.lower-tol:
        raise ExperimentViolation('solver_bug_QDMTT_reduces_certified_total_tax',
                                  {'before_lower':before.lower,'after_T':after.achieved})
    if after.lower>fixed.total+tol:
        raise ExperimentViolation('solver_bug_after_lower_exceeds_feasible_before_allocation',
                                  {'after_lower':after.lower,'fixed_allocation_T':fixed.total})
    r=before.evaluation.reports[index]
    j=base.jurisdictions[index]
    increase=after.achieved-before.achieved
    return {'adopter':j.name,'adopter_index':index,'adopter_tau':j.tau,'phi_before':j.phi,'phi_after':1.,
            'rho_before':r.rho,'I_before':r.I,'I_after':after.allocation[index],
            'adopter_income_share_before':r.I/base.I_total,
            'sheltered_share_before':math.fsum(min(k.S,ev.I) for k,ev in zip(base.jurisdictions,before.evaluation.reports,strict=True))/base.I_total,
            'other_tau_below_t_min':sum(k.tau<base.t_min for n,k in enumerate(base.jurisdictions) if n!=index),
            'T_before':before.achieved,'T_after':after.achieved,'delta_T':increase,
            'tax_increase_fraction':increase/before.achieved if before.achieved!=0 else None,
            'topup_before':before.evaluation.collected_top_up_total,'topup_after':after.evaluation.collected_top_up_total,
            'C_before':before.evaluation.C_total,'C_after':after.evaluation.C_total,
            'T_after_at_before_allocation':fixed.total,'reoptimization_benefit':fixed.total-after.achieved,
            'cost_lower_bound':after.lower-before.achieved,'cost_upper_bound':after.achieved-before.lower,
            'negative_delta_beyond_tolerance':increase < -tol,
            'before':result_record(before),'after':result_record(after),
            **movement(base,before.allocation,after.allocation,index)}


def audit_pair(base,index,before,after,before_enum):
    changed=adoption_problem(base,index)
    after_enum=solve_enumeration(changed)
    before_audit=verify_enumeration(before,before_enum)
    after_audit=verify_enumeration(after,after_enum)
    public_move=movement(base,before.allocation,after.allocation,index)
    enum_move=movement(base,before_enum.allocation,after_enum.allocation,index)
    return {'before':before_audit,'after':after_audit,
            'before_allocation_differs':allocation_differs(base,before.allocation,before_enum.allocation),
            'after_allocation_differs':allocation_differs(base,after.allocation,after_enum.allocation),
            'before_enum_allocation':list(before_enum.allocation),'after_enum_allocation':list(after_enum.allocation),
            'enum_state':enum_move['state'],'public_state':public_move['state'],
            'collapse_classification_agrees':(enum_move['state']=='collapse')==(public_move['state']=='collapse'),
            'before_adopter_income_agrees':abs(before.allocation[index]-before_enum.allocation[index])<=public_move['material_loss_threshold'],
            'after_adopter_income_agrees':abs(after.allocation[index]-after_enum.allocation[index])<=public_move['material_loss_threshold'],
            'enum_delta_T':after_enum.achieved-before_enum.achieved,
            'enum_adopter_loss':enum_move['adopter_income_loss']}


def verified_pair(case):
    return all(case[stage]['objective_certified'] or bool(case['enumeration'] and case['enumeration'][stage]['enum_objective_agrees'])
               for stage in ('before','after'))


def unchanged_arrangement_status(case):
    lower=case['enumeration']['after']['T_enum'] if case['enumeration'] else case['after']['lower']
    fixed=case['T_after_at_before_allocation']
    tol=tolerance(fixed,case['T_after'])
    if fixed<=lower+tol:
        return 'still_optimal_verified'
    if fixed>case['T_after']+tol:
        return 'strictly_suboptimal_verified'
    return 'unresolved_certificate_gap'


def allocation_differs(problem,left,right):
    return any(abs(a-b)>MOVE_TOL*max(1,j.I_max-j.I_min)
               for j,a,b in zip(problem.jurisdictions,left,right,strict=True))


def summarize(metadata,bases,before_rows,cases):
    groups={label:[c for c in cases if c['state']==label] for label in ('collapse','stays_put','income_gain')}
    fractions=[c['tax_increase_fraction'] for c in cases if c['tax_increase_fraction'] is not None]
    small=[c for c in cases if c['enumeration'] is not None]
    collapsed=groups['collapse']
    by_loss=max(collapsed,key=lambda c:c['adopter_income_loss']) if collapsed else None
    by_fraction=max(collapsed,key=lambda c:c['adopter_loss_fraction']) if collapsed else None
    selected={f"{c['instance']}:{c['adopter_index']}":c for c in (by_loss,by_fraction) if c}
    original_status=Counter(c['unchanged_arrangement_status'] for c in cases)
    report={'unchanged_arrangement_status':dict(original_status),
            'material_collapse_but_before_arrangement_still_optimal':sum(c['state']=='collapse' and c['unchanged_arrangement_status']=='still_optimal_verified' for c in cases),
            'material_collapse_and_before_arrangement_strictly_suboptimal':sum(c['state']=='collapse' and c['unchanged_arrangement_status']=='strictly_suboptimal_verified' for c in cases),
            'metadata':metadata,'status':'complete','generated_instances':len(bases),'adoption_cases':len(cases),
            'instances_with_eligible_adopters':sum(bool(r['eligible_indices']) for r in before_rows),
            'tax_increase_fraction_distribution':saving_summary(fractions),
            'zero_before_T_exclusions':len(cases)-len(fractions),
            'zero_delta_T_within_numeric_tolerance':sum(abs(c['delta_T'])<=tolerance(c['T_before'],c['T_after']) for c in cases),
            'negative_delta_beyond_tolerance':sum(c['negative_delta_beyond_tolerance'] for c in cases),
            'movement_groups':{label:{'n':len(rows),'share':len(rows)/len(cases) if cases else None,
                                      'tax_increase_fraction':saving_summary([c['tax_increase_fraction'] for c in rows if c['tax_increase_fraction'] is not None]),
                                      'characteristics':{key:saving_summary([c[key] for c in rows]) for key in FEATURES}}
                               for label,rows in groups.items()},
            'any_allocation_change_count':sum(c['any_allocation_change'] for c in cases),
            'certificates':{'cases_with_both_optima_verified':sum(verified_pair(c) for c in cases),
                            'nonnegative_tax_increase_certified_by_bounds':sum(c['cost_lower_bound']>=-tolerance(c['T_before'],c['T_after']) for c in cases)},
            'enumeration':{'selection':'All generated n<=4 before instances; all public-before-eligible adopters for those instances',
                           'before_instances':sum(r['enumeration'] is not None for r in before_rows),'adoption_pairs':len(small),
                           'before_objective_disagreements':sum(not r['enumeration']['enum_objective_agrees'] for r in before_rows if r['enumeration']),
                           'after_objective_disagreements':sum(not c['enumeration']['after']['enum_objective_agrees'] for c in small),
                           'before_topup_disagreements':sum(not r['enumeration']['enum_topup_agrees'] for r in before_rows if r['enumeration']),
                           'after_topup_disagreements':sum(not c['enumeration']['after']['enum_topup_agrees'] for c in small),
                           'pairs_with_different_before_or_after_allocation':sum(c['enumeration']['before_allocation_differs'] or c['enumeration']['after_allocation_differs'] for c in small),
                           'collapse_classification_disagreements':sum(not c['enumeration']['collapse_classification_agrees'] for c in small),
                           'before_eligibility_set_disagreements':sum(r['enum_eligible_indices']!=r['eligible_indices'] for r in before_rows if r['enumeration']),
                           'public_collapse_count':sum(c['state']=='collapse' for c in small),
                           'enum_collapse_count_same_pairs':sum(c['enumeration']['enum_state']=='collapse' for c in small),
                           'classification_disagreement_cases':[{'instance':c['instance'],'adopter':c['adopter'],'public_state':c['state'],'enum_state':c['enumeration']['enum_state'],
                                                                'before_T_difference':c['enumeration']['before']['T_minus_enum'],'after_T_difference':c['enumeration']['after']['T_minus_enum']}
                                                               for c in small if not c['enumeration']['collapse_classification_agrees']]},
            'largest_absolute_collapse':{'instance':by_loss['instance'],'adopter':by_loss['adopter']} if by_loss else None,
            'largest_proportional_collapse':{'instance':by_fraction['instance'],'adopter':by_fraction['adopter']} if by_fraction else None,
            'largest_cases':{key:{'parameters':primitive_record(bases[c['instance']],c['instance']),'case':c} for key,c in selected.items()}}
    return report


def audit_largest(report,bases):
    audits=[]
    for record in report['largest_cases'].values():
        case=record['case']
        base=bases[case['instance']]
        index=case['adopter_index']
        counter=adoption_problem(base,index)
        enums=[]
        for problem,name in ((base,'before'),(counter,'after')):
            ref=solve_enumeration(problem,max_jurisdictions=max(10,len(base.jurisdictions)))
            point=case[name]
            if not point['lower']-tolerance(point['T'],ref.achieved)<=ref.achieved<=point['T']+tolerance(point['T'],ref.achieved):
                raise ExperimentViolation('largest_case_enumeration_outside_certificate',{'instance':case['instance'],'stage':name})
            enums.append(ref)
        delta=movement(base,enums[0].allocation,enums[1].allocation,index)
        audits.append({'instance':case['instance'],'adopter':case['adopter'],'n':len(base.jurisdictions),
                       'before_T_enum':enums[0].achieved,'after_T_enum':enums[1].achieved,
                       'before_T_agrees':abs(enums[0].achieved-case['T_before'])<=tolerance(enums[0].achieved,case['T_before']),
                       'after_T_agrees':abs(enums[1].achieved-case['T_after'])<=tolerance(enums[1].achieved,case['T_after']),
                       'before_enum_allocation':list(enums[0].allocation),'after_enum_allocation':list(enums[1].allocation),
                       'enum_state':delta['state'],'enum_adopter_loss':delta['adopter_income_loss']})
    report['largest_case_enumeration']=audits


def render(report):
    lines=['# QDMTT adoption experiment','',f"Seed {report['metadata']['seed']}; {report['generated_instances']} instances; {report['adoption_cases']} eligible one-at-a-time adoptions.",
           '', '## Tax increase as fraction of before T','','```json',json.dumps(report['tax_increase_fraction_distribution'],indent=2),'```','']
    def table(headers,rows):
        lines.append('| '+' | '.join(headers)+' |')
        lines.append('| '+' | '.join('---' for _ in headers)+' |')
        lines.extend('| '+' | '.join(map(str,row))+' |' for row in rows)
        lines.append('')
    lines+=['## Material income changes','']
    table(['State','N','Share'],[[k,v['n'],v['share']] for k,v in report['movement_groups'].items()])
    table(['Characteristic','State','N','Min','Q25','Median','Q75','Max'],
          [[key,label,stats['n'],*[stats[k] for k in ('min','q25','median','q75','max')]]
           for label,group in report['movement_groups'].items() for key,stats in group['characteristics'].items()])
    lines+=['## Does the old arrangement remain optimal?','',json.dumps(report['unchanged_arrangement_status']),'',
            f"{report['material_collapse_but_before_arrangement_still_optimal']} materially falling adopter allocations can nevertheless retain their original allocation at the new optimum. These are not necessary collapses of the current arrangement.",'',
            'These flags compare the old allocation evaluated under the new phi against enumeration or objective bounds, rather than assuming a changed optimizer output makes the old allocation invalid.','']
    for title,key in (('Enumeration audit','enumeration'),('Certificates','certificates'),('Additional largest-case enumeration','largest_case_enumeration')):
        lines+=['## '+title,'','```json',json.dumps(report[key],indent=2),'```','']
    for name,record in report['largest_cases'].items():
        case=record['case']
        lines+=['## Case '+name+'; adopter '+case['adopter'],'',f"I_total={record['parameters']['I_total']}; t_min=0.15.",'',
                f"T: {case['T_before']} -> {case['T_after']}; increase fraction={case['tax_increase_fraction']}.",'',
                f"Collected top-up: {case['topup_before']} -> {case['topup_after']}; covered tax: {case['C_before']} -> {case['C_after']}.",'',
                f"Adopter loss={case['adopter_income_loss']}; fraction lost={case['adopter_loss_fraction']}; largest absorber={case['largest_absorber']}, net gain={case['largest_absorber_gain']}.",'']
        table(['Name','tau','S','D','phi before','phi after','I_min','I_max','I before','I after','Delta I'],
              [[j['name'],j['tau'],j['S'],j['D'],j['phi'],1 if i==case['adopter_index'] else j['phi'],j['I_min'],j['I_max'],
                case['before']['allocation'][i],case['after']['allocation'][i],case['delta_allocation'][i]]
               for i,j in enumerate(record['parameters']['jurisdictions'])])
    lines+=['## Reproduce','','```sh',report['metadata']['command'],'```','','## Conventions','',
            *['- '+key+': '+str(value) for key,value in report['metadata']['protocol'].items()],'']
    return '\n'.join(lines)


def run(args):
    output=args.output_dir
    output.mkdir(parents=True,exist_ok=True)
    rng=random.Random(args.seed)
    bases=[generate_seeded_problem(rng,i,t_min=T_MIN,sample_qdmtt=True,sample_zero_s=True,n_min=args.n_min,n_max=args.n_max)
           for i in range(args.instances)]
    metadata={**_summary_metadata(args.seed,args.instances,args.K,args.n_min,args.n_max),'t_min':T_MIN,
              'analysis_versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__},
              'source_hashes':{str(p):sha(p) for p in (Path(__file__),Path('experiments/run_batch.py'),*sorted(Path('globe_opt').glob('*.py')))},
              'command':f'python -m experiments.qdmtt_adoption --seed {args.seed} --instances {args.instances} --n-min {args.n_min} --n-max {args.n_max} --K {args.K} --output-dir {output}',
              'protocol':{'counterfactual':'For each eligible j independently, set only phi_j to 1 from the original generated instance; no cumulative adoptions.',
                          'eligibility':f'Generated phi<1; before-optimum evaluator rho defined and rho<t_min-{ETR_TOL}. Near-cure values excluded as numerical borderline, not genuine low ETR. Carve-out-sheltered low ETR rows remain eligible.',
                          'material_collapse':f'I_before_j-I_after_j > max({LOSS_SHARE}*I_before_j,{MOVE_TOL}*max(1,I_max_j-I_min_j)). Stays put is absolute change within this threshold; gains are separate.',
                          'characteristics':'adopter tau, its before-optimum income share, group sheltered_share evaluated at BEFORE OPTIMUM, number of other tau<t_min jurisdictions (regardless of phi, substance or remaining capacity).',
                          'weighting':'Each eligible (instance,j) is one equally weighted observation; several observations can share an instance. No causal inference across characteristic groups.',
                          'movement':'All jurisdiction net changes saved; gross reallocation=.5*sum(abs(delta_I)). Largest absorber is the largest material positive net change excluding j. Net changes do not identify bilateral transfer flows.',
                          'cost':'(T_after-T_before)/T_before; null for zero before T. No clipping. Also evaluate the before allocation under new phi to report reoptimization benefit.',
                          'old_arrangement':'Evaluate the entire before allocation at new phi: if its cost matches an enumerated optimum or lower certificate, it remains optimal; if another feasible allocation is cheaper, it is strictly suboptimal. Otherwise certificate gap leaves status unresolved.',
                          'largest':'Primary largest collapse by absolute adopter income loss; maximum proportional loss is reported separately.',
                          'verification':'All n<=4 original instances and every public-before-eligible adoption pair enumerated. Eligibility remains selected by public solve; differences in enum eligibility recorded. Equal total tax does not imply equal top-up or allocation.',
                          'numerics':'Tax comparisons use 1e-8+1e-10*max(abs(values)); before/after lower, achieved, gamma and eps_sum retained. Bound contradictions abort; approximate negative point-estimate changes are flagged, not clamped.'}}
    (output/'inputs.json').write_text(json.dumps({'metadata':metadata,'instances':[primitive_record(p,i) for i,p in enumerate(bases)]},indent=2)+'\n',encoding='utf-8')
    cases,before_rows,changes=[],[],[]
    instance,index=-1,None
    try:
        for instance,base in enumerate(bases):
            before=solve(base,K=args.K)
            eligible=eligible_indices(base,before.evaluation)
            before_enum=solve_enumeration(base) if len(base.jurisdictions)<=4 else None
            before_rows.append({'instance':instance,**result_record(before),'eligible_indices':eligible,
                                'enumeration':verify_enumeration(before,before_enum) if before_enum else None,
                                'enum_eligible_indices':eligible_indices(base,before_enum.evaluation) if before_enum else None})
            for index in eligible:
                after_problem=adoption_problem(base,index)
                after=solve(after_problem,K=args.K)
                case={'instance':instance,'seed':args.seed,'n':len(base.jurisdictions),'t_min':T_MIN,'K':args.K,
                      **compute_case(base,index,before,after)}
                case['enumeration']=audit_pair(base,index,before,after,before_enum) if before_enum else None
                case['unchanged_arrangement_status']=unchanged_arrangement_status(case)
                cases.append(case)
                for k,j in enumerate(base.jurisdictions):
                    changes.append({'instance':instance,'adopter':case['adopter'],'jurisdiction':j.name,'is_adopter':k==index,
                                    'I_before':before.allocation[k],'I_after':after.allocation[k],'delta_I':case['delta_allocation'][k]})
            if (instance+1)%100==0: print(f'Completed {instance+1}/{args.instances}; adoption cases={len(cases)}',flush=True)
        report=summarize(metadata,bases,before_rows,cases)
        audit_largest(report,bases)
    except Exception as exc:
        bug={'status':'aborted','instance':instance,'adopter_index':index,
             'kind':exc.kind if isinstance(exc,ExperimentViolation) else 'experiment_exception',
             'details':exc.details if isinstance(exc,ExperimentViolation) else repr(exc),
             'parameters':primitive_record(bases[instance],instance) if instance>=0 else None,'metadata':metadata}
        (output/'bug.json').write_text(json.dumps(bug,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(bug,indent=2),flush=True)
        return 2
    (output/'cases.json').write_text(json.dumps(cases,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    write_csv(output/'cases.csv',cases)
    write_csv(output/'before.csv',before_rows)
    write_csv(output/'income_changes.csv',changes)
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (output/'report.md').write_text(render(report),encoding='utf-8')
    print(json.dumps({key:report[key] for key in ('adoption_cases','tax_increase_fraction_distribution','zero_before_T_exclusions','negative_delta_beyond_tolerance','enumeration','certificates','largest_absolute_collapse','largest_proportional_collapse')},indent=2))
    return 0


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=20260917)
    parser.add_argument('--instances',type=int,default=2000)
    parser.add_argument('--n-min',type=int,default=3)
    parser.add_argument('--n-max',type=int,default=12)
    parser.add_argument('--K',type=int,default=20)
    parser.add_argument('--output-dir',type=Path,default=Path('artifacts/experiments/qdmtt-adoption'))
    args=parser.parse_args(argv)
    if args.instances<1: parser.error('instances must be positive')
    return run(args)


if __name__=='__main__':
    raise SystemExit(main())
