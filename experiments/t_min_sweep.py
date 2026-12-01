"""Seeded fixed-instance minimum-tax-rate experiment via public solve().

python -m experiments.t_min_sweep --seed 20260916 --instances 2000 --n-min 3 --n-max 12 --K 20 --output-dir artifacts/experiments/t-min
Stops on any total-tax monotonicity violation; never repairs solver code.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import platform
import random
import numpy as np
import scipy
from experiments.run_batch import generate_seeded_problem, _summary_metadata, _instance_summary
from experiments.e1_freedom import freedom_measures
from experiments.e1_distribution import sha, saving_summary, write_csv
from globe_opt.baseline import evaluate_baseline
from globe_opt.enumeration import solve_enumeration
from globe_opt.evaluate import evaluate
from globe_opt.model import GlobeProblem
from globe_opt.solver import solve

RATES=(.15,.175,.20,.225,.25)
ABS_TOL=1e-8
REL_TOL=1e-10
CHARACTERISTICS=('qdmtt_income_share','sheltered_share','tau_dispersion','effective_width','n')


class ExperimentViolation(RuntimeError):
    def __init__(self, kind, details):
        super().__init__(kind)
        self.kind,self.details=kind,details


def tolerance(*values):
    return ABS_TOL+REL_TOL*max((abs(v) for v in values),default=0)


def tax_monotonicity(previous,current):
    tol=tolerance(previous,current)
    if current < previous-tol:
        raise ExperimentViolation('solver_bug_total_tax_decrease',
                                  dict(previous_T=previous,current_T=current,delta_T=current-previous,tolerance=tol))
    return current-previous


def sequence_flags(values):
    steps=[b-a for a,b in zip(values,values[1:])]
    falls=[i for i,(a,b) in enumerate(zip(values,values[1:])) if b<a-tolerance(a,b)]
    rises=[i for i,(a,b) in enumerate(zip(values,values[1:])) if b>a+tolerance(a,b)]
    return {'any_decrease':bool(falls),'both_rises_and_falls':bool(falls and rises),
            'fall_steps':falls,'rise_steps':rises,'adjacent_changes':steps}


def primitive_record(problem,instance):
    return {'instance':instance,'I_total':problem.I_total,'generation_t_min':problem.t_min,
            'jurisdictions':[{k:getattr(j,k) for k in ('name','tau','S','D','phi','I_min','I_max')}
                             for j in problem.jurisdictions]}


def rate_problem(base,rate):
    return GlobeProblem(base.jurisdictions,base.I_total,rate)


def verify_enumeration(result,reference):
    difference=result.achieved-reference.achieved
    tol=tolerance(result.achieved,reference.achieved)
    if reference.achieved < result.lower-tol or reference.achieved > result.achieved+tol:
        raise ExperimentViolation('solver_certificate_disagrees_with_enumeration',
                                  dict(T_solve=result.achieved,T_enum=reference.achieved,lower=result.lower,tolerance=tol))
    return {'T_enum':reference.achieved,'topup_enum':reference.evaluation.collected_top_up_total,
            'T_minus_enum':difference,'enum_objective_agrees':abs(difference)<=tol,
            'enum_topup_agrees':abs(result.evaluation.collected_top_up_total-reference.evaluation.collected_top_up_total)
                                 <=tolerance(result.evaluation.collected_top_up_total,reference.evaluation.collected_top_up_total)}


def assemble_report(metadata,instances,rate_rows,inputs):
    falling=[r for r in instances if r['any_decrease']]
    other=[r for r in instances if not r['any_decrease']]
    checked=[r for r in instances if r['enumerated']]
    enum_rows=[r for r in rate_rows if r['enumerated']]
    comparisons={name:{key:saving_summary([r[key] for r in rows]) for key in CHARACTERISTICS}
                 for name,rows in (('any_topup_decrease',falling),('no_topup_decrease',other))}
    # Largest decrease over any pair, and largest adjacent-grid decrease, are
    # both reported. A cumulative multi-step fall need not equal the latter.
    drops=[]
    for r in instances:
        for a in range(len(RATES)):
            for b in range(a+1,len(RATES)):
                decrease=r['topups'][a]-r['topups'][b]
                if decrease>tolerance(r['topups'][a],r['topups'][b]):
                    drops.append(dict(instance=r['instance'],from_rate=RATES[a],to_rate=RATES[b],
                                      drop=decrease,adjacent=b==a+1))
    largest=max(drops,key=lambda r:r['drop']) if drops else None
    adjacent=max((r for r in drops if r['adjacent']),key=lambda r:r['drop'],default=None)
    cases={str(d['instance']):{'parameters':inputs[d['instance']],
                             'rates':[r for r in rate_rows if r['instance']==d['instance']]}
           for d in (largest,adjacent) if d is not None}
    return {'metadata':metadata,'status':'complete','instances':len(instances),'rate_solves':len(rate_rows),
            'frequency':{'any_topup_decrease_count':len(falling),'any_topup_decrease_share':len(falling)/len(instances),
                         'both_rises_and_falls_count':sum(r['both_rises_and_falls'] for r in instances),
                         'both_rises_and_falls_share':sum(r['both_rises_and_falls'] for r in instances)/len(instances)},
            'total_tax_checks':{'adjacent_checks':sum(len(r['totals'])-1 for r in instances),'violations':0,
                                'all_pair_checks':sum(len(r['totals'])*(len(r['totals'])-1)//2 for r in instances),
                                'pairs_certified_by_nonoverlapping_objective_bounds':sum(r['certified_pairs'] for r in instances),
                                'rate_optima_certified_to_numeric_tolerance':sum(r['objective_certified'] for r in rate_rows),
                                'max_gamma':max(r['gamma'] for r in rate_rows)},
            'enumeration':{'selection':'All generated instances with n <= 4, all five rates; independent of outcomes',
                           'instances':len(checked),'rate_optima':len(enum_rows),
                           'objective_disagreements':sum(not r['enum_objective_agrees'] for r in enum_rows),
                           'topup_disagreements':sum(not r['enum_topup_agrees'] for r in enum_rows),
                           'max_absolute_objective_difference':max((abs(r['T_minus_enum']) for r in enum_rows),default=0),
                           'any_decrease_count_public':sum(r['any_decrease'] for r in checked),
                           'any_decrease_count_enum':sum(r['enum_any_decrease'] for r in checked),
                           'event_classification_disagreements':sum(r['any_decrease']!=r['enum_any_decrease'] for r in checked)},
            'objective_verification': objective_verification(instances,rate_rows),
            'characteristics':comparisons,'largest_any_pair_decrease':largest,'largest_adjacent_decrease':adjacent,
            'largest_cases':cases,'route_counts':dict(Counter(r['solver_route'] for r in rate_rows))}


def objective_verification(instances,rates):
    lookup={(r['instance'],r['t_min']):r for r in rates}
    def verified(r):
        return r['objective_certified'] or (r['enumerated'] and r['enum_objective_agrees'])
    witnesses=sum(any(verified(lookup[(r['instance'],RATES[i])]) and verified(lookup[(r['instance'],RATES[i+1])])
                      for i in r['fall_steps']) for r in instances if r['any_decrease'])
    return {'rate_optima_verified_by_certificate_or_enumeration':sum(verified(r) for r in rates),
            'decrease_instances_with_verified_endpoints':witnesses}


def audit_largest_and_ties(report,bases,rates):
    extra=[]
    for case in report['largest_cases'].values():
        instance=case['parameters']['instance']
        previous=None
        for row in case['rates']:
            if row['enumerated']:
                continue  # already in the preselected small-n audit
            problem=rate_problem(bases[instance],row['t_min'])
            reference=solve_enumeration(problem,max_jurisdictions=max(10,len(problem.jurisdictions)))
            tol=tolerance(row['T'],reference.achieved)
            if not row['lower']-tol<=reference.achieved<=row['T']+tol:
                raise ExperimentViolation('largest_case_certificate_disagrees_with_enumeration',
                                          {'instance':instance,'t_min':row['t_min'],'T':row['T'],'T_enum':reference.achieved})
            if previous is not None:
                tax_monotonicity(previous,reference.achieved)
            previous=reference.achieved
            extra.append({'instance':instance,'t_min':row['t_min'],'n':len(problem.jurisdictions),
                          'T_enum':reference.achieved,'topup_enum':reference.evaluation.collected_top_up_total,
                          'T_difference':row['T']-reference.achieved,
                          'objective_agrees':abs(row['T']-reference.achieved)<=tol,
                          'topup_agrees':abs(row['topup']-reference.evaluation.collected_top_up_total)<=tolerance(row['topup'],reference.evaluation.collected_top_up_total),
                          'allocation_enum':list(reference.allocation)})
    ties=[]
    for row in rates:
        if not row['enumerated'] or row['enum_topup_agrees']:
            continue
        problem=rate_problem(bases[row['instance']],row['t_min'])
        left=evaluate(problem,row['allocation'])
        right=evaluate(problem,row['enum_allocation'])
        ties.append({'instance':row['instance'],'t_min':row['t_min'],
                     'public_T_re_evaluated':left.total,'enum_T_re_evaluated':right.total,
                     'same_objective':abs(left.total-right.total)<=tolerance(left.total,right.total),
                     'public_topup':left.collected_top_up_total,'enum_topup':right.collected_top_up_total,
                     'public_allocation':row['allocation'],'enum_allocation':row['enum_allocation']})
    report['largest_case_enumeration']=extra
    report['equal_objective_different_topup_audit']=ties


def render(report):
    lines=['# Minimum-rate experiment','',json.dumps(report['frequency']), '',
           'collected top-up at the total-tax-minimising allocation can fall as t_min rises, while optimal total tax is non-decreasing.', '',
           'Tax and top-up amounts use the generated income units. Characteristics are baseline income weighted at the fixed generation-rate instance; allocation-dependent weights are not recomputed at each rate.','']
    def table(headers,rows):
        lines.append('| '+' | '.join(headers)+' |')
        lines.append('| '+' | '.join('---' for _ in headers)+' |')
        lines.extend('| '+' | '.join(map(str,row))+' |' for row in rows)
        lines.append('')
    lines+=['## Characteristics','']
    table(['Characteristic','Group','N','Min','Q25','Median','Q75','Max'],
          [[k,g,v['n'],*[f"{v[q]:.6f}" if v[q] is not None else 'NA' for q in ('min','q25','median','q75','max')]]
           for g,stats in report['characteristics'].items() for k,v in stats.items()])
    for title,key in (('Total-tax verification','total_tax_checks'),('Enumeration verification','enumeration'),('Objective verification scope','objective_verification'),
                      ('Additional enumeration of largest-drop case','largest_case_enumeration'),
                      ('Largest decrease (any rate pair)','largest_any_pair_decrease'),('Largest adjacent decrease','largest_adjacent_decrease')):
        lines+=['## '+title,'','```json',json.dumps(report[key],indent=2),'```','']
    for instance,case in report['largest_cases'].items():
        lines+=['## Instance '+instance,'',f"I_total={case['parameters']['I_total']}",'']
        table(['Name','tau','S','D','phi','I_min','I_max'],
              [[j[k] for k in ('name','tau','S','D','phi','I_min','I_max')] for j in case['parameters']['jurisdictions']])
        table(['t_min','T','Covered tax','Collected top-up','Lower certificate','Gamma','Route','Allocation'],
              [[r[k] for k in ('t_min','T','C','topup','lower','gamma','solver_route','allocation')] for r in case['rates']])
    lines+=['## Alternative optima and frequency interpretation','',
            f"Enumeration found {report['enumeration']['topup_disagreements']} different top-up components at numerically equal optimal total tax, changing {report['enumeration']['event_classification_disagreements']} instance event classification. The headline is the frequency under public solve() choices, not an invariant frequency across all optimal-allocation selections.",'',
            'Some PWL returned allocations have nonzero objective uncertainty; see objective_verification for the certificate-or-enumeration count and how many decrease witnesses have verified endpoint optima. All true optimal-total-tax rate comparisons pass the nonoverlapping objective-bound test.','']
    lines+=['## Reproduce','', '```sh',report['metadata']['command'],'```','',
            '## Protocol and limitations','',*['- '+k+': '+str(v) for k,v in report['metadata']['protocol'].items()],'']
    return '\n'.join(lines)


def run(args):
    output=args.output_dir
    output.mkdir(parents=True,exist_ok=True)
    rng=random.Random(args.seed)
    bases=[generate_seeded_problem(rng,i,t_min=RATES[0],sample_qdmtt=True,sample_zero_s=True,n_min=args.n_min,n_max=args.n_max)
           for i in range(args.instances)]
    inputs=[primitive_record(p,i) for i,p in enumerate(bases)]
    metadata={**_summary_metadata(args.seed,args.instances,args.K,args.n_min,args.n_max),
              'rate_grid':RATES,'python_version':platform.python_version(),'numpy_version':np.__version__,'scipy_version':scipy.__version__,
              'source_hashes':{str(p):sha(p) for p in (Path(__file__),Path('experiments/run_batch.py'),*sorted(Path('globe_opt').glob('*.py')))},
              'command':f'python -m experiments.t_min_sweep --seed {args.seed} --instances {args.instances} --n-min {args.n_min} --n-max {args.n_max} --K {args.K} --output-dir {output}',
              'protocol':{'fixed_inputs':'Draw once at .15; reuse identical jurisdiction tuple and I_total for every rate. No rate-dependent resampling or resizing.',
                          'numerical_tolerance':f'{ABS_TOL} + {REL_TOL}*max(abs(compared values)); no approximation-gap allowance in monotonicity test',
                          'event':'Report any adjacent decrease and both rises-and-falls separately; rest means no decrease.',
                          'characteristics':'Shared baseline at generation rate .15; QDMTT income share, sheltered_share and tau dispersion from existing batch summary; effective_width from e1_freedom.',
                          'optimality':'Public solve K=20 by default; retain lower, achieved, gamma and eps_sum. Report exact enumeration agreement separately. Nonoverlapping lower/upper certificates verify ordering of true optima.',
                          'tie_handling':'Use the allocation returned by each solver; do not impose a new secondary objective. Enumeration top-up differences at equal total tax can indicate alternative optima.',
                          'stop':'Abort on any total-tax decrease beyond numerical tolerance, or invalid enumeration certificate bracket; record the solver bug and do not publish a full-sample frequency.'}}
    (output/'inputs.json').write_text(json.dumps({'metadata':metadata,'instances':inputs},indent=2)+'\n',encoding='utf-8')
    rates,instances,allocations=[],[],[]
    instance=-1
    rate=None
    try:
        for instance,base in enumerate(bases):
            baseline=evaluate_baseline(base)
            current=[]
            initial_summary=None
            for rate in RATES:
                problem=rate_problem(base,rate)
                result=None
                result=solve(problem,K=args.K)
                if current:
                    tax_monotonicity(current[-1]['T'],result.achieved)
                summary=_instance_summary(problem,result,baseline)
                if initial_summary is None:
                    initial_summary=summary
                row={'instance':instance,'seed':args.seed,'n':len(base.jurisdictions),'t_min':rate,'K':args.K,
                     'T':result.achieved,'C':result.evaluation.C_total,'topup':result.evaluation.collected_top_up_total,
                     'lower':result.lower,'gamma':result.gamma,'eps_sum':result.eps_sum,
                     'objective_certified':result.gamma<=tolerance(result.achieved,result.lower),
                     'solver_route':summary['solver_route'],'allocation':list(result.allocation),
                     'enumerated':len(base.jurisdictions)<=4}
                if row['enumerated']:
                    reference=solve_enumeration(problem)
                    row.update(verify_enumeration(result,reference))
                    row['enum_allocation']=list(reference.allocation)
                    if current:
                        tax_monotonicity(current[-1]['T_enum'],reference.achieved)
                else:
                    row.update(dict(T_enum=None,topup_enum=None,T_minus_enum=None,enum_objective_agrees=None,enum_topup_agrees=None,enum_allocation=None))
                rates.append(row)
                current.append(row)
                for j,ev,initial in zip(base.jurisdictions,result.evaluation.reports,baseline.reports,strict=True):
                    allocations.append({'instance':instance,'seed':args.seed,'t_min':rate,'I_total':base.I_total,
                                        **{k:getattr(j,k) for k in ('name','tau','S','D','phi','I_min','I_max')},
                                        'I_baseline':initial.I,'I_optimized':ev.I,'C':ev.C,'collected_top_up':ev.collected_top_up,'T_j':ev.T_j})
            # Check all ordered pairs, not only adjacent steps; record bound-based
            # verification of the true optimal values as well as achieved values.
            certified_pairs=0
            for a in range(len(current)):
                for b in range(a+1,len(current)):
                    tax_monotonicity(current[a]['T'],current[b]['T'])
                    certified_pairs+=current[b]['lower']>=current[a]['T']-tolerance(current[a]['T'],current[b]['lower'])
            metrics={key:initial_summary[key] for key in ('qdmtt_income_share','sheltered_share','tau_dispersion','n')}
            metrics['effective_width']=freedom_measures(base.I_total,[j.I_min for j in base.jurisdictions],
                                                       [j.I_max for j in base.jurisdictions])['effective_width']
            flags=sequence_flags([r['topup'] for r in current])
            enum_flags=sequence_flags([r['topup_enum'] for r in current]) if current[0]['enumerated'] else None
            instances.append({'instance':instance,'seed':args.seed,**metrics,**flags,
                              'topups':[r['topup'] for r in current],'totals':[r['T'] for r in current],
                              'enumerated':current[0]['enumerated'],'enum_any_decrease':enum_flags['any_decrease'] if enum_flags else None,
                              'certified_pairs':certified_pairs})
            if (instance+1)%100==0:
                print(f'Completed {instance+1}/{args.instances} instances',flush=True)
    except Exception as exc:
        bug={'status':'aborted','instance':instance,'rate':rate,'completed_instances':len(instances),
             'kind':exc.kind if isinstance(exc,ExperimentViolation) else 'solver_or_experiment_exception',
             'details':exc.details if isinstance(exc,ExperimentViolation) else repr(exc),
             'parameters':inputs[instance] if instance>=0 else None,'completed_rates_for_instance':[r for r in rates if r['instance']==instance],
             'attempted_solution':{'T':result.achieved,'C':result.evaluation.C_total,'topup':result.evaluation.collected_top_up_total,'allocation':list(result.allocation),'lower':result.lower,'gamma':result.gamma,'eps_sum':result.eps_sum} if result is not None else None,
             'metadata':metadata}
        (output/'bug.json').write_text(json.dumps(bug,indent=2)+'\n',encoding='utf-8')
        if rates: write_csv(output/'rates_partial.csv',rates)
        print(json.dumps(bug,indent=2),flush=True)
        return 2
    report=assemble_report(metadata,instances,rates,inputs)
    try:
        audit_largest_and_ties(report,bases,rates)
    except ExperimentViolation as exc:
        (output/'bug.json').write_text(json.dumps({'status':'aborted','kind':exc.kind,'details':exc.details,'metadata':metadata},indent=2)+'\n',encoding='utf-8')
        print(exc.kind,exc.details,flush=True)
        return 2
    write_csv(output/'rates.csv',rates)
    write_csv(output/'instances.csv',instances)
    write_csv(output/'allocations.csv',allocations)
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (output/'report.md').write_text(render(report),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('frequency','total_tax_checks','enumeration','largest_any_pair_decrease','largest_adjacent_decrease')},indent=2))
    return 0


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=20260916)
    parser.add_argument('--instances',type=int,default=2000)
    parser.add_argument('--n-min',type=int,default=3)
    parser.add_argument('--n-max',type=int,default=12)
    parser.add_argument('--K',type=int,default=20)
    parser.add_argument('--output-dir',type=Path,default=Path('artifacts/experiments/t-min'))
    args=parser.parse_args(argv)
    if args.instances<1: parser.error('--instances must be positive')
    return run(args)


if __name__=='__main__':
    raise SystemExit(main())
