"""Audit saved native measurements and propose a finite, unadmitted population.

No simulator, pose synthesis, native collision certificate or runtime approval.
Observed fixed-root motion is deliberately separate from collision eligibility.
"""
from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import tarfile


def _load(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


HERE=Path(__file__).resolve().parent
A=_load('_eligibility_capture_admission',HERE/'pilot_admission.py')
C=A.C
PROTOCOL=_load('_eligibility_collection_protocol',HERE/'collection_protocol.py')
DRIVER=_load('_eligibility_pilot_driver',HERE.parents[1]/'scripts/train_acquisition_pilot.py')
CHECK=_load('_eligibility_physical_checker',HERE.parents[1]/'scripts/check_harvest_evaluation.py')


def _finite_vector(value, length):
    if (not isinstance(value,list) or len(value)!=length
            or not all(type(v) in (int,float) and math.isfinite(v) for v in value)):
        raise ValueError('Malformed/nonfinite measured vector')
    return value


def _angle(a,b):
    a,b=_finite_vector(a,4),_finite_vector(b,4)
    na,nb=math.sqrt(sum(v*v for v in a)),math.sqrt(sum(v*v for v in b))
    if abs(na-1)>1e-5 or abs(nb-1)>1e-5:
        raise ValueError('Measured quaternion is not unit length')
    dot=abs(sum(x*y for x,y in zip(a,b))/(na*nb))
    return 2*math.acos(min(1.,dot))


def audit_observed_trace(contract, reference, trace_reference):
    """Verify a hash-bound completed original-policy trace against native reset.

    The comparison tolerance1e-5 is inherited from M0. It is not a walking,
    balance or collision threshold. Cannot audit recovery404 from an unrelated
    older report plus its newer initialization-only capture.
    """
    alias=A.prepare_initialization_alias(contract,reference)
    report=A._artifact(reference['report'])
    errors=CHECK.errors_for(report)
    if errors:raise ValueError('Incomplete physical outcome: '+'; '.join(errors))
    path=Path(trace_reference['path'])
    if not path.is_absolute():raise ValueError('Absolute trace path required')
    C.checked(path,trace_reference['sha256'])
    if reference.get('kind')!='evaluator_capture_v1':
        raise ValueError('A trace must come from the same native evaluator capture')
    raw_report_trace=report.get('trace_jsonl')
    # Downloaded traces live in an evidence directory; bind their original
    # recorded path explicitly, rather than silently treating any JSONL as it.
    if trace_reference.get('recorded_path')!=raw_report_trace:
        raise ValueError('Trace recorded identity differs from evaluator report')
    if not isinstance(raw_report_trace,str) or not raw_report_trace.startswith('/'):
        raise ValueError('Missing native trace identity')
    archive=trace_reference['native_archive']
    archive_path=Path(archive['path'])
    if not archive_path.is_absolute():raise ValueError('Absolute native archive required')
    C.checked(archive_path,archive['sha256'])
    with tarfile.open(archive_path) as stored:
        for member_name,expected in [(archive['trace_member'],trace_reference['sha256']),
                                     (archive['report_member'],reference['report']['sha256'])]:
            member=stored.getmember(member_name)
            if not member.isfile():raise ValueError('Native archive member must be a regular file')
            if hashlib.sha256(stored.extractfile(member).read()).hexdigest()!=expected:
                raise ValueError('Trace/report differs from the same retained native archive')
    trace=[json.loads(line) for line in path.read_text().splitlines()]
    if (not trace or len(trace)!=report['control_steps_executed']
            or [r['step'] for r in trace]!=list(range(1,len(trace)+1))
            or any(r['episode']!=1 for r in trace)):
        raise ValueError('Incomplete, reordered or reset-discontinuous trace')
    measured=alias['measurement'];base=measured['base']
    joint_names=report['all_joint_names']
    if (joint_names!=measured['all_joint_names'] or len(set(joint_names))!=len(joint_names)
            or report['joint_names']!=measured['arm']['joint_names']):
        raise ValueError('Measured trace joint identities changed')
    translation=[];rotation=[]
    for row in trace:
        position=_finite_vector(row['root_pos'],3)
        _finite_vector(row['all_joint_position'],len(joint_names))
        _finite_vector(row['q'],len(report['joint_names']))
        translation.append(math.dist(position,base['position']))
        rotation.append(_angle(row['root_quat'],base['orientation_xyzw']))
    return dict(schema='observed_fixed_root_trace_v1',case_id=contract['case_id'],
        reset_seed=contract['reset_seed'],request_sha256=contract['request_sha256'],
        report_sha256=reference['report']['sha256'],trace_sha256=trace_reference['sha256'],
        samples=len(trace),duration_s=len(trace)*report['step_dt_s'],
        max_translation_from_measured_initial_base_m=max(translation),
        max_rotation_from_measured_initial_base_rad=max(rotation),
        observed_fixed_root_within_initialization_tolerance=max(translation)<=1e-5 and max(rotation)<=1e-5,
        reset_collision_free=None,approach_collision_free=None,fixed_base_stable=None,
        covers_other_seeds=False,covers_policy_updates=False,eligibility='incomplete',
        authorizes_policy_runtime=False)


def prepare_population(binding,references,max_episode_starts,proposed_budget):
    """Freeze only proposed v2 requests; every collection actual state stays null."""
    if C.digest({k:v for k,v in binding.items() if k!='binding_sha256'})!=binding['binding_sha256']:
        raise ValueError('Frozen binding changed')
    expected=('anchor_1001','anchor_303','anchor_202','recovery_404')
    if tuple(r['case_id'] for r in binding['cases'])!=expected:
        raise ValueError('Frozen four-case round-robin changed')
    protocol=PROTOCOL.collection_protocol(max_episode_starts)
    budget=DRIVER.reviewed_budget({'budget':proposed_budget})
    if max_episode_starts*900<budget.transitions:
        raise ValueError('Population upper bound cannot complete proposed transition budget; stopped runs are inspection-only')
    comparison_seeds={row['reset_seed'] for row in binding['cases']}
    domains=[]
    for row in binding['cases']:
        contract=row['initialization_contract']
        observed=A.prepare_initialization_alias(contract,references[row['case_id']])['measurement']
        names=observed['arm']['joint_names'];default=observed['arm']['default_position']
        positions=observed['arm']['position']
        if len(set(names))!=14 or names!=observed['expected_joint_names']:
            raise ValueError('Reset-domain joint identity changed')
        _finite_vector(default,14);_finite_vector(positions,14)
        outer=[[x-.1,x+.1] for x in default]
        if any(not lo-1e-5<=q<=hi+1e-5 for q,(lo,hi) in zip(positions,outer)):
            raise ValueError('Observed comparison reset outside proposed noise domain')
        domains.append(dict(case_id=row['case_id'],parent_request_sha256=contract['request_sha256'],
            observed_comparison_reset_seed=row['reset_seed'],joint_names=names,
            unclipped_outer_reset_command_bounds_rad=outer,
            limitation='Outer bounds before native soft-limit clamp, not native feasibility or exact seeded initialized positions',
            measured_tree_pose=observed['tree'],measured_base_pose=observed['base'],
            measurement_provenance=copy.deepcopy(references[row['case_id']]),
            reset_collision_free=None,approach_collision_free=None,fixed_base_stable=None,
            required_collection_contract_sha256s=[],native_eligibility_reference=None))
    population=[]
    for index in range(max_episode_starts):
        base=binding['cases'][index%4];contract=copy.deepcopy(base['initialization_contract'])
        seed=protocol['first_seed']+index
        if seed in comparison_seeds:raise ValueError('Collection seed overlaps comparison')
        contract['reset_seed']=seed
        DRIVER.validate_population_contract(contract,base['initialization_contract'],index)
        if contract['actual_initialized_state'] is not None or contract['eligibility']!='incomplete':
            raise ValueError('Collection requests cannot inherit actual state or eligibility')
        digest=C.digest(contract)
        domains[index%4]['required_collection_contract_sha256s'].append(digest)
        population.append(dict(episode_index=index,case_id=base['case_id'],reset_seed=seed,
            initialization_contract=contract,initialization_contract_sha256=digest,
            eligibility='incomplete',actual_initialized_state=None,human_review_reference=None,
            native_collision_and_stability_passed=False,native_eligibility_path=None,native_eligibility_sha256=None))
    result=dict(schema='pilot_collection_population_proposal_v2',runtime_authorized=False,
        human_review_reference=None,binding_sha256=binding['binding_sha256'],collection_protocol=protocol,
        proposed_budget=vars(budget).copy(),stochastic_training_failure_exception_approved=False,
        collection_population=population,native_domain_requests=domains,
        no_automatic_population_extension=True,final_evaluation_excluded=True,
        eligibility='incomplete',authorizes_training=False,
        population_transition_upper_bound=max_episode_starts*900,
        upper_bound_note='At30Hz/30s per episode; early terminals/population exhaustion can stop much earlier. No learning/window completion guaranteed.')
    result['proposal_sha256']=C.digest(result)
    return result
