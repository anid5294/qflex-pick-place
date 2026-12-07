"""One explicitly reviewed basket-case diagnostic; no training/admission authority."""
import argparse,copy,importlib.util,json
from pathlib import Path
HERE=Path(__file__).resolve().parent

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
P=load(HERE/'pilot_evaluation.py','_basket_validation_parent')
C=P.C
CASE='recovery_404_basket_clearance_v1'
PARENT=Path('/home/vlakbnn/anikad/harvest_rl_validation_20261022/policy_recovery404_contact_audit_20261029')
SPEC_SHA='f51bc4cd992fa051222d133a77e6fd35e6d3489c91e53bf074a3f074674d614e'
THIRD_SHA='3b9c72ce5d9d30ee9e2a65735f67926cf6ad92b35b44c1eea624a52d74b5db84'
THIRD_FILES='18e46dbd9750e087a6c397cf809da48d425e08af5a02f3523a147a65d2aa6168'
CENTER=[7.922294852029832,-1.0174596937807545,.78]


def sources():
    return dict(P.source_hashes(),**{'harvest_rl/training/basket_fix_validation.py':C.sha256(Path(__file__))})


def revised_contract(parent,review):
    result=copy.deepcopy(parent)
    if parent['case_id']!='recovery_404' or parent['reset_seed']!=45:
        raise ValueError('Exact original404/reset45 contract required')
    result.update(case_id=CASE,spec_path=review['revised_spec_path'],spec_sha256=SPEC_SHA,
                  eligibility='incomplete',actual_initialized_state=None,
                  eligibility_note='Explicit basket-only revision; prefix is not full-task or collection admission')
    result['frozen_adapter_request']['use_spec_basket']=True
    result['requested_state']['basket']['position']=CENTER.copy()
    return result


def validate_review(review,check_files=True):
    required=dict(schema='reviewed_basket_fix_prefix_v1',case_id=CASE,parent_audit_attempts=3,
        parent_audit_failures=3,validation_only=True,eligibility_claim=False,training_authorized=False,
        original_policy_only=True,max_attempts=1,max_control_steps=30,wall_seconds=180,cleanup_seconds=15,
        record_video=False,enable_cameras=False,stop_after_first_error=True)
    if any(type(review.get(k)) is not type(v) or review[k]!=v for k,v in required.items()):
        raise ValueError('Exact reviewed30step basket-case diagnostic required')
    if (review.get('parent_group')!=str(PARENT) or review.get('group_directory')!=str(PARENT/'continuation4/result')
            or review.get('output')!=str(PARENT/'continuation4/result'/f'{CASE}.json')
            or review.get('revised_spec_path')!=str(PARENT/'continuation4/orchard404_basket_clearance_v1.json')
            or review.get('revised_spec_sha256')!=SPEC_SHA
            or C.digest(review.get('prior_attempt3_files'))!=THIRD_FILES):
        raise ValueError('Exact revision, original parent and complete third-history inventory required')
    if review.get('binding_path')!=str(PARENT/'continuation4/binding.json') or review.get('checkpoint_path')!=str(PARENT.parent/'pluck500.pt'):
        raise ValueError('Fixed private binding/checkpoint paths required')
    if not check_files:return
    if (review.get('runtime_authorized') is not True or review.get('human_inspection_completed') is not True
            or not review.get('human_review_reference') or not review.get('clears_audit_stop_for_this_attempt_only') is True):
        raise ValueError('Stopped3/3 requires explicit human inspection and single-attempt clearance')
    for name,h in review['prior_attempt3_files'].items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts:raise ValueError('Invalid history path')
        C.checked(PARENT/path,h)
    C.checked(PARENT/'continuation3/audit_outcome.json',THIRD_SHA)
    prior=C.read_json(PARENT/'continuation3/audit_outcome.json')
    if (prior.get('cumulative_invocations')!=3 or prior.get('cumulative_infrastructure_failures')!=3
            or prior.get('status')!='failed_stop_human_review_required'
            or prior.get('cumulative_known_recovery404_full_task_failures')!=1):
        raise ValueError('Preserve exact stopped audit3/3 and known task failure1')
    P.validate_recovery_contact_audit(C.read_json(PARENT/'continuation3/review.json'),'recovery_404')
    consumed=[C.read_json(PARENT/'audit_outcome.json')['approval_reference']]
    consumed += [C.read_json(PARENT/f'continuation{i}.claim.json')['approval_reference'] for i in (2,3)]
    if review['human_review_reference'] in consumed:raise ValueError('Prior approval consumed')
    if review.get('source_sha256')!=sources():raise ValueError('Diagnostic sources changed')
    C.checked(review['revised_spec_path'],SPEC_SHA)
    C.checked(review['binding_path'],review['binding_file_sha256'])
    C.checked(review['checkpoint_path'],'986524f1a723e99950c9b49f7e794da1bf16d1fde8475cd45ebdbf751ef92943')
    sensor=P.load(HERE/'calibration_admission.py','_basket_sensor')
    sensor.require_verified_calibration(review['sensor_calibration'])
    original=P.read_binding(review['binding_path'])['cases'][-1]['initialization_contract']
    for name,path in original['source_paths'].items():C.checked(path,original['source_hashes'][name])
    for asset in original['asset_hashes'].values():
        for kind in ('canonical','usd','manifest'):
            C.checked(Path(original['tree_pool'])/asset[kind+'_path'],asset[kind+'_sha256'])


def claim_value(review):
    return dict(attempt=4,case_id=CASE,approval_reference=review['human_review_reference'],
                expected_failed_outcome_sha256=THIRD_SHA,prior_audit_attempts=3,prior_audit_failures=3)


def preflight(argv):
    if not any(a.split('=',1)[0]=='--basket-fix-review' for a in argv):return None
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--basket-fix-review',required=True)
    parser.add_argument('--basket-fix-dry-run',action='store_true')
    parser.add_argument('--basket-fix-output')
    args=parser.parse_args(argv);review=C.read_json(args.basket_fix_review)
    validate_review(review,check_files=not args.basket_fix_dry_run)
    binding=P.read_binding(review['binding_path']) if not args.basket_fix_dry_run else P.read_binding(Path(args.basket_fix_review).parent/'binding.json')
    original=revised_contract(binding['cases'][-1]['initialization_contract'],review)
    context=dict(original=original,binding_sha256=binding['binding_sha256'],dry_run=args.basket_fix_dry_run,
        actual_initialized_state=None,basket_fix_validation=True,recovery_contact_audit=True,case_id=CASE,
        group=review['group_directory'],output=review['output'],review_sha256=C.sha256(args.basket_fix_review),
        contact_audit_path=str(Path(review['output']).with_suffix('.contacts.jsonl')))
    if args.basket_fix_dry_run:
        if not args.basket_fix_output:raise ValueError('Dry-run output required')
        with Path(args.basket_fix_output).open('x') as f:json.dump(context,f,indent=2)
        return context
    if args.basket_fix_output:raise ValueError('Runtime output is review-owned')
    if C.read_json(PARENT/'continuation4.claim.json')!=claim_value(review):raise ValueError('Missing exact parent attempt4 claim')
    group=Path(review['group_directory']).resolve(strict=True)
    if str(group)!=review['group_directory']:raise ValueError('No redirected result directory')
    driver=P.load(HERE.parents[1]/'scripts/train_acquisition_pilot.py','_basket_capture_driver')
    import fcntl
    lock=(PARENT.parent.parent/'.harvest_simulation.lock').open('a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);driver.no_competing_trial()
        for path in [Path(context['output']),Path(context['contact_audit_path'])]:
            if path.exists():raise ValueError('No result overwrite or retry')
        with (group/f'{CASE}.claim.json').open('x') as f:json.dump(claim_value(review),f,indent=2)
        context['capture']=driver.prepare_capture_contract(original,Path(context['output']).with_suffix('.capture_manifest.json'),C)
    except BaseException:lock.close();raise
    context['lock']=lock
    return context


def evaluator_argv(context):
    o=context['original']
    return ['--checkpoint',str(PARENT.parent/'pluck500.pt'),'--output',context['output'],
        '--tree-pool',o['tree_pool'],'--headless']


def configure_args(args,context):
    P.configure_args(args,context)
    args.max_steps=30
    args.video_dir,args.enable_cameras=None,False
    args.require_success=False


def diagnostic_errors(report):
    errors=[]
    native=report.get('native_contact_audit',{})
    if (report.get('control_steps_executed')!=30 or report.get('max_steps')!=30
            or report.get('stop_reason')!='step_limit' or report.get('episodes')!=[]
            or report.get('summary',{}).get('complete') is not False):
        errors.append('Incomplete prefix, early terminal or invalid task-success accounting')
    if (native.get('samples')!=30 or native.get('measured_native_physics_steps')!=120
            or native.get('unexpected_contact_points')!=0 or native.get('errors')!=[]):
        errors.append('Incomplete native intervals or unexpected contact/backend capture error')
    if report.get('videos')!=[] or report.get('seed')!=45 or report.get('eligibility_claim') is not False:
        errors.append('Changed scope/seed/cameras')
    if report.get('evidence_scope')!='revised404_basket_clearance_prefix_only':errors.append('Missing revised-case scope')
    return errors


def finish(context,report=None,error=None):
    errors=([error] if error else [])+diagnostic_errors(report or {})
    record=dict(case_id=CASE,diagnostic_complete=not errors,errors=errors,review_sha256=context['review_sha256'],
        report_sha256=C.sha256(context['output']) if Path(context['output']).exists() else None,
        complete=False,named_success=False,full_task_evaluated=False,eligibility_claim=False,training_authorized=False,
        current_infrastructure_failures=int(bool(errors)),prior_audit_attempts=3,prior_audit_failures=3,
        cumulative_audit_attempts=4,cumulative_audit_failures=3+int(bool(errors)),human_review_required=bool(errors))
    with (Path(context['group'])/f'{CASE}.result.json').open('x') as f:json.dump(record,f,indent=2)
