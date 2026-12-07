"""Narrow original-policy four-case baseline bridge; importable without Isaac.

Dry-run resolves requests only. Runtime requires reviewed native admission,
an exact source/path-bound review and an exclusive ordered attempt claim.
"""
import argparse
import copy
import importlib.util
import json
from pathlib import Path


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HERE = Path(__file__).resolve().parent
P = load(HERE / 'pilot_cases.py', '_baseline_pilot_cases')
C = P.C
ORDER = ('recovery_404', 'anchor_1001', 'anchor_303', 'anchor_202')


def read_binding(path):
    binding = C.read_json(path)
    if C.digest({k:v for k,v in binding.items() if k != 'binding_sha256'}) != binding['binding_sha256']:
        raise ValueError('Pilot binding changed')
    if (binding.get('schema') != 'pilot_case_binding_v1'
            or binding.get('frozen_transfer_flags') != P.B_FLAGS
            or tuple(binding.get('comparison_case_ids', [])) != P.COMPARISON_IDS
            or [r['case_id'] for r in binding['cases']] != list(P.COMPARISON_IDS)
            or [r['reset_seed'] for r in binding['cases']] != [201001,44,43,45]):
        raise ValueError('Fixed comparison identities or B flags changed')
    return binding


def source_hashes():
    root = HERE.parents[1]
    names = ['scripts/evaluate_harvest.py', 'scripts/train_acquisition_pilot.py',
             'harvest_rl/training/pilot_evaluation.py', 'harvest_rl/training/pilot_cases.py',
             'harvest_rl/training/pilot_selection.py', 'harvest_rl/training/pilot_admission.py',
             'harvest_rl/training/enabled_collision_audit.py', 'harvest_rl/mounted_contact_reports.py',
             'harvest_rl/training/calibration_admission.py', 'harvest_rl/case_manifest.py',
             'harvest_rl/orchard_cases.py', 'harvest_rl/orchard_env.py',
             'harvest_rl/orchard_env_cfg.py', 'harvest_rl/hybrid_policy.py',
             'harvest_rl/checkpoint_policy.py', 'harvest_rl/robot.py',
             'harvest_rl/task_logic.py', 'harvest_rl/pluck/env.py', 'harvest_rl/pluck/env_cfg.py']
    return {name:C.sha256(root/name) for name in names}


def claim_case(group, case_id, review_hash):
    """No pending/failed/incomplete earlier attempt can be silently restarted."""
    group = Path(group)
    group.mkdir(parents=True, exist_ok=True)
    for earlier in ORDER[:ORDER.index(case_id)]:
        claim = C.read_json(group / (earlier+'.claim.json'))
        result = C.read_json(group / (earlier+'.result.json'))
        if (claim['review_sha256'] != review_hash or result.get('review_sha256') != review_hash
                or result.get('complete') is not True or result.get('infrastructure_error') is not None):
            raise ValueError('Earlier baseline attempt unresolved or from another review')
    failures = sum(C.read_json(p).get('named_success') is False for p in group.glob('*.result.json'))
    if failures >= 3:
        raise ValueError('Three baseline failures require human inspection')
    if any((group/(later+'.claim.json')).exists() for later in ORDER[ORDER.index(case_id)+1:]):
        raise ValueError('Baseline order changed')
    with (group/(case_id+'.claim.json')).open('x') as f:
        json.dump(dict(case_id=case_id, review_sha256=review_hash, status='reserved_no_retry'), f)


def preflight(argv):
    if not any(a.split('=',1)[0].startswith('--pilot') for a in argv):
        return None
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for name in ('pilot-binding','pilot-case','checkpoint','output'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--pilot-admission')
    parser.add_argument('--pilot-review')
    parser.add_argument('--pilot-dry-run', action='store_true')
    args, remaining = parser.parse_known_args(argv)
    # This bridge owns all runtime knobs. Legacy evaluation keeps its own CLI.
    if remaining:
        raise ValueError('Pilot baseline owns evaluator flags; unexpected arguments: '+repr(remaining))
    binding = read_binding(args.pilot_binding)
    if args.pilot_case not in ORDER:
        raise ValueError('Only the four frozen pilot cases are allowed')
    row = next(r for r in binding['cases'] if r['case_id'] == args.pilot_case)
    original = copy.deepcopy(row['initialization_contract'])
    preliminary_review = C.read_json(args.pilot_review) if args.pilot_review and not args.pilot_dry_run else {}
    candidate_screen = preliminary_review.get('schema') == 'reviewed_four_case_candidate_v1'
    if candidate_screen:
        validate_candidate(preliminary_review, args.checkpoint, binding)
    elif (C.sha256(args.checkpoint) != binding['parent_hashes']['original_checkpoint']
            or C.sha256(args.checkpoint) != '986524f1a723e99950c9b49f7e794da1bf16d1fde8475cd45ebdbf751ef92943'):
        raise ValueError('This baseline bridge requires original model500; candidate review is separate')
    output = Path(args.output).resolve()
    result = dict(original=original, binding_sha256=binding['binding_sha256'],
                  dry_run=args.pilot_dry_run, actual_initialized_state=None)
    if args.pilot_dry_run:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('x') as f:
            json.dump(result, f, indent=2, allow_nan=False)
        return result
    if not args.pilot_review:
        raise ValueError('Runtime requires native admission and explicit baseline review')
    review = C.read_json(args.pilot_review)
    recovery_audit = review.get('schema') == 'reviewed_recovery_contact_audit_v1'
    anchor_evidence = review.get('schema') == 'reviewed_policy_anchor_evidence_v1'
    demonstration = review.get('schema') == 'reviewed_policy_demonstration_v1' or anchor_evidence
    evidence_only = demonstration or recovery_audit
    if evidence_only:
        if recovery_audit:
            validate_recovery_contact_audit(review,args.pilot_case)
        else:
            validate_demonstration(review, args.pilot_case)
        if anchor_evidence:
            validate_anchor_evidence(review, args.pilot_case)
        sensor = load(HERE/'calibration_admission.py', '_demo_sensor')
        sensor.require_verified_calibration(review['sensor_calibration'])
        for key, path in original['source_paths'].items():
            C.checked(path, original['source_hashes'][key])
        C.checked(original['spec_path'], original['spec_sha256'])
        for asset in original['asset_hashes'].values():
            for kind in ('canonical', 'usd', 'manifest'):
                C.checked(Path(original['tree_pool'])/asset[kind+'_path'], asset[kind+'_sha256'])
    else:
        if not args.pilot_admission:
            raise ValueError('Runtime requires native admission and explicit baseline review')
        P.require_runtime_cases(binding, args.pilot_admission)
    if (review.get('schema') not in ('reviewed_four_case_baseline_v1', 'reviewed_policy_demonstration_v1',
                                   'reviewed_policy_anchor_evidence_v1', 'reviewed_four_case_candidate_v1',
                                   'reviewed_recovery_contact_audit_v1')
            or review.get('runtime_authorized') is not True
            or not review.get('human_review_reference')
            or review.get('binding_sha256') != binding['binding_sha256']
            or review.get('binding_file_sha256') != C.sha256(args.pilot_binding)
            or (not evidence_only and review.get('admission_sha256') != C.sha256(args.pilot_admission))
            or review.get('source_sha256') != source_hashes()
            or review.get('case_order') != ([args.pilot_case] if evidence_only else list(ORDER))
            or review.get('episode_seconds') != 30
            or review.get('wall_seconds_per_case') != 300
            or review.get('cleanup_seconds') != 15):
        raise ValueError('Baseline review mismatched or unauthorized')
    if recovery_audit and review.get('reviewed_continuation') is True:
        require_recovery_continuation_claim(review)
    group = Path(review['group_directory']).resolve(strict=True)
    if str(group) != review['group_directory'] or str(output) != review['outputs'][args.pilot_case]:
        raise ValueError('Reviewed baseline paths changed')
    if not output.is_relative_to(group) or output.exists() or output.with_suffix('.initialization.json').exists():
        raise ValueError('Baseline output must be new and inside reviewed group')
    lock_root = Path(review['simulation_lock_root']).resolve(strict=True)
    if str(lock_root) != review['simulation_lock_root'] or not group.is_relative_to(lock_root):
        raise ValueError('Shared lock root changed')
    result.update(group=str(group), review_sha256=C.sha256(args.pilot_review),
                  output=str(output), lock_root=str(lock_root), case_id=args.pilot_case)
    if candidate_screen:
        result['candidate_screen'] = True
    if recovery_audit:
        contacts=output.with_suffix('.contacts.jsonl')
        if any(p.exists() for p in (contacts,contacts.with_suffix('.metadata.json'),contacts.with_suffix('.summary.json'),contacts.with_suffix('.identities.json'))):
            raise ValueError('Native contact output already exists; no overwrite/retry')
        result.update(recovery_contact_audit=True,
            contact_audit_path=str(contacts),
            prior_recovery_full_task_failures=1,audit_attempt=review.get('audit_attempt',1))
    elif anchor_evidence:
        result.update(anchor_evidence_validation=True, unproved_channels=review['unproved_channels'])
    elif demonstration:
        video = Path(review['video_directory']).resolve()
        if not video.is_relative_to(group) or video.exists():
            raise ValueError('Demonstration video directory must be new and private')
        result.update(demonstration_validation=True, video_directory=str(video))
    # No simulator import; guard and common lock precede exclusive attempt claim.
    driver = load(HERE.parents[1]/'scripts/train_acquisition_pilot.py', '_baseline_capture_driver')
    import fcntl
    lock = (lock_root/'.harvest_simulation.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        driver.no_competing_trial()
        if evidence_only:
            with (group/(args.pilot_case+'.claim.json')).open('x') as f:
                json.dump(dict(case_id=args.pilot_case, review_sha256=result['review_sha256'],
                               validation_only=True, eligibility_claim=False, status='reserved_no_retry'), f)
        else:
            if candidate_screen:
                for earlier in ORDER[:ORDER.index(args.pilot_case)]:
                    prior = C.read_json(group/(earlier+'.result.json'))
                    if prior.get('named_success') is not True:
                        raise ValueError('Candidate failed recovery or regressed an anchor; stop screen')
            claim_case(group, args.pilot_case, result['review_sha256'])
        result['capture'] = driver.prepare_capture_contract(
            original, output.with_suffix('.capture_manifest.json'), C)
    except BaseException:
        lock.close()
        raise
    result['lock'] = lock
    return result


def finish(context, report=None, error=None):
    """Persist result once; missing result after kill remains an unresolved claim."""
    complete = bool(report and report.get('summary',{}).get('complete') is True
                    and len(report.get('episodes',[])) == 1)
    success = bool(complete and report['episodes'][0].get('success_termination') is True)
    record = dict(case_id=context['case_id'], review_sha256=context['review_sha256'],
                  complete=complete, named_success=success, infrastructure_error=error,
                  report_sha256=C.sha256(context['output']) if Path(context['output']).exists() else None)
    if context.get('recovery_contact_audit'):
        record.update(prior_recovery_full_task_failures=1,
            current_full_task_failures=int(complete and not success),
            cumulative_recovery_full_task_failures=1+int(complete and not success),
            measurement_gate_passed=bool(report and report.get('native_contact_audit',{}).get('measurement_gate_passed') is True),
            authorizes_training=False)
        if context.get('audit_attempt') in (2,3):
            record.update(audit_attempt=context['audit_attempt'],prior_audit_infrastructure_failures=context['audit_attempt']-1,
                          current_audit_measurement_passed=record['measurement_gate_passed'])
    with (Path(context['group'])/(context['case_id']+'.result.json')).open('x') as f:
        json.dump(record, f, indent=2)


def configure_args(args, context):
    original = context['original']
    args.seed, args.task, args.episodes = original['reset_seed'], 'pluck', 1
    args.orchard_spec, args.tree_pool = original['spec_path'], original['tree_pool']
    args.target_asset = original['frozen_adapter_request']['target_asset']
    args.spec_basket = original['frozen_adapter_request']['use_spec_basket']
    args.fixed, args.headless, args.device = True, True, 'cpu'
    args.episode_seconds, args.max_steps, args.stop_after_failures = 30., 1801, 1
    args.normalizer_epsilon = .01
    if context.get('demonstration_validation'):
        args.video_dir = context['video_directory']
        args.trace = str(Path(context['output']).with_suffix('.jsonl'))
        args.require_success = True
    if context.get('anchor_evidence_validation'):
        args.video_dir, args.enable_cameras = None, False
        args.trace = str(Path(context['output']).with_suffix('.jsonl'))
        args.require_success = True
    if context.get('recovery_contact_audit'):
        args.video_dir,args.enable_cameras=None,False
        args.trace=str(Path(context['output']).with_suffix('.jsonl'))
        args.require_success=True  # Exit2 is retained as a physical task failure.
    for name, value in P.B_FLAGS.items():
        setattr(args, name, value)


def validate_demonstration(review, case_id):
    """Explicit bounded reproduction, not admission or a training-budget bypass."""
    if (case_id not in ORDER[1:] or review.get('validation_only') is not True
            or review.get('eligibility_claim') is not False
            or review.get('training_authorized') is not False
            or review.get('max_attempts') != 1
            or review.get('original_policy_only') is not True):
        raise ValueError('Demonstration review must be one original-policy anchor validation, not training admission')


UNPROVED_ANCHOR_CHANNELS = ['whole_arm_reset_collision', 'whole_arm_approach_collision',
                           'full_episode_base_stability', 'collection_reset_noise_envelope']


def validate_anchor_evidence(review, case_id):
    """Camera-free initial capture and named outcome, no implicit safety envelope."""
    validate_demonstration(review, case_id)
    if (review.get('record_video') is not False or review.get('enable_cameras') is not False
            or review.get('trace_required') is not True
            or review.get('unproved_channels') != UNPROVED_ANCHOR_CHANNELS
            or 'video_directory' in review):
        raise ValueError('Anchor evidence requires no cameras/video, raw trace and explicit unproved channels')


FAILED_RECOVERY_AUDIT_SHA256='dc0ddb49364a327458fd586aa4d0d40d5fce1f8ee911c7152eb50f32f0713014'
FAILED_RECOVERY_AUDIT_SOURCES_SHA256='05d519a989c8afc71d46d745e78f6dbdbf634ae5ab0426210ed781c44b75ae86'
FAILED_RECOVERY_AUDIT2_SHA256='65827b156ca527adfcc71a960b72c8d0a32053a7a73c28017823d5575c81ccbc'
FAILED_RECOVERY_AUDIT2_FILES_DIGEST='6d5202e5c6a462153f3836b28ad4df5cbcc31a7fc1bb14cc67e60e44ab2781dc'


def validate_recovery_attempt2_history(review):
    """Exact consumed second attempt, including sources, claims and partial data."""
    parent=Path(review['continuation_parent_group'])
    files=review['prior_attempt2_files']
    if C.digest(files)!=FAILED_RECOVERY_AUDIT2_FILES_DIGEST:
        raise ValueError('Exact attempt2 file inventory required')
    for name,checksum in files.items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Invalid attempt2 history path')
        C.checked(parent/path,checksum)
    prior=C.read_json(parent/'continuation2/audit_outcome.json')
    claim=C.read_json(parent/'continuation2.claim.json')
    if (prior.get('attempt')!=2 or prior.get('status')!='failed_stop_no_retry'
            or prior.get('cumulative_invocations')!=2 or prior.get('cumulative_infrastructure_failures')!=2
            or prior.get('cumulative_known_recovery404_full_task_failures')!=1
            or prior.get('prior_failure',{}).get('sha256')!=FAILED_RECOVERY_AUDIT_SHA256
            or not review.get('human_review_reference')
            or review['human_review_reference']==claim['approval_reference']):
        raise ValueError('Preserve both failed attempts and require distinct attempt3 review')


def require_recovery_continuation_claim(review):
    attempt=review['audit_attempt']
    if type(attempt) is not int or attempt not in (2,3):
        raise ValueError('Only explicit reviewed attempts2/3 supported')
    claim=C.read_json(Path(review['continuation_parent_group'])/f'continuation{attempt}.claim.json')
    expected=FAILED_RECOVERY_AUDIT_SHA256 if attempt==2 else FAILED_RECOVERY_AUDIT2_SHA256
    if claim!=dict(attempt=attempt,approval_reference=review['human_review_reference'],expected_failed_outcome_sha256=expected):
        raise ValueError('Same-group continuation claim missing or mismatched')


def validate_recovery_contact_audit(review,case_id):
    """One measured404prefix, not an admission or stopped1002 continuation."""
    required=dict(validation_only=True,eligibility_claim=False,training_authorized=False,
                  original_policy_only=True,max_attempts=1,record_video=False,enable_cameras=False,
                  trace_required=True,native_contact_audit=True,prior_recovery_full_task_failures=1)
    if (case_id!='recovery_404' or any(type(review.get(k)) is not type(v) or review[k]!=v for k,v in required.items())
            or 'video_directory' in review):
        raise ValueError('Recovery audit requires one camera-free original404attempt and preserved history')
    C.checked(review['historical_recovery_report_path'],P.RECOVERY_SHA256)
    prior=C.read_json(review['historical_recovery_report_path'])
    if len(prior['episodes'])!=1 or prior['episodes'][0]['outcome']!='detached_without_sustained_grasp':
        raise ValueError('Exact prior404failure required')
    if review.get('reviewed_continuation') is True:
        if type(review.get('audit_attempt')) is not int or review['audit_attempt'] not in (2,3):
            raise ValueError('Only explicit reviewed audit attempt2 or attempt3 required')
        attempt=review['audit_attempt']
        parent=Path(review['continuation_parent_group'])
        failure=review['prior_audit_failure']
        if (not parent.is_absolute() or '..' in parent.parts
                or Path(failure['path'])!=parent/'audit_outcome.json'
                or failure['sha256']!=FAILED_RECOVERY_AUDIT_SHA256
                or Path(review['group_directory'])!=parent/f'continuation{attempt}/result'):
            raise ValueError('Continuation must stay in original group and pin its exact failure')
        C.checked(failure['path'],FAILED_RECOVERY_AUDIT_SHA256)
        old=C.read_json(failure['path'])
        if (old.get('status')!='failed_stop_no_retry' or old.get('invocations')!=1
                or old.get('infrastructure_failures')!=1 or old.get('policy_actions')!=0
                or old.get('cumulative_known_recovery404_full_task_failures')!=1):
            raise ValueError('Preserve original failed audit counts')
        if review.get('human_review_reference')==old['approval_reference']:
            raise ValueError('Consumed first approval cannot authorize a continuation')
        for name,checksum in old['evidence_sha256'].items():C.checked(parent/name,checksum)
        C.checked(parent/'source_hashes.json',FAILED_RECOVERY_AUDIT_SOURCES_SHA256)
        for name,checksum in C.read_json(parent/'source_hashes.json').items():C.checked(parent/name,checksum)
        if attempt==3:
            validate_recovery_attempt2_history(review)
    elif any(k in review for k in ('prior_audit_failure','continuation_parent_group','audit_attempt')):
        raise ValueError('Explicit reviewed continuation required; no implicit attempt2')


def validate_candidate(review, checkpoint, binding):
    """Require the one deterministic selected export and a complete matched baseline."""
    selection = load(HERE/'pilot_selection.py', '_candidate_selection')
    ledger = Path(review['pilot_ledger_path'])
    C.checked(ledger, review['pilot_ledger_sha256'])
    result = selection.verify_and_select(ledger, source_root=review['pilot_source_root'])
    selected = result['selected']
    if not selected or C.sha256(checkpoint) != selected['sha256']:
        raise ValueError('Checkpoint is not the single verified selected candidate')
    ledger_data = C.read_json(ledger)
    if ledger_data['provenance']['binding_sha256'] != binding['binding_sha256']:
        raise ValueError('Training and screen bindings differ')
    baseline = review['baseline_reports']
    if set(baseline) != set(ORDER):
        raise ValueError('Candidate screen requires all four baseline reports')
    for case in binding['cases']:
        ref = baseline[case['case_id']]
        C.checked(ref['path'], ref['sha256'])
        report = C.read_json(ref['path'])
        episodes = report.get('episodes', [])
        if (report.get('checkpoint_sha256') != binding['parent_hashes']['original_checkpoint']
                or report.get('seed') != case['reset_seed']
                or report.get('summary', {}).get('complete') is not True or len(episodes) != 1
                or report.get('pilot_binding_sha256') != binding['binding_sha256']
                or report.get('pilot_parent_contract') != case['initialization_contract']
                or any(report.get(k) != v for k,v in P.B_FLAGS.items())
                or report.get('learned_grasp_slew') is not False
                or not C.compare_initialization(report['frozen_case'],report['actual_initialized_state'])['passed']):
            raise ValueError('Unmatched or incomplete original baseline report')
        success = episodes[0].get('success_termination')
        if type(success) is not bool or success != (case['case_id'] != 'recovery_404'):
            raise ValueError('Baseline must preserve anchors and establish failed recovery404')
