"""One review-bound diverse scene-prefix batch; no training/admission authority."""
import argparse,importlib.util,json
from pathlib import Path
HERE=Path(__file__).resolve().parent

def load(path,name):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
B=load(HERE/'basket_fix_validation.py','_diverse_prefix_basket_reuse');P=B.P;C=P.C
PARENT=B.PARENT
STAGE=PARENT/'diverse_prefix_v1'
SCOPE='diverse_case_geometry_prefix_only'
EVIDENCE_SCOPE=SCOPE
COHORT_SHA='cac252f6a31c781b6141cdd78f243be8e6087c0484ee3c5666e1770f7dbdd424'
PRIOR_FILES_SHA='0d9dc8e9fea72a3a02b2c52df9dcf5b5a76631cafde4ed2946d62fffe93651b8'
PRIOR_OUTCOME_SHA='2a14b9548bcaa968f6934504da195c156cd94149e8c69ac5678e1e90572393be'
ACTIVE=None


def sources():return dict(B.sources(),**{'harvest_rl/training/diverse_prefix_validation.py':C.sha256(__file__)})


def validate_cohort(cohort):
 unsigned={k:v for k,v in cohort.items() if k!='cohort_sha256'}
 if (cohort.get('schema')!='diverse_geometry_prefix_cohort_v1' or C.digest(unsigned)!=COHORT_SHA
     or cohort.get('cohort_sha256')!=COHORT_SHA or len(cohort.get('cases',[]))!=8
     or {c['requested_state']['target_asset'] for c in cohort['cases']}!={'seed42','seed21','seed67'}):
  raise ValueError('Exact eight-case three-asset revision cohort required')
 return cohort


def validate_review(review,check_files=True):
 expected=dict(schema='reviewed_diverse_geometry_prefix_v1',cohort_sha256=COHORT_SHA,prior_native_attempts=4,prior_native_failures=3,
  max_cases=8,max_attempts_per_case=1,max_control_steps=30,wall_seconds_per_case=180,cleanup_seconds=15,batch_wall_seconds=1600,
  validation_only=True,training_authorized=False,eligibility_claim=False,record_video=False,enable_cameras=False,stop_after_first_error=True)
 if any(type(review.get(k)) is not type(v) or review[k]!=v for k,v in expected.items()):raise ValueError('Exact bounded diverse-prefix review required')
 if (review.get('parent_group')!=str(PARENT) or review.get('stage_directory')!=str(STAGE)
     or C.digest(review.get('prior_attempt4_files'))!=PRIOR_FILES_SHA):raise ValueError('Original group and all fourth-attempt history required')
 if not check_files:return
 if (review.get('runtime_authorized') is not True or review.get('human_reviewed_prior_history') is not True
     or not review.get('human_review_reference')):raise ValueError('Explicit new diverse-prefix runtime/history review required')
 for name,h in review['prior_attempt4_files'].items():
  path=Path(name)
  if path.is_absolute() or '..' in path.parts:raise ValueError('Invalid preserved history path')
  C.checked(PARENT/path,h)
 C.checked(PARENT/'continuation4/audit_outcome.json',PRIOR_OUTCOME_SHA)
 # Validate earlier histories through the exact immutable helper used by attempt4.
 old=load(PARENT/'continuation4/harvest_rl/harvest_rl/training/basket_fix_validation.py','_preserved_fourth_prefix_gate')
 old.validate_review(C.read_json(PARENT/'continuation4/review.json'))
 prior=C.read_json(PARENT/'continuation4/audit_outcome.json')
 if not prior.get('diagnostic_passed') or prior.get('cumulative_audit_failures')!=3:raise ValueError('Preserve passed fourth prefix and three failed predecessors')
 references=[C.read_json(PARENT/'audit_outcome.json')['approval_reference']]
 references += [C.read_json(PARENT/f'continuation{i}.claim.json')['approval_reference'] for i in (2,3,4)]
 if review['human_review_reference'] in references:raise ValueError('Prior runtime approval consumed')
 if review.get('source_sha256')!=sources():raise ValueError('Reviewed diverse-prefix sources changed')
 cohort=validate_cohort(C.read_json(STAGE/'cohort.json'))
 C.checked(PARENT.parent/'pluck500.pt','986524f1a723e99950c9b49f7e794da1bf16d1fde8475cd45ebdbf751ef92943')
 for contract in cohort['cases']:
  C.checked(contract['spec_path'],contract['spec_sha256'])
  for name,path in contract['source_paths'].items():C.checked(path,contract['source_hashes'][name])
  for asset in contract['asset_hashes'].values():
   for kind in ('canonical','usd','manifest'):C.checked(Path(contract['tree_pool'])/asset[kind+'_path'],asset[kind+'_sha256'])
 sensor=load(HERE/'calibration_admission.py','_diverse_prefix_calibration');sensor.require_verified_calibration(review['sensor_calibration'])
 for name,h in [('acquisition_smoke_group_20261023.json','849b261661ed9688c0a1e9b3a307ca536fb3e48ecc03d230e0e57ca8b19265f7'),('contact_filter_calibration_reviewed_20261023.json','4b0a6de205e0317bf465ec9202b016b78d0d8888964680d086fde83d97671730')]:C.checked(PARENT.parent/name,h)


def batch_claim(review):return dict(cohort_sha256=COHORT_SHA,approval_reference=review['human_review_reference'],prior_native_attempts=4,prior_native_failures=3,max_new_invocations=8)


def summarize_batch(review, records, error=None):
 """Additive diagnostic accounting; absence of a failure is not admission."""
 failures=sum(r.get('diagnostic_passed') is not True for r in records)
 passed=len(records)==8 and failures==0 and error is None
 first=next((r for r in records if r.get('diagnostic_passed') is not True),None)
 return dict(schema='diverse_geometry_prefix_outcome_v1',diagnostic_passed=passed,
  status='prefixes_complete_pending_review' if passed else 'stopped_human_review_required',
  prior_native_attempts=4,prior_native_failures=3,new_invocations=len(records),new_failed_invocations=failures,
  cumulative_invocations=4+len(records),cumulative_audit_failures=3+failures,
  approval_reference=review['human_review_reference'],cohort_sha256=COHORT_SHA,case_results=records,
  first_divergence=(first.get('errors') or ['Missing checker acceptance'])[0] if first else error,
  orchestration_error=error,human_review_required=not passed,full_task_evaluated=False,
  eligibility_claim=False,training_authorized=False,retry_authorized=False,
  known_original404_full_task_failures=1,prior_stop_preserved=True)


def preflight(argv):
 global ACTIVE
 parser=argparse.ArgumentParser(allow_abbrev=False)
 parser.add_argument('--diverse-prefix-review',required=True);parser.add_argument('--diverse-prefix-case',required=True)
 parser.add_argument('--diverse-prefix-dry-run',action='store_true');parser.add_argument('--diverse-prefix-output')
 args=parser.parse_args(argv);review=C.read_json(args.diverse_prefix_review)
 validate_review(review,check_files=not args.diverse_prefix_dry_run)
 local=Path(args.diverse_prefix_review).parent/'cohort.json' if args.diverse_prefix_dry_run else STAGE/'cohort.json'
 ACTIVE=validate_cohort(C.read_json(local))
 if args.diverse_prefix_case not in ACTIVE['case_order']:raise ValueError('Unknown or substituted case')
 original=next(c for c in ACTIVE['cases'] if c['case_id']==args.diverse_prefix_case)
 group=STAGE/'result';output=group/(original['case_id']+'.json')
 context=dict(original=original,binding_sha256=COHORT_SHA,dry_run=args.diverse_prefix_dry_run,actual_initialized_state=None,
  diverse_prefix_validation=True,recovery_contact_audit=True,case_id=original['case_id'],group=str(group),output=str(output),
  review_sha256=C.sha256(args.diverse_prefix_review),contact_audit_path=str(output.with_suffix('.contacts.jsonl')))
 if args.diverse_prefix_dry_run:
  if not args.diverse_prefix_output:raise ValueError('Dry-run output required')
  with Path(args.diverse_prefix_output).open('x') as f:json.dump(context,f,indent=2)
  return context
 if args.diverse_prefix_output:raise ValueError('Runtime outputs review-owned')
 if C.read_json(PARENT/'diverse_prefix_v1.claim.json')!=batch_claim(review):raise ValueError('Missing exact one-shot batch claim')
 if str(group.resolve(strict=True))!=str(group):raise ValueError('No redirected result paths')
 for earlier in ACTIVE['case_order'][:ACTIVE['case_order'].index(original['case_id'])]:
  if C.read_json(group/(earlier+'.checker.json')).get('diagnostic_passed') is not True:raise ValueError('Previous case unresolved; stop batch')
 driver=P.load(HERE.parents[1]/'scripts/train_acquisition_pilot.py','_diverse_prefix_driver')
 import fcntl
 lock=(PARENT.parent.parent/'.harvest_simulation.lock').open('a')
 try:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);driver.no_competing_trial()
  if output.exists() or Path(context['contact_audit_path']).exists():raise ValueError('No prefix overwrite/retry')
  with (group/(original['case_id']+'.claim.json')).open('x') as f:json.dump(dict(batch_claim(review),case_id=original['case_id']),f,indent=2)
  context['capture']=driver.prepare_capture_contract(original,output.with_suffix('.capture_manifest.json'),C)
 except BaseException:lock.close();raise
 context['lock']=lock;return context


evaluator_argv=B.evaluator_argv
configure_args=B.configure_args


def diagnostic_errors(report,cohort=None):
 cohort=cohort or ACTIVE or validate_cohort(C.read_json(STAGE/'cohort.json'));errors=[]
 parent=report.get('pilot_parent_contract',{});case_id=parent.get('case_id')
 expected=next((c for c in cohort['cases'] if c['case_id']==case_id),None)
 if expected is None or parent!=expected:errors.append('Exact revised parent contract missing')
 if report.get('control_steps_executed')!=30 or report.get('max_steps')!=30 or report.get('stop_reason')!='step_limit' or report.get('episodes')!=[] or report.get('summary',{}).get('complete') is not False:errors.append('Incomplete prefix/early terminal; no full-task credit')
 raw=report.get('native_contact_audit',{})
 if raw.get('samples')!=30 or raw.get('measured_native_physics_steps')!=120 or raw.get('unexpected_contact_points')!=0 or raw.get('errors')!=[]:errors.append('Native contact capture/geometry error')
 if report.get('seed')!=(expected or {}).get('reset_seed') or report.get('evidence_scope')!=SCOPE or report.get('videos')!=[] or report.get('eligibility_claim') is not False:errors.append('Prefix scope/seed/cameras changed')
 dimensions=report.get('diverse_contact_contract',{})
 filters=dimensions.get('filter_paths',[])
 if (dimensions.get('actor_dim')!=72 or dimensions.get('critic_dim')!=78 or dimensions.get('observations_finite') is not True
     or dimensions.get('matrix_shape')!=[1,1,len(filters),3] or len(filters)<=15 or dimensions.get('matrix_finite') is not True):errors.append('Per-asset observation/contact-matrix contract invalid')
 return errors


def extra_report_metadata(env,observations):
 import torch
 from harvest_rl.compat import as_torch
 matrix=as_torch(env._apple_contact.data.force_matrix_w)
 return dict(diverse_contact_contract=dict(actor_dim=observations['policy'].shape[-1],critic_dim=observations['critic'].shape[-1],
  observations_finite=all(bool(torch.isfinite(x).all()) for x in observations.values()),matrix_shape=list(matrix.shape),matrix_finite=bool(torch.isfinite(matrix).all()),
  filter_paths=list(env.cfg.scene.apple_contact.filter_prim_paths_expr),contact_bodies=list(env.cfg.robot.contact_bodies)))


def finish(context,report=None,error=None):
 errors=([error] if error else [])+diagnostic_errors(report or {})
 record=dict(case_id=context['case_id'],diagnostic_complete=not errors,errors=errors,review_sha256=context['review_sha256'],
  report_sha256=C.sha256(context['output']) if Path(context['output']).exists() else None,complete=False,named_success=False,
  full_task_evaluated=False,eligibility_claim=False,training_authorized=False,target_unreachable_claim=False)
 with (Path(context['group'])/(context['case_id']+'.result.json')).open('x') as f:json.dump(record,f,indent=2)
