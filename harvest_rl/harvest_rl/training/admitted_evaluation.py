"""Thin full-task bridge for the frozen admitted development cases."""
import argparse,copy,fcntl,hashlib,importlib.util,json,os
from pathlib import Path
HERE=Path(__file__).resolve().parent
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
P=load('_admitted_eval_cases',HERE/'pilot_cases.py');C=P.C
EVIDENCE_SCOPE='selected_admitted_full_harvest_development_evaluation'
FULL_TASK_EVALUATION=True
WALL_SECONDS=300.
FINISH_BEFORE_TEARDOWN=True
def source_hashes():
 root=HERE.parents[1]
 names=('scripts/evaluate_harvest.py','scripts/check_harvest_evaluation.py','harvest_rl/training/admitted_evaluation.py',
        'harvest_rl/hybrid_policy.py','harvest_rl/orchard_cases.py','harvest_rl/orchard_env.py','harvest_rl/orchard_env_cfg.py',
        'harvest_rl/robot.py','harvest_rl/checkpoint_policy.py','harvest_rl/task_logic.py','harvest_rl/pluck/env.py',
        'harvest_rl/pluck/env_cfg.py','harvest_rl/training/enabled_collision_audit.py','harvest_rl/mounted_contact_reports.py')
 return {n:C.sha256(root/n) for n in names}

def preflight(argv):
 parser=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
 for name in ('admitted-evaluation-review','evaluation-case','checkpoint','output'):parser.add_argument('--'+name,required=True)
 parser.add_argument('--evaluation-dry-run',action='store_true')
 args,remaining=parser.parse_known_args(argv)
 if remaining:raise ValueError('Admitted evaluation owns exact flags: '+repr(remaining))
 review=C.read_json(args.admitted_evaluation_review);binding=C.read_json(review['binding_path'])
 diverse=load('_admitted_eval_binding',HERE/'diverse_acquisition_cases.py');diverse.validate_binding(binding)
 case=next((r for r in binding['cases'] if r['case_id']==args.evaluation_case),None)
 if case is None:raise ValueError('Unknown admitted target; no substitution')
 if (review.get('schema')!='reviewed_admitted_full_task_evaluation_v1' or (not args.evaluation_dry_run and (review.get('runtime_authorized') is not True or not review.get('human_review_reference'))) or review.get('episode_seconds')!=30 or review.get('max_steps')!=901
     or review.get('wall_seconds_per_case')!=300 or review.get('cleanup_seconds')!=15
     or review.get('binding_sha256')!=binding['binding_sha256']
     or review.get('binding_file_sha256')!=C.sha256(review['binding_path'])
     or review.get('frozen_transfer_flags')!=P.B_FLAGS):
  raise ValueError('Exact frozen full-task review/budgets required')
 C.checked(args.checkpoint,review['checkpoint_sha256'])
 output=Path(args.output).resolve();group=Path(review['group_directory']).resolve()
 if str(output)!=review['outputs'].get(args.evaluation_case) or not output.is_relative_to(group):raise ValueError('Exact new output/group required')
 context=dict(original=copy.deepcopy(case['initialization_contract']),binding_sha256=binding['binding_sha256'],
  review_sha256=C.sha256(args.admitted_evaluation_review),output=str(output),group=str(group),case_id=args.evaluation_case,
  checkpoint=str(Path(args.checkpoint).resolve()),dry_run=args.evaluation_dry_run,review=review,
  admitted_full_evaluation=True,recovery_contact_audit=True,contact_audit_path=str(output.with_suffix('.contacts.jsonl')),
  video_directory=review.get('video_directories',{}).get(args.evaluation_case),source_hashes=source_hashes())
 if args.evaluation_dry_run:
  output.parent.mkdir(parents=True,exist_ok=True)
  with output.open('x') as f:json.dump(dict(case_id=args.evaluation_case,requested=context['original'],actual_initialized_state=None,full_task_evaluated=False),f,indent=2)
  return context
 if review.get('source_sha256')!=source_hashes():raise ValueError('Evaluator/controller source changed')
 C.checked(review['admission_path'],review['admission_sha256'])
 P.require_runtime_cases(binding,review['admission_path'])
 lock_root=Path(review['simulation_lock_root']).resolve(strict=True)
 if not group.is_relative_to(lock_root):raise ValueError('Private group outside approved lock root')
 if any(output.with_suffix(s).exists() for s in ('.json','.initialization.json','.capture_manifest.json','.result.json','.claim.json')):raise ValueError('No result overwrite/retry')
 group.mkdir(parents=True,exist_ok=True)
 lock=(lock_root/'.harvest_simulation.lock').open('a')
 try:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  driver=load('_admitted_eval_driver_guard',HERE.parents[1]/'scripts/train_acquisition_pilot.py');driver.no_competing_trial()
  with output.with_suffix('.claim.json').open('x') as f:json.dump(dict(case_id=args.evaluation_case,review_sha256=context['review_sha256'],checkpoint_sha256=review['checkpoint_sha256']),f)
  context['capture']=driver.prepare_capture_contract(context['original'],output.with_suffix('.capture_manifest.json'),C)
 except BaseException:lock.close();raise
 context['lock']=lock
 return context

def evaluator_argv(context):
 args=['--checkpoint',context['checkpoint'],'--output',context['output'],'--tree-pool',context['original']['tree_pool'],'--headless']
 camera=context['review'].get('camera')
 if camera:
  import math
  if (len(camera['eye'])!=3 or len(camera['lookat'])!=3 or not all(math.isfinite(x) for x in camera['eye']+camera['lookat'])
      or not 10<=camera['focal_length_mm']<=30):raise ValueError('Finite bounded presentation camera required')
  args+=['--eye',*map(str,camera['eye']),'--lookat',*map(str,camera['lookat']),'--camera-focal-length',str(camera['focal_length_mm'])]
 return args

def configure_args(args,context):
 o=context['original'];args.seed=o['reset_seed'];args.task='pluck';args.episodes=1
 args.orchard_spec=o['spec_path'];args.tree_pool=o['tree_pool'];args.target_asset=o['requested_state']['target_asset'];args.spec_basket=o['frozen_adapter_request']['use_spec_basket']
 args.fixed=True;args.headless=True;args.device='cpu';args.episode_seconds=30.;args.max_steps=901;args.stop_after_failures=1;args.normalizer_epsilon=.01
 args.trace=str(Path(context['output']).with_suffix('.jsonl'));args.trace_kinematics=False
 args.video_dir=context['video_directory'];args.enable_cameras=bool(args.video_dir);args.require_success=True
 for key,value in P.B_FLAGS.items():setattr(args,key,value)

def diagnostic_errors(report):
 check=load('_admitted_physical_checker',HERE.parents[1]/'scripts/check_harvest_evaluation.py')
 errors=check.errors_for(report,minimum_success_rate=1.)
 native=report.get('native_contact_audit',{})
 if report.get('unapproved_native_contact_points',native.get('unexpected_contact_points',0))!=0 or native.get('errors'):errors.append('Unexpected native robot contact/backend error')
 return errors

def finish(context,report=None,error=None):
 complete=bool(report and report.get('summary',{}).get('complete') is True and len(report.get('episodes',[]))==1)
 errors=diagnostic_errors(report or {})
 named=bool(complete and report['episodes'][0].get('success_termination') is True and not errors and error is None)
 contact_stop=bool(error and 'Unexpected enabled robot contact' in error)
 record=dict(case_id=context['case_id'],checkpoint_sha256=context['review']['checkpoint_sha256'],review_sha256=context['review_sha256'],
  full_task_evaluated=True,complete=complete,named_success=named,physical_checker_errors=errors,
  infrastructure_error=None if contact_stop else error,native_contact_stop=contact_stop,
  report_sha256=C.sha256(context['output']) if Path(context['output']).exists() else None,
  general_success_rate_estimate=False,selected_development_case=True,automatic_retry=False)
 with Path(context['output']).with_suffix('.result.json').open('x') as f:json.dump(record,f,indent=2);f.flush();os.fsync(f.fileno())



def placement_basket_contact(contact,phase,robot_actors,fruit_actor):
 if phase not in ('lower','release','withdraw'):return False
 root=fruit_actor.rsplit('/',1)[0]
 basket={root+'/BasketFloor',*(root+'/BasketWall_'+str(i) for i in range(4))}
 a,b=contact['actor0'],contact['actor1']
 return (a in robot_actors and b in basket) or (b in robot_actors and a in basket)

def audited_full_environment(base,path):
 audit_module=load('_full_eval_native_audit',HERE/'enabled_collision_audit.py')
 audited=audit_module.audited_environment(base,path)
 class FullTaskAudit(audited):
  def __init__(self,*args,**kwargs):
   self.transfer_basket_contact_points=0;self.unapproved_native_contact_points=0
   super().__init__(*args,**kwargs)
  def _get_dones(self):
   result=super()._get_dones()
   if self._audit_started and (self.last_terminated or self.last_timed_out) and not self.completed:
    self._finish_evidence_episode()
   return result
  def step(self,actions):
   audit=self.enabled_contact_audit
   try:
    if self._audit_started and self.completed:raise RuntimeError('Full evaluation already terminal; no next action')
    self._audit_started=True;audit.begin(self)
    result=super(audited,self).step(actions)
    classified=audit.capture_interval(self)
    phase=getattr(self,'controller_phase','')
    for contact in classified['unexpected']:
     if placement_basket_contact(contact,phase,set(audit.rules['robot_actors']),audit.rules['fruit_actor']):
      self.transfer_basket_contact_points+=1
     else:self.unapproved_native_contact_points+=1
    if self.unapproved_native_contact_points:raise RuntimeError('Unexpected enabled robot contact; stop before another action')
    return result
   except BaseException as exc:audit.fail(exc);raise
 return FullTaskAudit

def extra_report_metadata(env,obs):
 return dict(transfer_basket_contact_points=env.transfer_basket_contact_points,
  unapproved_native_contact_points=env.unapproved_native_contact_points,collision_free_claim=False,
  contact_scope='All native contacts retained; only basket contacts during frozen IK lower/release/withdraw are observational; acquisition/tree/non-hand apple contacts remain failures')
