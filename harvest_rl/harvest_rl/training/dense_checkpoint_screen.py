"""Narrow existing-checkpoint screen contracts; no SDK/Torch on import."""
import copy,json,math,os
from pathlib import Path
from . import dense_acquisition_review as R
CANDIDATES=[('Oct30_update64','0e8117e8f63da174e2c4b784c10196da20bb057df516195fe0adf0f782dd6097'),('Nov4_update8_recovered_completed_checkpoint','9581f2940d08db93890412639fed2362055c707f556be8e954e7485c98f58928')]
EVAL='harvest_rl/harvest_rl/training/dense_acquisition_eval.py'
BOUNDS=dict(episodes=1,worlds=1,cameras=False,training_updates=0,task_seconds=40,control_steps=1201,physics_steps=4804,wall_seconds=900,cleanup_seconds=15,per_pick_steps=900,stow_steps=300)

def load_packet(path,authorization=None):
    p=R.read(path);maps=p.get('path_maps',[]);root=R.mapped_path(p['repository'],maps,require_file=False)
    if root!=Path(__file__).resolve().parents[3] or p.get('schema')!='dense_existing_checkpoint_screen_v1' or p.get('runtime_authorized') is not False:raise ValueError('Exact unapproved screen-only packet required')
    proposal=R.checked(p['proposal'],maps);original=R.checked(p['original_packet'],maps)
    if R.sha(R.mapped_path(p['decision']['path'],maps))!=p['decision']['sha256']:raise ValueError('Changed Astra decision')
    case=R.checked(p['case'],maps);scene=R.checked(p['scene'],maps);manifest=R.checked(p['manifest'],maps)
    old_scene=R.checked(original['scene_review'],maps)
    expected=copy.deepcopy(old_scene);expected['bounds']=BOUNDS;expected['schema']='dense_existing_checkpoint_scene_v1'
    if scene!=expected or scene['robot_stance']!=proposal['robot_stance'] or scene['mount']!=proposal['mount']:raise ValueError('Changed physical screen configuration')
    if p['case']!=proposal['case'] or case['manifest_sha256']!=p['manifest']['sha256'] or len(manifest['inventory'])!=40:raise ValueError('Changed measured case/manifest')
    if p['dependencies']!=original['dependencies'] or p['manifest']!=original['manifest']:raise ValueError('Changed frozen dependencies/manifest')
    cards=R.checked(p['checkpoint_cards'],maps)
    if [(c['identity'],c['sha256']) for c in cards]!=CANDIDATES or any((c['actor_shape'],c['critic_shape'],c['actions'],c['weights_finite'],c['original_normalizers_exact'])!=(72,78,14,True,True) for c in cards):raise ValueError('Missing exact finite checkpoint contracts')
    if [(x['identity'],x['sha256']) for x in p['candidates']]!=CANDIDATES or p['candidates']!=proposal['candidate_order']:raise ValueError('Changed exact checkpoint allowlist/order')
    for row in p['candidates']:
        if R.sha(R.mapped_path(row['path'],maps))!=row['sha256']:raise ValueError('Changed candidate bytes')
    for name,h in p['source_hashes'].items():
        if R.sha(root/name)!=h:raise ValueError('Changed screen source: '+name)
    if any(p['source_hashes'].get(n)!=h for n,h in original['source_hashes'].items() if n!=EVAL):raise ValueError('Unreviewed change to original controller/physics/trainer')
    if R.sha(R.mapped_path(p['previous_evaluator']['path'],maps))!=original['source_hashes'][EVAL]:raise ValueError('Lost previous evaluator source')
    if p['group']!=str(Path(p['repository'])/'outputs/harvest_direction_review_20261105/runtime_once') or p['bounds']!=BOUNDS or p['batch_wall_seconds']!=1830:raise ValueError('Changed fixed screen group/bounds')
    if p['stopped_native']!=proposal['stopped_native'] or p['outcome']!=proposal['retained_pilot_outcome']:raise ValueError('Changed stopped result provenance')
    stop=R.checked(p['stopped_native'],maps)
    if (stop['attempts'],stop['failures'])!=(6,6):raise ValueError('Stopped6/6history missing')
    for i,row in enumerate(original['parent_failure_ledgers'],1):
        d=R.checked(row,maps)
        if (d['attempts'],d['failures'],d['status'])!=(i,i,'failed_stop_no_retry'):raise ValueError('Changed parent failure ledger')
    baseline=R.checked(p['baseline'],maps);R.checked(p['baseline_before'],maps);R.checked(p['baseline_after'],maps)
    if p['baseline']!=proposal['baseline'] or not baseline['contact_mapping_verified'] or baseline['first_unsafe_sample']!=22:raise ValueError('Changed original006reference')
    for name,h in manifest['files'].items():
        if R.sha(R.mapped_path(p['manifest']['path'],maps).parent/name)!=h:raise ValueError('Changed scene asset')
    for name,h in scene['asset_hashes'].items():
        if R.sha(R.mapped_path(name,maps))!=h:raise ValueError('Changed robot/collision asset')
    for row in p['dependencies']:
        if R.sha(R.mapped_path(row['path'],maps))!=row['sha256']:raise ValueError('Changed private dependency')
    validate_recovery(p,maps)
    # Source/config-bound native name bridge, never sort or guess joint order.
    bridge_before=R.checked(p['joint_order_bridge_before'],maps);bridge_after=R.checked(p['joint_order_bridge_after'],maps)
    names=bridge_before['joint_names']
    if len(names)!=43 or len(set(names))!=43 or names!=bridge_after['joint_names'] or names!=p['joint_order']:raise ValueError('Native joint-order bridge unavailable')
    for a,b in ((R.checked(p['baseline_before'],maps),bridge_before),(R.checked(p['baseline_after'],maps),bridge_after)):
        if not match_state(a,b,names)['matched']:raise ValueError('Original006/bridge physical state unmatched')
    if authorization is not None:
        a=R.read(authorization)
        required=('runtime_authorized','staging_authorized','human_review_clearance_after_six','reviewed_update8_interrupted_ledger','allow_two_case_task_failure_diagnostic')
        if (any(a.get(k) is not True for k in required) or not a.get('human_review_reference') or a.get('packet_sha256')!=R.sha(path)
                or a.get('proposal_sha256')!=p['proposal']['sha256'] or a.get('update8_sha256')!=CANDIDATES[1][1] or a.get('max_task_failures')!=2):raise ValueError('Exact screen/staging/6history/update8recovery/two-case approval required')
    return R.mapped_object(p,maps),R.mapped_object(scene,maps),R.mapped_object(manifest,maps)

def validate_recovery(p,maps=()):
    outcome=R.checked(p['outcome'],maps);ledger=R.checked(p['pilot_ledger'],maps);supervisor=R.checked(p['pilot_supervisor'],maps);sidecar=R.checked(p['update8_sidecar'],maps)
    if (supervisor!=dict(process_exit=0,wall_limit=True,training_contract_complete=False)
            or ledger['status']!='collecting' or ledger['pending']!='step'
            or (ledger['transitions'],ledger['reserved_transitions'],ledger['updates'],ledger['rollout_steps'])!=(1092,1093,8,68)
            or ledger['checkpoints'][-1]!=sidecar or sidecar['sha256']!=CANDIDATES[1][1] or sidecar['transitions']!=1024
            or outcome['checkpoints'][-1]['sha256']!=CANDIDATES[1][1]
            or not outcome['latest_checkpoint_weights_finite'] or not outcome['frozen_normalizers_exact']):raise ValueError('Changed interrupted ledger or recovered completed checkpoint')
    if any(not math.isfinite(v) for v in sidecar['metrics'].values()) or not 0<=sidecar['metrics']['kl']<=.02:raise ValueError('Invalid recovered metrics')


def match_state(baseline,current,joint_order):
    """Both sampling points; SI tolerances fixed before runtime. No pose writes."""
    errors={}
    def compare(name,a,b,tol,quat=False):
        def flat(v):return sum((flat(x) for x in v),[]) if isinstance(v,list) else [float(v)]
        try:
            a,b=flat(a),flat(b)
            if len(a)!=len(b) or not a or not all(math.isfinite(x) for x in a+b):raise ValueError('Invalid vector')
            e=max(abs(x-y) for x,y in zip(a,b))
            if quat:e=min(e,max(abs(x+y) for x,y in zip(a,b)))
        except (ValueError,TypeError):e=math.inf
        errors[name]=dict(error=e if math.isfinite(e) else None,tolerance=tol,passed=e<=tol)
    names_ok=current.get('joint_names')==joint_order and len(joint_order)==43 and len(set(joint_order))==43
    compare('root_position',baseline['root_position_m'],current['root_position_m'],1e-5)
    compare('root_orientation',baseline['root_orientation_xyzw'],current['root_orientation_xyzw'],1e-5,True)
    compare('all43_joint_positions',baseline['actual_robot_joint_pos'],current['joint_positions'],1e-4)
    compare('actions',baseline['actual_actions'],current['actions'],1e-5)
    identity=baseline['inventory'].keys()==current['inventory'].keys() and len(current['inventory'])==40
    for fid,b in baseline['inventory'].items():
        if fid not in current['inventory']:continue
        c=current['inventory'][fid]
        for name,tol,quat in (('apple_pos',1e-5,False),('apple_quat',1e-5,True),('apple_lin_vel',1e-3,False),('apple_ang_vel',1e-3,False),('joint_vel',1e-3,False),('ctrl_joint_target',1e-4,False)):
            compare(fid+'/'+name,b[name],c[name],tol,quat)
        compare(fid+'/attachment',b['apple_attached'],c['apple_attached'],0.)
        identity=identity and b['apple_attached']==[True] and c['apple_attached']==[True]
    for name,tol,quat in (('position_w_m',1e-5,False),('orientation_xyzw',1e-5,True),('linear_velocity_w_m_s',1e-3,False),('angular_velocity_w_rad_s',1e-3,False),('time_s',1e-9,False)):
        compare('basket/'+name,baseline['basket'][name],current['basket'][name],tol,quat)
    identity=identity and baseline['native_identity_map']==current['native_identity_map'] and baseline['camera_joint_filter_proof']==current['camera_joint_filter_proof']
    return dict(matched=bool(names_ok and identity and all(x['passed'] for x in errors.values())),joint_names_match=names_ok,identity_and_filter_proof_match=identity,errors=errors)


def classify(report):
    """Only a measured physical failure permits the fixed second case."""
    if report.get('initialization_matched') is not True:return 'unmatched_initialization'
    if report.get('world_resets_after_start')!=0:return 'infrastructure_failure'
    if report.get('contact_mapping_verified') is not True:return 'unvalidated_contacts'
    if report.get('physical_verifier_valid') is not True:return 'infrastructure_failure'
    d=report.get('diagnostic',{});signals=d.get('last_signals') or {}
    if report.get('control_samples',math.inf)>1201 or report.get('simulation_time_s',math.inf)>40.00000001:return 'infrastructure_failure'
    if signals.get('time_limit_reached'):return 'incomplete_timeout'
    events=report.get('cycle',{}).get('events',[]);reasons=[x.get('reason','') for x in events]
    if any(x in {'per_pick_timeout','physical_stow_timeout','mounted_task_timeout'} for x in reasons):return 'incomplete_timeout'
    if report.get('named_target_success') is True:
        if (report.get('target_id')!='30' or signals.get('unsafe_collision') or signals.get('fallen') or signals.get('extra_apple_assistance') or report.get('named_tree_success') is not False
                or report.get('retained_target_ids')!=['30'] or report.get('deposited_target_ids')!=['30'] or report.get('final_stow_complete') is not True):return 'infrastructure_failure'
        return 'named_success'
    if signals.get('unsafe_collision') and (d.get('first_prohibited_contact') or {}).get('contacts'):return 'valid_task_failure'
    allowed={'detached_without_verified_grasp','native_failure_or_unsafe_assistance','outside_parked_level_controller_contract','mounted_basket_full_no_clear_deposit_slot','payload_spill_or_unverified_retention'}
    if any(x in allowed for x in reasons):return 'valid_task_failure'
    return 'infrastructure_failure'


class ScreenRun:
    """Exclusive fixed claim; every attempted candidate retained, no resume."""
    def __init__(self,group,provenance):
        self.group=Path(group);self.group.mkdir(parents=True,exist_ok=True);self.path=self.group/'screen_group.json'
        self.data=dict(schema='dense_existing_checkpoint_screen_ledger_v1',status='claimed',parent_native_attempts=6,parent_native_failures=6,consumed_pilot_claims=1,provenance=provenance,cases=[],pending=None,task_failures=0,automatic_retry=False)
        with self.path.open('x') as f:json.dump(self.data,f)
    def save(self):
        temp=self.path.with_suffix('.tmp')
        with temp.open('w') as f:json.dump(self.data,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
        os.replace(temp,self.path)
    def reserve(self,index):
        if self.data['pending'] is not None or self.data['status'] not in ('claimed','next_predeclared_case') or index!=len(self.data['cases']) or index>1:raise ValueError('No retry/reorder/extra screen')
        if index and self.data['cases'][0]['classification']!='valid_task_failure':raise ValueError('Second screen requires measured first task failure')
        self.data['pending']=dict(index=index,identity=CANDIDATES[index][0],sha256=CANDIDATES[index][1]);self.data['status']='running';self.save()
    def finish(self,classification,evidence):
        if self.data['pending'] is None:raise ValueError('Unreserved result')
        self.data['cases'].append(dict(**self.data['pending'],classification=classification,evidence=evidence));self.data['pending']=None
        self.data['task_failures']+=int(classification=='valid_task_failure')
        self.data['status']='named_success_pending_review' if classification=='named_success' else 'next_predeclared_case' if classification=='valid_task_failure' and len(self.data['cases'])==1 else 'stopped_no_retry'
        self.save()
