"""Hash-bound measured-case factory; no SDK import or admission by preparation."""
import copy,hashlib,json
from pathlib import Path
from . import dense_acquisition_review as R
from .dense_video_recovery import validate_initial_case

BUDGET=dict(transitions=4096,updates=32,wall_seconds=2400,failures=64,horizon=128,window=128,empty_windows=2)
GROUP='outputs/dense_geometry_warmstart_20261105/runtime_once/generalizable_acquisition_pilot_once'
CHECKPOINT_SHA='986524f1a723e99950c9b49f7e794da1bf16d1fde8475cd45ebdbf751ef92943'

def check_recovery_metadata(p,original,current_root):
    # The stager may only rebind its two declared namespaces and owned lock root.
    allowed={'source_hashes','prior_source_hashes','history','group_protected_files','phase_wall_seconds','total_batch_wall_seconds','reviewed_setup_recovery','path_maps','simulation_lock_root'}
    if any(p.get(k)!=v for k,v in original.items() if k not in allowed):raise ValueError('Recovery changes original experiment')
    current_root=Path(current_root)
    if p.get('path_maps'):
        expected=[original['repository']+'='+str(current_root),str(Path(original['repository']).parent/'harvest_isaac/outputs/orchardbench')+'='+str(current_root.parent/'orchard_inputs')]
        if p['path_maps']!=expected or p['simulation_lock_root']!=str(current_root.parent):raise ValueError('Unreviewed staging namespace or lock root')
    elif p['simulation_lock_root']!=original['simulation_lock_root']:raise ValueError('Changed local lock root')


def validate_setup_recovery(p,maps):
    recovery=p.get('reviewed_setup_recovery')
    if recovery is None:return
    if recovery['original_plan']['sha256']!='d38063f298e128c388ca8fd744762870c726358033b487733ab0fbb6eb85ac61':raise ValueError('Original approved allocation required')
    original=R.checked(recovery['original_plan'],maps);claim=R.checked(recovery['original_claim'],maps)
    failure=R.checked(recovery['original_failure'],maps);outcome=R.checked(recovery['original_outcome'],maps)
    check_recovery_metadata(p,original,R.mapped_path(p['repository'],maps,require_file=False))
    if (recovery['kind']!='output_lifecycle_once' or recovery['prior_infrastructure_failures']!=1
        or p['prior_source_hashes']!=original['source_hashes']
        or claim['status']!='stopped_no_retry' or claim['supervisor']['wall_limit']
        or outcome['physics_steps']!=0 or outcome['training_transitions']!=0 or outcome['new_infrastructure_failures']!=1
        or not failure['error'].startswith('FileExistsError(')
        or 'out.mkdir(exist_ok=False)' not in failure['traceback']):raise ValueError('Exact first setup stop required')
    consumed=claim['supervisor']['elapsed_seconds']
    if consumed!=outcome['elapsed_wall_seconds'] or not 0<consumed<3:raise ValueError('Changed consumed setup time')
    if p['phase_wall_seconds']!=dict(baseline=417,train=2400,evaluate=1800) or p['total_batch_wall_seconds']!=4662 or p['total_batch_wall_seconds']+consumed>original['total_batch_wall_seconds']:raise ValueError('Recovery refunds consumed wall time')
    if any(p['group_protected_files'].get(n)!=h for n,h in original['group_protected_files'].items()):raise ValueError('Lost previous history')


def validate_stage_finalization(p,maps):
    f=p.get('reviewed_staging_finalization')
    if f is None:return
    if f['partial_local_plan']['sha256']!='c37985dd41e1cfbc4169b692ff947d2aa8c2d5674e4842e03723c4f144f0399d':raise ValueError('Exact partial-stage predecessor required')
    original=R.checked(f['partial_local_plan'],maps);evidence=R.checked(f['stage_evidence'],maps);outcome=R.checked(f['stage_outcome'],maps)
    allowed={'source_hashes','history','group_protected_files','path_maps','simulation_lock_root'}
    if any(p.get(k)!=v for k,v in original.items() if k not in allowed):raise ValueError('Finalization changes remaining experiment')
    if (f['prior_staging_failures']!=1 or outcome['cumulative_pilot_infrastructure_failures']!=2
        or outcome['physics_steps']!=0 or outcome['training_transitions']!=0
        or not evidence['source_hashes_match'] or not evidence['protected_group_hashes_match']
        or evidence['new_baseline_claim_exists'] or evidence['training_ledger_exists']):raise ValueError('Exact pre-runtime staging stop required')
    changes={n for n,h in original['source_hashes'].items() if p['source_hashes'].get(n)!=h}
    if changes!={'harvest_rl/harvest_rl/training/multi_case_acquisition.py','scripts/train_measured_multicase_pilot.py'}:raise ValueError('Only reviewed metadata/lineage patches permitted')
    if any(p['group_protected_files'].get(n)!=h for n,h in original['group_protected_files'].items()):raise ValueError('Finalization loses prior history')


def require_finalized_stage(p,plan_sha256):
    if not p.get('reviewed_staging_finalization'):return
    marker=Path(p['group']).parent/'generalizable_pilot_mapping_finalization_claim.json'
    if not marker.is_file():raise ValueError('Existing-stage finalization has not completed')
    value=R.read(marker)
    if value.get('status')!='finalized_no_simulation' or value.get('staged_plan_sha256')!=plan_sha256:raise ValueError('Exact stage finalization required before runtime')


def phase_slot(p,phase):
    return 'baseline_recovery1' if phase=='baseline' and p.get('reviewed_setup_recovery') else phase


def blocking_failures(p,group):
    recovery=p.get('reviewed_setup_recovery');blocked=[]
    for path in Path(group).glob('worker_failure_*.json'):
        if (recovery and path.name=='worker_failure_baseline.json'
            and R.sha(path)==recovery['original_failure']['sha256']):continue
        blocked.append(str(path))
    return blocked


def exploration_permitted(case):
    a=case.get('collection_authorization',{})
    return (case.get('training_eligible') is False and a.get('scope')=='bounded_acquisition_feasibility_only'
            and a.get('approved') is True and bool(a.get('human_review_reference'))
            and a.get('case_contract_sha256')==case.get('contract_sha256'))


def load_plan(path,authorization=None):
    p=R.read(path);maps=p.get('path_maps',[]);root=R.mapped_path(p['repository'],maps,require_file=False)
    if root!=Path(__file__).resolve().parents[3] or p.get('schema')!='measured_multi_case_pilot_v1' or p.get('runtime_authorized') is not False:raise ValueError('Frozen unapproved multi-case plan required')
    if p['budget']!=BUDGET or p['max_episode_starts']!=64 or p['episode_controls']!=900 or p['finalization_reserve_seconds']!=90:raise ValueError('Changed pilot bounds')
    if p['group']!=str(Path(p['repository'])/GROUP):raise ValueError('Renamed group refused')
    validate_setup_recovery(p,maps)
    validate_stage_finalization(p,maps)
    if not p.get('reviewed_setup_recovery') and (p['phase_wall_seconds']!=dict(baseline=420,train=2400,evaluate=1800) or p['total_batch_wall_seconds']!=4665):raise ValueError('Changed full batch bounds')
    if p['cleanup_seconds_per_phase']!=15:raise ValueError('Changed cleanup allowance')
    if len(p['cases'])!=2 or len({c['case_id'] for c in p['cases']})!=2:raise ValueError('Exactly two frozen cases required')
    for n,h in p['source_hashes'].items():
        if R.sha(root/n)!=h:raise ValueError('Changed source: '+n)
    for row in p['history'].values():R.checked(row,maps)
    for row in p['dependencies']:
        if R.sha(R.mapped_path(row['path'],maps))!=row['sha256']:raise ValueError('Changed private dependency')
    if p['checkpoint']['sha256']!=CHECKPOINT_SHA or R.sha(R.mapped_path(p['checkpoint']['path'],maps))!=CHECKPOINT_SHA:raise ValueError('Original model500 required')
    cases=[]
    for raw in p['cases']:
        row=copy.deepcopy(raw);scene=R.checked(row['scene'],maps);manifest=R.checked(row['manifest'],maps)
        if row.get('training_eligible') is not False or row['target_id']!=scene['evaluation_target'] or row['target_id']!=validate_initial_case(scene,manifest,scene['initial_case']):raise ValueError('Changed target or fabricated eligibility')
        if row['tree_id']!=manifest['tree_id'] or row['reset_seed']!=42:raise ValueError('Changed tree/reset')
        for n,h in manifest['files'].items():
            if R.sha(R.mapped_path(row['manifest']['path'],maps).parent/n)!=h:raise ValueError('Changed full inventory asset')
        for n,h in scene['asset_hashes'].items():
            if R.sha(R.mapped_path(n,maps))!=h:raise ValueError('Changed robot physics asset')
        before=R.checked(row['before'],maps);after=R.checked(row['after'],maps)
        if 'reset_seed' not in before or 'reset_seed' not in after:
            proof=row.get('legacy_seed_factory');execution=R.checked(row['reset_seed_execution_review'],maps) if proof else {}
            if (row['case_id']!='mounted_seed42_fruit28_nominal_v1' or not proof
                or proof['sha256']!=execution['source_hashes']['harvest_rl/harvest_rl/training/dense_acquisition_env.py']
                or R.sha(R.mapped_path(proof['path'],maps))!=proof['sha256']):raise ValueError('Missing executed reset-seed provenance')
            text=R.mapped_path(proof['path'],maps).read_text()
            if 'torch.manual_seed(42)' not in text or 'env.reset(seed=42)' not in text:raise ValueError('Archived factory did not declare seed42')
        if before.get('reset_seed',42)!=42 or after.get('reset_seed',42)!=42 or len(after['inventory'])!=40 or any(s['apple_attached']!=[True] for s in after['inventory'].values()):raise ValueError('Missing intact measured inventory')
        expected=scene['initial_case']['joint_positions'];q=dict(zip(before['joint_names'],before['joint_positions'][0]));home=dict(zip(before['joint_names'],before['policy_home_joint_positions'][0]))
        if set(expected)!=set(q) or max(abs(q[n]-v) for n,v in expected.items())>1e-5 or max(abs(home[n]-v) for n,v in scene['initial_case']['policy_home_joint_positions'].items())>1e-5:raise ValueError('Measured reset/home mismatch')
        if max(abs(x-y) for x,y in zip(before['root_position_m'],scene['robot_stance']['position_m']))>1e-5:raise ValueError('Measured stance mismatch')
        R.checked(row['initialization_outcome'],maps)
        contract={k:v for k,v in row.items() if k!='contract_sha256'}
        if hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(',',':')).encode()).hexdigest()!=row['contract_sha256']:raise ValueError('Changed case contract')
        cases.append(row)
    if authorization is not None:
        a=R.read(authorization)
        if not (a.get('approved') is True and a.get('plan_sha256')==R.sha(path) and a.get('human_review_reference') and a.get('history_reviewed') is True and a.get('allow_acquisition_feasibility_exploration') is True and a.get('task_failure_exception')==64 and a.get('max_episode_starts')==64 and a.get('allow_matched_prefixes') is True and a.get('allow_conditional_full_harvest_checks') is True):raise ValueError('Exact exploration/history/failure approval required')
        if p.get('reviewed_setup_recovery') and (a.get('allow_known_setup_recovery') is not True or a.get('prior_setup_failure_sha256')!=p['reviewed_setup_recovery']['original_failure']['sha256']):raise ValueError('Specific stopped-setup continuation review required')
        if p.get('reviewed_staging_finalization') and (a.get('allow_known_staging_finalization') is not True or a.get('partial_staged_plan_sha256')!=p['reviewed_staging_finalization']['partial_staged_plan_sha256']):raise ValueError('Exact partial-stage finalization approval required')
        for row in cases:row['collection_authorization']=dict(approved=True,scope='bounded_acquisition_feasibility_only',human_review_reference=a['human_review_reference'],case_contract_sha256=row['contract_sha256'])
    p=R.mapped_object(p,maps);return p,R.mapped_object(cases,maps)


def match_snapshot(reference,current):
    from .dense_checkpoint_screen import match_state
    source={**reference,'actual_robot_joint_pos':reference['joint_positions'],'actual_actions':reference['actions']}
    result=match_state(source,current,reference['joint_names'])
    if reference['policy_home_joint_positions']!=current['policy_home_joint_positions']:result['matched']=False
    return result


class MeasuredCaseFactory:
    def __init__(self,cases,output,review_reference,*,opener=None,path_maps=(),max_task_seconds=30.):
        self.cases={c['case_id']:copy.deepcopy(c) for c in cases};self.output=Path(output);self.reference=review_reference;self.opener=opener;self.path_maps=path_maps;self.max_task_seconds=max_task_seconds
    def __call__(self,index,case):
        if self.cases.get(case['case_id'])!=case or not exploration_permitted(case):raise ValueError('Unapproved or substituted measured case')
        if self.opener is None:
            from .dense_acquisition_env import open_dense_episode
            opener=open_dense_episode
        else:opener=self.opener
        scene=R.mapped_object(R.checked(case['scene']),self.path_maps);manifest=R.mapped_object(R.checked(case['manifest']),self.path_maps);handle=opener(scene,manifest,self.output,index,self.reference,initial_case=scene['initial_case'],reset_seed=case['reset_seed'],max_task_seconds=self.max_task_seconds)
        try:
            directory=Path(handle.initialization_directory)
            for field,file in [('before','before_prime.json'),('after','initialization.json')]:
                match=match_snapshot(R.checked(case[field]),R.read(directory/file))
                if not match['matched']:raise ValueError('Actual initialization differs from frozen '+field)
            if str(handle.env.active_target_id)!=case['target_id'] or handle.reset_seed!=case['reset_seed']:raise ValueError('Actual target/seed substitution')
            handle.case_binding=copy.deepcopy(case);return handle
        except BaseException:handle.close();raise
