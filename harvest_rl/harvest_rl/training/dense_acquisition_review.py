"""Exact, simulator-free pilot packet/approval checks and final candidate lookup."""
import hashlib,json
from pathlib import Path

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def mapped_path(path,maps,*,require_file=True):
    from ..case_manifest import mapped_path as existing_mapper
    if require_file:return existing_mapper(path,maps)
    # Directory/output bindings cannot use M0's existing-file provenance check.
    source=Path(path)
    if not source.is_absolute():raise ValueError('Absolute pilot path required')
    matches=[]
    for item in maps:
        old,sep,new=item.partition('=')
        if not sep or not Path(old).is_absolute() or not Path(new).is_absolute():raise ValueError('Absolute explicit prefix mapping required')
        if source.is_relative_to(old):matches.append(Path(new)/source.relative_to(old))
    if len(matches)>1:raise ValueError('Ambiguous pilot path mapping')
    return (matches[0] if matches else source).resolve()

def mapped_object(value,maps):
    if isinstance(value,str) and value.startswith('/'):
        if any(Path(value).is_relative_to(item.partition('=')[0]) for item in maps):return str(mapped_path(value,maps,require_file=False))
    if isinstance(value,list):return [mapped_object(v,maps) for v in value]
    if isinstance(value,dict):return {mapped_object(k,maps):mapped_object(v,maps) for k,v in value.items()}
    return value

def checked(ref,maps=()):
    path=mapped_path(ref['path'],maps)
    if sha(path)!=ref['sha256']:raise ValueError('Changed pilot evidence: '+ref['path'])
    return read(path)

def load_packet(path,authorization=None):
    path=Path(path);p=read(path);maps=p.get('path_maps',[]);root=mapped_path(p['repository'],maps,require_file=False)
    if root!=Path(__file__).resolve().parents[3]:raise ValueError('Pilot source repository differs from running checkout')
    geometry=p.get('schema')=='dense_geometry_pilot_review_v2'
    if p.get('schema') not in ('dense_acquisition_pilot_review_v1','dense_geometry_pilot_review_v2') or p.get('runtime_authorized') is not False:
        raise ValueError('Require frozen unapproved dense pilot packet')
    if not geometry and p.get('observation_schema') is not None:
        raise ValueError('Geometry experiment requires a separately reviewed versioned packet; legacy v1 cannot enable it')
    for name,h in p['source_hashes'].items():
        if sha(root/name)!=h:raise ValueError('Changed pilot source: '+name)
    case=checked(p['case'],maps);scene=checked(p['scene_review'],maps);manifest=checked(p['manifest'],maps);original_manifest=checked(p['manifest_original'],maps);stop=checked(p['parent_stop'],maps);ledger=checked(p['parent_ledger'],maps)
    measured=checked(case['measured_failure'],maps);checked(case['actual_initialization'],maps)
    original=checked(scene['frozen_source_review'],maps)
    if (not measured['contact_mapping_verified'] or measured['first_unsafe_sample']!=22
            or measured['branch_id']!=25 or p['manifest_original']['sha256']!=case['manifest_sha256']
            or any(scene[k]!=original[k] for k in ('robot_stance','mount','contact_review','history','payload_limit_kg','target_order'))
            or any(manifest[k]!=original_manifest[k] for k in ('inventory','files','tree_id'))):
        raise ValueError('Changed measured baseline or physical scene')
    if (case['target']['target_id']!='30' or case['target']['parent_branch_id']!=25
            or scene['robot_stance']!=case['robot_stance'] or scene['mount']!=case['mount']
            or scene.get('camera_joint_filters') is not True or len(manifest['inventory'])!=40
            or manifest['inventory']!=read(mapped_path(scene['manifest'],maps))['inventory']
            or (stop['attempts'],stop['failures'])!=(6,6)
            or (ledger['attempts'],ledger['failures'])!=(6,6)
            or stop['sixth_ledger_sha256']!=p['parent_ledger']['sha256']):
        raise ValueError('Changed measured dense case or stopped6/6history')
    for index,row in enumerate(p['parent_failure_ledgers'],1):
        prior=checked(row,maps)
        if (prior.get('attempts'),prior.get('failures'),prior.get('status'))!=(index,index,'failed_stop_no_retry'):
            raise ValueError('Changed cumulative native failure history')
    if len(p['parent_failure_ledgers'])!=6 or p['parent_failure_ledgers'][-1]['sha256']!=p['parent_ledger']['sha256']:
        raise ValueError('All six prior failed ledgers must remain bound')
    if not geometry and scene['bounds']!=original['bounds']:raise ValueError('Changed legacy scene bounds')
    if geometry:
        from .dense_geometry_review import SCREEN_BOUNDS
        if scene['bounds']!=SCREEN_BOUNDS:raise ValueError('Changed geometry screen bounds')
    group_name='outputs/dense_geometry_warmstart_20261105/runtime_once' if geometry else 'outputs/dense_acquisition_binding_20261103/runtime_once'
    if mapped_path(p['group'],maps,require_file=False)!=root/group_name:
        raise ValueError('Renamed dense pilot group/budget reset refused')
    if sha(mapped_path(scene['checkpoint']['path'],maps))!=scene['checkpoint']['sha256'] or scene['checkpoint']['sha256']!='986524f1a723e99950c9b49f7e794da1bf16d1fde8475cd45ebdbf751ef92943':
        raise ValueError('Original model500 initializer required')
    for name,h in manifest['files'].items():
        if sha(mapped_path(p['manifest']['path'],maps).parent/name)!=h:raise ValueError('Changed dense physical asset')
    for name,h in scene['asset_hashes'].items():
        if sha(mapped_path(name,maps))!=h:raise ValueError('Changed robot/collision geometry')
    for row in p['dependencies']:
        if sha(mapped_path(row['path'],maps))!=row['sha256']:raise ValueError('Changed private pinned dependency')
    expected_budget=dict(transitions=8192,updates=64,wall_seconds=1200,failures=64,horizon=128,window=4096,empty_windows=3)
    if geometry:
        from .dense_geometry_review import BUDGET
        expected_budget=BUDGET
    if p['budget']!=expected_budget or p['max_episode_starts']!=(48 if geometry else 64) or p['episode_controls']!=900:
        raise ValueError('Changed dense pilot ceilings/accounting')
    parent=checked(p['anchor_parent'],maps);anchors=parent['cases'][:3]
    if p['anchors']!=anchors or p['anchor_flags']!=parent['frozen_transfer_flags'] or [x['case_id'] for x in anchors]!=['anchor_1001','anchor_303','anchor_202']:
        raise ValueError('Changed legacy anchor identities; no substitution')
    if len(p['anchor_baseline_reports'])!=3:raise ValueError('Three preserved positive anchors required')
    for row,baseline_ref in zip(anchors,p['anchor_baseline_reports']):
        c=mapped_object(row['initialization_contract'],maps)
        if sha(c['spec_path'])!=c['spec_sha256']:raise ValueError('Changed anchor source spec')
        # Plain evaluator CLI must resolve the EXACT configured historical case.
        from ..orchard_cases import load_orchard_case
        explicit=load_orchard_case(c['spec_path'],c['tree_pool'],**c['frozen_adapter_request'])
        cli=load_orchard_case(c['spec_path'],c['tree_pool'],target_asset='seed42')
        if any(explicit[k]!=cli[k] for k in ('fruit','robot_position','robot_rot_xyzw','basket_position','branches')):
            raise ValueError('Anchor CLI would substitute a different target/stance')
        for name,source in c['source_paths'].items():
            if sha(source)!=c['source_hashes'][name]:raise ValueError('Changed frozen anchor implementation')
        baseline=checked(baseline_ref,maps)
        if (baseline['checkpoint_sha256']!=scene['checkpoint']['sha256'] or baseline['seed']!=c['reset_seed']
                or baseline['summary']['successes']!=1 or baseline['orchard_case']['spec_sha256']!=c['spec_sha256']
                or any(baseline.get(k,False)!=v for k,v in p['anchor_flags'].items())):
            raise ValueError('Changed positive anchor baseline/controller')
    if geometry:
        from .dense_geometry_review import validate
        validate(p,maps)
    if authorization is not None:
        a=read(authorization)
        if geometry and (a.get('reviewed_consumed_pilot_and_two_screens') is not True or a.get('allow_geometry10_warmstart') is not True):raise ValueError('Explicit geometry and consumed-history approval required')
        if (a.get('runtime_authorized') is not True or not a.get('human_review_reference')
                or a.get('packet_sha256')!=sha(path) or a.get('human_review_clearance_after_six') is not True
                or a.get('stochastic_training_failure_exception')!=(48 if geometry else 64) or a.get('max_episode_starts')!=(48 if geometry else 64)
                or a.get('parent_stop_sha256')!=p['parent_stop']['sha256']
                or a.get('allow_single_dense_case_training_with_legacy_anchor_screen') is not True
                or a.get('allow_candidate_full_task_screen') is not True):
            raise ValueError('Exact6/6review, training/failure/screen approval required')
    return mapped_object(p,maps),mapped_object(scene,maps),mapped_object(manifest,maps)


def match_dense_initialization(baseline,current):
    """Compare saved pre-action physical prefixes; never manufacture a handoff."""
    import math
    def delta(a,b):
        if len(a)!=len(b):return math.inf
        if any(not math.isfinite(float(x)) for x in (*a,*b)):return math.inf
        return max((abs(float(x)-float(y)) for x,y in zip(a,b)),default=0.)
    position=delta(baseline['root_position_m'],current['root_position_m'])
    rotation=min(delta(baseline['root_orientation_xyzw'],[s*x for x in current['root_orientation_xyzw']]) for s in (-1,1))
    joint=delta(baseline['actual_robot_joint_pos'][0],current['joint_positions'][0])
    velocity=delta(baseline['inventory']['30']['joint_vel'][0],current['inventory']['30']['joint_vel'][0])
    identity=baseline['inventory'].keys()==current['inventory'].keys()
    fruit=max((delta(s['apple_pos'][0],current['inventory'][i]['apple_pos'][0]) for i,s in baseline['inventory'].items()),default=math.inf) if identity else math.inf
    safe=lambda x:x if math.isfinite(x) else None
    return dict(matched=bool(position<=1e-5 and rotation<=1e-5 and joint<=1e-4 and velocity<=1e-3 and fruit<=1e-5),
        root_position_max_error_m=safe(position),root_quaternion_max_error=safe(rotation),joint_max_error_rad=safe(joint),
        joint_velocity_max_error_rad_s=safe(velocity),fruit_position_max_error_m=safe(fruit),
        joint_order_scope='same frozen USD/native ABI; baseline did not log names, current collector logs native joint names')


def select_final_candidate(group):
    """One predeclared candidate: latest completed finite checkpoint, no sweep."""
    import math
    from .pilot_loop import digest
    group=Path(group);d=read(group/'acquisition_pilot_group_20261028.json')
    if (d['infrastructure_failures'] or not d['checkpoints']
            or d['status'] not in ('budget_complete_pending_review','stopped_no_retry')
            or (d['status']=='stopped_no_retry' and not d.get('stop_reason','').startswith('PilotStop:'))):
        raise ValueError('No screen after infrastructure error/unfinished process or without complete checkpoint')
    cp=d['checkpoints'][-1];path=Path(cp['path']).resolve()
    if not path.is_relative_to(group.resolve()) or digest(path)!=cp['sha256']:raise ValueError('Changed bounded pilot checkpoint')
    sidecar=read(path.with_suffix('.json'))
    metrics=cp['metrics']
    if (sidecar!=cp or not 0<cp['updates']<=d['updates']
            or any(type(v) not in (int,float) or not math.isfinite(v) for v in metrics.values())
            or not 0<=metrics.get('kl',math.inf)<=.02):raise ValueError('Incomplete/unbound checkpoint')
    return cp
