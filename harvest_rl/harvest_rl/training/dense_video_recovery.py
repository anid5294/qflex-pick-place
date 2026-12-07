"""One reviewed acquisition-distribution recovery; no simulator imports on import."""
import json,math
from pathlib import Path
from . import dense_acquisition_review as R
BOUNDS=dict(episodes=1,worlds=1,cameras=True,training_updates=0,task_seconds=40,control_steps=1201,physics_steps=4804,wall_seconds=900,cleanup_seconds=15,per_pick_steps=900,stow_steps=300)
CP='0e8117e8f63da174e2c4b784c10196da20bb057df516195fe0adf0f782dd6097'
OUTPUT='screen/apple28_video_recovery_once'
CLAIM='apple28_video_recovery_claim.json'

def validate_initial_case(scene,manifest,case):
    names=case['joint_names'];positions=case['joint_positions'];target=case['target_id']
    if (case.get('schema') not in ('saved_reset_apple28_initial_case_v1','saved_reset_dense_curriculum_v1')
        or (case['schema']=='saved_reset_apple28_initial_case_v1' and target!='28')
        or len(names)!=43 or len(set(names))!=43 or set(names)!=set(positions)
        or any(not math.isfinite(float(v)) for v in positions.values())
        or scene.get('evaluation_target')!=target or scene['target_order']!=[target]
        or scene['robot_stance']['arm_reset_noise_rad']!=0
        or {str(x['target_id']) for x in manifest['inventory']}!={str(i) for i in range(40)}):
        raise ValueError('Exact saved RESET posture, declared target and full40 inventory required')
    return target

def initial_reset_positions(default_q,names,positions):
    # Called only inside the already single-use dense reset; no new state-write path.
    import torch
    if len(names)!=43 or len(set(names))!=43 or set(names)!=set(positions) or tuple(default_q.shape)!=(1,43):
        raise ValueError('Exact43 initial reset order required')
    q=default_q.new_tensor([[positions[n] for n in names]])
    if not torch.isfinite(q).all():raise ValueError('Nonfinite initial reset posture')
    return q  # Deliberately never modify default_q: PPO offsets/stow keep original home.

def configure_capture_camera(cfg,recording):
    # Same demo_camera + EpisodeVideo pipeline as evaluate_harvest.py. Physics unchanged.
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg
    from ..compat import backend_quat_xyzw
    from ..orchard_env_cfg import _look_at_xyzw
    eye,look=recording['eye'],recording['lookat']
    cfg.scene.demo_camera=CameraCfg(prim_path='{ENV_REGEX_NS}/DemoCamera',update_period=0.,width=1280,height=720,data_types=['rgb'],
        offset=CameraCfg.OffsetCfg(pos=tuple(eye),rot=backend_quat_xyzw(_look_at_xyzw(eye,look)),convention='opengl'),
        spawn=sim_utils.PinholeCameraCfg(focal_length=recording['focal_length'],focus_distance=1.5,horizontal_aperture=20.955,clipping_range=(.05,30.)))

class MeasuredFrames:
    """At most one frame per measured control sample, no physics/reset calls."""
    def __init__(self,video):self.video=video;self.samples=[]
    def __call__(self,env,sample):
        if self.samples and sample==self.samples[-1]:return
        if self.samples and sample!=self.samples[-1]+1:raise ValueError('Skipped/reversed video control sample')
        env.sim.render();camera=env.scene['demo_camera'];camera.update(dt=0.,force_recompute=True)
        self.video.append(camera);self.samples.append(sample)

def load_review(path,authorization=None):
    p=R.read(path);maps=p.get('path_maps',[]);root=R.mapped_path(p['repository'],maps,require_file=False)
    if root!=Path(__file__).resolve().parents[3] or p.get('schema')!='dense_apple28_video_runtime_review_v1' or p.get('runtime_authorized') is not False:
        raise ValueError('Exact frozen unapproved video review required')
    for name,h in p['source_hashes'].items():
        if R.sha(root/name)!=h:raise ValueError('Changed source: '+name)
    scene=R.checked(p['scene'],maps);manifest=R.checked(p['manifest'],maps)
    baseline=R.checked(p['base_scene'],maps)
    for name in ('mount','asset_hashes','contact_review','history','camera_joint_filters','payload_limit_kg'):
        if scene[name]!=baseline[name]:raise ValueError('Changed physical/contact contract: '+name)
    if R.mapped_path(p['group'],maps,require_file=False)!=root/'outputs/dense_geometry_warmstart_20261105/runtime_once':
        raise ValueError('Must preserve existing stopped group, no new output budget')
    for name,h in manifest['files'].items():
        if R.sha(R.mapped_path(p['manifest']['path'],maps).parent/name)!=h:raise ValueError('Changed dense physical asset')
    for name,h in scene['asset_hashes'].items():
        if R.sha(R.mapped_path(name,maps))!=h:raise ValueError('Changed robot/collider asset')
    if scene['bounds']!=BOUNDS or p['checkpoint']['sha256']!=CP or R.sha(R.mapped_path(p['checkpoint']['path'],maps))!=CP:
        raise ValueError('Changed one-case camera bounds or known-success actor')
    source=R.checked(p['reset_source_report'],maps);case=scene['initial_case'];validate_initial_case(scene,manifest,case)
    if case['target_id']!='28':raise ValueError('Video recovery is apple28 only')
    actual=source['actual_initialized_state']
    policy_home=dict(zip(actual['all_joint_names'],actual['all_joint_position']));policy_home.update(zip(actual['arm']['joint_names'],actual['arm']['default_position']))
    if case['policy_home_joint_positions']!=policy_home or scene['robot_stance']['default_joint_positions']!=baseline['robot_stance']['default_joint_positions']:
        raise ValueError('PPO joint-home reference must stay original')
    if (case['joint_names']!=actual['all_joint_names'] or case['joint_positions']!=dict(zip(actual['all_joint_names'],actual['all_joint_position']))
        or source['checkpoint_sha256']!=CP or source['orchard_case']['fruit']['id']!=28 or not source['episodes'] or source['summary']['successes']!=1):
        raise ValueError('Initial joints must come from saved successful RESET, not post-action replay')
    audit=R.checked(p['approach_audit'],maps)
    if audit['mapped_anchor28']['source_case']!='anchor_202_resetclearance_v1':raise ValueError('Wrong fixed approach evidence')
    mapped=audit['mapped_anchor28']['root_at_saved_first_sample'];stance=scene['robot_stance'];norm=math.sqrt(sum(x*x for x in mapped['orientation_xyzw']))
    if stance['position_m']!=mapped['position'] or stance['orientation_xyzw']!=[x/norm for x in mapped['orientation_xyzw']]:raise ValueError('Changed mapped prospective stance')
    if abs(stance['policy_frame_yaw_deg']-(90.-math.degrees(2*math.atan2(stance['orientation_xyzw'][2],stance['orientation_xyzw'][3]))))>1e-6:raise ValueError('Changed actor frame')
    from ..dense_stance import verify_measured_root
    verify_measured_root(stance['position_m'],stance['orientation_xyzw'],stance)
    mount=R.checked(scene['mount_screen'],maps)
    if mount.get('native_validated') is not False or mount.get('actual_initialized_state') is not None:raise ValueError('No fabricated native mount certification')
    recording=scene['recording'];fruit=next(x for x in manifest['inventory'] if x['target_id']=='28')['fruit']['center']
    if recording!=dict(eye=[fruit[0]+1.5,fruit[1]-2.,fruit[2]+1.],lookat=[fruit[0],fruit[1]-.18,.95],focal_length=18.,fps=30):raise ValueError('Changed fixed camera/capture convention')
    # Check every preserved failure/artifact; never repair ledgers or refund attempts.
    for ref in p['protected_history'].values():R.checked(ref,maps)
    old=R.checked(p['protected_history']['geometry_recovery_outcome'],maps)
    if old['classification']!='valid_physical_acquisition_failure' or old['named_target_success'] is not False:raise ValueError('Lost last physical failure')
    if p['eligibility']!='incomplete' or p['actual_initialized_state'] is not None or p['training_updates']!=0:raise ValueError('No fabricated eligibility/training authority')
    for row in p['dependencies']:
        if R.sha(R.mapped_path(row['path'],maps))!=row['sha256']:raise ValueError('Changed private wheel')
    if authorization is not None:
        a=R.read(authorization)
        if not (a.get('approved') is True and a.get('review_sha256')==R.sha(path) and a.get('human_review_reference')
            and a.get('history_reviewed') is True and a.get('allow_one_task_failure') is True
            and a.get('allow_private_staging') is True and a.get('allow_camera') is True and a.get('allow_one_apple28_only') is True):
            raise ValueError('Exact history/private-staging/camera/one-case approval required')
    return R.mapped_object(p,maps),R.mapped_object(scene,maps),R.mapped_object(manifest,maps)
