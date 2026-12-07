"""Lazy factory for the measured full40/mounted scene; no SDK on import."""
import dataclasses,json
from pathlib import Path


def _serial(value):
    if dataclasses.is_dataclass(value):return dataclasses.asdict(value)
    if hasattr(value,'detach'):return value.detach().cpu().tolist()
    if isinstance(value,(set,frozenset)):return sorted(value)
    raise TypeError(type(value).__name__)


class DenseEpisode:
    def __init__(self,env,native,windows,observations,*,initialization_directory=None,reset_seed=42):
        self.env,self.native,self.windows,self.observations=env,native,windows,observations
        self.initialization_directory=initialization_directory
        self.reset_seed=reset_seed
    def close(self):
        try:self.env.close()
        finally:self.windows.close()


def open_dense_episode(review,manifest,output,episode_index,review_reference,*,max_task_seconds=30.,initial_case=None,recording=None,reset_seed=42,allow_robot_branch_contact=False):
    """New world only at an explicitly declared training episode boundary.

    One initial reset + counted neutral step; no mid-episode/rollout reset.
    Same physical config and native reader as the measured harvest evaluator.
    """
    import torch
    from isaacsim.core.utils.stage import create_new_stage
    from ..pluck.env_cfg import PluckEnvCfg
    from ..orchard_dense_env_cfg import configure_dense_inventory
    from ..orchard_mounted_basket import MountedBasketSpec
    from ..orchard_mounted_env import configure_dense_mounted_case,make_dense_mounted_env_class
    from ..mounted_native_telemetry import NativeMountedTelemetryReader
    from ..dense_window_evidence import DurableNativeWindows
    from ..dense_stance import bind_reviewed_stance,verify_measured_root
    from ..compat import backend_quat_xyzw,canonical_quat
    if type(allow_robot_branch_contact) is not bool:raise ValueError('Explicit branch-contact task policy required')
    if type(reset_seed) is not int or reset_seed<0:raise ValueError('Explicit nonnegative reset seed required')
    target='30'
    if initial_case is not None:
        from .dense_video_recovery import validate_initial_case
        target=validate_initial_case(review,manifest,initial_case)
    if not review_reference or review['target_order'][0]!=target or review.get('camera_joint_filters') is not True:

        raise ValueError('Exact reviewed dense target30 and18pair setup required')
    directory=Path(output)/f'episode{episode_index:04d}';directory.mkdir(exist_ok=False)
    from .dense_deadline import lifecycle_timing
    timing=Path(output)/'lifecycle_timings.jsonl'
    with lifecycle_timing(timing,'create_stage',episode=episode_index):create_new_stage()
    torch.manual_seed(reset_seed)
    cfg=PluckEnvCfg();cfg.scene.num_envs=1;cfg.sim.device='cpu';cfg.cameras=False;cfg.seed=reset_seed
    cfg.scene.apple.spawn.usd_path=manifest['apple_usd']
    cfg.case_branches=json.loads(Path(manifest['source_tree_json']).read_text())['branches']
    bind_reviewed_stance(cfg,review['robot_stance'],backend_quat_xyzw)
    if initial_case is not None:
        # Keep PPO default_joint_pos unchanged; only the first reset receives this pose.
        cfg.dense_initial_joint_positions=dict(initial_case['joint_positions'])
    cfg=configure_dense_inventory(cfg,manifest['inventory'],manifest['tree_usd'],active_fruit_id=target)
    windows=DurableNativeWindows(directory/'raw_contacts.jsonl');native=NativeMountedTelemetryReader(window_sink=windows,**({'allow_robot_branch_contact':True} if allow_robot_branch_contact else {}))
    cfg=configure_dense_mounted_case(cfg,MountedBasketSpec(**review['mount']),
        diagnostic_target_ids=review['target_order'],contact_reader=native,safety_reader=native.safety,
        prior_failures=review['history']['native_reset_historical_failures'],runtime_review_reference=review_reference,
        contact_review={**review['contact_review'],'runtime_review_reference':review_reference},
        history_review_reference=review_reference,max_task_seconds=max_task_seconds,camera_joint_filters=True)
    env=None
    def snapshot():
        return dict(reset_seed=reset_seed,root_position_m=env._robot.data.root_pos_w[0].detach().cpu().tolist(),
            root_orientation_xyzw=canonical_quat(env._robot.data.root_quat_w)[0].detach().cpu().tolist(),
            joint_names=list(env._robot.joint_names),joint_positions=env._robot.data.joint_pos,
            policy_home_joint_positions=getattr(env._robot.data,'default_joint_pos',None),
            actions=env.actions,inventory=env.inventory_states(),basket=env._mounted_motion(float(env.episode_length_buf[0])*env.step_dt),
            native_identity_map=native.geometry,camera_joint_filter_proof=getattr(env,'_camera_joint_filter_proof',None))
    try:
        if recording is not None:
            if initial_case is None:raise ValueError('Recording requires a separately reviewed case')
            from .dense_video_recovery import configure_capture_camera
            configure_capture_camera(cfg,recording)
        with lifecycle_timing(timing,'construct_environment',episode=episode_index):env=make_dense_mounted_env_class()(cfg=cfg)
        with lifecycle_timing(timing,'initial_reset',episode=episode_index):env.reset(seed=reset_seed)
        before=snapshot();(directory/'before_prime.json').write_text(json.dumps(before,default=_serial,indent=2))
        strengths={fid:float(record['buffers']['stem_break_force'][0]) for fid,record in env._dense_records.items()}
        expected_strengths={row['target_id']:row['fruit']['stem_break_force'] for row in manifest['inventory']}
        if set(strengths)!=set(expected_strengths) or any(abs(strengths[fid]-value)>1e-4 for fid,value in expected_strengths.items()):
            raise ValueError('Measured initial stem strengths differ from requested inventory')
        (directory/'reset_parameters.json').write_text(json.dumps(dict(reset_seed=reset_seed,
            scenario=review.get('reset_variation'), measured_stem_break_forces_n=strengths),indent=2)+'\n')
        verify_measured_root(before['root_position_m'],before['root_orientation_xyzw'],review['robot_stance'])
        actual=dict(zip(before['joint_names'],before['joint_positions'][0].detach().cpu().tolist()))
        expected_initial=initial_case['joint_positions'] if initial_case is not None else review['robot_stance']['default_joint_positions']
        if any(abs(actual[n]-v)>1e-5 for n,v in expected_initial.items()):
            raise ValueError('Measured dense initial joint home differs')
        if initial_case is not None:
            policy_home=dict(zip(before['joint_names'],before['policy_home_joint_positions'][0].detach().cpu().tolist()))
            if any(abs(policy_home[n]-v)>1e-5 for n,v in initial_case['policy_home_joint_positions'].items()):
                raise ValueError('PPO joint-home reference changed while binding reset pose')
        try:
            with lifecycle_timing(timing,'neutral_prime',episode=episode_index):env.prime_native_telemetry()
        except BaseException:
            try:(directory/'failed_prime.json').write_text(json.dumps(snapshot(),default=_serial,indent=2))
            except BaseException:pass  # Original native error is authoritative.
            raise
        initial=snapshot();(directory/'initialization.json').write_text(json.dumps(initial,default=_serial,indent=2))
        verify_measured_root(initial['root_position_m'],initial['root_orientation_xyzw'],review['robot_stance'])
        byid={r['target_id']:r for r in manifest['inventory']}
        if set(initial['inventory'])!=set(byid) or len(byid)!=40:raise ValueError('Dense inventory identity changed')
        for fid,state in initial['inventory'].items():
            p=state['apple_pos'][0];expected=byid[fid]['fruit']['center']
            if not bool(state['apple_attached'][0]) or not torch.isfinite(p).all() or float(torch.linalg.norm(p-p.new_tensor(expected)))>1e-5:
                raise ValueError('Dense actual initialization/attachment mismatch: '+fid)
        if initial['camera_joint_filter_proof']['schema']!='hand_fixed_island_adjacency_v2' or len(initial['camera_joint_filter_proof']['pairs'])!=18:
            raise ValueError('Missing exact18pair hand correction')
        frame,safety=env.read_mounted_telemetry()
        if safety['unsafe_collision'] or safety['fallen'] or not frame.contacts_complete:
            raise ValueError('Unsafe or incomplete training initialization')
        observations=env._get_observations()
        for name,size in (('policy',72),('critic',78)):
            if tuple(observations[name].shape)!=(1,size) or not torch.isfinite(observations[name]).all():raise ValueError('Invalid dense '+name+' observation')
        return DenseEpisode(env,native,windows,observations,initialization_directory=directory,reset_seed=reset_seed)
    except BaseException:
        try:
            if env is not None:env.close()
            else:native.close()
        finally:windows.close()
        raise
