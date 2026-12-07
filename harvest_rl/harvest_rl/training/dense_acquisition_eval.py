"""One named dense target with the existing physical task/retention verifier."""
import dataclasses,json
from pathlib import Path

def evaluate_dense_target(handle,policy,review,manifest,output,*,frame_sink=None):
    import torch
    from ..mounted_basket_verifier import BasketGeometry,FruitGeometry,MountedBasketVerifier
    from ..harvest_cycle import BasketProposal,FruitTarget,HarvestCycle
    from ..harvest_cycle_adapter import ParkedTaskSignals
    from ..dense_cycle_adapter import DenseHarvestCycleAdapter
    from ..orchard_mounted_basket import choose_empty_deposit_slot
    from ..baseline.pick_place_env import PickPlaceEnv
    from .dense_acquisition_env import _serial
    env,native=handle.env,handle.native;plan=env._mounted_plan;ids=plan['contact_ids']
    target_id=review.get('evaluation_target','30')
    if str(env.active_target_id)!=target_id or target_id not in review.get('target_order',[target_id]):
        raise ValueError('Active target differs from reviewed evaluation identity')
    diagnostic=dict(first_prohibited_contact=None,grasp_seen=False,opposing_seen=False,
        detached_seen=False,retained_extraction_seen=False,release_time_s=None,support_time_s=None,
        phase_seconds={},joint_total_absolute_motion_rad=None,last_signals=None,last_safety=None)
    previous_joint=env._robot.data.joint_pos.detach().clone();previous_time=None;held_steps=0
    geometry=BasketGeometry(plan['body_path'],ids['floor_contact_id'],tuple(ids['wall_contact_ids']),tuple(env.cfg.mounted_spec.inner_size_m))
    fruits=env.dense_fruit_inventory();byid={r['target_id']:r for r in manifest['inventory']};r=byid[target_id]
    verifier=MountedBasketVerifier(geometry,[FruitGeometry(x['target_id'],x['body_id'],tuple(x['half_extents_m']),x['mass_kg']) for x in fruits],
        hand_body_ids=native.hand_actor_ids,other_body_ids=tuple(x for x in native.other_actor_ids if x not in native.fruit_actors))
    target=FruitTarget(target_id,manifest['tree_id'],r['fruit_id'],r['fruit']['mass'],r['parent_branch_id'],manifest['files']['source_tree.json'])
    cycle=HarvestCycle([target],basket=BasketProposal(inner_size_m=tuple(env.cfg.mounted_spec.inner_size_m),wall_thickness_m=env.cfg.mounted_spec.wall_thickness_m,dry_mass_kg=env.cfg.mounted_spec.dry_mass_kg,payload_limit_kg=.48))
    def read(e):
        nonlocal previous_joint,previous_time,held_steps
        frame,safety=e.read_mounted_telemetry();s=e.get_state();flag=lambda k:bool(s[k][0]);norm=lambda v:float(torch.linalg.norm(v[0]))
        joint=e._robot.data.joint_pos.detach().clone()
        delta=(joint-previous_joint).abs()[0].cpu().tolist();previous_joint=joint
        old=diagnostic['joint_total_absolute_motion_rad'] or [0.]*len(delta)
        diagnostic['joint_total_absolute_motion_rad']=[a+b for a,b in zip(old,delta)]
        if previous_time is not None:
            phase=cycle.phase.value;diagnostic['phase_seconds'][phase]=diagnostic['phase_seconds'].get(phase,0.)+frame.time_s-previous_time
        previous_time=frame.time_s
        diagnostic['last_safety']=safety
        if safety['unsafe_collision'] and diagnostic['first_prohibited_contact'] is None:
            diagnostic['first_prohibited_contact']=dict(sample=frame.sample,time_s=frame.time_s,contacts=safety.get('unexpected_contacts',[]))
        diagnostic['grasp_seen']|=flag('grasp_contact');diagnostic['opposing_seen']|=flag('opposing_contact')
        diagnostic['detached_seen']|=not flag('apple_attached')
        held_steps=held_steps+1 if not flag('apple_attached') and flag('opposing_contact') and frame.calibrated_contacts and not safety['unsafe_collision'] else 0
        extraction=float(torch.linalg.norm(s['apple_pos'][0,:2]-e._apple_center[0,:2]))>=.10
        diagnostic['retained_extraction_seen']|=held_steps>=30 and extraction
        for key,flagname in (('release_time_s','released'),('support_time_s','basket_supported')):
            if diagnostic[key] is None and flag(flagname):diagnostic[key]=frame.time_s
        collateral=[x['target_id'] for x in e.dense_fruit_inventory() if x['target_id'] not in cycle.deposited and x['target_id']!=cycle.active and not x['attached']]
        if collateral:raise RuntimeError('Collateral fruit detached: '+','.join(collateral))
        signals=ParkedTaskSignals(frame.sample,frame.time_s,str(e.active_target_id),flag('apple_attached'),flag('grasp_contact'),flag('opposing_contact'),flag('carried'),flag('released'),int(s['failure'][0]),
            extra_apple_assistance=norm(e.apple_external_force)>0,fallen=safety['fallen'],unsafe_collision=safety['unsafe_collision'],base_linear_speed_m_s=norm(e._robot.data.root_lin_vel_w),base_angular_speed_rad_s=norm(e._robot.data.root_ang_vel_w),time_limit_reached=e.dense_timeout_reached)
        diagnostic['last_signals']=dataclasses.asdict(signals)
        return frame,signals
    def slot(frame,verified,target):
        centers=[f.position_b_m for f in verified.fruits if f.target_id in cycle.deposited]
        return choose_empty_deposit_slot(env.cfg.dense_capacity_plan,centers,tuple(byid[target]['fruit']['half_extents']))
    from .dense_geometry_observations import append_dense_geometry
    dim=getattr(policy,'observation_dim',72)
    if dim not in (72,82):raise ValueError('Unsupported evaluator observation dimension')
    def observations(view):
        return append_dense_geometry(view,PickPlaceEnv._get_observations(view),geometry10=dim==82)
    adapter=DenseHarvestCycleAdapter(env,policy,cycle,verifier,target_order=[target_id],reader=read,
        observation_builder=observations,slot_selector=slot,
        max_pick_steps=review['bounds']['per_pick_steps'],max_stow_steps=review['bounds']['stow_steps'])
    with (Path(output)/'trace.jsonl').open('x') as trace:
        for _ in range(review['bounds']['control_steps']-1):
            if frame_sink is not None:frame_sink(env,int(env.episode_length_buf[0]))
            action=adapter.action();trace.write(json.dumps(dict(sample=adapter.last_sample,cycle=cycle.snapshot(),verification=adapter.last_result,inventory=env.inventory_states(),diagnostic=diagnostic),default=_serial,allow_nan=False)+'\n');trace.flush()
            if action is None:break
            if (int(env.episode_length_buf[0])+1)*env.step_dt>review['bounds']['task_seconds']+1e-9:break
            env.step(action)
    if frame_sink is not None:frame_sink(env,int(env.episode_length_buf[0]))
    return dict(named_target_success=bool(adapter.named_tree_success and cycle.deposited=={target_id} and target_id in adapter.last_result.retained_ids),
        target_id=target_id,scope='one_named_harvest_full40_physical_scene',named_tree_success=False,all_reachable_claim=False,
        cycle=cycle.snapshot(),verification=adapter.last_result,contact_mapping_verified=native.contact_mapping_verified,
        diagnostic=diagnostic,physical_verifier_valid=bool(adapter.last_result and adapter.last_result.valid),
        retained_target_ids=sorted(adapter.last_result.retained_ids) if adapter.last_result else [],
        deposited_target_ids=sorted(cycle.deposited),final_stow_complete=bool(adapter.named_tree_success),
        control_samples=int(env.episode_length_buf[0]),simulation_time_s=float(env.episode_length_buf[0])*env.step_dt,
        mapping_observations=native.mapping_observations,unattempted_ids=[x for x in byid if x!=target_id],world_resets_after_start=max(0,env._dense_reset_count-1))
