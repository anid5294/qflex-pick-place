"""Explicit opt-in geometry observations. No SDK import or physical state writes."""
BODY_NAMES=('left_hand_palm_link','left_hand_index_1_link','left_hand_middle_1_link')
SCHEMA='parent_capsule_geometry10_v1'

def append_dense_geometry(env, observations, *, geometry10=False):
    import math
    import torch
    for key,dim in (('policy',72),('critic',78)):
        x=observations[key]
        if tuple(x.shape)!=(1,dim) or not torch.isfinite(x).all():
            raise ValueError('Nonfinite/malformed legacy dense observation prefix: '+key)
    if not geometry10:return observations
    from ..compat import canonical_quat,as_torch
    from ..geometry_features import build_geometry_features
    # Frozen authored branches are in world coordinates for this one-world task.
    origin=as_torch(env.scene.env_origins)
    if tuple(origin.shape)!=(1,3) or not torch.isfinite(origin).all() or bool((origin.abs()>1e-8).any()):
        raise ValueError('Geometry contract requires the declared zero-origin single world')
    records=env.dense_fruit_inventory()
    target=next((r for r in env.cfg.dense_inventory if str(r['target_id'])==str(env.active_target_id)),None)
    if target is None:raise ValueError('Active target missing from immutable geometry inventory')
    if len(records)!=40:raise ValueError('Full40 geometry context required')
    branches=env.cfg.case_branches
    indices=[i for i,b in enumerate(branches) if b['id']==target['parent_branch_id']]
    if len(indices)!=1:raise ValueError('Unique target parent branch required')
    native=env.cfg.mounted_contact_reader
    return append_link_geometry(env,observations,branches,indices[0],native.geometry['actor_bounds'],env.cfg.mounted_spec.robot_prim_path)

def append_link_geometry(env,observations,branches,parent_index,bounds,prefix):
    """Shared exact feature function for dense and explicitly frozen legacy contexts."""
    import math
    import torch
    from ..compat import canonical_quat,as_torch
    from ..geometry_features import build_geometry_features
    for key,dim in (('policy',72),('critic',78)):
        if tuple(observations[key].shape)!=(1,dim) or not torch.isfinite(observations[key]).all():raise ValueError('Invalid legacy observation prefix')
    origin=as_torch(env.scene.env_origins)
    if tuple(origin.shape)!=(1,3) or not torch.isfinite(origin).all() or bool((origin.abs()>1e-8).any()):raise ValueError('Single zero-origin geometry world required')
    ids,names=env._robot.find_bodies(list(BODY_NAMES),preserve_order=True)
    if tuple(names)!=BODY_NAMES:raise ValueError('Geometry link ordering differs')
    centers=[];radii=[]
    for name in BODY_NAMES:
        low,high=bounds[prefix+'/'+name]
        if len(low)!=3 or len(high)!=3 or any(not math.isfinite(v) for v in (*low,*high)) or any(a>=b for a,b in zip(low,high)):
            raise ValueError('Invalid actual local collision bounds')
        centers.append([(a+b)/2 for a,b in zip(low,high)])
        radii.append(math.sqrt(sum(((b-a)/2)**2 for a,b in zip(low,high))))
    data=env._robot.data
    features=build_geometry_features(
        link_positions_world=as_torch(data.body_pos_w)[0,ids].detach().cpu().tolist(),
        link_quaternions_xyzw_world=canonical_quat(as_torch(data.body_quat_w))[0,ids].detach().cpu().tolist(),
        collision_bound_centers_local=centers,collision_bound_radii=radii,
        branches_world=branches,parent_branch_index=parent_index,policy_yaw_degrees=env.cfg.policy_frame_yaw_deg)
    extra=observations['policy'].new_tensor(features).reshape(1,10)
    return {k:torch.cat((v,extra.to(v)),dim=-1) for k,v in observations.items() if k in ('policy','critic')}
