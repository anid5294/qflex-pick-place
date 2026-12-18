"""Experimental fixed-target acquisition and detachment. Never score placement here."""
import math
import torch


class Bridge:
    def __init__(self, n, device):
        self.attached_seen=torch.zeros(n,dtype=torch.bool,device=device)
        self.broken=self.attached_seen.clone()
        self.streak=self.attached_seen.long()
        self.done=self.attached_seen.clone()
        self.goal=torch.full_like(self.streak,6)

    def reset(self, ids):
        self.goal[ids]=6
        for x in (self.attached_seen,self.broken,self.streak,self.done):
            x[ids]=0

    def advance(self, attached, grasp, unsafe, failure):
        live=~self.done
        first=~attached & ~self.broken
        invalid=(first & ~(grasp & self.attached_seen)) | (attached & self.broken)
        failed=live & (unsafe | failure | invalid)
        valid=live & ~failed
        acquired=valid & attached & grasp & ~self.attached_seen
        self.attached_seen |= acquired
        keep=valid & ~attached & grasp & (first | (self.streak>0))
        previous=self.streak.clone()
        self.streak=torch.where(live,torch.where(keep,previous+1,0),previous)
        self.broken |= live & ~attached
        controlled=valid & (self.streak==self.goal)
        self.done |= controlled | failed
        return dict(acquired=acquired, verified_break=valid & first,
                    retained=keep & (previous>0), controlled=controlled, failed=failed)


def arm_command(raw, distance, load, grasp, first):
    """Same rate function and clip order as the scalar 14-command interface."""
    scale=torch.minimum(.35+.65*((distance-.18)/.06).clamp(0,1),((.8-load)/.6).clamp(0,1))
    scale=torch.where(grasp,1.,scale)
    scale=torch.where(first,scale.clamp(max=.35),scale)
    cmd=raw.clamp(-1,1)
    cmd[:,:7]*=scale[:,None]
    return cmd


def geometry(pos, quat, centers, radii, branches, parent, yaw):
    """Environment-local positions and xyzw rotations. Branches contain a,b,rmax."""
    a,b,r=branches[:,:3],branches[:,3:6],branches[:,6]
    v=quat[:,:,:3]
    t=2*torch.cross(v,centers.expand_as(v),dim=-1)
    c=pos+centers+quat[:,:,3:]*t+torch.cross(v,t,dim=-1)
    u=b-a
    delta=c[:,:,None,:]-a
    w=((delta*u).sum(-1)/u.square().sum(-1)).clamp(0,1)
    gap=((delta-w[...,None]*u).norm(dim=-1)-r).amin(-1)-radii
    endpoints=torch.stack((a[parent],b[parent]))-pos[:,:1]
    co,si=math.cos(math.radians(yaw)),math.sin(math.radians(yaw))
    x,y,z=endpoints.unbind(-1)
    rot=torch.stack((co*x-si*y,si*x+co*y,z),-1)
    return torch.cat((rot.flatten(1),r[parent].expand(len(pos),1)*10,(gap*10).clamp(-1,1)),1)


class Observation:
    def __init__(self,env,bounds):
        from .dense_geometry_observations import BODY_NAMES
        self.ids,names=env._robot.find_bodies(list(BODY_NAMES),preserve_order=True)
        if tuple(names)!=BODY_NAMES:raise ValueError('Unexpected body order')
        tensor=lambda x:torch.as_tensor(x,device=env.device,dtype=torch.float32)
        box=tensor([bounds[env.cfg.mounted_spec.robot_prim_path+'/'+name] for name in names])
        self.centers=box.mean(1)
        self.radii=(box[:,1]-box[:,0]).norm(dim=1)/2
        branches=env.cfg.case_branches
        self.branches=tensor([[*x['start'],*x['end'],max(x['radius_start'],x['radius_end'])] for x in branches])
        target=next(r for r in env.cfg.dense_inventory if str(r['target_id'])==env.active_target_id)
        self.parent,=[i for i,b in enumerate(branches) if b['id']==target['parent_branch_id']]

    def read(self,env,state):
        from ..compat import canonical_quat
        from ..baseline.pick_place_env import PickPlaceEnv
        data=env._robot.data
        obs=PickPlaceEnv._get_observations(env)['policy']
        g=geometry(data.body_pos_w[:,self.ids]-env.scene.env_origins[:,None],
                   canonical_quat(data.body_quat_w[:,self.ids]),self.centers,self.radii,
                   self.branches,self.parent,env.cfg.policy_frame_yaw_deg)
        flags=torch.stack([state[k].float() for k in ('carried','released','basket_supported')]+[
            (1.-env.episode_length_buf.float()/env.max_episode_length).clamp_min(0)],1)
        return torch.cat((obs,g,flags),1)


def residual_forces(net, allowed, permitted):
    """Residual normal force is a collision proxy, not individual collider impulse proof."""
    return (net-allowed*permitted[...,None]).norm(dim=-1)


class Collision:
    def __init__(self,env):
        import omni.physics.tensors as tensors
        self.sim=tensors.create_simulation_view('torch')
        self.sim.set_subspace_roots('/')
        self.views=[]
        hand=set(env.contact_body_names)|{env.cfg.robot.grasp_palm_body}
        self.names=list(env._robot.body_names)+['MountedBasket']
        actors=[]
        filters=[]
        for i in range(env.num_envs):
            root=f'/World/envs/env_{i}/'
            for name in self.names:
                actors.append(root+('Robot/' if name!='MountedBasket' else '')+name)
                filters.append([root+'Apple_'+env.active_target_id])
        self.view=self.sim.create_rigid_contact_view(actors,filter_patterns=filters)
        paths=list(self.view.sensor_paths)
        if set(paths)!=set(actors) or len(paths)!=len(actors) or self.view.filter_count!=1:
            raise RuntimeError(f'Contact coverage {len(paths)} vs {len(actors)}, filters {self.view.filter_count}')
        self.order=torch.tensor([paths.index(p) for p in actors],device=env.device)
        self.permitted=torch.tensor([k in hand or k=='MountedBasket' for k in self.names],device=env.device)
        self.peak=torch.zeros((env.num_envs,len(self.names)),device=env.device)
        self.allowed=torch.zeros(env.num_envs,device=env.device)

    def sample(self,dt):
        net=self.view.get_net_contact_forces(dt)[self.order].view(*self.peak.shape,3)
        pair=self.view.get_contact_force_matrix(dt)[self.order].view_as(net)
        if hasattr(self, "wood"):
            force = self.wood.sample(net-pair*self.permitted[...,None], dt)
        else:
            force = residual_forces(net,pair,self.permitted)
        self.peak=torch.maximum(self.peak,force)
        self.allowed=torch.maximum(self.allowed,pair.norm(dim=-1).amax(1))


def make_probe_env():
    from ..orchard_dense_env import make_dense_orchard_env_class
    from ..compat import canonical_quat
    class Pair(make_dense_orchard_env_class(tensor_probe=True)):
        def prepare(self,bounds):
            self.monitor=Collision(self)
            self.features=Observation(self,bounds)
            self.bridge=Bridge(self.num_envs,self.device)
            self.basket_initial=self._mounted_body.data.root_state_w.clone()
            self.begin_dense_episode()

        def enable_clearance(self, geometry):
            from .finger_clearance import FingerGeometry, FingerContacts
            self.fingers = FingerGeometry(self, geometry["actor_bounds"])
            self.monitor.wood = FingerContacts(self, self.monitor, geometry)

        def reset_rows(self,ids):
            if self._dense_in_interval or not len(ids):raise ValueError('Between controls only')
            self._probe_reset=True
            try:
                self._reset_idx(ids)
                self._mounted_body.write_root_pose_to_sim(self.basket_initial[ids,:7],env_ids=ids)
                self._mounted_body.write_root_velocity_to_sim(torch.zeros((len(ids),6),device=self.device),env_ids=ids)
                self.bridge.reset(ids)
                if hasattr(self.monitor, "wood"):
                    self.monitor.wood.reset(ids)
                self.episode_length_buf[ids]=0
                self.scene.write_data_to_sim()
                self.sim.forward()
            finally:self._probe_reset=False

        def _apply_action(self):
            if self._substep:self.monitor.sample(self.physics_dt)
            self._substep+=1
            super()._apply_action()

        def advance_commands(self,executed):
            self._substep=0
            if hasattr(self.monitor, "wood"):
                self.monitor.wood.brush.zero_()
            self.monitor.peak.zero_()
            self.monitor.allowed.zero_()
            super().step(executed)
            self.monitor.sample(self.physics_dt)
            if self._substep!=self.cfg.decimation:raise RuntimeError('Missing physics step')
            st=self.get_state()
            obs=self.features.read(self,st)
            peak=self.monitor.peak.amax(1)
            collision=peak>.01
            collateral=torch.stack([~r['buffers']['apple_attached'] for k,r in self._dense_records.items()
                                    if k!=self.active_target_id]).any(0)
            robot,basket=self._robot.data,self._mounted_body.data
            speed=(robot.root_lin_vel_w.norm(dim=-1)>.005)|(robot.root_ang_vel_w.norm(dim=-1)>.01)
            speed|=(basket.root_lin_vel_w.norm(dim=-1)>.005)|(basket.root_ang_vel_w.norm(dim=-1)>.01)
            tilt=lambda q,lim:1-2*q[:,:2].square().sum(1)<math.cos(lim)
            speed|=tilt(canonical_quat(basket.root_quat_w),.02)|tilt(st['root_quat'],.10)
            speed|=st['root_pos'][:,2]<self.cfg.scene.robot.init_state.pos[2]-.05
            invalid=~torch.isfinite(obs).all(1)|~torch.isfinite(peak)|self.apple_external_force.ne(0).any(1)
            opposing=st['grasp_contact'] & st['opposing_contact']
            event=self.bridge.advance(st['apple_attached'],opposing,collision,
                                      invalid|collateral|speed|(st['failure']!=0))
            if hasattr(self.monitor, "wood"):
                event["brush"] = self.monitor.wood.brush & ~collision
            return obs,dict(**event,collision=collision,peak=peak,allowed=self.monitor.allowed,
                attached=st['apple_attached'],grasp=opposing,native=st['failure'],limits=speed,
                collateral=collateral,invalid=invalid,force=st['finger_contact_force'][:,:7].amax(1))
    return Pair
