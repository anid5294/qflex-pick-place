"""Dense/mounted collection bridge to the existing AcquisitionPPO/PilotRun.

No SDK or Torch imports at module load; factory is the physical scene boundary.
Training episodes end at true outcomes, never at optimizer horizon cutoffs.
"""
import copy,hashlib,json
from pathlib import Path


class DenseAcquisitionBackend:
    def __init__(self, trainer, episode_factory, output, checkpoint, *,
                 case_id, contract_sha256, max_episode_starts=64,
                 max_episode_controls=900, pluck_reward=None, geometry10=False, deadline=None, episode_cases=None):
        if (type(max_episode_starts) is not int or not 1<=max_episode_starts<=64
                or type(max_episode_controls) is not int or not 1<=max_episode_controls<=900
                or len(contract_sha256)!=64):
            raise ValueError('Exact bounded dense collection contract required')
        self.trainer,self.factory,self.output,self.checkpoint_source=trainer,episode_factory,Path(output),checkpoint
        self.case_id,self.contract_sha256=case_id,contract_sha256
        self.max_starts,self.max_controls=max_episode_starts,max_episode_controls
        self.pluck_reward=pluck_reward
        from .multi_case_acquisition import exploration_permitted
        self.case_cycle=tuple(copy.deepcopy(episode_cases or ()))
        if episode_cases is not None and (not self.case_cycle or len(self.case_cycle)>32
            or len({c['case_id'] for c in self.case_cycle})!=len(self.case_cycle)
            or any((c.get('training_eligible') is not True and not exploration_permitted(c)) or not c.get('case_id') or not c.get('tree_asset') or not isinstance(c.get('target_id'),str)
                   or len(c.get('contract_sha256',''))!=64 or type(c.get('reset_seed')) is not int for c in self.case_cycle)):
            raise ValueError('Explicitly eligible distinct frozen case IDs, target/assets, reset seeds and contract hashes required')
        self.current_case=None;self.actual_initialization=None
        self.geometry10=geometry10;self.deadline=deadline
        if type(geometry10) is not bool or bool(getattr(trainer,'geometry10',False))!=geometry10:
            raise ValueError('Collector/trainer observation schema mismatch')
        self.dimensions=(82,88) if geometry10 else (72,78)
        self.timing_path=self.output/'lifecycle_timings.jsonl' 
        self.handle=self.env=None;self.episode_index=-1;self.episode_step=0
        self.needs_reset=True;self.observations=None
        self.trace=(self.output/'collection.jsonl').open('x')

    def start_rollout(self,index):
        self.index=index
        if self.deadline:self.deadline.check_collection()
        if self.handle is None:self._start_episode()

    def _start_episode(self):
        import torch
        from .pilot_loop import PilotStop
        from .dense_deadline import lifecycle_timing
        if self.deadline:self.deadline.check_collection(minimum_remaining=35.)
        if self.episode_index+1>=self.max_starts:raise PilotStop('dense_episode_start_budget')
        if self.handle is not None:
            if not self.needs_reset:raise RuntimeError('No replacement of live dense episode')
            with lifecycle_timing(self.timing_path,'episode_close',episode=self.episode_index):
                self.handle.close()
        if self.deadline:self.deadline.check_collection(minimum_remaining=35.)
        # Reserve the start before factory side effects; failed creation is not retried.
        self.episode_index+=1;self.episode_step=0
        # Physical reset seed stays42; policy exploration/shuffle RNG continues.
        with lifecycle_timing(self.timing_path,'episode_factory',episode=self.episode_index):
            with torch.random.fork_rng(devices=[]):
                if self.case_cycle:
                    self.current_case=copy.deepcopy(self.case_cycle[self.episode_index%len(self.case_cycle)])
                    self.handle=self.factory(self.episode_index,copy.deepcopy(self.current_case))
                else:
                    self.current_case=dict(case_id=self.case_id,contract_sha256=self.contract_sha256,reset_seed=42)
                    self.handle=self.factory(self.episode_index)
        if self.deadline:self.deadline.check_collection()
        self.env=self.handle.env
        if self.case_cycle:
            if getattr(self.handle,'case_binding',None)!=self.current_case or str(self.env.active_target_id)!=self.current_case['target_id']:
                raise ValueError('Factory silently substituted the frozen case/target')
            if getattr(self.handle,'reset_seed',None)!=self.current_case['reset_seed']:
                raise ValueError('Factory reset seed differs from frozen case')
        directory=getattr(self.handle,'initialization_directory',None)
        self.actual_initialization=None
        if directory is not None:
            path=Path(directory)/'initialization.json'
            self.actual_initialization=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if self.case_cycle and self.actual_initialization is None:
            raise ValueError('Diverse collection requires the actual initialization artifact')
        from .dense_geometry_observations import append_dense_geometry
        self.observations=append_dense_geometry(self.env,self.handle.observations,geometry10=self.geometry10)
        if (self.env.num_envs!=1 or self.env.num_controlled_joints!=14
                or self.env.cfg.action_mode!='delta' or not self.env._robot.is_fixed_base):
            raise ValueError('Exact fixed-root single-world14D dense collector required')
        self.reward_state=_RewardState(self.env,self.pluck_reward)
        self.needs_reset=False

    def collect_step(self,cutoff):
        import torch
        from ..hybrid_policy import _learned_arm_rate
        if self.needs_reset:self._start_episode()
        with torch.no_grad():
            before={k:v.detach().clone() for k,v in self.observations.items()}
            raw=self.trainer.act(before)
            state=self.env.get_state()
            distance=float(torch.linalg.norm(state['apple_pos'][0]-state['body_pos'][0,0]))
            scale=_learned_arm_rate(distance,float(state['stem_tension'][0]/self.env.stem_break_force[0]),bool(state['grasp_contact'][0]))
            if self.episode_step==0:scale=min(scale,.35)  # Skill-relative; native counter includes neutral priming.
            executed=raw.detach().clone().clamp(-1.,1.);executed[:,:7]*=scale
            if self.deadline:self.deadline.check_collection()
            self.env.step(executed)  # No autoreset, callback consumes/persists native window.
            frame,safety=self.env.read_mounted_telemetry()
            if not frame.contacts_complete:
                raise ValueError('Incomplete dense native interval')
            from .dense_geometry_observations import append_dense_geometry
            following={k:v.detach().clone() for k,v in append_dense_geometry(self.env,self.env._get_observations(),geometry10=self.geometry10).items()}
            for name,size in zip(('policy','critic'),self.dimensions):
                if tuple(following[name].shape)!=(1,size) or not torch.isfinite(following[name]).all():
                    raise ValueError('Nonfinite/malformed dense terminal observation')
            inventory=self.env.inventory_states();state=self.env.get_state()
            collateral=[i for i,s in inventory.items() if i!=str(self.env.active_target_id) and not bool(s['apple_attached'][0])]
            collision=bool(safety['unsafe_collision'])
            parked_error=outside_parked_limits(self.env,frame)
            failed=bool(collision or safety['fallen'] or collateral or int(state['failure'][0])
                        or parked_error or bool(torch.linalg.norm(self.env.apple_external_force[0])>0))
            # Acquisition is never credited before a positive independent contact mapping.
            retained=self.reward_state.retention(state,bool(frame.calibrated_contacts),failed)
            self.episode_step+=1
            timeout=bool(not failed and not retained and (self.episode_step>=self.max_controls or self.env.dense_timeout_reached))
            terminated=bool(failed or retained);ended=bool(terminated or timeout)
            reward=torch.full((1,),-10.,device=self.env.device) if failed else self.reward_state.reward(state,bool(frame.calibrated_contacts),retained)
            self.trainer.record(reward,torch.tensor([ended],device=self.env.device),
                terminal_observations=following if timeout else None,timeout=timeout)
        outcome='task_failure' if failed else 'retained_extraction' if retained else 'timeout' if timeout else None
        provenance=dict(episode_index=self.episode_index,episode_step=self.episode_step,
            case_id=self.current_case['case_id'],reset_seed=self.current_case['reset_seed'],initialization_contract_sha256=self.current_case['contract_sha256'],
            target_id=str(self.env.active_target_id),tree_asset=self.current_case.get('tree_asset'),actual_initialization=self.actual_initialization)
        record=dict(episode_provenance=provenance,rollout=self.index,
            native_sample=frame.sample,native_time_s=frame.time_s,calibrated_contacts=frame.calibrated_contacts,
            policy_observation=before['policy'][0].tolist(),critic_observation=before['critic'][0].tolist(),
            normalized_policy_observation=self.trainer.last_normalized[0][0].tolist(),
            normalized_critic_observation=self.trainer.last_normalized[1][0].tolist(),
            raw_action=self.trainer.last_raw[0].tolist(),raw_log_prob=float(self.trainer.last_log_prob[0]),
            executed_action=executed[0].tolist(),governor_scale=scale,reward=float(reward[0]),
            terminated=terminated,truncated=timeout,segment_cutoff=bool(cutoff and not ended),
            bootstrap=self.trainer.last_bootstrap,terminal_observations={k:v[0].tolist() for k,v in following.items()} if ended else None,
            outcome=outcome,native_collision=collision,unexpected_contacts=safety.get('unexpected_contacts',[]),
            accepted_branch_contacts=safety.get('accepted_branch_contacts',[]),
            grasp_contact=bool(state['grasp_contact'][0]),
            opposing_contact=bool(state['opposing_contact'][0]),
            apple_attached=bool(state['apple_attached'][0]),
            sustained_grasp=bool(self.reward_state.retained_steps>=30 and not failed),
            retained_extraction=retained,
            governor_distance_m=float(torch.linalg.norm(state['apple_pos'][0]-state['body_pos'][0,0])),
            stem_tension_n=float(state['stem_tension'][0]),
            collateral_detach_ids=collateral,parked_limit_violation=parked_error,full_task_success=False)
        self.trace.write(json.dumps(record,allow_nan=False)+'\n');self.trace.flush()
        self.observations,self.needs_reset=following,ended
        return dict(outcome=outcome,sustained_grasp=bool(self.reward_state.retained_steps>=30 and not failed),
            retained_extraction=retained,native_collision=collision,episode_provenance=provenance)

    def update(self):
        from .dense_deadline import lifecycle_timing
        if self.deadline:self.deadline.check_collection()
        with lifecycle_timing(self.timing_path,'ppo_update',episode=self.episode_index):
            return self.trainer.update(self.observations)

    def checkpoint(self,path,metadata):
        from .dense_deadline import lifecycle_timing
        with lifecycle_timing(self.timing_path,'checkpoint_export',episode=self.episode_index):
            import torch
            from ..checkpoint_policy import CheckpointPolicy
            payload=self.trainer.export();payload['iter']=metadata['updates'];payload['infos'].update(metadata)
            with Path(path).open('xb') as stream:torch.save(payload,stream)
            exported=CheckpointPolicy(path,'cpu')
            with torch.no_grad():
                normalized,_=self.trainer.normalize(self.observations)
                error=float((exported(self.observations)-self.trainer.policy.act_inference(normalized)).abs().max())
            if error>1e-5:raise RuntimeError('Exported evaluator parity exceeds1e-5')

    def close(self):
        try:self.trace.close()
        finally:
            if self.handle is not None:self.handle.close()


def outside_parked_limits(env,frame):
    """Preserve the existing mounted task's root/basket motion limits."""
    import math
    from ..harvest_cycle_adapter import ParkedLimits
    from ..mounted_basket_verifier import rotate
    limits=ParkedLimits();b=frame.basket
    vectors=(b.linear_velocity_w_m_s,b.angular_velocity_w_rad_s,
             env._robot.data.root_lin_vel_w[0].tolist(),env._robot.data.root_ang_vel_w[0].tolist())
    if any(not math.isfinite(x) for v in vectors for x in v):raise ValueError('Nonfinite parked motion')
    norms=[math.sqrt(sum(x*x for x in v)) for v in vectors]
    tilt=math.acos(max(-1.,min(1.,rotate(b.orientation_xyzw,(0.,0.,1.))[2])))
    return bool(norms[0]>limits.max_basket_speed_m_s or norms[1]>limits.max_basket_angular_speed_rad_s
                or norms[2]>limits.max_base_speed_m_s or norms[3]>limits.max_base_angular_speed_rad_s
                or tilt>limits.max_basket_tilt_rad)


class _RewardState:
    """Existing Pluck reward math and smoke shaping, gated by native evidence."""
    def __init__(self,env,pluck_reward=None):
        import torch
        self.env,self.cfg,self.device=env,env.cfg,env.device
        self.num_envs=env.num_envs
        if pluck_reward is None:
            from ..pluck.env import PluckEnv
            pluck_reward=PluckEnv._get_rewards
        self.pluck_reward=pluck_reward
        self._terms={k:torch.zeros(1,device=self.device) for k in ('reach','grasp','pluck','hold','chest')}
        self._prev_reach=torch.zeros(1,device=self.device);self._prev_chest=torch.zeros(1,device=self.device)
        self._valid=torch.zeros(1,dtype=torch.bool,device=self.device)
        self._grasped=self._valid.clone();self._plucked=self._valid.clone()
        self._touch_age=torch.full((1,),1000,dtype=torch.long,device=self.device)
        self._hold_steps=torch.zeros(1,device=self.device)
        self.retained_steps=0;self.contact_budget=0.;self.calibrated=False
    def get_state(self):return self.env.get_state()
    def _grasp_point(self):return self.env._grasp_point()
    def _all_fingers_touch(self,s):return self.env._all_fingers_touch(s)&self.calibrated
    def retention(self,s,calibrated,failed):
        import torch
        held=not bool(s['apple_attached'][0]) and bool(s['opposing_contact'][0]) and not failed and calibrated
        self.retained_steps=self.retained_steps+1 if held else 0
        extraction=float(torch.linalg.norm(s['apple_pos'][0,:2]-self.env._apple_center[0,:2]))>=.10
        return bool(self.retained_steps>=30 and extraction)
    def reward(self,s,calibrated,retained):
        self.calibrated=calibrated
        reward=self.pluck_reward(self)
        contact=min(.02*float(bool(s['opposing_contact'][0]) and calibrated),max(0.,.5-self.contact_budget))
        self.contact_budget+=contact
        rate=(self.env.actions-self.env._prev_actions).square().sum(-1).mul(.001).clamp(max=.05)
        return reward+contact+5.*float(retained)-rate
