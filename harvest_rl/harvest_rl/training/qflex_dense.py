"""Opt-in Qflex bridge for an already measured dense episode; no new physics."""
import json
from pathlib import Path
from .acquisition_qflex import array


class QflexPolicy:
    """Deterministic Torch facade accepted by frozen HybridHarvestPolicy/B."""
    def __init__(self, learner, device='cpu'):
        self.learner=learner
        self.device=device
        self.observation_dim=learner.config['obs_dim']
        self.geometry10=self.observation_dim==82
        self.action_dim=14

    def __call__(self, observations):
        import torch
        return torch.as_tensor(self.learner.act(observations,deterministic=True),device=self.device)


class QflexDenseCollector:
    """One real episode, no autoreset, no PPO log probabilities/storage.

    Episode ownership/initialization and global lock remain the caller's job.
    Task rewards and retained-extraction criteria reuse DenseAcquisitionBackend.
    """
    def __init__(self,handle,learner,trace_path,*,max_controls=64,deterministic=False,startup_cap=True):
        from .dense_acquisition import _RewardState
        self.handle,self.env,self.learner=handle,handle.env,learner
        if (self.env.num_envs!=1 or self.env.num_controlled_joints!=14
                or self.env.cfg.action_mode!='delta' or not self.env._robot.is_fixed_base):
            raise ValueError('Require existing fixed-root single-world14D delta collector')
        self.max_controls=max_controls;self.step_count=0;self.ended=False
        self.deterministic=deterministic
        self.startup_cap=startup_cap
        self.reward_state=_RewardState(self.env)
        self.observations=self._observe()
        self.trace=Path(trace_path).open('x')

    def _observe(self):
        from .dense_geometry_observations import append_dense_geometry
        result=append_dense_geometry(self.env,self.env._get_observations(),geometry10=self.learner.config['obs_dim']==82)
        self.learner.observation(result)
        return result

    def step(self):
        import torch
        from ..hybrid_policy import _learned_arm_rate
        from .dense_acquisition import outside_parked_limits
        if self.ended:raise RuntimeError('No action after terminal/cutoff; no hidden reset')
        env=self.env;before=self.observations
        command=self.learner.act(before,deterministic=self.deterministic)
        state=env.get_state()
        distance=float(torch.linalg.norm(state['apple_pos'][0]-state['body_pos'][0,0]))
        scale=_learned_arm_rate(distance,float(state['stem_tension'][0]/env.stem_break_force[0]),bool(state['grasp_contact'][0]))
        if self.step_count==0 and self.startup_cap:scale=min(scale,.35)
        executed=torch.as_tensor(command.copy(),device=env.device);executed[:,:7]*=scale
        env.step(executed)
        frame,safety=env.read_mounted_telemetry()
        if not frame.contacts_complete:raise ValueError('Incomplete native contact interval')
        following=self._observe();state=env.get_state()
        collateral=[i for i,s in env.inventory_states().items() if i!=str(env.active_target_id) and not bool(s['apple_attached'][0])]
        failed=bool(safety['unsafe_collision'] or safety['fallen'] or collateral or int(state['failure'][0])
            or outside_parked_limits(env,frame) or bool(torch.linalg.norm(env.apple_external_force[0])>0))
        retained=self.reward_state.retention(state,bool(frame.calibrated_contacts),failed)
        self.step_count+=1
        timeout=bool(not failed and not retained and (self.step_count>=self.max_controls or env.dense_timeout_reached))
        reward=torch.full((1,),-10.,device=env.device) if failed else self.reward_state.reward(state,bool(frame.calibrated_contacts),retained)
        terminated=bool(failed or retained)
        # Keep independent physical terminal observation before any future reset.
        if not self.deterministic:
            self.learner.record(before,command,reward,following,terminated=terminated,truncated=timeout)
        record=dict(step=self.step_count,policy_observation=array(before['policy']).tolist(),
            next_policy_observation=array(following['policy']).tolist(),command=command.tolist(),
            executed_action=array(executed).tolist(),governor_scale=scale,reward=float(reward[0]),
            terminated=terminated,truncated=timeout,retained_extraction=retained,task_failure=failed,
            native_sample=frame.sample,calibrated_contacts=bool(frame.calibrated_contacts),
            unexpected_contacts=safety.get('unexpected_contacts',[]),collateral_detach_ids=collateral,
            grasp_contact=bool(state['grasp_contact'][0]),opposing_contact=bool(state['opposing_contact'][0]),
            apple_attached=bool(state['apple_attached'][0]),full_harvest_success=False,
            observation_contract=self.learner.observation_contract)
        self.trace.write(json.dumps(record,allow_nan=False)+'\n');self.trace.flush()
        self.observations=following;self.ended=bool(terminated or timeout)
        return record

    def close(self):
        self.trace.close()
