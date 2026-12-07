"""Frozen smoke subtask mechanics, reused without changing archived smoke."""
import torch
from harvest_rl.pluck.env import PluckEnv
from harvest_rl.training.enabled_collision_audit import EnabledCollisionAudit

class SmokeEnv(PluckEnv):
            def _configure_gym_env_spaces(self):
                super()._configure_gym_env_spaces()
                self.retained_steps=torch.zeros(self.num_envs,dtype=torch.long,device=self.device)
                self.contact_budget=torch.zeros(self.num_envs,device=self.device)
                self.pre_reset=None

            def _get_dones(self):
                terminated,truncated=super()._get_dones()
                s=self.get_state()
                held=(~s['apple_attached']) & s['opposing_contact'] & (s['failure']==0)
                self.retained_steps=torch.where(held,self.retained_steps+1,torch.zeros_like(self.retained_steps))
                # Local training subtask only; never writes harvest.success.
                extraction=torch.linalg.norm(s['apple_pos'][:,:2]-self._apple_center[:,:2],dim=-1)>=.10
                retained=(self.retained_steps>=30)&extraction
                subtask_done=terminated|retained
                self.retention_done=retained
                self.current_opposing=s['opposing_contact'].clone()
                self.current_failure=(s['failure']!=0).clone()
                self.pre_reset={'observations':{k:v.detach().clone() for k,v in self._get_observations().items()},
                    'terminated':bool(subtask_done[0]),'truncated':bool(truncated[0]),
                    'outcome':('full_task_success' if bool(s['success'][0]) else
                               'task_failure' if bool(self.current_failure[0]) else
                               'retained_extraction' if bool(retained[0]) else
                               'timeout' if bool(truncated[0]) else None),
                    'steps':int(self.episode_length_buf[0])}
                return subtask_done,truncated

            def _get_rewards(self):
                reward=super()._get_rewards()
                # Bounded contact shaping; early break/failure cannot earn retention bonus.
                contact=torch.minimum(.02*self.current_opposing.float(),(.5-self.contact_budget).clamp(min=0))
                self.contact_budget+=contact
                rate=(self.actions-self._prev_actions).square().sum(-1).mul(.001).clamp(max=.05)
                return reward+contact+5.*self.retention_done.float()-10.*self.current_failure.float()-rate

            def _reset_idx(self,env_ids):
                super()._reset_idx(env_ids)
                if hasattr(self,'retained_steps'):
                    self.retained_steps[env_ids]=0
                    self.contact_budget[env_ids]=0

class PilotEnv(SmokeEnv):
    """Account for native collisions before rewards/autoreset; keep SmokeEnv frozen."""
    def __init__(self,*args,native_contact_path,**kwargs):
        self.enabled_contact_audit=EnabledCollisionAudit(native_contact_path)
        self._pilot_started=False
        self._pilot_terminal=False
        self._native_collision=False
        self._collision_classification=None
        try:
            super().__init__(*args,**kwargs)
        except BaseException as exc:
            self.enabled_contact_audit.fail(exc)
            self.enabled_contact_audit.close()
            raise

    def _setup_scene(self):
        super()._setup_scene()
        self.enabled_contact_audit.attach(self)

    def reset(self,*args,**kwargs):
        if self._pilot_started:
            raise RuntimeError('Use the next frozen collection contract; no explicit in-episode reset')
        return super().reset(*args,**kwargs)

    def step(self,actions):
        if self._pilot_terminal:
            raise RuntimeError('No action after terminal; start the next frozen collection episode')
        self._pilot_started=True
        self._native_collision=False
        self._collision_classification=None
        try:
            self.enabled_contact_audit.begin(self)
            result=super().step(actions)
            if self.enabled_contact_audit.in_step:
                raise RuntimeError('Native contact interval was not consumed before reward/autoreset')
            return result
        except BaseException as exc:
            self.enabled_contact_audit.fail(exc)
            raise

    def _get_dones(self):
        terminated,truncated=super()._get_dones()
        if self.enabled_contact_audit.in_step:
            # All decimated physics has completed; reward/autoreset have not run.
            classified=self.enabled_contact_audit.capture_interval(self)
            self._collision_classification=classified
            self._native_collision=bool(classified['unexpected'])
            if self._native_collision:
                terminated=torch.ones_like(terminated)
                truncated=torch.zeros_like(truncated)
                self.retention_done=torch.zeros_like(self.retention_done)
                self.pre_reset.update(terminated=True,truncated=False,outcome='task_failure')
            self._pilot_terminal=bool(terminated[0] or truncated[0])
        self.pre_reset.update(
            sustained_grasp=bool(self.retained_steps[0]>=30) and not self._native_collision,
            native_collision=self._native_collision,
            native_contact_sample=self.enabled_contact_audit.sample,
            native_contact_points=(len(self._collision_classification['unexpected'])
                                   if self._collision_classification is not None else 0))
        return terminated,truncated

    def _get_rewards(self):
        reward=super()._get_rewards()
        # Replace all progress/grasp/retention credit on a collision terminal.
        return torch.full_like(reward,-10.0) if self._native_collision else reward

    def close(self):
        try:
            self.enabled_contact_audit.close()
        finally:
            super().close()
