"""Adapter to upstream RSL-RL 2.3.3; actor warm-start, not historical PPO resume.

No simulator imports. Observations are normalized with frozen checkpoint buffers
before entering upstream storage. PPO always stores raw Gaussian samples; only
cloned action tensors are filtered for execution by the environment.
"""
from __future__ import annotations
from importlib.metadata import version
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic
from .acquisition_contract import timeout_reward
from .geometry_warmstart import (expand_geometry_checkpoint, geometry_checkpoint_contract,
                                 normalize_checkpoint_observation, GEOMETRY_CONTRACT)


class AcquisitionPPO:
    def __init__(self, payload, *, device='cpu', horizon=128, geometry10=False):
        if version('rsl-rl-lib') != '2.3.3':
            raise ValueError('Only the inspected RSL-RL 2.3.3 API is supported')
        if geometry10:
            payload = expand_geometry_checkpoint(payload)
        self.dimensions = geometry_checkpoint_contract(payload)
        self.geometry10 = self.dimensions == (82, 88)
        if self.geometry10 and not geometry10:
            raise ValueError('Geometry checkpoint requires explicit geometry10=True')
        self.device = torch.device(device)
        self.source = {key: {n: t.detach().clone().to(device) for n, t in payload[key].items()}
                       for key in ('actor_state_dict', 'critic_state_dict')}
        self.policy = ActorCritic(*self.dimensions, 14, actor_hidden_dims=[512,256,128],
                                 critic_hidden_dims=[512,256,128], activation='elu',
                                 noise_std_type='scalar').to(device)
        for name, net, dimension in (('actor', self.policy.actor, 72), ('critic', self.policy.critic, 78)):
            state = self.source[name+'_state_dict']
            for key in ('_mean', '_var', '_std'):
                value = state['obs_normalizer.'+key]
                if tuple(value.shape) not in ((dimension,), (1,dimension)) or not torch.isfinite(value).all():
                    raise ValueError('Invalid '+name+' normalizer')
            if (state['obs_normalizer._std'] < 0).any():
                raise ValueError('Negative normalizer std')
            net.load_state_dict({k.removeprefix('mlp.'):v for k,v in state.items() if k.startswith('mlp.')}, strict=True)
            if not all(torch.isfinite(p).all() for p in net.parameters()):
                raise ValueError('Nonfinite network')
        std = self.source['actor_state_dict']['distribution.std_param']
        if tuple(std.shape) != (14,) or not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError('Invalid scalar Gaussian standard deviation')
        with torch.no_grad():
            self.policy.std.copy_(std)
        self.alg = PPO(self.policy, device=device, num_learning_epochs=1, num_mini_batches=1,
                       gamma=.99, lam=.95, learning_rate=3e-5, schedule='fixed',
                       desired_kl=.01, entropy_coef=.005, max_grad_norm=1.,
                       value_loss_coef=1., use_clipped_value_loss=True, clip_param=.2)
        # Fresh Adam state: saved moments/iteration intentionally not migrated.
        self.alg.init_storage('rl',1,horizon,[self.dimensions[0]],[self.dimensions[1]],[14])

    def normalize(self, observations):
        result=[]
        for group, dim, name in (('policy',72,'actor'),('critic',78,'critic')):
            x=observations[group].detach().to(self.device).clone()
            if tuple(x.shape)!=(1,dim + (10 if self.geometry10 else 0)) or not torch.isfinite(x).all():
                raise ValueError('Invalid '+group+' observation')
            state=self.source[name+'_state_dict']
            normalized=normalize_checkpoint_observation(x,state,dim,self.geometry10)
            if not torch.isfinite(normalized).all():
                raise ValueError('Nonfinite normalized '+group+' observation')
            result.append(normalized)
        return result

    @torch.no_grad()
    def act(self, observations):
        actor, critic=self.normalize(observations)
        self.last_normalized = (actor.clone(), critic.clone())
        raw=self.alg.act(actor,critic)
        # Keep upstream transition sample immutable even when the caller clips/scales.
        self.last_raw=raw.detach().clone()
        self.last_log_prob=self.alg.transition.actions_log_prob.detach().clone()
        if not torch.isfinite(raw).all() or not torch.isfinite(self.last_log_prob).all():
            raise ValueError('Nonfinite raw action or old log probability')
        return raw.detach().clone()

    @torch.no_grad()
    def record(self, reward, done, *, terminal_observations=None, timeout=False):
        adjusted=reward.detach().clone().to(self.device)
        self.last_bootstrap={'applied': bool(timeout), 'terminal_value': None}
        if timeout:
            if terminal_observations is None:
                raise ValueError('Timeout requires pre-reset terminal critic observations')
            _,critic=self.normalize(terminal_observations)
            self.last_bootstrap['critic_observation']=terminal_observations['critic'][0].tolist()
            self.last_bootstrap['normalized_critic_observation']=critic[0].tolist()
            value=float(self.policy.evaluate(critic).item())
            self.last_bootstrap['terminal_value']=value
            adjusted.fill_(timeout_reward(float(adjusted.item()),self.alg.gamma,value,terminated=False,truncated=True))
        self.last_bootstrap['stored_reward']=float(adjusted.item())
        if not torch.isfinite(adjusted).all():
            raise ValueError('Nonfinite stored reward')
        if not torch.equal(self.alg.transition.actions, self.last_raw):
            raise RuntimeError('Raw PPO sample changed before storage')
        # Do not pass time_outs: terminal-state bootstrap above replaces upstream's
        # approximation using the *pre-action* value and cannot be applied twice.
        self.alg.process_env_step(adjusted,done.to(self.device),{})

    def update(self, observations):
        before={n:p.detach().clone() for n,p in self.policy.named_parameters()}
        with torch.no_grad():
            _,critic=self.normalize(observations)
            self.alg.compute_returns(critic)
            old_mean=self.policy.act_inference(self.alg.storage.observations.flatten(0,1)).clone()
            old_std=self.policy.std.detach().clone()
            update_observations=self.alg.storage.observations.flatten(0,1).clone()
        losses=self.alg.update()
        if not all(torch.isfinite(p).all() for p in self.policy.parameters()) or (self.policy.std<=0).any():
            raise RuntimeError('Nonfinite policy or invalid std after update; candidate rejected')
        with torch.no_grad():
            new_mean=self.policy.act_inference(update_observations)
            new_std=self.policy.std
            kl=(torch.log(new_std/old_std)+(old_std.square()+(old_mean-new_mean).square())/(2*new_std.square())-.5).sum(-1).mean()
        if not torch.isfinite(kl) or float(kl)>.02:
            raise RuntimeError('Post-update KL exceeds .02; candidate rejected')
        result={k:float(v) for k,v in losses.items()}
        result['kl']=float(kl)
        deltas={n:float((p.detach()-before[n]).abs().max()) for n,p in self.policy.named_parameters()}
        result['changed_parameter_tensors']=sum(v>0 for v in deltas.values())
        result['max_parameter_change']=max(deltas.values())
        if result['changed_parameter_tensors']==0:
            raise RuntimeError('PPO update did not change parameters')
        if not all(torch.isfinite(torch.tensor(v)) for v in result.values()):
            raise RuntimeError('Nonfinite update losses')
        return result

    def export(self):
        result={}
        for name,net in (('actor',self.policy.actor),('critic',self.policy.critic)):
            state={k:v.detach().cpu().clone() for k,v in self.source[name+'_state_dict'].items()}
            state.update({'mlp.'+k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
            if name=='actor': state['distribution.std_param']=self.policy.std.detach().cpu().clone()
            result[name+'_state_dict']=state
        if self.geometry10:
            result['observation_schema'] = dict(GEOMETRY_CONTRACT)
        # This is a warm-start candidate; historical checkpoint iter500 is not reused.
        result.update(optimizer_state_dict=self.alg.optimizer.state_dict(),iter=1,
                      infos={'migration':'actor+critic warm-start; fresh Adam; frozen normalization',
                             'optimizer_format':'rsl_rl_2.3.3_combined_actor_critic',
                             'normalizer_epsilon':.01,'not_full_task_evaluation':True})
        geometry_checkpoint_contract(result)
        return result
