"""Thin, CPU/NumPy boundary around pinned official Qflex; no Isaac imports.

Qflex uses the existing policy observation for both Q and policy networks.
Actions in replay are bounded policy commands BEFORE the existing governor:
that governor is part of the environment transition, including at bootstrap.
"""
from pathlib import Path
import hashlib
import json
import pickle
import sys

import numpy as np

UPSTREAM = Path(__file__).resolve().parents[3] / 'third_party' / 'qflex'
provenance = json.loads((UPSTREAM / 'PROVENANCE.json').read_text())
for name, digest in provenance['unmodified_files'].items():
    if hashlib.sha256((UPSTREAM / name).read_bytes()).hexdigest() != digest:
        raise RuntimeError('Modified Qflex source: ' + name)
sys.path.insert(0, str(UPSTREAM))
import jax
import jax.numpy as jnp
from relax.algorithm.flow_exp import FlowExp
from relax.network.flow import create_flow_net
from relax.utils.experience import Experience


def array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    result = np.asarray(value, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite input rejected before upstream nan_to_num')
    return result.copy()


class AcquisitionQflex:
    def __init__(self, *, obs_dim=72, seed=0, hidden_sizes=(256,256,256),
                 flow_steps=20, gradient_steps=20, capacity=4096, gamma=0.99,
                 contract_name='qflex_policy_physical_v1'):
        if obs_dim not in (72,82,86,88,89,92,94,106,114,121) or capacity < 2 or flow_steps < 2 or gradient_steps < 1 or not 0 < gamma <= 1:
            raise ValueError('Invalid Qflex configuration')
        if (contract_name == 'harvest_stability_121_v1') != (obs_dim == 121):
            raise ValueError('Post-break stability requires 121 inputs')
        if (contract_name == 'harvest_grip_114_v1') != (obs_dim == 114):
            raise ValueError('Grip force feedback requires 114 inputs')
        if (contract_name == 'harvest_clearance_106_v1') != (obs_dim == 106):
            raise ValueError('Finger clearance requires 106 inputs')
        if (contract_name == 'harvest_stem_92_v1') != (obs_dim == 92):
            raise ValueError('Stem geometry requires 92 inputs')
        if (contract_name == 'harvest_release_94_v1') != (obs_dim == 94):
            raise ValueError('Learned release requires 94 inputs')
        if (contract_name == 'harvest_objective_88_v1') != (obs_dim == 88):
            raise ValueError('Rehearsal requires 88 inputs')
        if (contract_name == 'qflex_grasp_progress_89_v1') != (obs_dim == 89):
            raise ValueError('Grasp progress contract requires exactly 89 inputs')
        if (contract_name == 'qflex_full_pick_place_86_v1') != (obs_dim == 86):
            raise ValueError('Full-task observation contract must use exactly 86 inputs')
        self.config = dict(obs_dim=obs_dim, seed=seed, hidden_sizes=tuple(hidden_sizes),
                           flow_steps=flow_steps, gradient_steps=gradient_steps, capacity=capacity,
                           gamma=gamma, contract_name=contract_name)
        self.key = jax.random.key(seed)
        net, params = create_flow_net(self._key(), obs_dim, 14, hidden_sizes,
            num_timesteps=flow_steps, use_bn=True, learn_reference_gn=True)
        self.algorithm = FlowExp(net, params, grad_step_num=gradient_steps, gamma=gamma)
        self.observation_contract=dict(name=contract_name,policy_dim=obs_dim,
            action_dim=14,critic_input='same_as_policy',normalization='upstream_batch_renorm_only',
            input_scaling='existing_environment_physical_scaling',geometry10=obs_dim in (82,86,88,89,92,94,106,114,121),
            replay_action='bounded_pre_governor_command',asymmetric_ppo_critic=False)
        self.replay=[]
        self.cursor=0
        self.rng=np.random.default_rng(seed)
        self.updates=0

    def _key(self):
        self.key, key = jax.random.split(self.key)
        return key

    def observation(self, observations):
        x=array(observations['policy'] if isinstance(observations,dict) else observations)
        if x.shape != (1,self.config['obs_dim']):
            raise ValueError('Require one policy observation of declared dimension')
        return x

    def act(self, observations, *, deterministic=False):
        obs=self.observation(observations)
        a=self.algorithm
        # Use the flow network deterministic evaluation entry point.
        result=(a._get_deterministic_action(a.get_policy_params(),a.get_policy_state(),obs)
                if deterministic else a.get_action(self._key(),obs))
        result=array(result)
        if result.shape != (1,14): raise ValueError('Invalid action shape')
        return np.clip(result,-1.,1.)

    def record(self, obs, command, reward, following, *, terminated=False, truncated=False):
        x,y=self.observation(obs)[0],self.observation(following)[0]
        u=array(command)
        if u.shape != (1,14) or (np.abs(u)>1).any(): raise ValueError('Unbounded command')
        r=array(reward)
        if r.size != 1: raise ValueError('Require scalar reward')
        if type(terminated) is not bool or type(truncated) is not bool: raise ValueError('Boolean done flags required')
        # following MUST be pre-reset terminal observation for time-limit bootstrap.
        row=(x,u[0],float(r.item()),float(terminated),y)
        if len(self.replay)<self.config['capacity']: self.replay.append(row)
        else: self.replay[self.cursor]=row
        self.cursor=(self.cursor+1)%self.config['capacity']

    def update(self, batch_size=32):
        if batch_size<2 or len(self.replay)<batch_size: raise ValueError('Insufficient replay')
        rows=[self.replay[i] for i in self.rng.integers(len(self.replay),size=batch_size)]
        obs,act,rew,done,nxt=map(lambda x:jnp.asarray(np.stack(x)),zip(*rows))
        before=self.algorithm.state.params
        metrics,_=self.algorithm.update(self._key(),Experience(obs,act,rew,done,nxt))
        after=self.algorithm.state.params
        changes={name:max(float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
                         for a,b in zip(jax.tree.leaves(getattr(after,name)),jax.tree.leaves(getattr(before,name))))
                 for name in ('q1','q2','velocity_field','reference_gn')}
        delta=max(changes.values())
        if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(self.algorithm.state)):
            raise RuntimeError('Nonfinite Qflex state')
        if not all(np.isfinite(x) for x in metrics.values()) or delta<=0:
            raise RuntimeError('Nonfinite metrics or unchanged parameters')
        self.updates+=1
        return {**metrics,'max_parameter_change':delta,'parameter_changes':changes,'updates':self.updates}

    def terminal_calibration(self):
        """Score replay terminals with exact one-step targets, without updating BN or RNG."""
        rows = [row for row in self.replay if row[3]]
        if not rows:
            return dict(terminals=0)
        obs, actions, targets = (jnp.asarray(np.stack(values)) for values in list(zip(*rows))[:3])
        actor = self.algorithm
        p = actor.state.params
        predictions = [actor.agent.q(w, h, obs, actions, is_training=False)[0]
                       for w, h in ((p.q1, p.q1_state), (p.q2, p.q2_state))]
        low = np.asarray(jnp.minimum(*predictions)).reshape(-1)
        y = np.asarray(targets).reshape(-1)
        if low.shape != y.shape or not np.isfinite(low).all():
            raise ValueError("Invalid replay critic predictions")
        result = dict(terminals=len(rows))
        for name, mask in (("penalty", y == -10), ("other", y != -10)):
            if mask.any():
                result[name] = dict(count=int(mask.sum()), median=float(np.median(low[mask])),
                                    mae=float(np.mean(np.abs(low[mask] - y[mask]))))
        return result

    def save(self,path):
        # Trusted local checkpoint only; pickle must never load untrusted files.
        payload=dict(schema='harvest_qflex_v1',commit=provenance['commit'],config=self.config,observation_contract=self.observation_contract,
            state=jax.device_get(self.algorithm.state),key=np.asarray(jax.random.key_data(self.key)),
            replay=self.replay,cursor=self.cursor,rng=self.rng.bit_generator.state,updates=self.updates)
        with Path(path).open('xb') as f: pickle.dump(payload,f)

    def initialize_actor_from(self, trusted_local_checkpoint):
        """Copy only a compatible Qflex actor into a fresh learner.

        This is the shared warm-start boundary. Critics, target critics,
        temperature, replay, RNG and update count remain those of this newly
        constructed learner. The source is a trusted local Qflex checkpoint;
        pickle is not safe for untrusted files.
        """
        if self.replay or self.updates:
            raise ValueError('Actor warm start must precede RL collection')
        source=self.load(trusted_local_checkpoint)
        shape_keys=('obs_dim','hidden_sizes','flow_steps','gradient_steps','gamma','contract_name')
        if any(source.config.get(k,0.99 if k=='gamma' else None)!=self.config[k] for k in shape_keys):
            raise ValueError('IK actor checkpoint has a different Qflex task architecture')
        old=self.algorithm.state
        trained=source.algorithm.state.params
        params=old.params._replace(
            velocity_field=trained.velocity_field,
            reference_gn=trained.reference_gn,
            velocity_field_state=trained.velocity_field_state,
            reference_gn_state=trained.reference_gn_state)
        opt=old.opt_state._replace(
            velocity_field=self.algorithm.velocity_field_optim.init(params.velocity_field),
            reference_gn=self.algorithm.reference_gn_optim.init(params.reference_gn))
        self.algorithm.state=old._replace(params=params,opt_state=opt)
        if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(self.algorithm.state)):
            raise ValueError('Nonfinite actor warm start')
        return dict(source=str(trusted_local_checkpoint),copied=('velocity_field','reference_gn'),
                    copied_normalizer_state=('velocity_field_state','reference_gn_state'),
                    fresh_critics=True,fresh_actor_optimizers=True,empty_replay=True,updates=0)

    @classmethod
    def load(cls,path):
        with Path(path).open('rb') as f: p=pickle.load(f)
        if p['schema']!='harvest_qflex_v1' or p['commit']!=provenance['commit']: raise ValueError('Checkpoint provenance mismatch')
        result=cls(**p['config'])
        if p['observation_contract']!=result.observation_contract: raise ValueError('Observation contract mismatch')
        result.algorithm.state=jax.device_put(p['state'])
        result.key=jax.random.wrap_key_data(p['key'])
        result.replay=p['replay'];result.cursor=p['cursor'];result.updates=p['updates']
        result.rng.bit_generator.state=p['rng']
        return result
