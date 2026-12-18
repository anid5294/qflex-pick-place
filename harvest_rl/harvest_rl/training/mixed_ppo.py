"""Synchronous scene shards. Pool live transitions before GAE and normalization."""
import math
import torch
from .vector_ppo import collect, optimize_rollout

FIELDS = ('observations', 'privileged_observations', 'actions', 'values', 'actions_log_prob',
          'mu', 'sigma', 'rewards', 'dones')


def sample_scene(learner, stream, version, tree):
    b = stream.storage
    stats = collect(stream.env, learner, detach=stream.detach, stream=stream, handoff=getattr(stream,"handoff",None),
                    reward_version=getattr(stream,"reward_version",None))
    # Pipes serialize synchronously. Clone here so later sampling cannot mutate a shard.
    shard = dict(tree=tree, version=version, stats=stats, counts=b.counts.clone(),
                last=learner._next_observation.clone(),
                fields={k:getattr(b,k).clone() for k in FIELDS})
    b.clear()  # A collector never runs PPO.update() to release this buffer.
    return shard


def next_rate(rate, kl, target=.01):
    """Bound the step size once per complete update, using actual rollout KL."""
    if not math.isfinite(kl) or kl < -1e-6:
        raise ValueError('Invalid measured KL')
    factor = 1/1.5 if kl > 2*target else (1.5 if kl < target/2 else 1.)
    return min(1e-4, max(1e-5, rate*factor))


def mixed_update(learner, stream, shards):
    b = stream.storage
    if (len(shards)!=3 or len({s['tree'] for s in shards})!=3 or
            any(s['version'] != learner.updates for s in shards) or
            learner.alg.storage is not b or b.step or learner.alg.schedule != 'fixed'):
        raise ValueError('Require three distinct current-policy scenes and idle fixed inner optimizer')
    horizon = b.num_transitions_per_env
    for s in shards:
        counts = s['counts']
        if (counts.shape != (b.num_envs//3,) or counts.dtype != torch.long or
                (counts<0).any() or ("acquisition_controls" not in s["stats"] and (counts==0).any()) or (counts>horizon).any() or
                counts.sum().item()!=s['stats']['controls'] or
                s['stats']['controls']+s['stats'].get('acquisition_controls',0)+s['stats']['primes']!=len(counts)*horizon):
            raise ValueError('Invalid scene accounting')
    for k in FIELDS:
        data = torch.cat([s['fields'][k] for s in shards], dim=1)
        if data.shape != getattr(b,k).shape or not torch.isfinite(data).all():
            raise ValueError('Invalid rollout field '+k)
        getattr(b,k).copy_(data)
    b.counts = torch.cat([s['counts'] for s in shards])
    learner._next_observation = torch.cat([s['last'] for s in shards])
    if (learner._next_observation.shape!=b.observations[0].shape or
            not torch.isfinite(learner._next_observation).all()):
        raise ValueError('Invalid successors')
    live = torch.arange(horizon)[:,None] < b.counts
    with torch.no_grad():
        mean = learner.policy.act_inference(b.observations[live])
        if not torch.allclose(mean,b.mu[live],atol=1e-5,rtol=1e-5):
            raise ValueError('Stale collector policy')
    b.step = horizon
    controls = int(b.counts.sum())
    learner.transitions += controls
    result = optimize_rollout(learner, dict(controls=controls), stream)
    if "acquisition_controls" in shards[0]["stats"]:
        result.update(mean_value=float(b.values[b.valid].mean()),mean_return=float(b.returns[b.valid].mean()),
                      return_rmse=float((b.returns[b.valid]-b.values[b.valid]).square().mean().sqrt()))
    rate = next_rate(result['learning_rate'],result['policy_kl'])
    learner.alg.learning_rate = rate
    for group in learner.alg.optimizer.param_groups:
        group['lr'] = rate
    return dict(result,next_lr=rate)
