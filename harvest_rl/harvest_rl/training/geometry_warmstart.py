"""Offline versioned geometry10 migration; no simulator or fitted normalization."""
from copy import deepcopy
import torch

GEOMETRY_SCHEMA = 'parent_capsule_geometry10_v1'
GEOMETRY_CONTRACT = {
    'version': 1, 'name': GEOMETRY_SCHEMA, 'actor_dim': 82, 'critic_dim': 88,
    'base_actor_dim': 72, 'base_critic_dim': 78, 'action_dim': 14,
    'geometry_dim': 10, 'geometry_normalization': 'fixed_physical_scaling_only',
    'normalizer_epsilon': .01,
}


def geometry_checkpoint_contract(payload):
    """Reject undeclared expanded networks and unknown/partial schema metadata."""
    schema = payload.get('observation_schema')
    if schema is not None and schema != GEOMETRY_CONTRACT:
        raise ValueError('Unsupported observation_schema')
    dimensions = (82, 88) if schema is not None else (72, 78)
    for name, dim, base, output in (('actor', dimensions[0], 72, 14),
                                   ('critic', dimensions[1], 78, 1)):
        state = payload.get(name + '_state_dict')
        if not isinstance(state, dict):
            raise ValueError('Missing ' + name + '_state_dict')
        expected = {'obs_normalizer.' + key for key in ('_mean', '_var', '_std', 'count')}
        if name == 'actor':
            expected.add('distribution.std_param')
        for layer, inputs, outputs in ((0, dim, 512), (2, 512, 256),
                                       (4, 256, 128), (6, 128, output)):
            for suffix, shape in (('weight', (outputs, inputs)), ('bias', (outputs,))):
                key = f'mlp.{layer}.{suffix}'
                expected.add(key)
                if key not in state or tuple(state[key].shape) != shape:
                    raise ValueError('Invalid ' + name + ' shape: ' + key)
        if set(state) != expected:
            raise ValueError('Unexpected ' + name + ' checkpoint keys')
        for key in ('_mean', '_var', '_std'):
            if tuple(state['obs_normalizer.' + key].shape) not in ((base,), (1, base)):
                raise ValueError('Invalid frozen base normalizer shape')
        if state['obs_normalizer.count'].numel() != 1:
            raise ValueError('Invalid normalizer count')
        if any(not torch.isfinite(value).all() for value in state.values()):
            raise ValueError('Nonfinite checkpoint tensor')
        if (state['obs_normalizer._std'] < 0).any() or (state['obs_normalizer._var'] < 0).any():
            raise ValueError('Negative normalizer variance or std')
    std = payload['actor_state_dict']['distribution.std_param']
    if tuple(std.shape) != (14,) or (std <= 0).any():
        raise ValueError('Invalid action distribution')
    return dimensions


def expand_geometry_checkpoint(payload):
    """Return an independent warm start, preserving every old tensor exactly."""
    dimensions = geometry_checkpoint_contract(payload)
    result = deepcopy(payload)
    if dimensions == (72, 78):
        for name in ('actor', 'critic'):
            state = result[name + '_state_dict']
            weight = state['mlp.0.weight']
            state['mlp.0.weight'] = torch.cat((weight, weight.new_zeros((512, 10))), dim=1)
    result['observation_schema'] = deepcopy(GEOMETRY_CONTRACT)
    # Historical optimizer moments cannot describe the expanded parameters.
    result.pop('optimizer_state_dict', None)
    geometry_checkpoint_contract(result)
    return result


def normalize_checkpoint_observation(x, state, base_dim, geometry_enabled, epsilon=.01):
    dim = base_dim + (10 if geometry_enabled else 0)
    if x.ndim != 2 or x.shape[1] != dim or not torch.isfinite(x).all():
        raise ValueError(f'Expected finite (batch, {dim}) observation')
    prefix = (x[:, :base_dim] - state['obs_normalizer._mean']) / (state['obs_normalizer._std'] + epsilon)
    return torch.cat((prefix, x[:, base_dim:]), dim=1) if geometry_enabled else prefix
