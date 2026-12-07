"""Reviewed collection semantics, independent of optimizer rollout budgets."""


def collection_protocol(max_episode_starts=512):
    if type(max_episode_starts) is not int or not 1 <= max_episode_starts <= 512:
        raise ValueError('max_episode_starts must be an integer in [1, 512]')
    return dict(schema='episode_continuous_collection_v2', first_seed=10000000,
                increment_per_episode=1, max_episode_starts=max_episode_starts,
                reset_only_after_true_terminal=True, preserve_episode_across_updates=True,
                episode_length_s=30.0, arm_reset_noise_rad=0.1,
                comparison_resets_excluded=True,
                actual_initialization_check_before_each_episode=True,
                population_exhaustion='stop_no_retry')


def require_collection_protocol(protocol):
    if not isinstance(protocol, dict) or protocol != collection_protocol(protocol.get('max_episode_starts')):
        raise ValueError('Explicit reviewed episode-continuous collection v2 protocol required')
    return protocol
