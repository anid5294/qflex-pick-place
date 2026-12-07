"""SDK-free v2 packet constants and consumed-history/anchor checks."""
from pathlib import Path
CONTRACT=dict(version=1,name='parent_capsule_geometry10_v1',actor_dim=82,critic_dim=88,base_actor_dim=72,base_critic_dim=78,action_dim=14,geometry_dim=10,geometry_normalization='fixed_physical_scaling_only',normalizer_epsilon=.01)
BUDGET=dict(transitions=1024,updates=8,wall_seconds=1500,failures=48,horizon=128,window=4096,empty_windows=3)
SCREEN_BOUNDS=dict(episodes=1,worlds=1,cameras=False,training_updates=0,task_seconds=40,control_steps=1201,physics_steps=4804,wall_seconds=900,cleanup_seconds=15,per_pick_steps=900,stow_steps=300)

def validate(p,maps):
    from . import dense_acquisition_review as R
    if p['observation_schema']!=CONTRACT or p['finalization_reserve_seconds']!=90 or p['minimum_screen_updates']!=4 or p['maximum_total_batch_wall_seconds']!=2430:raise ValueError('Changed geometry schema/deadline/acceptance budget')
    if p['candidate_screen'].get('include_anchors') is not False or p['candidate_screen']['max_cases']!=1:raise ValueError('Only one dense harvest screen authorized by geometry packet')
    proposal=R.checked(p['experiment_proposal'],maps)
    if proposal['training_bounds']!=dict(transitions=1024,updates=8,horizon=128,episode_starts=48,task_failures=48,wall_seconds=1500,finalization_reserve_seconds=90,external_cleanup_seconds=15):raise ValueError('Changed experiment proposal')
    R.checked(p['baseline_before'],maps);R.checked(p['baseline_after'],maps)
    bridge=R.checked(p['joint_order_source'],maps)
    if p['joint_order']!=bridge['joint_names'] or len(set(p['joint_order']))!=43:raise ValueError('Unbound native joint order')
    h=p['consumed_history'];pilot=R.checked(h['pilot_ledger'],maps);supervisor=R.checked(h['pilot_supervisor'],maps);raw=R.checked(h['screen_raw_ledger'],maps);case0=R.checked(h['screen_raw_result'],maps);case1=R.checked(h['screen_case1_result'],maps);claim=R.checked(h['screen_case1_claim'],maps)
    if (pilot['transitions'],pilot['reserved_transitions'],pilot['updates'],pilot['failures'],pilot['status'],pilot['pending'])!=(1092,1093,8,37,'collecting','step'):raise ValueError('Lost stopped pilot history')
    if supervisor['wall_limit'] is not True or supervisor['training_contract_complete'] is not False:raise ValueError('Lost pilot stop')
    if raw['status']!='stopped_no_retry' or len(raw['cases'])!=1 or raw['cases'][0]['classification']!='incomplete_timeout' or case0['classification']!='incomplete_timeout':raise ValueError('Original classifier-error history changed')
    if claim['status']!='stopped_no_retry' or claim['cumulative_screen_measured_task_failures']!=2 or case1['classification']!='valid_task_failure' or case1['named_target_success']:raise ValueError('Lost unused screen failure')
    for result in (case0,case1):
        if not result['initialization_matched'] or not result['contact_mapping_verified'] or result['diagnostic']['last_signals']['time_limit_reached'] or result['diagnostic']['first_prohibited_contact']['contacts'][0]['actor1'].split('/')[-1]!='B25':raise ValueError('Changed matched acquisition evidence')
    for row,context_ref in zip(p['anchors'],p['anchor_geometry_contexts']):
        context=R.checked(context_ref,maps);c=R.mapped_object(row['initialization_contract'],maps)
        from ..orchard_cases import load_orchard_case
        from .legacy_geometry_context import context_from_case
        expected=context_from_case(load_orchard_case(c['spec_path'],c['tree_pool'],**c['frozen_adapter_request']),c['spec_path'],c['tree_pool'])
        if R.mapped_object(context,maps)!=expected:raise ValueError('Changed authentic legacy geometry')
    if len(p['anchor_geometry_contexts'])!=3:raise ValueError('Three authentic anchor contexts required')
