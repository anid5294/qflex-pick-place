"""Frozen diverse state-teacher training cases; preparation grants no runtime."""
from __future__ import annotations
import copy,importlib.util
from pathlib import Path


def load(path,name):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
HERE=Path(__file__).resolve().parent
C=load(HERE.parent/'case_manifest.py','_diverse_acquisition_contract')
PROTOCOL=load(HERE/'collection_protocol.py','_diverse_collection_protocol')
SCHEMA='diverse_acquisition_binding_v1'
REVISION_SCHEMA='diverse_acquisition_binding_v2'
REVISION_COHORT_SHA='cac252f6a31c781b6141cdd78f243be8e6087c0484ee3c5666e1770f7dbdd424'
PARENT_BINDING_SHA='8c533e28a4b8cc77e4fe55fae45cff6f814991244a465e67fe5c1ab6cd245e87'
REVISION_SUFFIX='_resetclearance_v1'
ALTERNATIVE_VARIANT='explicit_seed67_fruit29_v1'
ALTERNATIVE_COHORT_SHA='464d1abe9085bbc3e75a7d3b39559c4cd4191cd3ed78b011396b35392ea04237'
PARENT_REVISED_BINDING_SHA='3f4230bcde70ce41ca758764ec40a2846161367b16725fe71b7dccc812110f44'
ALTERNATIVE_ID='seed67_fruit29_stance0_v1'
IDS=('anchor_1001','anchor_303','anchor_202','seed21_stance0','seed21_stance1','seed21_stance2','seed67_stance0','seed67_stance1')
ASSETS=('seed42','seed42','seed42','seed21','seed21','seed21','seed67','seed67')
P=load(HERE/'pilot_cases.py','_diverse_parent_cases')
CHECKPOINT='986524f1a723e99950c9b49f7e794da1bf16d1fde8475cd45ebdbf751ef92943'
# Four slots preserve exact50/25/25 asset balance in every complete4episode block.
CYCLE=('anchor_1001','seed21_stance0','anchor_303','seed67_stance0',
       'anchor_202','seed21_stance1','anchor_1001','seed67_stance1',
       'anchor_303','seed21_stance2','anchor_202','seed67_stance0',
       'anchor_1001','seed21_stance0','anchor_303','seed67_stance1',
       'anchor_202','seed21_stance1','anchor_1001','seed67_stance0',
       'anchor_303','seed21_stance2','anchor_202','seed67_stance1')


def validate_binding(binding):
 if binding.get('cohort_variant')=='explicit_working_subset_v1':return validate_working_subset(binding)
 revised=binding.get('schema')==REVISION_SCHEMA
 alternative=binding.get('cohort_variant')==ALTERNATIVE_VARIANT
 ids=tuple(i+REVISION_SUFFIX for i in IDS) if revised else IDS
 cycle=[i+REVISION_SUFFIX for i in CYCLE] if revised else list(CYCLE)
 assets=ASSETS
 if alternative:
  ids=tuple(i+REVISION_SUFFIX for i in IDS[:6])+(ALTERNATIVE_ID,)
  cycle=[ALTERNATIVE_ID if i.startswith('seed67_') else i+REVISION_SUFFIX for i in CYCLE]
  assets=ASSETS[:6]+('seed67',)
 if (binding.get('schema') not in (SCHEMA,REVISION_SCHEMA) or (alternative and not revised)
     or binding.get('cohort_variant') not in (None,ALTERNATIVE_VARIANT)
     or C.digest({k:v for k,v in binding.items() if k!='binding_sha256'})!=binding.get('binding_sha256')
     or tuple(c['case_id'] for c in binding.get('cases',[]))!=ids
     or tuple(c['initialization_contract']['requested_state']['target_asset'] for c in binding['cases'])!=assets
     or binding.get('episode_case_cycle')!=cycle
     or binding.get('parent_hashes',{}).get('frozen_v3')!=C.FROZEN_V3_SHA256
     or binding['parent_hashes'].get('original_checkpoint')!=CHECKPOINT
     or binding.get('final_evaluation_excluded') is not True
     or binding.get('frozen_transfer_flags')!=P.B_FLAGS
     or binding.get('teacher_inputs',{}).get('actor')!=72
     or binding['teacher_inputs'].get('critic')!=78
     or binding['teacher_inputs'].get('actions')!=14
     or binding['teacher_inputs'].get('images') is not False):
  raise ValueError('Exact eight-case diverse training binding and balanced schedule required')
 if revised:
  cohort=binding.get('revision_cohort',{})
  if (C.digest({k:v for k,v in cohort.items() if k!='cohort_sha256'})!=REVISION_COHORT_SHA
      or cohort.get('cohort_sha256')!=REVISION_COHORT_SHA
      or binding['parent_hashes'].get('parent_binding')!=PARENT_BINDING_SHA
      or binding.get('revision_adoption')!='proposed_pending_native_admission'):
   raise ValueError('Exact preserved parent and frozen basket revision cohort required')
  contracts={c['case_id']:c for c in cohort['cases']}
  if alternative:
   variant=binding.get('alternative_cohort',{})
   if (C.digest({k:v for k,v in variant.items() if k!='cohort_sha256'})!=ALTERNATIVE_COHORT_SHA
       or variant.get('cohort_sha256')!=ALTERNATIVE_COHORT_SHA
       or variant.get('parent_binding_sha256')!=PARENT_REVISED_BINDING_SHA
       or binding['parent_hashes'].get('parent_revised_binding')!=PARENT_REVISED_BINDING_SHA):
    raise ValueError('Exact user-directed alternative and preserved unresolved originals required')
   contracts={c['case_id']:c for c in variant['cases']}
  if any(row['initialization_contract']!=contracts.get(row['case_id']) for row in binding['cases']):
   raise ValueError('Revised training contract differs from reviewed native cohort')
 for row in binding['cases']:
  c=row['initialization_contract']
  if (row['case_id']!=c['case_id'] or row['reset_seed']!=c['reset_seed'] or row['spec_path']!=c['spec_path']
      or row['spec_sha256']!=c['spec_sha256'] or row['adapter_request']!=c['frozen_adapter_request']):
   raise ValueError('Diverse case/contract identity mismatch')
 return binding


def propose_revised_binding(parent,cohort):
 """Version the exact native-review geometries; do not grant case admission."""
 validate_binding(parent)
 if parent.get('schema')!=SCHEMA or parent['binding_sha256']!=PARENT_BINDING_SHA:
  raise ValueError('Exact original preserved diverse binding required')
 result=copy.deepcopy(parent)
 result.update(schema=REVISION_SCHEMA,revision_cohort=copy.deepcopy(cohort),
  revision_adoption='proposed_pending_native_admission',diversity_gate_complete=False,training_authorized=False)
 result['parent_hashes']['parent_binding']=parent['binding_sha256']
 result['episode_case_cycle']=[i+REVISION_SUFFIX for i in CYCLE]
 by_parent={c['parent_case_id']:c for c in cohort['cases']}
 for row in result['cases']:
  original_id=row['case_id'];contract=copy.deepcopy(by_parent[original_id])
  row.update(case_id=contract['case_id'],parent_case_id=original_id,
   role='revised_anchor' if original_id.startswith('anchor_') else 'diverse_development',
   reset_seed=contract['reset_seed'],spec_path=contract['spec_path'],spec_sha256=contract['spec_sha256'],
   adapter_request=copy.deepcopy(contract['frozen_adapter_request']),initialization_contract=contract,
   actual_initialized_state=None,eligibility='incomplete')
 result.pop('binding_sha256',None);result['binding_sha256']=C.digest(result)
 return validate_binding(result)


def propose_alternative_binding(parent,cohort):
 """Keep original seed67 requests unresolved; propose one explicitly new fruit."""
 validate_binding(parent)
 if parent.get('schema')!=REVISION_SCHEMA or parent['binding_sha256']!=PARENT_REVISED_BINDING_SHA:
  raise ValueError('Exact preserved revised parent required')
 result=copy.deepcopy(parent)
 result.update(cohort_variant=ALTERNATIVE_VARIANT,alternative_cohort=copy.deepcopy(cohort),
               diversity_gate_complete=False,training_authorized=False)
 result['parent_hashes']['parent_revised_binding']=parent['binding_sha256']
 result['episode_case_cycle']=[ALTERNATIVE_ID if i.startswith('seed67_') else i+REVISION_SUFFIX for i in CYCLE]
 alternative=copy.deepcopy(cohort['cases'][-1])
 result['cases']=copy.deepcopy(parent['cases'][:6])+[dict(case_id=alternative['case_id'],
  role='explicit_alternative_development',reset_seed=alternative['reset_seed'],spec_path=alternative['spec_path'],
  spec_sha256=alternative['spec_sha256'],adapter_request=copy.deepcopy(alternative['frozen_adapter_request']),
  initialization_contract=alternative,actual_initialized_state=None,eligibility='incomplete')]
 result.pop('binding_sha256',None);result['binding_sha256']=C.digest(result)
 return validate_binding(result)


def resolve_cases(requests,tree_pool,checkpoint,path_maps=()):
 inventory=C.resolve_inventory(requests,tree_pool,checkpoint,path_maps)
 cases=inventory['cases']
 if tuple(c['case_id'] for c in cases)!=IDS:raise ValueError('Preserve all frozen diverse requests, no substitution')
 binding=dict(schema=SCHEMA,path_maps=list(path_maps),cases=[dict(case_id=c['case_id'],role='anchor' if c['case_id'].startswith('anchor_') else 'diverse_development',
    reset_seed=c['reset_seed'],spec_path=c['spec_path'],spec_sha256=c['spec_sha256'],adapter_request=copy.deepcopy(c['frozen_adapter_request']),
    initialization_contract=copy.deepcopy(c),actual_initialized_state=None,eligibility='incomplete') for c in cases],
    parent_hashes=dict(frozen_v3=C.sha256(requests),original_checkpoint=C.sha256(checkpoint)),
    episode_case_cycle=list(CYCLE),frozen_transfer_flags=copy.deepcopy(P.B_FLAGS),collection_reset_protocol=copy.deepcopy(P.COLLECTION_RESET_PROTOCOL),
    final_evaluation_excluded=True,diversity_gate_complete=False,
    pretraining_full_harvest_baseline_required=False,matched_improvement_claim_allowed=False,
    teacher_inputs=dict(actor=72,critic=78,actions=14,source='native exact target/joint/contact state',images=False),
    lighting_scope='Recording-domain variation; no image input to current PPO actor',
    native_case_eligibility_required=True,training_authorized=False)
 binding['binding_sha256']=C.digest(binding);return validate_binding(binding)


def case_for_episode(binding,index):
 validate_binding(binding)
 if type(index) is not int or index<0:raise ValueError('Nonnegative episode index required')
 cycle=binding['episode_case_cycle'];case_id=cycle[index%len(cycle)]
 return next(row for row in binding['cases'] if row['case_id']==case_id)


def propose_population(binding,max_episode_starts=64):
 validate_binding(binding);protocol=PROTOCOL.collection_protocol(max_episode_starts)
 comparison_seeds={c['reset_seed'] for c in binding['cases']};rows=[]
 for index in range(max_episode_starts):
  base=case_for_episode(binding,index);contract=copy.deepcopy(base['initialization_contract']);seed=protocol['first_seed']+index
  if seed in comparison_seeds:raise ValueError('Training seed overlaps development comparison')
  contract['reset_seed']=seed
  rows.append(dict(episode_index=index,case_id=base['case_id'],reset_seed=seed,initialization_contract=contract,
    initialization_contract_sha256=C.digest(contract),actual_initialized_state=None,eligibility='incomplete',native_eligibility_reference=None))
 return dict(schema='diverse_collection_population_proposed_v1',binding_sha256=binding['binding_sha256'],collection_protocol=protocol,
   collection_population=rows,teacher_mode='exact-state privileged teacher; existing actor/critic contracts',runtime_authorized=False,training_authorized=False,
   geometry_exclusions=[],policy_failures_are_not_geometry_exclusions=True,
   lighting_profiles_for_future_recording_only=[dict(profile_id='source_lighting',dome_intensity_scale=1.,sun_intensity_scale=1.),
    dict(profile_id='overcast_render',dome_intensity_scale=.7,sun_intensity_scale=.3),
    dict(profile_id='bright_render',dome_intensity_scale=1.2,sun_intensity_scale=1.3)],
   lighting_profiles_applied=False,
   limitations=['Native collision/reach and reset-envelope eligibility unproved for new target assets.',
    ('Explicit basket revisions remain unadmitted; original success anchors are preserved separately.'
      if binding['schema']==REVISION_SCHEMA else 'Frozen anchors retain original basket geometry; revised404prefix does not admit these poses.'),
    'One source-selected branch-attached fruit per target asset; all reachable fruits not represented.',
    'Target position covaries with morphology; no within-tree free fruit jitter.',
    'Render-only lighting variants do not affect image-free PPO observations.',
    'No attached-basket, persistent multi-fruit or walking capability claimed.'])


WORKING_SUBSET_REVIEW='user_prioritize_working_trees_five_hour_cycle_20261030'


def propose_working_subset(parent, selected_ids, exclusions):
 """Select a bounded subset while preserving source cases and failure records.

 This proposes geometry/configuration only. Existing independent case/population
 admission remains mandatory; a selection never labels a case eligible.
 """
 validate_binding(parent)
 if parent.get('cohort_variant')!=ALTERNATIVE_VARIANT or parent['binding_sha256']!='99f31314ceffe72cbaa8eb46b0dfb59ff1b0c702151002d71e13dc0e11950267':
  raise ValueError('Exact preserved alternative parent required')
 available=[c['case_id'] for c in parent['cases']]
 selected=list(selected_ids)
 if not selected or selected!=[c for c in available if c in selected] or len(set(selected))!=len(selected):
  raise ValueError('Nonempty ordered subset of exact parent cases required')
 excluded=[c for c in available if c not in selected]
 if set(exclusions)!=set(excluded) or any(not isinstance(exclusions[c],dict) or not exclusions[c].get('reason') for c in excluded):
  raise ValueError('Every omitted case needs a retained explicit exclusion/unresolved reason')
 result=copy.deepcopy(parent)
 result.update(cohort_variant='explicit_working_subset_v1',working_parent_binding=copy.deepcopy(parent),
  working_subset_review=dict(reference=WORKING_SUBSET_REVIEW,selected_case_ids=selected,exclusions=copy.deepcopy(exclusions),
    three_asset_gate_waived_for_this_cycle=True,representative_generalization_claim=False),
  cases=[copy.deepcopy(c) for c in parent['cases'] if c['case_id'] in selected],
  episode_case_cycle=[c for c in parent['episode_case_cycle'] if c in selected],
  diversity_gate_complete=False,training_authorized=False)
 result['parent_hashes']['working_subset_parent']=parent['binding_sha256']
 result.pop('binding_sha256',None);result['binding_sha256']=C.digest(result)
 return result


def validate_working_subset(binding):
 parent=binding.get('working_parent_binding',{})
 review=binding.get('working_subset_review',{})
 if review.get('reference')!=WORKING_SUBSET_REVIEW or review.get('three_asset_gate_waived_for_this_cycle') is not True:
  raise ValueError('Explicit current working-subset instruction required')
 expected=propose_working_subset(parent,review.get('selected_case_ids',[]),review.get('exclusions',{}))
 if binding!=expected:raise ValueError('Working subset differs from frozen preserved parent/selection')
 return binding
