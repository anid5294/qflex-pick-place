"""Training-only admission from native reset checks plus geometric feasibility.

Never labels a geometric witness as a native executed approach or task success.
"""
import ast,copy,hashlib,importlib.util,json
from pathlib import Path
_spec=importlib.util.spec_from_file_location('_model_scope_contract',Path(__file__).resolve().parents[1]/'case_manifest.py')
C=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(C)
PROTOCOL='finite_native_reset_geometric_approach_v1'
ALLOWED_DRIVER_CHANGES={'validate_approval','no_competing_trial'}

def artifact(ref):
 C.checked(ref['path'],ref['sha256']);return C.read_json(ref['path'])

def require_record(native,contract):
 if (native.get('schema')!=PROTOCOL or native.get('case_id')!=contract['case_id']
     or native.get('request_sha256')!=contract['request_sha256']
     or C.digest(contract) not in native.get('reviewed_contract_sha256s',[])
     or native.get('native_approach_evaluated') is not False
     or native.get('self_collision_certificate') is not False
     or native.get('fixed_root_model') is not True
     or native.get('reset_collision_free') is not True or native.get('fixed_base_stable') is not True):
  raise ValueError('Exact finite native reset/geometric training scope required')
 checker=artifact(native['native_case_checker'])
 if checker.get('diagnostic_passed') is not True or checker.get('native_exit')!=0 or checker.get('case_id')!=contract['case_id']:
  raise ValueError('Passing native case/checker required')
 connection=artifact(native['measured_connections'])
 if connection.get('geometric_connections_clear') is not True or connection.get('binding_sha256')!=native['binding_sha256']:
  raise ValueError('Measured reset connection evidence incomplete')
 if not any(r['contract_sha256']==C.digest(contract) and r['geometric_connection_clear'] is True for r in connection['rows']):
  # The sole reused development reset has a separate actual-state connection.
  extra=artifact(native['reused_development_connection']) if native.get('reused_development_connection') else {}
  if extra.get('contract_sha256')!=C.digest(contract) or extra.get('geometric_connection_clear') is not True:
   raise ValueError('Exact reset contract lacks geometric connection')
 for key,flag in [('nominal_wood','full_body_wood_geometric_sweep_clear'),('nominal_basket','all_certified_witness_cells_basket_clear')]:
  data=artifact(native[key]);matches=[r for r in data['cases'] if r['case_id'] in (contract['case_id'],contract['case_id'].removesuffix('_resetclearance_v1'))]
  if len(matches)!=1 or matches[0].get(flag) is not True or matches[0].get('unresolved'):raise ValueError('Nominal whole-body witness incomplete')
 return native

def require_scope(approval,admission):
 if approval.get('eligibility_protocol')!=PROTOCOL or admission.get('eligibility_protocol')!=PROTOCOL:
  raise ValueError('Explicit model-scoped training protocol required')
 scope=admission.get('scope',{})
 if scope!=dict(native_reset_checks=True,geometric_approach_witness=True,native_executed_approach=False,
                fixed_root=True,self_collisions_enabled=False,full_task_reliability_claim=False):
  raise ValueError('Truthful model-scoped limitations required')
 for name,h in approval.get('extra_source_sha256',{}).items():C.checked(Path(__file__).resolve().parents[2]/name,h)
 if 'harvest_rl/training/model_scope_admission.py' not in approval.get('extra_source_sha256',{}):raise ValueError('Admission code hash required')
 import os
 validation=artifact(approval['native_collision_validation'])
 original_ref=validation.get('original_native_validation_ref')
 baseline_ref=validation.get('baseline_driver_reference')
 if not original_ref or not baseline_ref:raise ValueError('Original physical source provenance required')
 original=artifact(original_ref);C.checked(baseline_ref['path'],baseline_ref['sha256'])
 loop_ref=validation.get('baseline_loop_reference')
 if not loop_ref:raise ValueError('Original accounting/checkpoint source required')
 C.checked(loop_ref['path'],loop_ref['sha256'])
 expected=compatible_native_record(original,baseline_ref['path'],Path(__file__).resolve().parents[2]/'scripts/train_acquisition_pilot.py',validation['source_sha256'],loop_ref['path'],Path(__file__).with_name('pilot_loop.py'))
 expected.update(original_native_validation_ref=original_ref,baseline_driver_reference=baseline_ref,baseline_loop_reference=loop_ref)
 if validation!=expected:raise ValueError('Source-equivalent native collision record differs')
 sharing=Path(approval['sharing_stage'])
 if os.environ.get('HARVEST_REVIEWED_SHARING_STAGE')!=str(sharing):raise ValueError('Explicit private sharing stage required')
 C.checked(sharing/'sharing_guard.py',approval['sharing_guard_sha256'])
 C.checked(sharing/'concurrency_policy.json',approval['sharing_policy_sha256'])

def driver_equivalence(baseline,current):
 def stripped(path):
  tree=ast.parse(Path(path).read_text())
  found={n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
  if not ALLOWED_DRIVER_CHANGES.issubset(found):raise ValueError('Expected existing driver guards absent')
  tree.body=[n for n in tree.body if not isinstance(n,ast.FunctionDef) or n.name not in ALLOWED_DRIVER_CHANGES]
  return ast.dump(tree,include_attributes=False)
 if stripped(baseline)!=stripped(current):raise ValueError('Collection/update/physical driver code differs from native-validated source')
 return dict(allowed_changed_functions=sorted(ALLOWED_DRIVER_CHANGES),
  baseline_driver_sha256=C.sha256(baseline),compatible_driver_sha256=C.sha256(current),
  physical_collection_update_export_unchanged=True)

def loop_equivalence(baseline,current):
 def normalized(path,expected):
  tree=ast.parse(Path(path).read_text());found=0
  for function in tree.body:
   if isinstance(function,ast.FunctionDef) and function.name=='run_pilot':
    for node in ast.walk(function):
     if isinstance(node,ast.If) and len(node.body)==1 and isinstance(node.body[0],ast.Expr):
      call=node.body[0].value
      if isinstance(call,ast.Call) and ast.unparse(call)=='run.checkpoint(backend)':
       if ast.unparse(node.test)!=expected:raise ValueError('Only declared checkpoint cadence may differ')
       node.test=ast.Constant(value=True);found+=1
  if found!=1:raise ValueError('One existing periodic checkpoint branch required')
  return ast.dump(tree,include_attributes=False)
 if normalized(baseline,"run.data['updates'] in (64, 256, 512)")!=normalized(current,"run.data['updates'] in (8, 16, 32, 64, 256, 512)"):
  raise ValueError('Transition/update/failure accounting changed')
 return dict(baseline_loop_sha256=C.sha256(baseline),compatible_loop_sha256=C.sha256(current),only_completed_update_checkpoint_cadence_changed=True)

def compatible_native_record(original,baseline_driver,current_driver,current_sources,baseline_loop=None,current_loop=None):
 """Explicit derived compatibility record; preserve original physical run provenance."""
 if C.sha256(baseline_driver)!=original['source_sha256']['scripts/train_acquisition_pilot.py']:raise ValueError('Original native driver hash mismatch')
 changed={'scripts/train_acquisition_pilot.py'}
 if baseline_loop is not None:
  if C.sha256(baseline_loop)!=original['source_sha256']['harvest_rl/training/pilot_loop.py']:raise ValueError('Original loop hash mismatch')
  changed.add('harvest_rl/training/pilot_loop.py')
 if {k:v for k,v in original['source_sha256'].items() if k not in changed}!={k:v for k,v in current_sources.items() if k not in changed}:
  raise ValueError('Native collision/environment/physics source changed')
 result=copy.deepcopy(original)
 result['original_native_run_source_sha256']=copy.deepcopy(original['source_sha256'])
 result['source_compatibility']=driver_equivalence(baseline_driver,current_driver)
 if baseline_loop is not None:result['checkpoint_compatibility']=loop_equivalence(baseline_loop,current_loop)
 result['source_sha256']=copy.deepcopy(current_sources)
 result['derivation']='Original physical transition evidence; only admission/concurrency driver guards and completed-update checkpoint cadence changed; no simulator rerun'
 return result
