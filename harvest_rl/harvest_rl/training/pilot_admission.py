"""Pure preparation of reviewed evidence; this module grants no runtime authority."""
from __future__ import annotations
import copy
import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location('_admission_case_contract', Path(__file__).resolve().parents[1] / 'case_manifest.py')
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)


def _artifact(reference):
    path = Path(reference['path'])
    if not path.is_absolute():
        raise ValueError('Evidence path must be absolute')
    C.checked(path, reference['sha256'])
    return C.read_json(path)


def _relocate(value, path_maps):
    if isinstance(value, dict):
        return {k: _relocate(v, path_maps) for k, v in value.items()}
    if isinstance(value, list):
        return [_relocate(v, path_maps) for v in value]
    if isinstance(value, str) and value.startswith('/'):
        matches = []
        for mapping in path_maps:
            old, sep, new = mapping.partition('=')
            if not sep or not Path(old).is_absolute() or not Path(new).is_absolute():
                raise ValueError('Explicit absolute OLD=NEW path mapping required')
            try:
                matches.append(str(Path(new) / Path(value).relative_to(old)))
            except ValueError:
                pass
        if len(matches) > 1:
            raise ValueError('Ambiguous path relocation')
        return matches[0] if matches else value
    return value


def prepare_initialization_alias(contract, reference, path_maps=()):
    """Verify raw capture and rebind only the two capture-specific provenance IDs.

    Every reference is {path: absolute path, sha256: expected bytes hash}.
    parents maps each exact parent-evidence name to another such reference.
    No requested pose is substituted for a measurement.
    """
    if reference.get('kind') == 'evaluator_capture_v1':
        return prepare_evaluator_initialization_alias(contract, reference, path_maps)
    if reference.get('kind') == 'finite_reset_capture_v1':
        return prepare_finite_reset_initialization_alias(contract, reference)
    path_maps = path_maps or reference.get('path_maps', ())
    artifacts = {key: _artifact(reference[key]) for key in
                 ('initialization', 'capture_manifest', 'capture_contract', 'wrapper',
                  'source_hashes', 'parent_evidence')}
    raw = artifacts['initialization']
    measured = raw['actual_initialized_state']
    capture = artifacts['capture_contract']
    rows = [r for r in artifacts['capture_manifest']['cases'] if r['case_id'] == contract['case_id']]
    if len(rows) != 1 or raw['case_id'] != contract['case_id']:
        raise ValueError('Capture case identity mismatch')
    row = rows[0]
    if (measured['manifest_sha256'] != reference['capture_manifest']['sha256']
            or measured['request_sha256'] != C.digest(row)):
        raise ValueError('Raw capture manifest/full-row digest mismatch')
    wrapper = artifacts['wrapper']
    if (reference.get('expected_attempt') != 2 or reference.get('expected_failures') != 1
            or wrapper.get('cumulative_attempts') != 2 or wrapper.get('cumulative_failures') != 1
            or wrapper.get('native_exit') != 0 or wrapper.get('passed') is not True
            or wrapper.get('errors') != []):
        raise ValueError('Current passing attempt2 and prior failure1 must be retained')
    result = wrapper['result']
    if (result.get('status') != 'initialization_capture_passed'
            or result.get('capture_contract_sha256') != reference['capture_contract']['sha256']
            or result.get('actual_initialization_sha256') != reference['initialization']['sha256']
            or any(result.get(k) != 0 for k in ('policy_actions', 'ppo_updates', 'task_transitions', 'explicit_physics_steps'))):
        raise ValueError('Wrapper does not link this initialization-only capture')
    sources = artifacts['source_hashes']
    for name, key in [('capture_manifest.json', 'capture_manifest'), ('capture_contract.json', 'capture_contract'),
                      ('parent_evidence_hashes.json', 'parent_evidence')]:
        if sources.get(name) != reference[key]['sha256']:
            raise ValueError('Capture source ledger mismatch: ' + name)
    reader_key = 'harvest_rl/harvest_rl/case_manifest.py'
    if reader_key in sources:
        reader = reference.get('capture_reader')
        if not reader or reader['sha256'] != sources[reader_key]:
            raise ValueError('Hashed capture reader source required')
        path = Path(reader['path'])
        if not path.is_absolute():
            raise ValueError('Capture reader path must be absolute')
        C.checked(path, reader['sha256'])
    parents = reference.get('parents', {})
    for name, expected in artifacts['parent_evidence'].items():
        parent = parents.get(name)
        if not parent or parent['sha256'] != expected:
            raise ValueError('Exact parent evidence missing: ' + name)
        parent_path = Path(parent['path'])
        if not parent_path.is_absolute():
            raise ValueError('Parent evidence path must be absolute')
        C.checked(parent_path, expected)
    failed_wrappers = [C.read_json(parents[name]['path']) for name in parents
                       if name.endswith('/wrapper_result.json')]
    if (len(failed_wrappers) != 1 or failed_wrappers[0].get('passed') is not False
            or failed_wrappers[0].get('result', {}).get('status') != 'failed_stop_no_retry'):
        raise ValueError('Exact prior failed-stop wrapper required')
    # The manifest row carries original provenance; capture_contract changes only
    # the capture manifest location and IDs. Check both independently.
    for candidate, allow_manifest_path in [(row, False), (capture, True)]:
        ignored = {'manifest_sha256', 'request_sha256'}
        if allow_manifest_path:
            ignored.add('manifest_path')
        original = {k: v for k, v in contract.items() if k not in ignored}
        supplied = {k: v for k, v in candidate.items() if k not in ignored}
        if _relocate(original, path_maps) != _relocate(supplied, path_maps):
            raise ValueError('Original contract differs beyond explicit relocation/provenance')
    if not C.compare_initialization(capture, measured)['passed']:
        raise ValueError('Raw measured initialization fails capture contract')
    alias = copy.deepcopy(measured)
    for key in ('manifest_sha256', 'request_sha256'):
        alias[key] = contract[key]
    comparison = C.compare_initialization(contract, alias)
    if not comparison['passed']:
        raise ValueError('Measured initialization fails original contract: ' + str(comparison['errors']))
    return dict(measurement=alias, comparison=comparison,
                provenance=copy.deepcopy(reference), cumulative_attempts=2,
                cumulative_failures=1, authorizes_policy_runtime=False)


def prepare_pilot_admission(binding, references, path_maps=()):
    """Produce dry-run readiness only, retaining a gap for every unproved gate."""
    if C.digest({k: v for k, v in binding.items() if k != 'binding_sha256'}) != binding['binding_sha256']:
        raise ValueError('Pilot binding changed')
    rows = []
    for case in binding['cases']:
        case_id = case['case_id']
        gaps = ['hashed native whole-arm reset collision, approach collision and fixed-base stability proof',
                'human review reference', 'reviewed sensor calibration', 'reviewed collection reset protocol']
        row = dict(case_id=case_id, eligibility='incomplete', gaps=gaps)
        if case_id in references:
            try:
                row['prepared_initialization'] = prepare_initialization_alias(case['initialization_contract'], references[case_id], path_maps)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                gaps.append('initialization evidence: ' + str(exc))
        else:
            gaps.append('native actual initialization snapshot')
        rows.append(row)
    return dict(schema='pilot_admission_preparation_v1', binding_sha256=binding['binding_sha256'],
                cases=rows, ready=False, authorizes_policy_runtime=False,
                eligibility='incomplete')


def prepare_evaluator_initialization_alias(contract, reference, path_maps=()):
    """Reuse a pre-action capture from a bounded evaluator without claiming eligibility."""
    path_maps = path_maps or reference.get('path_maps', ())
    artifacts = {key:_artifact(reference[key]) for key in
                 ('report','initialization','capture_manifest','source_hashes','review','result_record')}
    report, raw, review = artifacts['report'], artifacts['initialization'], artifacts['review']
    record = artifacts['result_record']
    capture, measured = report['frozen_case'], raw['actual_initialized_state']
    rows = artifacts['capture_manifest']['cases']
    if len(rows) != 1 or rows[0]['case_id'] != contract['case_id'] or raw['case_id'] != contract['case_id']:
        raise ValueError('Evaluator capture identity mismatch')
    row = rows[0]
    if (record.get('report_sha256') != reference['report']['sha256']
            or record.get('review_sha256') != reference['review']['sha256']
            or record.get('infrastructure_error') is not None
            or report.get('pilot_review_sha256') != reference['review']['sha256']
            or review.get('runtime_authorized') is not True
            or not review.get('human_review_reference')
            or report['actual_initialized_state'] != measured
            or report['pilot_parent_contract'] != row
            or measured['manifest_sha256'] != reference['capture_manifest']['sha256']
            or measured['request_sha256'] != C.digest(row)):
        raise ValueError('Evaluator raw capture/report/review provenance mismatch')
    reader = reference['capture_reader']
    if (artifacts['source_hashes'].get('harvest_rl/harvest_rl/case_manifest.py') != reader['sha256']
            or review['source_sha256'].get('harvest_rl/case_manifest.py') != reader['sha256']):
        raise ValueError('Evaluator capture reader hash mismatch')
    C.checked(reader['path'], reader['sha256'])
    for candidate, allow_manifest_path in ((row,False),(capture,True)):
        ignored = {'manifest_sha256','request_sha256'}
        if allow_manifest_path:
            ignored.add('manifest_path')
        expected = {k:v for k,v in contract.items() if k not in ignored}
        observed = {k:v for k,v in candidate.items() if k not in ignored}
        if _relocate(expected,path_maps) != _relocate(observed,path_maps):
            raise ValueError('Evaluator contract differs beyond explicit relocation/provenance')
    if not C.compare_initialization(capture,measured)['passed']:
        raise ValueError('Raw evaluator measurement fails capture contract')
    alias = copy.deepcopy(measured)
    for key in ('manifest_sha256','request_sha256'):
        alias[key] = contract[key]
    comparison = C.compare_initialization(contract,alias)
    if not comparison['passed']:
        raise ValueError('Raw evaluator measurement fails original contract')
    return dict(measurement=alias, comparison=comparison, provenance=copy.deepcopy(reference),
                authorizes_policy_runtime=False, eligibility='incomplete')


def prepare_finite_reset_initialization_alias(contract, reference):
    """Rebind provenance of a verified census capture, never its measured poses."""
    values={k:_artifact(reference[k]) for k in ('initialization','capture_manifest','native_row',
            'case_report','checker','source_hashes','review')}
    raw,review,report=values['initialization'],values['review'],values['case_report']
    rows=values['capture_manifest']['cases'];measured=raw['actual_initialized_state']
    if (rows!=[contract] or raw['case_id']!=contract['case_id']
            or measured['manifest_sha256']!=reference['capture_manifest']['sha256']
            or measured['request_sha256']!=C.digest(contract)):
        raise ValueError('Finite reset capture contract/provenance mismatch')
    row_id='development_'+contract['case_id'];native=values['native_row']
    if (review.get('schema')!='reviewed_finite_reset_readiness_v1' or review.get('runtime_authorized') is not True
            or not review.get('human_review_reference') or report.get('diagnostic_passed') is not True
            or values['checker'].get('diagnostic_passed') is not True or values['checker'].get('native_exit')!=0
            or values['checker'].get('case_report_sha256')!=reference['case_report']['sha256']
            or values['checker'].get('review_sha256')!=reference['review']['sha256']
            or report.get('case_id')!=contract['case_id'] or values['checker'].get('case_id')!=contract['case_id']
            or report.get('source_binding_sha256')!=review.get('binding_sha256')
            or report.get('review_sha256')!=reference['review']['sha256']
            or not any(r.get('row_id')==row_id and r.get('result_sha256')==reference['native_row']['sha256'] for r in report['completed_rows'])
            or native.get('row_id')!=row_id or native.get('reset_seed')!=contract['reset_seed']
            or native.get('initialization_contract_sha256')!=C.digest(contract)):
        raise ValueError('Finite reset source/checker/row chain is incomplete')
    reader=reference['capture_reader']
    if values['source_hashes'].get('harvest_rl/harvest_rl/case_manifest.py')!=reader['sha256']:
        raise ValueError('Finite reset capture reader hash mismatch')
    C.checked(reader['path'],reader['sha256'])
    capture=dict(contract,manifest_sha256=reference['capture_manifest']['sha256'],request_sha256=C.digest(contract))
    if not C.compare_initialization(capture,measured)['passed']:
        raise ValueError('Finite raw measurement differs from capture contract')
    alias=copy.deepcopy(measured)
    for key in ('manifest_sha256','request_sha256'):alias[key]=contract[key]
    comparison=C.compare_initialization(contract,alias)
    if not comparison['passed']:raise ValueError('Finite measured state differs from original request')
    return dict(measurement=alias,comparison=comparison,provenance=copy.deepcopy(reference),
                authorizes_policy_runtime=False,eligibility='incomplete')
