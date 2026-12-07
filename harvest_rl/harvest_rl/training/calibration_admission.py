"""Read-only admission of the reviewed fixture evidence, never task eligibility."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path


def _artifact(reference, key, hash_key):
    path = Path(reference[key])
    expected = reference[hash_key]
    if not path.is_absolute() or not isinstance(expected, str) or len(expected) != 64:
        raise ValueError('Absolute evidence paths and SHA256 required')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('Calibration evidence hash mismatch: '+key)
    return path, raw


def require_verified_calibration(reference):
    """Verify all current-attempt evidence while retaining cumulative failures.

    Returned scope is only six-lane fixture contact response. It creates no
    admission, runtime approval, feasible case or initialized robot state.
    """
    try:
        if (reference.get('schema') != 'sensor_calibration_evidence_v1'
                or reference.get('scope') != 'six_lane_fixture_contact_response_v1'
                or type(reference.get('expected_attempt')) is not int
                or reference['expected_attempt'] != 3):
            raise ValueError('Explicit reviewed attempt3 fixture evidence required')
        ledger_path, raw = _artifact(reference, 'path', 'sha256')
        log_path, _ = _artifact(reference, 'log_path', 'log_sha256')
        parent_path, parent_raw = _artifact(reference, 'parent_ledger_path', 'parent_ledger_sha256')
        _, report_raw = _artifact(reference, 'checker_review_path', 'checker_review_sha256')
        _, trace_raw = _artifact(reference, 'trace_path', 'trace_sha256')
        ledger, report = json.loads(raw), json.loads(report_raw)
        spec = importlib.util.spec_from_file_location('_admission_calibration_checker',
            Path(__file__).resolve().parents[2]/'scripts/check_contact_calibration.py')
        checker = importlib.util.module_from_spec(spec); spec.loader.exec_module(checker)
        active = checker.DIAGNOSTIC.REVIEW_CONTRACT.current_attempt(ledger)
        if (type(report.get('process_exit')) is not int or report['process_exit'] != 0
                or report.get('passed') is not True or report.get('errors') != []
                or report.get('attempts') != ledger.get('attempts')
                or report.get('cumulative_failures') != ledger.get('failures')
                or report.get('authorizes_policy_runtime') is not False):
            raise ValueError('Independent checker report incomplete or mismatched')
        errors = checker.check(ledger_path, log_path, parent_path, report['process_exit'], expected_attempt=3)
        if errors:
            raise ValueError('; '.join(errors))
        parent = json.loads(parent_raw)
        if parent.get('historical_1002_failures') != 3:
            raise ValueError('Historical1002 stop must remain preserved')
        fixture = active['fixture_map']
        paths = fixture['physical_paths']
        if (paths != fixture['configured_paths'] or len(paths) != 183
                or len(set(paths)) != 183):
            raise ValueError('Ordered physical/filter identities changed')
        trace = json.loads(trace_raw)
        if not isinstance(trace, list) or len(trace) != 180:
            raise ValueError('Full180-step measured trace required')
        for sample in trace:
            if not isinstance(sample, list) or len(sample) != 6:
                raise ValueError('Six measured probe lanes required')
            for lane in sample:
                forces, position = lane['forces'], lane['position']
                if (len(forces) != 183 or any(len(v) != 3 for v in forces)
                        or len(position) != 3
                        or not all(type(v) in (int, float) and math.isfinite(v)
                                   for v in [*position, *(x for f in forces for x in f)])):
                    raise ValueError('Nonfinite or malformed measured matrix/position')
        columns = set()
        for index, result in enumerate(active['results']):
            column = result['column']
            if (type(column) is not int or not 0 <= column < 183 or column in columns
                    or result['path'] != paths[column]
                    or fixture['choices'][index] != [result['channel'], column]):
                raise ValueError('Measured channel/body pairing mismatch')
            columns.add(column)
            values = [math.sqrt(sum(x*x for x in s[index]['forces'][column])) for s in trace]
            other = max(math.sqrt(sum(x*x for x in f)) for s in trace
                        for c, f in enumerate(s[index]['forces']) if c != column)
            if not checker.DIAGNOSTIC.contact_response_passes(values, other):
                raise ValueError('Measured contact/separation gate failed: '+result['channel'])
            for name, measured in [('initial_max', max(values[:10])), ('peak', max(values)),
                                   ('final_max', max(values[-10:])), ('unintended_max', other)]:
                if not math.isclose(result[name], measured, rel_tol=1e-6, abs_tol=1e-5):
                    raise ValueError('Recorded summary differs from raw contact trace')
        return dict(scope=reference['scope'], current_attempt=3, current_failures=active['failures'],
                    cumulative_attempts=ledger['attempts'], cumulative_failures=ledger['failures'],
                    current_physics_steps=active['physics_steps'], evidence_sha256=reference['sha256'],
                    authorizes_policy_runtime=False, case_eligibility='incomplete', actual_initialized_state=None)
    except (KeyError, TypeError, ValueError, OSError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError('Sensor calibration did not pass evidence validation: '+str(exc)) from exc
