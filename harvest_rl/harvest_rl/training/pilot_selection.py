"""Read-only, deterministic development-screen selection; never runtime authorization.

Only sidecar-bound, completed checkpoints are considered. No deserialization of
policy files occurs. Hashes establish artifact consistency, not physical success.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    def pairs(rows):
        result = {}
        for key, value in rows:
            if key in result:
                raise ValueError('Duplicate JSON key: '+key)
            result[key] = value
        return result
    return json.loads(Path(path).read_text(), object_pairs_hook=pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value):
    return type(value) is int and value >= 0


def hash_string(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def verify_and_select(ledger_path, *, source_root=None):
    """Verify disk artifacts and return at most one unpromoted screen candidate.

    All stopped runs are inspection-only. Missing metrics, pending reservations,
    orphan sidecars, changed sources, and incomplete checkpoint exports fail closed.
    The first complete window is immutable baseline; a checkpoint must end exactly
    at its immediately preceding complete window. There is no window search.
    """
    ledger_path = Path(ledger_path).resolve(strict=True)
    d = read_json(ledger_path)
    require(d.get('schema') == 'bounded_acquisition_pilot_v1', 'Unknown ledger schema')
    require(d.get('status') in ('budget_complete_pending_review', 'stopped_no_retry'), 'Ledger is not terminal')
    require(d.get('pending') is None, 'Unresolved operation; inspection only')
    require(d.get('exact_resume_supported') is False, 'Unexpected resume contract')
    b = d['budget']
    require(b.get('window') == 4096 and b.get('horizon') == 128, 'Changed predeclared window/horizon')
    for key in ('transitions', 'updates', 'reserved_transitions', 'reserved_updates', 'failures', 'infrastructure_failures', 'rollout_steps', 'window_steps'):
        require(integer(d.get(key)), 'Invalid ledger counter: '+key)
    require(d['transitions'] == d['reserved_transitions'] and d['updates'] == d['reserved_updates'], 'Unresolved reservation counts')
    require(d['transitions'] <= b['transitions'] and d['updates'] <= b['updates'], 'Budget exceeded')
    require(d['transitions'] == d['updates']*128+d['rollout_steps'] and d['rollout_steps'] <= 128, 'Inconsistent cumulative update accounting')
    require(d['window_steps'] == d['transitions'] % 4096, 'Inconsistent incomplete window')
    if d['status'] == 'budget_complete_pending_review':
        require(d['rollout_steps'] == 0 and
                (d['updates'] == b['updates'] or d['transitions']+128 > b['transitions']),
                'Completed ledger has incomplete budget/update')
    p = d['provenance']
    require(isinstance(p, dict) and bool(d.get('approval_reference')), 'Missing provenance/review reference')
    for key in ('binding_sha256', 'admission_sha256', 'checkpoint_sha256', 'approval_sha256'):
        require(hash_string(p.get(key)), 'Missing provenance digest: '+key)
    sources = p.get('source_sha256')
    require(isinstance(sources, dict) and bool(sources), 'Missing source provenance')
    require(p['checkpoint_sha256'] == '986524f1a723e99950c9b49f7e794da1bf16d1fde8475cd45ebdbf751ef92943',
            'Original checkpoint provenance changed')
    source_root = Path(source_root or Path(__file__).resolve().parents[2]).resolve(strict=True)
    for name, checksum in sources.items():
        path = (source_root/name).resolve(strict=True)
        require(path.is_relative_to(source_root) and hash_string(checksum) and sha256(path) == checksum, 'Source provenance mismatch: '+name)
    windows = d['windows']
    require(len(windows) == d['transitions']//4096, 'Missing or extra diagnostic windows')
    for i, w in enumerate(windows, 1):
        require(w.get('end_transition') == i*4096, 'Noncontiguous diagnostic windows')
        for key in ('grasp_events', 'retained_events', 'failures'):
            require(integer(w.get(key)) and w[key] <= 4096, 'Invalid diagnostic count')
    output = Path(d['output']).resolve(strict=True)
    require(output.is_relative_to(ledger_path.parent), 'Output outside ledger root')
    accepted = []
    previous = 0
    for cp in d['checkpoints']:
        path = Path(cp['path']).resolve(strict=True)
        require(path.parent == output, 'Checkpoint outside reviewed output')
        require(hash_string(cp.get('sha256')) and sha256(path) == cp['sha256'], 'Checkpoint hash mismatch')
        require(read_json(path.with_suffix('.json')) == cp, 'Checkpoint sidecar mismatch')
        u, t = cp.get('updates'), cp.get('transitions')
        require(integer(u) and previous < u <= d['updates'] and t == u*128, 'Invalid cumulative checkpoint accounting')
        previous = u
        require(cp.get('iter') == u and cp.get('reserved_transitions') == t, 'Checkpoint not a complete update')
        require(u in (64,256,512) or (u == b['updates'] and b['updates'] < 512), 'Unscheduled checkpoint')
        require(cp.get('provenance') == p and cp.get('exact_resume_supported') is False and cp.get('normalization') == 'frozen' and cp.get('normalizer_epsilon') == .01 and cp.get('not_full_task_evaluation') is True, 'Checkpoint provenance/normalization changed')
        require(integer(cp.get('failures')) and cp['failures'] <= d['failures'], 'Invalid cumulative failures')
        require(type(cp.get('elapsed_seconds')) in (int,float) and math.isfinite(cp['elapsed_seconds']) and 0 <= cp['elapsed_seconds'] <= d['elapsed_seconds'] <= b['wall_seconds'], 'Invalid checkpoint elapsed time')
        metrics = cp.get('metrics')
        require(cp.get('metrics_source') == 'completed_update_metrics' and isinstance(metrics, dict) and bool(metrics), 'Missing checkpoint-specific metrics/source')
        require(all(type(v) in (int,float) and math.isfinite(v) for v in metrics.values()) and 0 <= metrics.get('kl',float('inf')) <= .02, 'Nonfinite metrics or invalid KL')
        window = windows[t//4096-1] if t % 4096 == 0 and t <= len(windows)*4096 else None
        accepted.append(dict(path=str(path), sha256=cp['sha256'], updates=u, transitions=t, window=window, metrics_source=cp['metrics_source']))
    expected = {Path(cp['path']).resolve() for cp in d['checkpoints']}
    require(set(output.glob('candidate_*.pt')) == expected, 'Unrecorded or missing checkpoint artifact')
    require(set(output.glob('candidate_*.json')) == {path.with_suffix('.json') for path in expected}, 'Unrecorded or missing checkpoint sidecar')
    baseline = windows[0] if windows else None
    selected, rule = None, None
    if d['status'] == 'budget_complete_pending_review' and not d['infrastructure_failures'] and baseline:
        for mode in ('retained', 'grasp'):
            rows = [cp for cp in accepted if cp['window'] and cp['transitions'] > 4096 and
                    (cp['window']['retained_events'] > baseline['retained_events'] if mode == 'retained' else
                     cp['window']['grasp_events'] > baseline['grasp_events'] and cp['window']['failures'] <= baseline['failures'])]
            if rows:
                selected, rule = rows[-1], mode
                break
    return dict(schema='acquisition_candidate_selection_v1', ledger_sha256=sha256(ledger_path),
                status=d['status'], baseline_window=baseline, windows=windows,
                checkpoints=accepted, selected=selected, selection_rule=rule,
                runtime_authorized=False, policy_promoted=False, full_task_success_established=False,
                reason='one development screen candidate' if selected else 'no eligible improvement or stopped run; no screen/video')


def verify_matched_screen(binding, baseline_reports, candidate_reports, candidate_sha256):
    """Verify four matched measured reports; return recording eligibility only.

    This does not authorize a recording, launch, promotion or reliability claim.
    Initialization is checked from raw M0 measurements, never cached pass flags.
    """
    import copy
    import importlib.util
    spec = importlib.util.spec_from_file_location('_selection_cases', Path(__file__).with_name('pilot_cases.py'))
    P = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(P)
    C = P.C
    binding = read_json(binding) if isinstance(binding, (str, Path)) else copy.deepcopy(binding)
    require(binding.get('schema') == 'pilot_case_binding_v1' and
            C.digest({k:v for k,v in binding.items() if k != 'binding_sha256'}) == binding.get('binding_sha256'), 'Binding digest/schema changed')
    require(tuple(binding.get('comparison_case_ids', [])) == P.COMPARISON_IDS and
            binding.get('frozen_transfer_flags') == P.B_FLAGS, 'Binding case identities/flags changed')
    require(set(baseline_reports) == set(P.COMPARISON_IDS) == set(candidate_reports), 'Exactly four comparison reports required')
    require(hash_string(candidate_sha256) and candidate_sha256 != binding['parent_hashes']['original_checkpoint'], 'Distinct selected candidate digest required')
    original_hash = '986524f1a723e99950c9b49f7e794da1bf16d1fde8475cd45ebdbf751ef92943'
    require(binding['parent_hashes']['original_checkpoint'] == original_hash, 'Original checkpoint changed')
    rows = binding['cases']
    require([r['case_id'] for r in rows] == list(P.COMPARISON_IDS) and
            [r['reset_seed'] for r in rows] == [201001,44,43,45], 'Comparison resets changed')

    def canonical(contract):
        result = copy.deepcopy(contract)
        # Capture manifests rebind these identifiers. Checkpoint is the sole
        # intentionally different physical-run input; all geometry stays fixed.
        for key in ('manifest_path', 'manifest_sha256', 'request_sha256', 'checkpoint_sha256'):
            result.pop(key, None)
        for key in ('source_hashes', 'source_paths'):
            if key in result:
                result[key].pop('checkpoint_sha256', None)
        return result

    physical = ('sampling_time','reset_seed','arm_reset_noise_rad','target_asset',
                'tree_instance','fruit_id','parent_branch_id','tree','fruit','base',
                'basket','anchor','stem_anchor','task_stem_anchor','arm','expected_joint_names')

    def same_measurement(a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            return set(a) == set(b) and all(
                C.quaternion_distance(a[k], b[k]) <= C.TOL if k == 'orientation_xyzw'
                else same_measurement(a[k], b[k]) for k in a)
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(same_measurement(x,y) for x,y in zip(a,b))
        if type(a) in (int,float) and type(b) in (int,float):
            return math.isfinite(a) and math.isfinite(b) and abs(a-b) <= C.TOL
        return type(a) == type(b) and a == b

    results = {}
    for row in rows:
        case_id, expected = row['case_id'], row['initialization_contract']
        require(expected['case_id'] == case_id and expected['reset_seed'] == row['reset_seed'], 'Binding contract identity mismatch')
        reports = []
        for reports_map, checkpoint in ((baseline_reports, original_hash), (candidate_reports, candidate_sha256)):
            path = Path(reports_map[case_id])
            report = read_json(path)
            require(report.get('checkpoint_sha256') == checkpoint and report.get('seed') == row['reset_seed'] and
                    report.get('fixed') is True and report.get('num_envs') == 1 and report.get('task') == 'pluck' and
                    report.get('normalizer_epsilon') == .01, 'Report checkpoint/reset/runtime configuration mismatch')
            require(all(report.get(k) is v for k,v in dict(P.B_FLAGS, learned_grasp_slew=False).items()), 'Transfer flags changed')
            require(report.get('summary',{}).get('complete') is True and report.get('stop_reason') == 'completed' and
                    len(report.get('episodes',[])) == 1 and type(report['episodes'][0].get('success_termination')) is bool, 'Incomplete or unnamed episode result')
            require(report.get('pilot_binding_sha256') == binding['binding_sha256'], 'Report binding provenance changed')
            require(canonical(report['pilot_parent_contract']) == canonical(expected), 'Parent request geometry changed')
            frozen, measured = report['frozen_case'], report.get('actual_initialized_state')
            require(canonical(frozen) == canonical(expected), 'Frozen initialization geometry changed')
            require(frozen.get('checkpoint_sha256') == checkpoint and frozen.get('source_hashes',{}).get('checkpoint_sha256') == checkpoint, 'Frozen checkpoint provenance changed')
            require(isinstance(measured, dict) and C.compare_initialization(frozen, measured)['passed'], 'Missing or invalid raw M0 initialization')
            reports.append((report, measured, sha256(path)))
        require(all(same_measurement(reports[0][1][key], reports[1][1][key]) for key in physical), 'Baseline/candidate measured initialization differs')
        results[case_id] = dict(baseline_named_success=reports[0][0]['episodes'][0]['success_termination'],
                               candidate_named_success=reports[1][0]['episodes'][0]['success_termination'],
                               baseline_report_sha256=reports[0][2], candidate_report_sha256=reports[1][2])
    eligible = (results['recovery_404']['baseline_named_success'] is False and
                all(r['candidate_named_success'] is True for r in results.values()) and
                all(results[k]['baseline_named_success'] is True for k in P.COMPARISON_IDS if k != 'recovery_404'))
    return dict(schema='matched_four_case_screen_v1', binding_sha256=binding['binding_sha256'],
                candidate_sha256=candidate_sha256, cases=results, recording_eligible=eligible,
                runtime_authorized=False, video_authorized=False, policy_promoted=False)
