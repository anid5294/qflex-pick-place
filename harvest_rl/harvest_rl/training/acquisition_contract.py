"""Dependency-free validation and persistent accounting for acquisition training."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

CHECKPOINT_SHA256 = '986524f1a723e99950c9b49f7e794da1bf16d1fde8475cd45ebdbf751ef92943'
RSL_VERSION = '2.3.3'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_smoke_manifest(manifest, root):
    """Two fixed collection segments, never final-test layouts or free apple offsets."""
    if manifest.get('schema') != 'harvest_acquisition_smoke_v1':
        raise ValueError('Unsupported smoke manifest')
    if manifest.get('transitions_per_segment') != 128:
        raise ValueError('Smoke requires two 128-transition segments')
    cases = manifest.get('cases', [])
    if len(cases) != 2 or {c.get('kind') for c in cases} != {'canonical', 'orchard'}:
        raise ValueError('Smoke must balance canonical and development orchard segments')
    canonical = next(c for c in cases if c['kind'] == 'canonical')
    if canonical.get('reset') != 42001:
        raise ValueError('Unapproved canonical reset')
    orchard = next(c for c in cases if c['kind'] == 'orchard')
    # First smoke uses a previously demonstrated case, not a new 1002 reproduction.
    if orchard.get('layout') != 1001 or orchard.get('reset') != 201001:
        raise ValueError('Unapproved smoke case; expected development1001/reset201001')
    for case in cases:
        if not isinstance(case.get('reset'), int) or isinstance(case.get('reset'), bool):
            raise ValueError('Each segment requires a preassigned integer reset')
        if case['kind'] == 'orchard':
            spec = (Path(root) / case['spec']).resolve()
            if not spec.is_relative_to(Path(root).resolve()):
                raise ValueError('Spec must remain inside approved validation root')
            if sha256(spec) != case['spec_sha256']:
                raise ValueError('Development spec hash mismatch')
    return cases


def timeout_reward(reward, gamma, terminal_value, *, terminated, truncated):
    """Bootstrap only a pure time limit, using pre-reset terminal critic state."""
    values = (reward, gamma, terminal_value)
    if not all(math.isfinite(x) for x in values):
        raise ValueError('Nonfinite reward/bootstrap')
    return reward + gamma * terminal_value if truncated and not terminated else reward


class FailureLedger:
    """Historical failures never reset; a new group needs explicit scoped approval."""
    def __init__(self, path, approval_reference, *, reviewed_continuation=False,
                 reviewed_guard_continuation=False):
        self.path = Path(path)
        if not approval_reference.strip():
            raise ValueError('Explicit smoke/failure-accounting approval reference required')
        if reviewed_continuation and reviewed_guard_continuation:
            raise ValueError('Choose one explicitly scoped continuation')
        if self.path.exists():
            if reviewed_guard_continuation:
                self.data=json.loads(self.path.read_text())
                if (self.data.get('schema')!='harvest_training_ledger_v1'
                        or self.data.get('status')!='aborted_for_inspection'
                        or self.data.get('smoke_failures')!=2
                        or self.data.get('transitions')!=0 or self.data.get('updates')!=0
                        or self.data.get('historical_1002_failures')!=3
                        or len(self.data.get('reviewed_continuations',[]))!=1
                        or self.data.get('guard_continuations')
                        or 'Existing trial process' not in self.data.get('infrastructure_failures',[''])[-1]):
                    raise ValueError('Guard continuation requires the reviewed two-failure pre-start history')
                self.data.setdefault('attempt_history',[]).append(json.loads(json.dumps(self.data)))
                self.data.setdefault('authorization_history',[]).append(
                    {'reference':approval_reference,'scope':'one tested concurrency-guard continuation'})
                self.data['guard_continuations']=[{'approval_reference':approval_reference,'failures_before':2}]
                self.data['status']='reviewed_guard_continuation_started'
                self.save()
                return
            if not reviewed_continuation:
                raise FileExistsError('Existing smoke group requires explicit reviewed continuation')
            self.data = json.loads(self.path.read_text())
            if (self.data.get('schema') != 'harvest_training_ledger_v1'
                    or self.data.get('status') != 'aborted_for_inspection'
                    or self.data.get('transitions') != 0 or self.data.get('updates') != 0
                    or self.data.get('smoke_failures') != 1
                    or self.data.get('reviewed_continuations')
                    or self.data.get('historical_1002_failures') != 3):
                raise ValueError('Continuation is limited to the reviewed, single preflight failure')
            self.data.setdefault('attempt_history', []).append(json.loads(json.dumps(self.data)))
            self.data.setdefault('authorization_history', []).extend([
                {'reference': self.data['approval_reference'], 'scope': 'original smoke'},
                {'reference': approval_reference, 'scope': 'one reviewed dependency/smoke continuation'}])
            self.data['reviewed_continuations'] = [{'approval_reference': approval_reference,
                                                   'failures_before': self.data['smoke_failures']}]
            self.data['status'] = 'reviewed_continuation_started'
            self.data['retry_authorized'] = False
            self.save()
            return
        if reviewed_continuation or reviewed_guard_continuation:
            raise ValueError('Cannot continue a missing historical ledger')
        self.data = {'schema': 'harvest_training_ledger_v1',
                     'approval_reference': approval_reference,
                     'historical_1002_failures': 3, 'smoke_failures': 0,
                     'episodes': [], 'segments': [], 'infrastructure_failures': [],
                     'updates': 0, 'transitions': 0, 'status': 'initialized'}
        self.save()

    def save(self):
        temp = self.path.with_suffix('.tmp')
        temp.write_text(json.dumps(self.data, indent=2) + '\n')
        temp.replace(self.path)

    def episode(self, *, outcome, full_task_success, steps):
        # Deliberate collection cutoffs are segments, never episodes or task successes.
        allowed = {'retained_extraction', 'full_task_success', 'task_failure', 'timeout'}
        if outcome not in allowed or full_task_success != (outcome == 'full_task_success'):
            raise ValueError('Inconsistent named outcome')
        self.data['episodes'].append({'outcome': outcome, 'full_task_success': full_task_success,
                                      'steps': steps})
        if outcome in {'task_failure', 'timeout'}:
            self.data['smoke_failures'] += 1
        self.save()

    def abort(self, message):
        self.data['infrastructure_failures'].append(str(message))
        self.data['smoke_failures'] += 1
        self.data['status'] = 'aborted_for_inspection'
        self.save()

    @property
    def must_pause(self):
        return self.data['smoke_failures'] >= 3
