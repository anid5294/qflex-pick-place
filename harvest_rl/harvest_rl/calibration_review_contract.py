"""Pure one-continuation accounting for the already stopped sensor diagnostic.

No simulator imports or authorization creation. Exact failed bytes are preserved
in the SAME group's cumulative ledger. Attempt3 is a separately reviewed,
hash-pinned fixture correction, never an implicit retry or new output budget.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
from pathlib import Path
import tempfile

FAILED_LEDGER_SHA256 = 'cefa58ed7fb66350c14970c77118e434eff32f9638b61d541f16c6fc4c6ce4fd'
FAILED_ATTEMPT2_SHA256 = '7ae5b4e87d1873edd9418e17e9e9af5b1fa3d7562314cd97ed5b54f5af855b41'
CHANNELS = ('coarse', 'fine', 'thumb', 'middle', 'index', 'basket')


def sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def atomic_json(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.'+path.name+'.write.', delete=False) as stream:
        stream.write(json.dumps(data, indent=2, allow_nan=False)+'\n')
        temporary = Path(stream.name)
    temporary.replace(path)


def current_attempt(ledger):
    return ledger.get('current_attempt', {}) if ledger.get('schema') in ('contact_filter_calibration_v2', 'contact_filter_calibration_v3') else ledger


def assembled(ledger):
    """Keep cumulative totals and current-attempt result distinct."""
    if ledger.get('schema') in ('contact_filter_calibration_v2', 'contact_filter_calibration_v3'):
        active = ledger['current_attempt']
        prior = ledger['attempt_history'][0]['ledger']
        ledger['attempts'] = 3 if ledger['schema'] == 'contact_filter_calibration_v3' else 2
        ledger['failures'] = prior['failures']+active['failures']
        ledger['status'] = active['status']
        for key in ('physics_steps', 'task_transitions', 'ppo_updates'):
            ledger[key] = prior[key]+active[key]
    return ledger


def _attempt_errors(attempt, schema, attempt_field, attempt_value):
    errors = []
    expected = dict(schema=schema, status='calibration_complete_pending_review', failures=0,
                    physics_steps=180, task_transitions=0, ppo_updates=0)
    expected[attempt_field] = attempt_value
    for key, value in expected.items():
        if type(attempt.get(key)) is not type(value) or attempt.get(key) != value:
            errors.append(f'current {key} must equal {value!r}')
    if attempt.get('error'):
        errors.append('current attempt contains an error')
    results = attempt.get('results')
    if not isinstance(results, list) or len(results) != len(CHANNELS):
        errors.append('exactly six current channel results required')
    elif (any(not isinstance(r, dict) for r in results)
          or [r.get('channel') for r in results] != list(CHANNELS)
          or not all(r.get('passed') is True for r in results)):
        errors.append('all six ordered current channels must explicitly pass')
    return errors


def result_errors(ledger):
    """Read-only v1/v2 acceptance. Prior failure1 remains even after a v2 pass."""
    if not isinstance(ledger, dict):
        return ['ledger must be a JSON object']
    if ledger.get('schema') == 'contact_filter_calibration_v1':
        return _attempt_errors(ledger, 'contact_filter_calibration_v1', 'attempts', 1)
    if ledger.get('schema') == 'contact_filter_calibration_v3':
        return _fixture_correction_errors(ledger)
    if ledger.get('schema') != 'contact_filter_calibration_v2':
        return ['unsupported calibration result schema']
    errors = []
    try:
        history = ledger['attempt_history']
        if not isinstance(history, list) or len(history) != 1:
            raise ValueError('exactly one preserved prior attempt required')
        old = history[0]
        raw = base64.b64decode(old['ledger_bytes_base64'], validate=True)
        if (type(old['attempt']) is not int or old['attempt'] != 1 or old['ledger_sha256'] != FAILED_LEDGER_SHA256
                or sha256_bytes(raw) != FAILED_LEDGER_SHA256 or json.loads(raw) != old['ledger']):
            raise ValueError('original failed ledger bytes/hash/history changed')
        previous = old['ledger']
        if (previous['schema'] != 'contact_filter_calibration_v1'
                or previous['status'] != 'failed_stop_no_retry' or previous['attempts'] != 1
                or previous['failures'] != 1 or previous['physics_steps'] != 0):
            raise ValueError('wrong reviewed prior failed attempt')
        active = ledger['current_attempt']
        errors.extend(_attempt_errors(active, 'contact_filter_calibration_attempt_v2', 'attempt', 2))
        authorizations = ledger['authorization_history']
        if (len(authorizations) != 2 or authorizations[0]['reference'] != previous['approval_reference']
                or authorizations[0].get('scope') != 'original one-attempt calibration'
                or authorizations[1]['reference'] != active['approval_reference']
                or authorizations[1].get('scope') != 'exactly one reviewed continuation'
                or not active['approval_reference'].strip()
                or active['approval_reference'] == previous['approval_reference']
                or authorizations[1]['expected_failed_ledger_sha256'] != FAILED_LEDGER_SHA256):
            raise ValueError('missing distinct reviewed continuation authorization/history')
        if (type(ledger.get('continuations_consumed')) is not int or ledger.get('continuations_consumed') != 1
                or type(ledger.get('attempts')) is not int or ledger.get('attempts') != 2):
            raise ValueError('exactly two cumulative attempts/one continuation required')
        if type(ledger.get('failures')) is not int or ledger['failures'] != previous['failures']+active['failures']:
            raise ValueError('cumulative failures must preserve the first failed attempt')
        if ledger.get('status') != active.get('status'):
            raise ValueError('cumulative/current status disagreement')
        for key in ('physics_steps', 'task_transitions', 'ppo_updates'):
            if type(ledger.get(key)) is not int or ledger[key] != previous[key]+active[key]:
                raise ValueError('cumulative/current work-count disagreement')
        for key in ('old_smoke_sha256', 'parent_failures', 'parent_stopped_group'):
            if ledger.get(key) != previous.get(key):
                raise ValueError('stopped smoke parent identity/history changed')
        if ledger.get('error'):
            raise ValueError('cumulative ledger contains an error')
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        errors.append('invalid cumulative continuation ledger: '+str(exc))
    return errors


def _fixture_correction_errors(ledger):
    """Exactly attempt3 atop the exact reviewed two-failure cumulative record."""
    errors = []
    try:
        history = ledger['attempt_history']
        if not isinstance(history, list) or len(history) != 1:
            raise ValueError('one complete preserved attempt2 cumulative ledger required')
        old = history[0]
        raw = base64.b64decode(old['ledger_bytes_base64'], validate=True)
        if (type(old.get('through_attempt')) is not int or old['through_attempt'] != 2
                or old['ledger_sha256'] != FAILED_ATTEMPT2_SHA256
                or sha256_bytes(raw) != FAILED_ATTEMPT2_SHA256 or json.loads(raw) != old['ledger']):
            raise ValueError('reviewed attempt2 bytes/hash/history changed')
        previous = old['ledger']
        active = ledger['current_attempt']
        errors.extend(_attempt_errors(active, 'contact_filter_calibration_attempt_v3', 'attempt', 3))
        auth = ledger['authorization_history']
        reference = active['approval_reference']
        if (auth[:-1] != previous['authorization_history'] or len(auth) != 3
                or not isinstance(reference, str) or not reference.strip()
                or reference in [a['reference'] for a in auth[:-1]]
                or auth[-1] != dict(reference=reference, scope='one cap-up fixture-correction attempt3',
                                   expected_failed_ledger_sha256=FAILED_ATTEMPT2_SHA256)):
            raise ValueError('distinct fixture-correction approval and full history required')
        for key, value in [('attempts', 3), ('continuations_consumed', 2)]:
            if type(ledger.get(key)) is not int or ledger[key] != value:
                raise ValueError('exactly three attempts/two consumed continuations required')
        for key in ('failures', 'physics_steps', 'task_transitions', 'ppo_updates'):
            if type(ledger.get(key)) is not int or ledger[key] != previous[key]+active[key]:
                raise ValueError('cumulative counts must preserve both prior attempts')
        for key in ('old_smoke_sha256', 'parent_failures', 'parent_stopped_group'):
            if ledger.get(key) != previous.get(key):
                raise ValueError('stopped parent identity/history changed')
        if ledger.get('status') != active.get('status') or ledger.get('error'):
            raise ValueError('invalid cumulative status/error')
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        errors.append('invalid fixture-correction ledger: '+str(exc))
    return errors


class ReviewedCalibrationRun:
    """One existing group path, with an exclusive continuation claim sidecar."""
    def __init__(self, group, parent, output, approval_reference, *, reviewed_continuation=False,
                 expected_failed_sha256=None, reviewed_fixture_correction=False):
        self.group, self.parent, self.output = map(Path, (group, parent, output))
        if not isinstance(approval_reference, str) or not approval_reference.strip():
            raise ValueError('Explicit calibration authorization reference required')
        if self.output.exists():
            raise FileExistsError('Calibration output already exists; no overwrite or retry')
        parent_raw = self.parent.read_bytes()
        if json.loads(parent_raw).get('smoke_failures') != 3:
            raise ValueError('Preserve stopped smoke3/3 before any calibration')
        self.parent_bytes = parent_raw
        if reviewed_fixture_correction:
            if not reviewed_continuation or expected_failed_sha256 != FAILED_ATTEMPT2_SHA256:
                raise ValueError('Attempt3 requires explicit fixture-correction review and exact failed hash')
            raw = self.group.read_bytes()
            if sha256_bytes(raw) != FAILED_ATTEMPT2_SHA256:
                raise ValueError('Attempt2 ledger differs from reviewed failure; stop')
            old = json.loads(raw)
            if old['old_smoke_sha256'] != sha256_bytes(parent_raw):
                raise ValueError('Stopped parent changed since attempt2')
            if approval_reference in [a['reference'] for a in old['authorization_history']]:
                raise ValueError('Prior approval cannot authorize fixture-correction attempt3')
            prior_claim = self.group.with_name(self.group.name+'.continuation2.claim')
            if json.loads(prior_claim.read_text()) != dict(
                    approval_reference=old['current_attempt']['approval_reference'],
                    expected_failed_ledger_sha256=FAILED_LEDGER_SHA256):
                raise ValueError('Original consumed attempt2 claim must remain intact')
            claim = self.group.with_name(self.group.name+'.continuation3.claim')
            with claim.open('x') as stream:
                json.dump(dict(approval_reference=approval_reference,
                               expected_failed_ledger_sha256=FAILED_ATTEMPT2_SHA256), stream)
            if self.group.read_bytes() != raw:
                raise ValueError('Calibration group changed during attempt3 claim')
            active = dict(schema='contact_filter_calibration_attempt_v3', attempt=3,
                approval_reference=approval_reference, failures=0, status='started',
                physics_steps=0, task_transitions=0, ppo_updates=0)
            self.data = dict(schema='contact_filter_calibration_v3', continuations_consumed=2,
                parent_stopped_group=old['parent_stopped_group'], parent_failures=3,
                old_smoke_sha256=old['old_smoke_sha256'],
                attempt_history=[dict(through_attempt=2, ledger_sha256=FAILED_ATTEMPT2_SHA256,
                    ledger_bytes_base64=base64.b64encode(raw).decode('ascii'), ledger=copy.deepcopy(old))],
                authorization_history=copy.deepcopy(old['authorization_history'])+[
                    dict(reference=approval_reference, scope='one cap-up fixture-correction attempt3',
                         expected_failed_ledger_sha256=FAILED_ATTEMPT2_SHA256)], current_attempt=active)
            atomic_json(self.group, assembled(self.data))
        elif not reviewed_continuation:
            if expected_failed_sha256 is not None:
                raise ValueError('Expected failed hash only belongs to an explicit continuation')
            data = dict(schema='contact_filter_calibration_v1', approval_reference=approval_reference,
                attempts=1, failures=0, status='started', physics_steps=0, task_transitions=0, ppo_updates=0,
                parent_stopped_group=str(self.parent), parent_failures=3, old_smoke_sha256=sha256_bytes(parent_raw))
            with self.group.open('x') as stream:
                json.dump(data, stream, indent=2)
            self.data = data
        else:
            if expected_failed_sha256 != FAILED_LEDGER_SHA256:
                raise ValueError('Continuation must name the exact reviewed failed-ledger SHA256')
            raw = self.group.read_bytes()
            if sha256_bytes(raw) != FAILED_LEDGER_SHA256:
                raise ValueError('Existing calibration differs from the reviewed failed attempt; stop')
            old = json.loads(raw)
            if old.get('old_smoke_sha256') != sha256_bytes(parent_raw):
                raise ValueError('Stopped smoke parent bytes changed since attempt1')
            if approval_reference == old.get('approval_reference'):
                raise ValueError('Original approval cannot authorize another calibration')
            # A singleton claim is scoped to the SAME fixed group, not the output
            # name. A crash after this claim requires review, never another retry.
            claim = self.group.with_name(self.group.name+'.continuation2.claim')
            with claim.open('x') as stream:
                json.dump(dict(approval_reference=approval_reference, expected_failed_ledger_sha256=FAILED_LEDGER_SHA256), stream)
            if self.group.read_bytes() != raw:
                raise ValueError('Calibration group changed while claiming continuation')
            active = dict(schema='contact_filter_calibration_attempt_v2', attempt=2,
                approval_reference=approval_reference, failures=0, status='started', physics_steps=0,
                task_transitions=0, ppo_updates=0)
            self.data = dict(schema='contact_filter_calibration_v2', attempts=2, failures=1,
                continuations_consumed=1, status='started', physics_steps=0, task_transitions=0, ppo_updates=0,
                parent_stopped_group=old['parent_stopped_group'], parent_failures=3,
                old_smoke_sha256=old['old_smoke_sha256'],
                attempt_history=[dict(attempt=1, ledger_sha256=FAILED_LEDGER_SHA256,
                    ledger_bytes_base64=base64.b64encode(raw).decode('ascii'), ledger=copy.deepcopy(old))],
                authorization_history=[dict(reference=old['approval_reference'], scope='original one-attempt calibration'),
                    dict(reference=approval_reference, scope='exactly one reviewed continuation',
                         expected_failed_ledger_sha256=FAILED_LEDGER_SHA256)], current_attempt=active)
            atomic_json(self.group, assembled(self.data))
        self.output.mkdir(parents=True, exist_ok=False)

    @property
    def attempt(self):
        return current_attempt(self.data)

    def snapshot(self):
        return assembled(self.data)

    def save(self):
        atomic_json(self.group, self.snapshot())

    def finish(self):
        if self.parent.read_bytes() != self.parent_bytes:
            self.attempt.update(status='failed_stop_no_retry', failures=1,
                                error='Stopped smoke ledger changed outside this diagnostic')
        self.save()
        atomic_json(self.output/'ledger.json', self.data)


def record_checker_failure(group, output, errors, process_exit, *, expected_attempt=2):
    """Additive wrapper review, including hard-kill/incomplete driver results."""
    group, output = Path(group), Path(output)
    data = json.loads(group.read_text())
    if (expected_attempt not in (2, 3) or data.get('schema') != f'contact_filter_calibration_v{expected_attempt}'
            or data.get('current_attempt',{}).get('attempt') != expected_attempt):
        raise ValueError('Checker review can update only its explicitly expected cumulative current attempt')
    output.mkdir(parents=True, exist_ok=True)
    snapshot = output/'ledger_before_checker_review.json'
    if not snapshot.exists():
        snapshot.write_bytes(group.read_bytes())
    active = current_attempt(data)
    active.update(status='failed_stop_no_retry', failures=1)
    review = dict(process_exit=process_exit, errors=list(errors))
    active.setdefault('checker_review', review)
    active.setdefault('checker_reviews', []).append(review)
    atomic_json(group, assembled(data))
    atomic_json(output/'ledger_after_checker_review.json', data)
