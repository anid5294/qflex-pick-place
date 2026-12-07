"""Durable one-shot pilot accounting; no simulator or numerical dependencies.

Reserve before side effects. An interrupted reservation is never refunded and
the group never auto-resumes. Checkpoints are warm-start exports, not exact
process/optimizer/RNG resumes. A new output name cannot reopen the fixed group.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import time


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class PilotBudget:
    def __init__(self, transitions=65536, updates=512, wall_seconds=7200,
                 failures=200, horizon=128, window=4096, empty_windows=3):
        values = locals().copy(); values.pop('self')
        if any(type(v) is not int or v <= 0 for v in values.values()):
            raise ValueError('Budgets must be positive integers')
        if transitions % horizon or window % horizon:
            raise ValueError('Transition and diagnostic windows must divide into rollouts')
        self.__dict__.update(values)


class PilotStop(RuntimeError):
    pass


class PilotRun:
    def __init__(self, root, output, provenance, approval_reference, budget, clock=time.monotonic,
                 ledger_name='acquisition_pilot_group_20261028.json', prior_ledger=None,
                 stop_on_empty_windows=True, reviewed_prior_stop=False):
        if not approval_reference or not provenance:
            raise ValueError('Explicit authorization and provenance required')
        self.root, self.output = Path(root).resolve(), Path(output).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.output.is_relative_to(self.root):
            raise ValueError('Output must be under the fixed reviewed group root')
        if (not isinstance(ledger_name, str) or Path(ledger_name).name != ledger_name
                or not ledger_name.endswith('.json')):
            raise ValueError('Ledger name must be a simple JSON filename')
        if type(stop_on_empty_windows) is not bool:
            raise ValueError('stop_on_empty_windows must be boolean')
        self.path = self.root / ledger_name
        self.clock, self.started = clock, clock()
        prior = None
        if prior_ledger is not None:
            prior_path = Path(prior_ledger).resolve()
            if prior_path.parent != self.root or prior_path == self.path or not prior_path.is_file():
                raise ValueError('Continuation source must be a different ledger in the same group')
            prior = json.loads(prior_path.read_text())
            pending = prior.get('pending')
            allowed_prior_status = prior.get('status') == 'stopped_no_retry' or (
                reviewed_prior_stop and prior.get('status') == 'budget_complete_pending_review')
            allowed_stop_reasons = {
                'wall_time', 'shared_collection_deadline', 'collection_deadline',
                'task_failure_budget', 'dense_episode_start_budget',
                'reviewed_operator_stop', 'retained_extraction_for_harvest_review',
            }
            stop_reason = str(prior.get('stop_reason', '')).split(': ', 1)[-1]
            pending_step_ok = (reviewed_prior_stop and pending == 'step'
                and prior.get('status') == 'stopped_no_retry'
                and stop_reason in allowed_stop_reasons)
            if not allowed_prior_status or (pending is not None and not pending_step_ok):
                raise ValueError('Continuation source must be stopped with no pending operation, except an explicitly reviewed censored step')
            if reviewed_prior_stop and prior.get('infrastructure_failures', 0) != 0:
                raise ValueError('Reviewed continuation cannot inherit infrastructure failures')
            consumed = {key: prior.get(key) for key in ('transitions', 'reserved_transitions',
                'updates', 'reserved_updates', 'failures')}
            if any(type(v) is not int or v < 0 for v in consumed.values()):
                raise ValueError('Continuation source has invalid consumed totals')
            if consumed['reserved_transitions'] < consumed['transitions'] or consumed['reserved_updates'] < consumed['updates']:
                raise ValueError('Continuation source has inconsistent reservations')
            # For a continuation, supplied budgets are the additional allocation.
            # Convert once to aggregate caps so every existing guard remains cumulative.
            aggregate_transitions = consumed['reserved_transitions'] + budget.transitions
            if reviewed_prior_stop:
                aggregate_transitions = (aggregate_transitions // budget.horizon) * budget.horizon
            budget = PilotBudget(transitions=aggregate_transitions,
                updates=consumed['reserved_updates'] + budget.updates,
                wall_seconds=budget.wall_seconds, failures=consumed['failures'] + budget.failures,
                horizon=budget.horizon, window=budget.window, empty_windows=budget.empty_windows)
        self.budget = budget
        self.data = dict(schema='bounded_acquisition_pilot_v1', status='claimed',
            approval_reference=approval_reference, provenance=provenance,
            budget=vars(budget).copy(), output=str(self.output), transitions=prior['transitions'] if prior else 0,
            reserved_transitions=prior['reserved_transitions'] if prior else 0,
            updates=prior['updates'] if prior else 0, reserved_updates=prior['reserved_updates'] if prior else 0,
            failures=prior['failures'] if prior else 0,
            native_collision_failures=prior.get('native_collision_failures', 0) if prior else 0,
            infrastructure_failures=prior.get('infrastructure_failures', 0) if prior else 0, elapsed_seconds=0.,
            rollout_steps=0, episodes=[], windows=[], window_steps=0,
            window_grasp_events=0, window_retained_events=0, window_failures=0, empty_windows=0,
            checkpoints=[], pending=None, current_episode=None, exact_resume_supported=False,
            continuation=dict(source_ledger=str(prior_ledger), prior_totals={k: prior[k] for k in
                ('transitions', 'reserved_transitions', 'updates', 'reserved_updates', 'failures')},
                source_sha256=digest(prior_ledger), prior_provenance=prior.get('provenance'),
                prior_history={**{k: prior.get(k, []) for k in ('episodes', 'windows', 'checkpoints')},
                    'current_episode': prior.get('current_episode'), 'stop_reason': prior.get('stop_reason'),
                    'pending_operation': prior.get('pending'), 'discarded_rollout_steps': prior.get('rollout_steps', 0)},
                warm_start_only=True,
                fresh_optimizer_and_rng=True) if prior else None,
            stop_on_empty_windows=stop_on_empty_windows)
        # Claim before output creation; a failed output creation consumes the claim.
        with self.path.open('x') as f:
            json.dump(self.data, f, allow_nan=False); f.flush(); os.fsync(f.fileno())
        try:
            self.output.mkdir(parents=True, exist_ok=False)
        except BaseException as exc:
            self.abort(exc)
            raise

    def save(self):
        self.data['elapsed_seconds'] = max(self.data['elapsed_seconds'], self.clock()-self.started)
        temporary = self.path.with_suffix('.tmp')
        with temporary.open('w') as f:
            json.dump(self.data, f, indent=2, allow_nan=False)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(temporary, self.path)

    def guard(self):
        d, b = self.data, self.budget
        if self.clock()-self.started >= b.wall_seconds:
            raise PilotStop('wall_time')
        if d['failures'] >= b.failures:
            raise PilotStop('task_failure_budget')
        if d['stop_on_empty_windows'] and d['empty_windows'] >= b.empty_windows:
            raise PilotStop('empty_diagnostic_windows')

    def reserve_step(self):
        self.guard()
        d = self.data
        if d['pending'] is not None:
            raise RuntimeError('Unresolved prior operation')
        if d['reserved_transitions'] >= self.budget.transitions:
            raise PilotStop('transition_budget')
        d['reserved_transitions'] += 1
        d['pending'] = 'step'
        self.save()

    def finish_step(self, evidence):
        d = self.data
        if d['pending'] != 'step':
            raise RuntimeError('Unreserved transition')
        outcome = evidence['outcome']
        if outcome not in (None, 'task_failure', 'timeout', 'retained_extraction', 'full_task_success'):
            raise ValueError('Unknown training outcome')
        collision=evidence.get('native_collision',False)
        if type(collision) is not bool or (collision and (outcome!='task_failure'
                or evidence['sustained_grasp'] or evidence['retained_extraction'])):
            raise ValueError('Native collision must be a counted training failure without grasp/retention credit')
        for name in ('sustained_grasp', 'retained_extraction'):
            if type(evidence[name]) is not bool:
                raise ValueError('Physical event must be an explicit boolean')
        episode = evidence.get('episode_provenance')
        if d['provenance'].get('collection_protocol') and episode is None:
            raise ValueError('Episode provenance missing from v2 collection')
        if episode is not None:
            self.record_episode(episode, outcome)
        d['transitions'] += 1
        d['rollout_steps'] += 1
        d['window_steps'] += 1
        d['window_grasp_events'] += int(evidence['sustained_grasp'])
        d['window_retained_events'] += int(evidence['retained_extraction'])
        if outcome is not None:
            event=dict(transition=d['transitions'],outcome=outcome)
            if collision:event['failure_reason']='native_robot_contact'
            d['episodes'].append(event)
        if outcome in ('task_failure', 'timeout'):
            d['failures'] += 1
            d['window_failures'] += 1
            d['native_collision_failures']=d.get('native_collision_failures',0)+int(collision)
        if d['window_steps'] == self.budget.window:
            empty = not (d['window_grasp_events'] or d['window_retained_events'])
            d['empty_windows'] = d['empty_windows']+1 if empty else 0
            d['windows'].append(dict(end_transition=d['transitions'],
                grasp_events=d['window_grasp_events'], retained_events=d['window_retained_events'],
                failures=d['window_failures']))
            d['window_steps'] = d['window_grasp_events'] = d['window_retained_events'] = 0
            d['window_failures'] = 0
        d['pending'] = None
        self.save()
        self.guard()

    def record_episode(self, episode, outcome):
        """Catch hidden resets at optimizer boundaries; retain unfinished state."""
        index, step = episode.get('episode_index'), episode.get('episode_step')
        if (type(index) is not int or index < 0 or type(step) is not int or step < 1
                or type(episode.get('reset_seed')) is not int or not episode.get('case_id')
                or len(episode.get('initialization_contract_sha256', '')) != 64):
            raise ValueError('Invalid episode provenance')
        previous = self.data['current_episode']
        if previous is None:
            if index != 0 or step != 1:
                raise ValueError('First episode must start at index0 step1')
        elif index == previous['episode_index']:
            if (previous['ended'] or step != previous['episode_step']+1
                    or any(episode[k] != previous[k] for k in
                           ('case_id', 'reset_seed', 'initialization_contract_sha256'))):
                raise ValueError('Episode changed without terminal or step continuity')
        elif not previous['ended'] or index != previous['episode_index']+1 or step != 1:
            raise ValueError('Reset before terminal or episode index skipped')
        self.data['current_episode'] = dict(episode, ended=outcome is not None)

    def reserve_update(self):
        self.guard()
        d = self.data
        if d['pending'] is not None or d['rollout_steps'] != self.budget.horizon:
            raise RuntimeError('Incomplete rollout cannot update')
        if d['reserved_updates'] >= self.budget.updates:
            raise PilotStop('update_budget')
        d['reserved_updates'] += 1
        d['pending'] = 'update'
        self.save()

    def finish_update(self, metrics):
        if self.data['pending'] != 'update':
            raise RuntimeError('Unreserved optimizer update')
        if (not metrics or any(type(v) not in (int, float) or not math.isfinite(v) for v in metrics.values())
                or not 0 <= metrics.get('kl', float('inf')) <= .02):
            raise ValueError('Nonfinite metrics or invalid/excess KL; candidate rejected')
        self.data['updates'] += 1
        self.data['last_metrics'] = metrics
        self.data['rollout_steps'] = 0
        self.data['pending'] = None
        self.save()
        self.guard()

    def checkpoint(self, backend):
        d = self.data
        if d['pending'] or d['rollout_steps'] or not d['updates']:
            raise RuntimeError('Only completed update checkpoints are permitted')
        if d['checkpoints'] and d['checkpoints'][-1]['updates'] == d['updates']:
            return
        self.guard()
        path = self.output / f"candidate_u{d['updates']:06d}_t{d['transitions']:09d}.pt"
        metadata = dict(iter=d['updates'], updates=d['updates'], transitions=d['transitions'],
            reserved_transitions=d['reserved_transitions'], failures=d['failures'],
            elapsed_seconds=d['elapsed_seconds'], provenance=d['provenance'],
            initialization=('saved actor+critic checkpoint warm-start; fresh Adam3e-5'
                            if d.get('continuation') else 'original actor+critic warm-start; fresh Adam3e-5'),
            exact_resume_supported=False, normalizer_epsilon=.01, normalization='frozen',
            not_full_task_evaluation=True)
        metadata.update(metrics=dict(d['last_metrics']), metrics_source='completed_update_metrics',
                        current_episode=d['current_episode'])
        # Exclusive file creation belongs to the writer; mark intent before I/O.
        d['pending'] = dict(checkpoint=str(path)); self.save()
        if path.exists():
            raise FileExistsError(path)
        backend.checkpoint(path, metadata)
        checksum = digest(path)
        record = dict(path=str(path), sha256=checksum, **metadata)
        with path.with_suffix('.json').open('x') as f:
            json.dump(record, f, indent=2, allow_nan=False)
        d['checkpoints'].append(record)
        d['pending'] = None
        self.save()

    def abort(self, exc):
        self.data['status'] = 'stopped_no_retry'
        self.data['stop_reason'] = f'{type(exc).__name__}: {exc}'
        if not isinstance(exc, PilotStop):
            self.data['infrastructure_failures'] += 1
        self.save()


def run_pilot(run, backend, *, checkpoint_each_update=False):
    """Backend owns numerical storage and physical evidence, never loop budgets."""
    try:
        run.data['status'] = 'collecting'; run.save()
        while (run.data['reserved_transitions']+run.budget.horizon <= run.budget.transitions
               and run.data['reserved_updates'] < run.budget.updates):
            run.guard()
            backend.start_rollout(run.data['updates'])
            for step in range(run.budget.horizon):
                run.reserve_step()
                evidence = backend.collect_step(cutoff=step == run.budget.horizon-1)
                run.finish_step(evidence)
            run.reserve_update()
            metrics = backend.update()
            run.finish_update(metrics)
            if checkpoint_each_update or run.data['updates'] in (8, 16, 32, 64, 256, 512):
                run.checkpoint(backend)
        run.checkpoint(backend)
        run.data['status'] = 'budget_complete_pending_review'; run.save()
    except BaseException as exc:
        run.abort(exc)
        raise
    return run.data
