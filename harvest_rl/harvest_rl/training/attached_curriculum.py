"""Development only. Shared, training-only bank and a 2048-control transfer screen."""
import hashlib
import json
from pathlib import Path
import random

BANK_SHA = 'e87c0a4212078e20754ccb8936208b839abb2a82e47a59c68b36ae3f20366d6d'
# Fixed learner controls, never episode fractions. A = acquisition rehearsal,
# D = controlled detachment from unassisted formation, B = verified handoff.
BLOCKS = (('B',384),('A',128),('B',320),('A',64),('D',128),
          ('B',192),('A',64),('D',256),('B',128),('A',64),('D',320))
BUDGET = sum(n for _,n in BLOCKS)


def stream(rows, seed):
    """Shuffle within tree, fruit and entry, cycling each level independently."""
    rng = random.Random(seed)
    groups = {}
    for r in rows:
        groups.setdefault(r['tree'], {}).setdefault(r['fruit'], []).append(r)

    def cycle(items):
        batch = list(items)
        if not batch:
            raise ValueError('Empty training stratum')
        while True:
            rng.shuffle(batch)
            yield from batch

    trees = cycle(groups)
    fruits = {t:cycle(g) for t,g in groups.items()}
    entries = {(t,f):cycle(g) for t,d in groups.items() for f,g in d.items()}
    while True:
        t = next(trees)
        yield next(entries[t,next(fruits[t])])


class TransferScreen:
    """Pass the output of end_to_end_binding. No validation or test paths."""
    def __init__(self, binding, path):
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != BANK_SHA:
            raise ValueError('Unverified prefix bank')
        spec = binding['curriculum']
        formation = spec['pools']['formation']
        fit = {x['scenario']:x for x in formation}
        if set(fit).intersection(spec['reserved']):
            raise ValueError('Reserved start in fit pool')
        verified = []
        for e in json.loads(raw)['verified']:
            r = fit[e['scenario']]
            if (r['case_id'],r['fruit'],r['joints']) != (e['case_id'],e['target_id'],e['joint_override']):
                raise ValueError('Mismatched bank entry')
            verified.append(dict(r, entry=e))
        self.pools = {k:stream(verified if k=='B' else formation, binding['schedule_seed']+i)
                      for i,k in enumerate('BAD')}

    def request(self, used):
        if not 0 <= used < BUDGET:
            raise ValueError('Outside bounded development screen')
        end = 0
        for code,n in BLOCKS:
            end += n
            if used < end:
                r = next(self.pools[code])
                settings = dict(objective='acquisition_v1' if code=='A' else 'controlled_detach_v1',
                    reward_version='v4' if code=='A' else 'bridge_v6',
                    task_limit_controls=45 if code=='B' else 180,
                    collection_limit_controls=end-used, require_ungrasped=True,
                    attached_entry=r.get('entry'))
                return code, r, settings


def handoff(adapter, policy, env, obs, entry, target, reset_seed, reward_state):
    """Replay through the normal governor before taking any learner action."""
    import numpy as np
    if (target != entry['target_id'] or reset_seed != entry['seed']
            or len(entry['setup_only']) != entry['controls']):
        raise ValueError('Wrong handoff request')
    for j,delta in enumerate(entry['setup_only'],1):
        # warmup.sample only supplies the pre-governor raw command.
        class Setup:
            def sample(self):
                return np.asarray([delta], dtype=np.float32)
        env.step(policy.command(obs, warmup=Setup()))
        obs = adapter.action()
        state = env.get_state()
        sample = int(env.episode_length_buf[0])
        if (sample != j+1 or str(env.active_target_id) != target or obs is None
                or adapter.stopped or policy.unsafe_collision or not bool(state['apple_attached'][0])
                or bool(env.apple_external_force.any()) or adapter.task.detached_seen):
            raise RuntimeError('Unsafe or changed prefix')
        if j >= entry['controls']-5:
            e = adapter.last_decision.evidence
            if (e.sample != sample or e.target_id != target or e.physical_detachment_verified
                    or not reward_state(adapter)['grasp_contact']):
                raise RuntimeError('Unverified grasp in handoff')
    h = entry['handoff']
    if float(env.stem_break_force[0]) != h['strength'] or sample != h['sample']:
        raise RuntimeError('Changed stem or timing')
    for key in ('ctrl_joint_pos','ctrl_joint_vel','ctrl_joint_target','apple_pos','apple_quat',
                'apple_lin_vel','apple_ang_vel','stem_tension','stem_twist','finger_contact_force'):
        if state[key][0].detach().cpu().tolist() != h[key]:
            raise RuntimeError('Changed physical handoff: '+key)
    return obs


def seal_rollout_cut(learner):
    """Stop GAE at a reset within a PPO rollout. Keep the actual successor value."""
    if getattr(learner,'algorithm_name',None) != 'ppo' or not learner.rollout_rows:
        return
    import torch
    storage = learner.alg.storage
    i = learner.rollout_rows - 1
    if storage.dones[i].any():
        raise ValueError('Terminal marked as cutoff')
    with torch.no_grad():
        v = learner.policy.evaluate(learner._next_observation)
        if not torch.isfinite(v).all():
            raise ValueError('Invalid bootstrap')
        storage.rewards[i].add_(learner.config['gamma'] * v.reshape_as(storage.rewards[i]))
        storage.dones[i].fill_(1)


def collect_screen_episode(screen, used, learner, open_training_handle, trace, after_step):
    """Common development hook. Caller owns native locks and optimizer cadence.

    open_training_handle(row) must be a context manager yielding (handle,review,asset)
    initialized at the requested screened training scenario and joint override.
    """
    from .qflex_full_task import collect_episode
    if learner.config['obs_dim'] != 88 or learner.config['gamma'] != .999:
        raise ValueError('Require objective labels and shared discount')
    code, row, settings = screen.request(used)
    with open_training_handle({k:v for k,v in row.items() if k != 'entry'}) as (handle,review,asset):
        if str(review['evaluation_target']) != row['fruit']:
            raise ValueError('Changed target')
        result = collect_episode(handle, learner, review, asset, trace,
                                 after_step=after_step, **settings)
    if result["administrative_cutoff"]:
        seal_rollout_cut(learner)
    return dict(result, start=used, stage=code, case_id=row['case_id'],
                scenario_id=row['scenario'], tree=row['tree'])


def transfer_gate(rows):
    """Development futility rule only. A pass permits unassisted probes, never scaling."""
    t = 0
    for r in rows:
        if r['start'] != t or r['controls'] <= 0:
            raise ValueError('Incomplete training accounting')
        t += r['controls']
    if t not in (1024, BUDGET):
        raise ValueError('Check only at fixed rollout boundaries')
    wins = [r for r in rows if r.get('controlled_detachment') and
            not r['physical_failure'] and not r['unsafe_collision']]
    if not wins:
        return 'stop_no_controlled_break'
    if t == 1024:
        return 'continue_to_2048'
    if len({r['tree'] for r in wins}) < 2 or not any(r['stage']=='D' for r in wins):
        return 'stop_insufficient_transfer'
    return 'probe_reserved_formation'


def run_screen(screen, learner, open_training_handle, output, after_step):
    """Run only inside an authorized simulator session. No automatic promotion."""
    output = Path(output)
    output.mkdir()
    rows = []
    used = setup = 0
    decision = 'stop_requested'
    while used < BUDGET and not (output/'STOP_REQUESTED').exists():
        # Bound setup replay separately even if all episodes end immediately.
        if setup + 30 > BUDGET:
            decision = 'stop_setup_budget'
            break
        r = collect_screen_episode(screen, used, learner, open_training_handle,
                                   output/f'episode{len(rows):04d}.jsonl', after_step)
        rows.append(r)
        used += r['controls']
        setup += r.get('setup_controls',0)
        with (output/'episodes.jsonl').open('a') as f:
            print(json.dumps(r,allow_nan=False),file=f)
        if used in (1024,BUDGET):
            gate = transfer_gate(rows)
            if gate != 'continue_to_2048':
                decision = gate
                break
    result = dict(decision=decision, learner_controls=used, setup_controls=setup,
                  bank_sha256=BANK_SHA, episodes=len(rows), scope='development_only')
    (output/'RESULT.json').write_text(json.dumps(result,indent=2))
    return result
