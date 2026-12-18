"""Development-only replay of train-only acquisition prefixes. Never updates a policy."""
import fcntl
import gzip
import json
import math
from pathlib import Path
import time

HOLD = 5
MAX_PREFIX = 25
SOURCE = 'f1a482b17f905302c1fcf634210ac861a63d65b8bc2abeec91b5f6fe966c616a'


def candidates(root):
    """One short, low apple-speed acquisition per training target, chosen before replay."""
    import hashlib
    raw = (root / 'RESULT.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError('Changed seed-0 source')
    result = json.loads(raw)
    assert result['algorithm']=='ppo' and result['mode']=='cold'
    selected = {}
    for i, e in enumerate(result['episodes']):
        if not e['acquisition_success'] or e['controls'] > MAX_PREFIX:
            continue
        assert e['objective']=='acquisition_v1' and e['curriculum_stage']=='formation'
        assert e['stop_reason']=='verified_attached_grasp' and not e['physical_failure']
        with gzip.open(root/f'episode{i:04d}_ppo.jsonl.gz') as stream:
            rows=list(map(json.loads,stream))
        assert len(rows)==e['controls'] and rows[-1]['acquisition_success']
        obs=rows[-1]['next_observation'][0]
        assert len(obs)==86 and obs[64]==1 and rows[-1]['verified_stage']['grasp_contact']
        score=(math.hypot(*obs[61:64]),len(rows),i)
        key=e['target_id']
        if key not in selected or score < selected[key][0]:
            selected[key]=(score,e,rows)
    assert len(selected)==6
    return [selected[k] for k in sorted(selected)]


def replay(handle, review, asset, rows):
    import numpy as np
    import torch
    from harvest_rl.training.qflex_full_task import make_native_adapter, reward_state

    class Source:
        # Use the existing deferred PPO command path, without any learner.
        algorithm_name='ppo'
        config={'obs_dim':86}
        def act(self, obs, *, deterministic):
            return self.command.copy()

    actor=Source()
    adapter,policy,cycle=make_native_adapter(handle,actor,review,asset,deterministic=False)
    env=handle.env
    target=str(review['evaluation_target'])
    obs=adapter.action()
    assert obs is not None and not adapter.stopped and policy.defer_action
    result=[]
    controls=len(rows)
    for j in range(controls+HOLD):
        r=rows[j] if j<controls else None
        before=obs['policy'].detach().cpu().numpy()
        if r and not np.allclose(before,r['observation'],atol=1e-5,rtol=0):
            return result,'source_observation_mismatch'
        actor.command=np.asarray(r['raw_action'] if r else [[0.]*14],dtype=np.float32)
        cmd=policy.command(obs)
        if r and not np.allclose(policy.last_executed,r['executed_action'],rtol=0,atol=1e-6):
            return result,'source_command_mismatch'
        env.step(cmd)
        obs=adapter.action()
        state=env.get_state()
        sample=int(env.episode_length_buf[0])
        assert sample==j+2 and str(env.active_target_id)==target
        assert not torch.count_nonzero(env.apple_external_force).item()
        e=adapter.last_decision.evidence if adapter.last_decision else None
        verified=bool(not adapter.stopped and e and e.sample==sample and e.target_id==target
                      and reward_state(adapter)['grasp_contact'] and not e.physical_detachment_verified
                      and not adapter.task.detached_seen and state['apple_attached'][0])
        frame=dict(step=j+1,attached=bool(state['apple_attached'][0]),verified=verified,
                   sample=sample,unsafe=bool(policy.unsafe_collision),stopped=bool(adapter.stopped),
                   strength=float(env.stem_break_force[0]))
        for k in ('ctrl_joint_pos','ctrl_joint_vel','ctrl_joint_target','apple_pos','apple_quat',
                  'apple_lin_vel','apple_ang_vel','stem_tension','stem_twist','finger_contact_force'):
            frame[k]=state[k][0].detach().cpu().tolist()
        result.append(frame)
        if adapter.stopped or obs is None or frame['unsafe']:
            return result,'native_stop'
        if not frame['attached']:
            return result,'detached'
        if j+1>=controls and not verified:
            return result,'lost_opposition'
        if r and not np.allclose(obs['policy'].detach().cpu().numpy(),r['next_observation'],rtol=0,atol=1e-5):
            return result,'source_successor_mismatch'
    return result,'passed'


def check(root, manifest, out):
    import torch
    from train_qflex_full_task import ROOT, verify_native_case
    from grasp_curriculum import end_to_end_binding
    from qflex_reset_variation import load_bank,resolve_inputs
    from prepare_cases import verify_curriculum_relocation
    from isaaclab.app import AppLauncher
    from harvest_rl.training.dense_acquisition_env import open_dense_episode
    bank=load_bank(manifest)
    verify_curriculum_relocation(manifest,bank)
    spec=dict(schedule_seed=1000,episode_budget=10)
    end_to_end_binding(spec,manifest,bank,ROOT/'configs/harvest_training/end_to_end_v1')
    fit={x['scenario']:x for x in spec['curriculum']['pools']['formation']}
    train={x['case_id']:x for x in manifest['cases'] if x['split']=='train'}
    jobs=candidates(root)
    torch.set_num_threads(1)
    app=AppLauncher(headless=True,device='cpu',enable_cameras=False,
        kit_args=f"--portable-root {out}/kit --/log/file={out}/kit.log").app
    report=[]
    passed=[]
    try:
        for (speed,n,i),ep,rows in jobs:
            cid,sid=ep['case_id'],ep['scenario_id']
            case=train[cid]
            verify_native_case(case)
            assert sid not in spec['curriculum']['reserved'] and fit[sid]['case_id']==cid
            scenario=next(x for x in bank['cases'][cid] if x['scenario_id']==sid)
            request=json.loads((root/f'episode{i:04d}_request.json').read_text())
            assert request['joint_override']==fit[sid]['joints'] and request['scenario']['scenario_id']==sid
            for trial in range(2):
                review,asset,seed=resolve_inputs(case,scenario)
                assert seed==request['reset_seed'] and str(review['evaluation_target'])==ep['target_id']
                review['initial_case']['joint_positions'].update(fit[sid]['joints'])
                start=time.monotonic()
                handle=open_dense_episode(review,asset,out,len(report),case['admission']['receipt_sha256'],
                          initial_case=review['initial_case'],reset_seed=seed,max_task_seconds=30.)
                try:
                    t=time.monotonic()
                    frames,status=replay(handle,review,asset,rows)
                    elapsed=time.monotonic()-t
                finally:
                    handle.close()
                record=dict(source_episode=i,scenario=sid,target=ep['target_id'],prefix=n,
                    trial=trial,source_speed=speed,status=status,setup_seconds=t-start,
                    replay_seconds=elapsed,frames=frames)
                report.append(record)
                with (out/'trials.jsonl').open('a') as f:
                    print(json.dumps(record,allow_nan=False),file=f)
                print('trial',i,trial,status,len(frames),flush=True)
                if status!='passed':
                    break
                if trial and frames==report[-2]['frames']:
                    passed.append(dict(case_id=cid,scenario=sid,seed=seed,source_episode=i,
                                       joint_override=fit[sid]['joints'],controls=n+HOLD,
                                       setup_only=[r['raw_action'][0] for r in rows]+[[0.]*14]*HOLD,
                                       handoff=frames[-1]))
        receipt=dict(schema='experimental_attached_prefix_v1',source=SOURCE,training_updates=0,
                     trials=len(report),targets=len(jobs),neutral_controls=HOLD,verified=passed)
        (out/'RESULT.json').write_text(json.dumps(receipt,indent=2,allow_nan=False))
    finally:
        app.close()


if __name__=='__main__':
    import sys
    from train_qflex_full_task import ROOT
    from qflex_comparison import load_manifest
    from harvest_rl.dense_runtime_review import competing_trials
    src,mp,out=map(lambda p:Path(p).resolve(),sys.argv[1:])
    manifest=load_manifest(mp)
    lock=Path(manifest['runtime_lock_path']).resolve()
    assert ROOT.parent in lock.parents and ROOT.parent in out.parents
    with lock.open('r') as claim:
        fcntl.flock(claim,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if competing_trials(): raise RuntimeError('Competing simulator')
        out.mkdir()
        check(src,manifest,out)
