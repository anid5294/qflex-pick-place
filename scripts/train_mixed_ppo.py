"""One locked seed-0 PPO job. Three synchronized tree collectors and a CPU learner."""
import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import time
import traceback

import train_vector_ppo as base

LANES, HORIZON = 32, 32
SOURCE = 'afbc8107208c0e7c4df2cd32d5fa1ae34c6e2d321f4e161a59ad21058f509fb6'


def schedule(pool, windows):
    # Equal time per tree. Rotate fruits and passing variants within each tree.
    trees = sorted({r['tree'] for r in pool})
    if len(trees)!=3 or len({(r['tree'],r['fruit']) for r in pool})!=6:
        raise ValueError('Need six fit targets across three training trees')
    columns = [base.balanced([r for r in pool if r['tree']==tree],1000+i,windows)
               for i,tree in enumerate(trees)]
    return [list(block) for block in zip(*columns)]


def overlay():
    import harvest_rl
    directory = Path(__file__).resolve().parent
    if directory != base.ROOT/'scripts':
        harvest_rl.__path__.insert(0,str(directory))
        import harvest_rl.training as training
        training.__path__ = [str(directory), *training.__path__]


def exchange(pipe, value):
    pipe.send_bytes(pickle.dumps(value, protocol=5))


def receive(pipe):
    if not pipe.poll(240):
        raise TimeoutError('Scene synchronization timeout')
    msg = pickle.loads(pipe.recv_bytes())
    if isinstance(msg,str) and msg.startswith('ERROR'):
        raise RuntimeError(msg)
    return msg


def worker(pipe, root, config, rank):
    for key in ('HOME','TMPDIR','XDG_RUNTIME_DIR','XDG_CACHE_HOME','XDG_CONFIG_HOME',
                'XDG_DATA_HOME','CUDA_CACHE_PATH'):
        path = root/key
        path.mkdir(mode=0o700,parents=True)
        os.environ[key] = str(path)
    import torch
    torch.set_num_threads(1)
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True,device='cuda:0',enable_cameras=False,
                      kit_args=f'--portable-root {root}/kit --/log/file={root}/kit.log').app
    try:
        overlay()
        from harvest_rl.training.full_task_ppo import FullTaskPPO
        from harvest_rl.training.vector_ppo import ContinuousRollout
        from harvest_rl.training.mixed_ppo import sample_scene
        replica = FullTaskPPO(**config)
        replica._rng = torch.Generator().manual_seed(6144+rank).get_state()
        exchange(pipe,'ready')
        replica._rng = receive(pipe)
        while True:
            job = receive(pipe)
            if job is None:
                break
            args,tree,count,state = job
            if count==0:
                replica.policy.load_state_dict(state)
                result = base.measure(*args,2,replica,True,True,False,1,HORIZON,False)
                exchange(pipe,result)
                continue
            def rollout(env):
                stream = ContinuousRollout(env,replica,HORIZON,detach=True,interleave=True)
                if state is not None:
                    from harvest_rl.training.detached_curriculum import DetachedStarts
                    DetachedStarts(env,*state).install(stream)
                for _ in range(count):
                    version,weights = receive(pipe)
                    replica.policy.load_state_dict(weights)
                    exchange(pipe,sample_scene(replica,stream,version,tree))
            base.measure(*args,LANES,replica,False,True,False,count,HORIZON,True,collector=rollout)
            exchange(pipe,replica._rng)
    except Exception:
        exchange(pipe,'ERROR '+traceback.format_exc())
        raise
    finally:
        app.close()


def setup(manifest, *, detached=False):
    bank = base.load_bank(manifest)
    base.verify_curriculum_relocation(manifest, bank)
    spec = dict(schedule_seed=1000,episode_budget=10)
    base.end_to_end_binding(spec,manifest,bank,base.ROOT/'configs/harvest_training/end_to_end_v1')
    curriculum = spec['curriculum']
    def resolve(row):
        sid = row['scenario']
        if sid in curriculum['reserved']:
            raise ValueError('Reserved start')
        case = next(c for c in manifest['cases'] if c['split']=='train' and c['case_id']==row['case_id'])
        base.verify_native_case(case)
        sc = next(s for s in bank['cases'][row['case_id']] if s['scenario_id']==sid)
        review,asset,seed = base.resolve_inputs(case,sc)
        if str(review['evaluation_target'])!=str(row['fruit']):
            raise ValueError('Target mismatch')
        review['initial_case']['joint_positions'].update(row['joints'])
        return review,asset,seed,case['admission']['receipt_sha256']
    pool = curriculum['pools']['formation']
    if detached:
        from harvest_rl.training.detached_curriculum import panel
        pool = panel(pool,curriculum['reserved'])
    return pool,resolve


def run(args,manifest,out,workers):
    import torch
    torch.set_num_threads(1)
    overlay()
    from harvest_rl.training.full_task_ppo import FullTaskPPO
    from harvest_rl.training.vector_ppo import ContinuousRollout
    from harvest_rl.training.mixed_ppo import mixed_update
    from types import SimpleNamespace
    pool,resolve = setup(manifest,detached=bool(args.detached_bank))
    scenes = None
    if args.detached_bank:
        from harvest_rl.training.detached_curriculum import identity, load_bank
        scenes = load_bank(args.detached_bank,args.bank_sha256,pool)
        for row in pool:
            resolve(row)
    windows = 1 if args.smoke else 16
    length = 2 if args.smoke else 10
    plan = schedule(pool,windows)
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()!=SOURCE:
        raise ValueError('Unmatched acquisition policy')
    source = FullTaskPPO.load(args.checkpoint)
    if source.config!=base.frozen_ppo_config(0) or (source.transitions,source.updates)!=(6144,24):
        raise ValueError('Invalid acquisition checkpoint')
    config = dict(source.config, obs_dim=121, learning_rate=.0001,epochs=2)
    learner = FullTaskPPO(**config)
    learner.inherit_acquisition(source)
    learner._rng = torch.Generator().manual_seed(9000).get_state()
    offset = 0
    elapsed = 0.
    seeds = [torch.Generator().manual_seed(6144+i).get_state() for i in range(3)]
    if args.resume:
        prev = args.resume.resolve()
        if base.ROOT.parent not in prev.parents or args.smoke:
            raise ValueError('Invalid resume directory')
        saved = json.loads((prev/'progress.json').read_text())
        offset = saved['updates']-24
        prior = (prev/'updates.jsonl').read_text().splitlines()[:offset]
        history = list(map(json.loads,prior))
        if (saved.get('bank_sha256')!=args.bank_sha256 or saved['source']!=SOURCE or saved['smoke'] or offset%length or
                len(history)!=offset or saved['windows']!=windows or
                saved['horizon']!=HORIZON or saved['lanes_per_tree']!=LANES or
                saved['updates_per_window']!=length):
            raise ValueError('Mismatched resume metadata')
        for i,u in enumerate(history):
            if (u['updates']!=25+i or [s['scenario'] for s in u['scenes']]!=
                    [s['scenario'] for s in plan[i//length]]):
                raise ValueError('Training schedule mismatch')
        n = 6144+sum(u['controls'] for u in history)
        learner = FullTaskPPO.load(prev/f'policy_{n:06d}.pt',restore_training=True)
        if (learner.config!=config or learner.training_window!=offset//length or
                learner.transitions!=n or learner.updates!=24+offset or
                learner.alg.learning_rate!=history[-1]['next_lr']):
            raise ValueError('Inconsistent checkpoint')
        seeds = torch.load(prev/f'samplers_{offset//length:02d}.pt',map_location='cpu',weights_only=True)
        if len({s.numpy().tobytes() for s in seeds})!=3:
            raise ValueError('Require three independent samplers')
        (out/'updates.jsonl').write_text(chr(10).join(prior)+chr(10))
        elapsed = history[-1]['wall_seconds']
    stream = ContinuousRollout(SimpleNamespace(num_envs=3*LANES),learner,HORIZON,detach=True,interleave=True)
    ctx = mp.get_context('spawn')
    pipes = []
    report = dict(config=config,source=SOURCE,bank_sha256=args.bank_sha256,windows=windows,updates_per_window=length,
                  horizon=HORIZON,lanes_per_tree=LANES,rehearsal=.25,fit_only=True,
                  schedule='post-update KL .01, multiplier 1.5, range 1e-5 to 1e-4',
                  evaluations={},stop='budget',smoke=args.smoke)
    if args.resume:
        report.update(evaluations=saved['evaluations'], resumed_from=str(prev),
                      updates=learner.updates, transitions=learner.transitions)
    def record():
        tmp = out/'progress.tmp'
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False))
        tmp.replace(out/'progress.json')
    start = time.monotonic()-elapsed
    record()
    for rank in range(3):
        parent,child = ctx.Pipe()
        proc = ctx.Process(target=worker,args=(child,out/f'worker{rank}',config,rank))
        proc.start()
        child.close()
        workers.append((proc,parent))
        pipes.append(parent)
        if receive(parent)!='ready':
            raise RuntimeError('Worker not ready')
        exchange(parent,seeds[rank])
        print('ready',rank,flush=True)
    bad = saved.get("bad",0) if args.resume else 0
    for w,block in enumerate(plan,1):
        if w<=offset//length:
            continue
        base.check_space(out)
        for pipe,row in zip(pipes,block):
            starts = None
            if scenes:
                visit = sum(row in block for block in plan[:w-1])
                starts = scenes[identity(row)],visit
            exchange(pipe,(resolve(row),row['tree'],length,starts))
        for _ in range(length):
            # Serialize GPU bursts to avoid interleaved CUDA context switches.
            # All three collectors see the same pre-update policy.
            shards = []
            for pipe in pipes:
                exchange(pipe,(learner.updates,learner.policy.state_dict()))
                shards.append(receive(pipe))
            if [s['tree'] for s in shards]!=[r['tree'] for r in block]:
                raise RuntimeError('Tree mismatch')
            result = mixed_update(learner,stream,shards)
            if result['actor_delta_l2']<=0:
                raise RuntimeError('No training')
            result['scenes'] = [dict(tree=r['tree'],fruit=r['fruit'],scenario=r['scenario'],
                                     **s['stats']) for s,r in zip(shards,block)]
            result['wall_seconds'] = time.monotonic()-start
            with (out/'updates.jsonl').open('a') as f:
                print(json.dumps(result,allow_nan=False),file=f)
        states = [receive(p) for p in pipes]
        if len({s.numpy().tobytes() for s in states})!=3:
            raise RuntimeError('Duplicate sampling streams')
        path = out/f'policy_{learner.transitions:06d}.pt'
        learner.save(path,training_window=w)
        torch.save(states,out/f'samplers_{w:02d}.pt')
        frozen = FullTaskPPO.load(path,restore_training=True)
        x = learner._next_observation
        if not torch.equal(learner.policy.act_inference(x),frozen.policy.act_inference(x)):
            raise RuntimeError('Checkpoint mismatch')
        report.update(transitions=learner.transitions,updates=learner.updates)
        print('window',w,learner.transitions,flush=True)
        if not args.smoke and w in (2,4,8,12,16):
            panel = []
            fixed = base.balanced(pool,1000,6)
            for rows in (fixed[:3],fixed[3:]):
                for pipe,row in zip(pipes,rows):
                    exchange(pipe,(resolve(row),row['tree'],0,frozen.policy.state_dict()))
                    panel.append(dict(receive(pipe),scenario=row['scenario'],tree=row['tree'],
                                      fruit=row['fruit'],deterministic=True,objective='controlled_detach_v1'))
            report['evaluations'][learner.transitions] = panel
            scores = {k:sum(r[k] for r in panel) for k in ('grasps','controlled','collisions','gripped_breaks')}
            report['gate'] = base.continuous_gate(panel) and scores['collisions']<9
            print('assessment',scores,flush=True)
            bad = bad+1 if scores['grasps']<4 or scores['collisions']>=11 else 0
            report['bad']=bad
            if bad>=2:
                report['stop']='repeated_collapse'
                break
        record()
    report['seconds']=time.monotonic()-start
    record()
    for p in pipes:
        exchange(p,None)
    for proc,_ in workers:
        proc.join(90)
        if proc.exitcode!=0:
            raise RuntimeError('Collector shutdown failed')
    (out/'RESULT.json').write_text(json.dumps(report,indent=2,allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('manifest','output','checkpoint'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--detached-bank',type=Path)
    parser.add_argument('--bank-sha256')
    args = parser.parse_args()
    if bool(args.detached_bank)!=bool(args.bank_sha256):
        parser.error("Supply both detached bank and digest")
    manifest = base.load_manifest(args.manifest.resolve())
    lock = Path(manifest['runtime_lock_path']).resolve()
    out = args.output.resolve()
    if base.ROOT.parent not in lock.parents or base.ROOT.parent not in out.parents:
        raise ValueError('Require isolated workspace')
    with lock.open('r') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if base.competing_trials():
            raise RuntimeError('Competing simulator')
        base.check_space(out.parent)
        out.mkdir()
        workers = []
        try:
            run(args,manifest,out,workers)
        finally:
            for process,pipe in workers:
                pipe.close()
            for process,_ in workers:
                process.join(15)
                if process.is_alive():
                    process.terminate()
                    process.join()


if __name__=='__main__':
    main()
