"""Bounded natural-handoff feasibility branch. No assisted starts or placement."""
import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

from train_mixed_ppo import base, overlay, exchange, receive, setup, schedule


def worker(pipe, root, checkpoint, rank, horizon, reward_version):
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
        from harvest_rl.training.vector_ppo import ContinuousRollout,collect
        from harvest_rl.training.mixed_ppo import sample_scene
        from harvest_rl.training.hierarchical_ppo import Handoff,split_parent
        frozen,replica=split_parent(FullTaskPPO.load(checkpoint))
        switch=Handoff(frozen)
        replica._rng=torch.Generator().manual_seed(6144+rank).get_state()
        exchange(pipe,'ready')
        while True:
            job=receive(pipe)
            if job is None:
                break
            args,tree,count,state,shadow=job
            if count==0:
                replica.policy.load_state_dict(state)
                def assess(env):
                    return collect(env,replica,evaluate=True,detach=True,handoff=switch,shadow=shadow,reward_version=reward_version)
                exchange(pipe,base.measure(*args,2,replica,False,True,False,1,horizon,False,collector=assess))
                continue

            def train(env):
                stream=ContinuousRollout(env,replica,horizon,detach=True)
                stream.handoff=switch
                stream.reward_version=reward_version
                for _ in range(count):
                    msg=receive(pipe)
                    if msg is None:
                        return
                    version,weights=msg
                    replica.policy.load_state_dict(weights)
                    exchange(pipe,sample_scene(replica,stream,version,tree))
            base.measure(*args,32,replica,False,True,False,count,horizon,False,collector=train)
            exchange(pipe,'complete')
    except Exception:
        exchange(pipe,'ERROR '+traceback.format_exc())
        raise
    finally:
        app.close()


def run(args,manifest,out,workers):
    import torch
    torch.set_num_threads(1)
    overlay()
    from harvest_rl.training.full_task_ppo import FullTaskPPO
    from harvest_rl.training.hierarchical_ppo import split_parent
    from harvest_rl.training.vector_ppo import ContinuousRollout
    from harvest_rl.training.mixed_ppo import mixed_update
    start=time.monotonic()
    protocol=json.loads(args.protocol.read_text())
    spec=protocol['development']
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()!=spec['parent_sha256']:
        raise ValueError("Wrong diagnostic parent")
    parent=FullTaskPPO.load(args.checkpoint)
    if parent.transitions!=66407 or parent.updates!=44:
        raise ValueError("Unexpected parent")
    _,learner=split_parent(parent)
    reward_version=spec.get('reward_version')
    reference=None
    if reward_version:
        if (reward_version!='opposition_load_v1' or not args.reference or
                hashlib.sha256(args.reference.read_bytes()).hexdigest()!=spec['reference_sha256']):
            raise ValueError('Expected V5 update-five reference')
        with torch.random.fork_rng(devices=[]):
            reference=FullTaskPPO.load(args.reference)
        if reference.updates!=5 or reference.config!=learner.config:
            raise ValueError('Incompatible reference')
    horizon=spec['ticks']
    if (spec['workers'],spec['worlds'],horizon,spec['assess_after'])!=(3,32,40,[5] if reward_version else [5,10,20]):
        raise ValueError("Unexpected development settings")
    stream=ContinuousRollout(SimpleNamespace(num_envs=96),learner,horizon,detach=True)
    pool,resolve=setup(manifest)
    panel=base.balanced(pool,spec['panel_seed'],6)
    plan=schedule(panel,3)
    report=dict(protocol=protocol,config=learner.config,training_ticks=0,evaluation_ticks=0,
                acquisition_controls=0,extraction_controls=0,primes=0,updates=0,
                panels={},stop='budget',advanced=False)
    def save():
        report['seconds']=time.monotonic()-start
        tmp=out/'progress.tmp'
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False))
        tmp.replace(out/'progress.json')
    save()
    ctx=mp.get_context('spawn')
    pipes=[]
    for rank in range(3):
        p,c=ctx.Pipe()
        proc=ctx.Process(target=worker,args=(c,out/f'worker{rank}',args.checkpoint,rank,horizon,reward_version))
        proc.start()
        c.close()
        workers.append((proc,p))
        pipes.append(p)
        if receive(p)!='ready':
            raise RuntimeError('Worker startup failed')
        print('ready',rank,flush=True)

    def assess(label,shadow=False,model=learner):
        base.check_space(out)
        if report['training_ticks']+report['evaluation_ticks']+3612>spec['all_new_world_ticks_ceiling']:
            raise RuntimeError("Physical budget exhausted")
        results=[]
        for block in (panel[:3],panel[3:]):
            for p,r in zip(pipes,block):
                exchange(p,(resolve(r),r['tree'],0,model.policy.state_dict(),shadow))
                stats=receive(p)
                report['evaluation_ticks']+=sum(stats[k] for k in ('primes','idle','acquisition_controls','extraction_controls'))
                results.append(dict(tree=r['tree'],fruit=r['fruit'],scenario=r['scenario'],
                                    deterministic=True,objective='controlled_detach_v1',**stats))
        scores={k:sum(x[k] for x in results) for k in ('grasps','attached_hold5','breaks','gripped_breaks',
                    'controlled','collisions','deadlines','acquisition_controls','extraction_controls')}
        if reward_version:
            for k in ('opposition_controls','load30','load60','load80','loss_events','load_paid',
                      'load_reversed','low_load_timeouts','extraction_collisions','grip10','observed10'):
                scores[k]=sum(x[k] for x in results)
            scores['opposition_fraction']=scores['opposition_controls']/max(1,scores['extraction_controls'])
        gate=base.continuous_gate(results) and scores['collisions']<9
        report['panels'][label]=dict(results=results,scores=scores,gate=gate,shadow=shadow)
        print('panel',label,scores,flush=True)
        save()
        return scores,gate

    baseline,_=assess('v5_05',model=reference) if reward_version else assess('baseline',True)
    if baseline['grasps']<10 or baseline['collisions']>=11 or not baseline['extraction_controls']:
        report['stop']='baseline_failure'
    else:
        for w,(block,goal) in enumerate(zip(plan,spec['assess_after']),1):
            length=goal-learner.updates
            for p,r in zip(pipes,block):
                exchange(p,(resolve(r),r['tree'],length,None,False))
            for i in range(length):
                base.check_space(out)
                if report['training_ticks']+96*horizon>spec['training_ceiling_including_primes']:
                    raise RuntimeError("Physical control ceiling")
                shards=[]
                for p in pipes:
                    exchange(p,(learner.updates,learner.policy.state_dict()))
                    shards.append(receive(p))
                report['training_ticks']+=96*horizon
                stats=[dict(tree=r['tree'],fruit=r['fruit'],scenario=r['scenario'],**s['stats']) for r,s in zip(block,shards)]
                for key in ('acquisition_controls','extraction_controls','primes'):
                    report[key]+=sum(x[key] for x in stats)
                if sum(x['controls'] for x in stats)<spec['minimum_extraction_rows']:
                    report['stop']='sparse_extraction'
                    report['unused_batch']=stats
                    if i+1<length:
                        for p in pipes:
                            exchange(p,None)
                    break
                result=mixed_update(learner,stream,shards)
                report['updates']=learner.updates
                result.update(scenes=stats,training_ticks=report['training_ticks'],wall_seconds=time.monotonic()-start)
                with (out/'updates.jsonl').open('a') as f:
                    print(json.dumps(result,allow_nan=False),file=f)
                save()
            for p in pipes:
                if receive(p)!='complete':
                    raise RuntimeError("Incomplete scene")
            if report['stop']=='sparse_extraction':
                break
            ck=out/f'extraction_{goal:02d}.pt'
            learner.save(ck,training_window=w)
            restored=FullTaskPPO.load(ck,restore_training=True)
            if any(not torch.equal(v,restored.policy.state_dict()[k]) for k,v in learner.policy.state_dict().items()):
                raise RuntimeError("Checkpoint mismatch")
            scores,gate=assess(str(goal))
            if scores['grasps']<10 or scores['collisions']>=11:
                report['stop']='acquisition_or_safety'
                break
            if reward_version:
                report['screen_passed']=(scores['grasps']>=baseline['grasps'] and
                    scores['opposition_fraction']>baseline['opposition_fraction'] and
                    scores['load30']>baseline['load30'] and scores['collisions']<=baseline['collisions'] and
                    scores['extraction_collisions']<=baseline['extraction_collisions'])
                report['stop']='screen_complete'
                break
            if gate:
                _,report['advanced']=assess('repeat')
                report['stop']='gate_reproduced' if report['advanced'] else 'unconfirmed'
                break
    save()
    for p in pipes:
        exchange(p,None)
    for proc,_ in workers:
        proc.join(90)
        if proc.exitcode!=0:
            raise RuntimeError('Collector shutdown failed')
    (out/'RESULT.json').write_text(json.dumps(report,indent=2,allow_nan=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('manifest','output','checkpoint','protocol'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--reference',type=Path)
    args=parser.parse_args()
    manifest=base.load_manifest(args.manifest.resolve())
    lock=Path(manifest['runtime_lock_path']).resolve()
    out=args.output.resolve()
    if base.ROOT.parent not in lock.parents or base.ROOT.parent not in out.parents:
        raise ValueError('Require isolated workspace')
    with lock.open('r') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if base.competing_trials():
            raise RuntimeError('Competing simulator')
        base.check_space(out.parent)
        out.mkdir()
        workers=[]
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
