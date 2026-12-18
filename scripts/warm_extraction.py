"""Matched warm extraction development. plan and fit are CPU-only.
Use only trusted local fit artifacts. Run qualify/train inside the isolated
Songkhla environment with a dedicated simulator root and both existing locks.
"""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from train_mixed_ppo import base, setup
from train_qflex_full_task import ROOT, frozen_config, frozen_ppo_config
from grasp_curriculum import partition, SCREENS
from harvest_rl.training.ik_demonstrations import Demonstrations, STABILITY_CONTRACT, sha256

CONFIG = ROOT/'configs/harvest_training/warm_extraction_v3.json'
SPEC = json.loads(CONFIG.read_text())
METHODS = {'ppo':'ppo.pt', 'qflex':'qflex.pkl'}


def write(path, obj):
    with path.open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False)


def panel():
    path = ROOT/'configs/harvest_training/end_to_end_v1/formation.json'
    if sha256(path) != SCREENS['formation']:
        raise ValueError('Unexpected formation screen')
    fit,reserved = partition([r for r in json.loads(path.read_text())['rows'] if r['passed']])
    selected = base.balanced(fit,SPEC['schedule_seed'],6)
    if len({r['tree'] for r in selected}) != 3 or len({r['scenario'] for r in selected}) != 6:
        raise ValueError('Expected six distinct training targets on three trees')
    return selected,sorted(r['scenario'] for r in reserved)


def validate(demos):
    if demos.contract != STABILITY_CONTRACT or SPEC['contract'] != demos.contract:
        raise ValueError('Require native 121-input demonstrations, without padding')
    allowed = {r['scenario']:r for r in panel()[0]}
    eps = demos.meta['episodes']
    seen = set()
    trees = set()
    for i,e in enumerate(eps):
        sid = e['scenario_id']
        r = allowed.get(sid)
        if (not r or not e['reservation_checked'] or sid in seen or
                (e['case_id'],e['tree'],str(e['target_id'])) != (r['case_id'],r['tree'],r['fruit'])):
            raise ValueError('Require one verified nonreserved formation attempt per selected scenario')
        seen.add(sid)
        if e['success']:
            mask = demos.episode==i
            if not (demos.executed_available[mask].all() and demos.terminal[mask][-1]
                    and demos.milestones[mask].any(axis=0).all()):
                raise ValueError('Incomplete physical placement evidence')
            trees.add(e['tree'])
    if (len(trees)<SPEC['minimum_teacher_trees'] or len({e['teacher_sha256'] for e in eps})!=1
            or len({e['trace_sha256'] for e in eps})!=len(eps)):
        raise ValueError('Need distinct verified placements on two training trees from one teacher version')
    return demos.select(SPEC['fit']['eligibility'])[1]


def config(method):
    seed = SPEC['seed']
    if method=='ppo':
        return dict(frozen_ppo_config(seed,STABILITY_CONTRACT),**SPEC['ppo'])
    return frozen_config(seed,STABILITY_CONTRACT)


def fit(data,out):
    from harvest_rl.training.actor_warm_start import fit_and_save
    selection = validate(Demonstrations.load(data))
    digest = sha256(data)
    out.mkdir()
    pair = dict(protocol=sha256(CONFIG),data=digest,selection=selection,actors={})
    for method,name in METHODS.items():
        side = fit_and_save(method,config(method),data,out/name,seed=SPEC['seed'],**SPEC['fit'])
        if side['selection']!=selection or side['demonstrations_sha256']!=digest:
            raise ValueError('Actor fitting used different data')
        pair['actors'][method]=dict(checkpoint=sha256(out/name),sidecar=sha256(out/(name+'.fit.json')))
    write(out/'pair.json',pair)


def check_fit_settings(meta, method):
    """Reject legacy uncalibrated mean fits even if pair hashes were regenerated."""
    expected = dict(SPEC['fit'], seed=SPEC['seed'])
    rule = expected.pop('eligibility')
    if method == 'ppo':
        expected['reference'] = None
    if meta['settings'] != expected or meta['selection']['rule'] != rule:
        raise ValueError('Actor fitting settings differ from warm protocol')
    if method == 'qflex' and expected['reference'] == 'mean':
        report = meta['fit']
        if (report.get('reference') != 'mean'
                or report.get('reference_calibration') != 'selected_rows'
                or report.get('log_std_target') != 'frozen_calibrated_reference'):
            raise ValueError('Require calibrated reference-mean fitting')


def actors(folder,method):
    from harvest_rl.training.actor_warm_start import initialize
    pair = json.loads((folder/'pair.json').read_text())
    if pair['protocol']!=sha256(CONFIG):
        raise ValueError('Warm protocol changed')
    for key,name in METHODS.items():
        path=folder/name
        side=folder/(name+'.fit.json')
        meta=json.loads(side.read_text())
        if (pair['actors'][key]!=dict(checkpoint=sha256(path),sidecar=sha256(side))
                or meta['demonstrations_sha256']!=pair['data'] or meta['selection']!=pair['selection']
                or meta['settings']['seed']!=SPEC['seed'] or meta['algorithm']!=key):
            raise ValueError('Unmatched actor provenance')
        check_fit_settings(meta, key)
    if method=='ppo':
        from harvest_rl.training.full_task_ppo import FullTaskPPO as Learner
    else:
        from harvest_rl.training.acquisition_qflex import AcquisitionQflex as Learner
    learner = Learner(**config(method))
    record = initialize(learner,mode='actor_warm_start',actor_checkpoint=folder/METHODS[method],
                        contract=STABILITY_CONTRACT)
    if method=='ppo':
        from harvest_rl.training.hierarchical_ppo import Handoff,split_parent
        frozen,child=split_parent(learner)
        return Handoff(frozen),child,record
    from harvest_rl.training.vector_qflex import batched,Trainer
    child=Learner(**config(method))
    child.initialize_actor_from(folder/METHODS[method])
    return batched(learner),Trainer(child,**SPEC['qflex']),record


def window(env,method,up,down,evaluate):
    from harvest_rl.training.extraction_reward import RECOVERY
    if SPEC['reward'] != RECOVERY:
        raise ValueError('Unrecognized warm extraction reward')
    blocks,ticks=SPEC['blocks'],SPEC['ticks']
    if method=='qflex':
        from harvest_rl.training.vector_qflex import collect,train_window
        if evaluate:
            return collect(env,down.learner,evaluate=True,detach=True,acquisition=up,reward_version=RECOVERY)
        return train_window(env,down,blocks=blocks,ticks=ticks,detach=True,acquisition=up,reward_version=RECOVERY)
    from harvest_rl.training.vector_ppo import collect,ContinuousRollout,optimize_rollout
    if evaluate:
        return collect(env,down,evaluate=True,detach=True,handoff=up,reward_version=RECOVERY)
    stream=ContinuousRollout(env,down,ticks,detach=True)
    history=[]
    for _ in range(blocks):
        stats=collect(env,down,stream=stream,detach=True,handoff=up,reward_version=RECOVERY)
        if not stats['controls']:
            # A failed acquisition scene still counts against the physical budget.
            stream.storage.clear()
            history.append(dict(stats,optimizer_updates=0))
            continue
        if stats['controls']<down.config['minibatches']:
            raise RuntimeError('Too few real samples for the configured PPO minibatches')
        history.append(optimize_rollout(down,stats,stream))
    keys=('acquisition_controls','extraction_controls','primes','idle','grasps','gripped_breaks',
          'controlled','collisions','deadlines','extraction_reward','opposition_controls',
          'loss_events','recoveries','recovered_successes','after_loss_controls',
          'unrecovered_tail_controls','load30','load60','load80','extraction_collisions')
    return dict({k:sum(x[k] for x in history) for k in keys},history=history,
                transitions=down.transitions,updates=down.updates)


def qualified(rows):
    return (base.continuous_gate(rows) and sum(r['collisions'] for r in rows)<9
            and {r['tree'] for r in rows if r['grasps']}=={r['tree'] for r in rows})


def run(args):
    if SPEC['ticks'] < SPEC['episode_limit']+1 or SPEC['blocks']!=1:
        raise ValueError('Allow one complete episode and prime before the first PPO update')
    from isaaclab.app import AppLauncher
    manifest=base.load_manifest(args.manifest)
    pool,resolve=setup(manifest)
    rows=base.balanced(pool,SPEC['schedule_seed'],6)
    ids=[r['scenario'] for r in rows]
    if ids!=[r['scenario'] for r in panel()[0]]:
        raise ValueError('Unexpected fit panel')
    out=args.output.resolve()
    root=Path('/home/vlakbnn/anikad')
    locks=[root/'.harvest_simulation.lock',Path(manifest['runtime_lock_path']).resolve()]
    if root not in out.parents or any(root not in p.resolve().parents for p in locks):
        raise ValueError('Require isolated Songkhla workspace')
    method=args.method
    binding=dict(protocol=sha256(CONFIG),pair=sha256(args.actors/'pair.json'),
                 manifest=sha256(args.manifest),method=method,scenarios=ids)
    if args.phase=='train':
        before=json.loads(args.qualification.read_text())
        if (before['phase']!='qualify' or before['binding']!=binding
                or [r['scenario'] for r in before['results']]!=ids
                or not qualified(before['results'])):
            raise ValueError('Missing matching successful pre-RL qualification')
    with ExitStack() as stack:
        for path in locks:
            f=stack.enter_context(path.open('r'))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (base.competing_trials() or shutil.disk_usage(out.parent).free<10*1024**3 or
                subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()):
            raise RuntimeError('Simulator busy or insufficient disk space')
        out.mkdir()
        up,down,record=actors(args.actors,method)
        learner=down if method=='ppo' else down.learner
        start=time.monotonic()
        app=AppLauncher(headless=True,device='cuda:0',enable_cameras=False,
            kit_args=f'--portable-root {out}/kit --/log/file={out}/kit.log').app
        stack.callback(app.close)
        report=dict(binding=binding,phase=args.phase,initialization=record,protocol=SPEC,
                    training=[],results=[],training_ticks=0,evaluation_ticks=0)
        def scene(row,evaluate):
            base.check_space(out)
            n=2 if evaluate else SPEC['worlds']
            stats=base.measure(*resolve(row),n,learner,False,True,False,1,SPEC['ticks'],False,
                               collector=lambda env:window(env,method,up,down,evaluate))
            ticks=sum(stats[k] for k in ('acquisition_controls','extraction_controls','primes','idle'))
            if not evaluate and ticks!=n*SPEC['ticks']*SPEC['blocks']:
                raise RuntimeError('Incorrect training tick count')
            key='evaluation_ticks' if evaluate else 'training_ticks'
            report[key]+=ticks
            if evaluate and report[key]>SPEC['assessment_tick_ceiling']//2:
                raise RuntimeError('Incorrect evaluation tick count')
            report['results' if evaluate else 'training'].append(dict(tree=row['tree'],fruit=row['fruit'],
                scenario=row['scenario'],deterministic=evaluate,objective='controlled_detach_v1',**stats))
            write(out/f"{key}_{report[key]}.json",report)
        if args.phase=='train':
            if 6*SPEC['worlds']*SPEC['blocks']*SPEC['ticks']!=SPEC['training_tick_ceiling']:
                raise ValueError('Budget mismatch')
            for row in rows:
                scene(row,False)
            if not learner.updates:
                raise RuntimeError('No extraction update completed')
            down.save(out/METHODS[method])
        for row in rows:
            scene(row,True)
        report.update(passed=qualified(report['results']),seconds=time.monotonic()-start)
        write(out/'RESULT.json',report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['plan','fit','qualify','train'])
    p.add_argument('output',type=Path)
    p.add_argument('--demonstrations',type=Path)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--actors',type=Path)
    p.add_argument('--method',choices=METHODS)
    p.add_argument('--qualification',type=Path)
    args=p.parse_args()
    if args.phase=='plan':
        rows,reserved=panel()
        args.output.mkdir()
        write(args.output/'reserved.json',reserved)
        write(args.output/'scenarios.json',[r['scenario'] for r in rows])
        return
    os.environ.setdefault('JAX_PLATFORMS','cpu')
    import torch
    torch.set_num_threads(1)
    if args.phase=='fit':
        if not args.demonstrations:
            p.error('Provide --demonstrations')
        return fit(args.demonstrations,args.output)
    if not (args.manifest and args.actors and args.method) or (args.phase=='train' and not args.qualification):
        p.error('Provide --actors, --manifest, --method and for training --qualification')
    run(args)


if __name__=='__main__':
    main()
