"""Recover a missing deterministic training assessment from a completed checkpoint."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import time
import traceback
from train_mixed_ppo import base,overlay,setup


def assess(args,manifest,out):
    import torch
    from isaaclab.app import AppLauncher
    torch.set_num_threads(1)
    start=time.monotonic()
    prior=json.loads((args.run/"progress.json").read_text())
    spec=prior["protocol"]["development"]
    goal=prior["updates"]
    if goal not in spec["assess_after"] or str(goal) in prior["panels"]:
        raise ValueError("No missing checkpoint panel")
    if (prior["training_ticks"]+prior["evaluation_ticks"]+2*3612>spec["all_new_world_ticks_ceiling"]
            or hashlib.sha256(args.parent.read_bytes()).hexdigest()!=spec["parent_sha256"]):
        raise ValueError("Budget or parent mismatch")
    app=AppLauncher(headless=True,device='cuda:0',enable_cameras=False,
                    kit_args=f'--portable-root {out}/kit --/log/file={out}/kit.log').app
    try:
        overlay()
        from harvest_rl.training.full_task_ppo import FullTaskPPO
        from harvest_rl.training.vector_ppo import collect
        from harvest_rl.training.hierarchical_ppo import Handoff
        parent=FullTaskPPO.load(args.parent)
        frozen=Handoff(parent.policy.eval().requires_grad_(False))
        path=args.run/f'extraction_{goal:02d}.pt'
        child=FullTaskPPO.load(path)
        if child.updates!=goal or child.transitions!=prior["extraction_controls"]:
            raise ValueError("Inconsistent checkpoint")
        pool,resolve=setup(manifest)
        panel=base.balanced(pool,spec["panel_seed"],6)
        if [r['scenario'] for r in panel]!=[r['scenario'] for r in prior['panels']['baseline']['results']]:
            raise ValueError("Training panel mismatch")
        results=[]
        for row in panel:
            base.check_space(out)
            stats=base.measure(*resolve(row),2,child,False,True,False,1,40,False,
                collector=lambda env:collect(env,child,evaluate=True,detach=True,handoff=frozen))
            results.append(dict(tree=row['tree'],fruit=row['fruit'],scenario=row['scenario'],
                                deterministic=True,objective='controlled_detach_v1',**stats))
            (out/'partial.json').write_text(json.dumps(results,indent=2))
            print(row['fruit'],stats['grasps'],stats['gripped_breaks'],stats['controlled'],flush=True)
        score={k:sum(r[k] for r in results) for k in prior['panels']['baseline']['scores']}
        gate=base.continuous_gate(results) and score['collisions']<9
        result=dict(results=results,scores=score,gate=gate,shadow=False,seconds=time.monotonic()-start,
                    checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),update=goal)
        (out/'RESULT.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('manifest','output','parent','run'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    manifest=base.load_manifest(args.manifest.resolve())
    lock=Path(manifest['runtime_lock_path']).resolve()
    out=args.output.resolve()
    if any(base.ROOT.parent not in p.resolve().parents for p in [lock,out,args.parent,args.run]):
        raise ValueError("Isolated runs only")
    with lock.open('r') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if base.competing_trials():
            raise RuntimeError('Competing simulator')
        base.check_space(out.parent)
        out.mkdir()
        assess(args,manifest,out)
