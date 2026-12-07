"""Single bounded CPU Qflex integration smoke; default validates packet only.

Two independently initialized measured episodes: <=64 training controls and
<=16 deterministic evaluation controls, <=2 task failures, <=3 network updates.
An infrastructure/contact-reader/nonfinite error stops without retry.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'harvest_rl'))
BOUNDS=dict(training_controls=64,evaluation_controls=16,episodes=2,updates=3,batch_size=8,
            wall_seconds=600,cleanup_seconds=15,cameras=False,device='cpu')


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_packet(path):
    from harvest_rl.training import dense_acquisition_review as R
    p=json.loads(path.read_text())
    if p['schema']!='harvest_qflex_native_smoke_v1' or p['bounds']!=BOUNDS:
        raise ValueError('Changed Qflex smoke contract')
    for n,h in p['source_hashes'].items():
        if sha(ROOT/n)!=h:raise ValueError('Changed Qflex source: '+n)
    maps=p['path_maps'];case=p['case']
    scene=R.checked(case['scene'],maps);manifest=R.checked(case['manifest'],maps)
    for ref in (case['before'],case['after'],case['initialization_outcome']):R.checked(ref,maps)
    for ref in p['preserved_history']:R.checked(ref,maps)
    for n,h in manifest['files'].items():
        if sha(R.mapped_path(case['manifest']['path'],maps).parent/n)!=h:raise ValueError('Changed inventory asset')
    for n,h in scene['asset_hashes'].items():
        if sha(R.mapped_path(n,maps))!=h:raise ValueError('Changed robot physics asset')
    for n,h in p['package_asset_hashes'].items():
        if sha(ROOT/n)!=h:raise ValueError('Changed package asset')
    from harvest_rl.training.dense_video_recovery import validate_initial_case
    if validate_initial_case(scene,manifest,scene['initial_case'])!='28' or case['reset_seed']!=42:
        raise ValueError('Exact measured seed42/apple28 required')
    if p['authorization']['scope']!='Qflex integration only; no efficacy training' or not p['authorization']['reference']:
        raise ValueError('Missing bounded integration authorization reference')
    return p,R.mapped_object(case,maps),R.mapped_object(scene,maps),R.mapped_object(manifest,maps)


def worker(p,case):
    import torch
    torch.set_num_threads(1)
    from harvest_rl.training.acquisition_qflex import AcquisitionQflex
    from harvest_rl.training.qflex_dense import QflexDenseCollector,QflexPolicy
    from harvest_rl.training.multi_case_acquisition import MeasuredCaseFactory
    from harvest_rl.training.dense_acquisition_env import open_dense_episode
    from isaaclab.app import AppLauncher
    out=ROOT/'outputs/native_smoke_once'
    out.mkdir(exist_ok=False)
    learner=AcquisitionQflex(obs_dim=82,seed=20261107,hidden_sizes=(32,32),flow_steps=4,gradient_steps=2,capacity=128)
    # Complete JAX compilation before Kit consumes CPU worker resources.
    import numpy as np
    learner.act(np.zeros((1,82),np.float32))
    reference=p['authorization']['reference']
    case['collection_authorization']=dict(approved=True,scope='bounded_acquisition_feasibility_only',
        human_review_reference=reference,case_contract_sha256=case['contract_sha256'])
    def opener(*args,**kwargs):return open_dense_episode(*args,**kwargs,allow_robot_branch_contact=True)
    factory=MeasuredCaseFactory([case],out,reference,opener=opener,path_maps=p['path_maps'])
    app=handle=collector=None
    summary=dict(native_transitions=0,training_transitions=0,evaluation_transitions=0,
        task_failures=0,retained_extractions=0,verified_harvests=0,learning_evidence=False,
        metrics=[],episodes=[],status='running',automatic_retry=False)
    try:
        app=AppLauncher(headless=True,device='cpu',enable_cameras=False,
            kit_args=f'--portable-root {out}/kit --/log/file={out}/kit.log').app
        for episode,controls in enumerate((64,16)):
            handle=factory(episode,case)
            collector=QflexDenseCollector(handle,learner,out/f'episode{episode}_collection.jsonl',
                max_controls=controls,deterministic=episode==1)
            last=None
            for _ in range(controls):
                last=collector.step();summary['native_transitions']+=1
                summary['evaluation_transitions' if episode else 'training_transitions']+=1
                if episode==0 and len(learner.replay)>=8 and learner.updates<3 and (len(learner.replay)%8==0 or collector.ended):
                    summary['metrics'].append(learner.update(8))
                if collector.ended:break
            summary['episodes'].append(last)
            summary['task_failures']+=int(last['task_failure'])
            summary['retained_extractions']+=int(last['retained_extraction'])
            collector.close();collector=None;handle.close();handle=None
            if episode==0:
                if not learner.updates:raise RuntimeError('Native episode too short for one8-sample update; stop for review')
                path=out/'checkpoint.pkl';learner.save(path)
                reloaded=AcquisitionQflex.load(path)
                probe=last['next_policy_observation']
                np.testing.assert_array_equal(learner.act(probe,deterministic=True),reloaded.act(probe,deterministic=True))
                learner=reloaded
                # Verify the exact frozen transfer-B facade call/shape.
                action=QflexPolicy(learner)(torch.tensor(probe))
                if tuple(action.shape)!=(1,14) or not torch.isfinite(action).all():raise ValueError('Invalid B facade')
                summary['checkpoint_sha256']=sha(path)
        summary['status']='integration_smoke_pass'
    except BaseException as exc:
        summary.update(status='stopped_no_retry',error=repr(exc))
        raise
    finally:
        (out/'RESULT.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        if collector is not None:collector.close()
        if handle is not None:handle.close()
        if app is not None:app.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--packet',type=Path,required=True)
    ap.add_argument('--execute',action='store_true')
    ap.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=ap.parse_args();p,case,_,_=load_packet(args.packet)
    if args.worker:
        claim=ROOT/'outputs/native_smoke_claim.json'
        if not claim.is_file() or json.loads(claim.read_text())['packet_sha256']!=sha(args.packet):raise ValueError('Missing parent claim')
        return worker(p,case)
    if not args.execute:
        print(json.dumps(dict(pre_sdk=True,bounds=BOUNDS,case_id=case['case_id']),indent=2));return 0
    from harvest_rl.dense_runtime_review import competing_trials
    with Path(p['lock_path']).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if competing_trials():raise RuntimeError('Competing trial; untouched')
        out=ROOT/'outputs';out.mkdir(exist_ok=True)
        claim=out/'native_smoke_claim.json'
        with claim.open('x') as f:json.dump(dict(packet_sha256=sha(args.packet),status='claimed',bounds=BOUNDS),f)
        if competing_trials():raise RuntimeError('Competing trial at launch; untouched')
        cmd=[sys.executable,'-B',str(Path(__file__).resolve()),'--packet',str(args.packet.resolve()),'--worker']
        started=time.monotonic()
        with (out/'native_supervisor.log').open('x') as log:
            child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            limit=False
            try:code=child.wait(timeout=600)
            except subprocess.TimeoutExpired:
                import signal
                limit=True;os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                code=child.returncode
        claim.write_text(json.dumps(dict(packet_sha256=sha(args.packet),process_exit=code,wall_limit=limit,
            elapsed_seconds=time.monotonic()-started,status='completed' if code==0 and not limit else 'stopped_no_retry',automatic_retry=False),indent=2)+'\n')
        return 0 if code==0 and not limit else 1

if __name__=='__main__':sys.exit(main())
