"""Bounded continuation of the validated Qflex acquisition path; dry-run default."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'harvest_rl'))
BOUNDS=dict(transitions=512,updates=16,starts=8,episode_controls=128,batch_size=32,
            update_interval=32,wall_seconds=600,finalize_seconds=45,cleanup_seconds=15,
            cumulative_failure_stop=3,prior_failures=1)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def durable_json(path,value):
    path=Path(path);temp=path.with_suffix('.tmp')
    with temp.open('w') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


class PilotState:
    """Reserve work before side effects; retain pending work on any error."""
    def __init__(self,started,clock=time.monotonic):
        self.clock,self.started=clock,started
        self.data=dict(status='running',transitions=0,reserved_transitions=0,updates=0,
            reserved_updates=0,starts=0,new_task_failures=0,cumulative_task_failures=1,
            pending=None,metrics=[],episodes=[],retained_extractions=0,verified_harvests=0,
            learning_evidence=False,prior_training_transitions=64,prior_eval_transitions=5,
            prior_updates=3,prior_starts=2,automatic_retry=False)

    def stop_reason(self,*,new_episode=False):
        d=self.data
        if d['cumulative_task_failures']>=3:return 'human_inspection_required_three_failures'
        if d['retained_extractions']:return 'retained_extraction_for_full_harvest_review'
        remaining=BOUNDS['wall_seconds']-(self.clock()-self.started)
        if remaining<=BOUNDS['finalize_seconds']+(40 if new_episode else 0):return 'collection_deadline'
        if d['transitions']>=512:return 'transition_budget'
        if new_episode and d['starts']>=8:return 'episode_start_budget'
        return None

    def reserve(self,operation):
        if self.data['pending'] is not None:raise RuntimeError('Pending operation cannot be refunded or retried')
        if operation not in ('step','update','start'):raise ValueError('Invalid operation')
        reason=self.stop_reason(new_episode=operation=='start')
        if reason and not (operation=='update' and reason=='transition_budget'):raise RuntimeError('Operation after stop gate')
        key={'step':'reserved_transitions','update':'reserved_updates','start':'starts'}[operation]
        if operation=='update' and self.data['reserved_updates']>=16:raise RuntimeError('Update budget exhausted')
        self.data[key]+=1;self.data['pending']=operation

    def complete_step(self,row):
        if self.data['pending']!='step':raise RuntimeError('Unreserved physical step')
        self.data['transitions']+=1;self.data['pending']=None
        if row['task_failure']:
            self.data['new_task_failures']+=1;self.data['cumulative_task_failures']+=1
        self.data['retained_extractions']+=int(row['retained_extraction'])


def load_contract(path):
    p=json.loads(Path(path).read_text())
    if p['schema']!='bounded_qflex_pilot_v1' or p['bounds']!=BOUNDS:raise ValueError('Changed bounded pilot')
    if not p['authorization_reference']:raise ValueError('Missing continuation instruction')
    for name,digest in p['new_source_hashes'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Changed pilot source: '+name)
    for key in ('base_packet','prior_result','prior_claim','checkpoint'):
        if sha(p[key]['path'])!=p[key]['sha256']:raise ValueError('Changed prior Qflex '+key)
    if p['checkpoint']['sha256']!='d862545df10cb5fe3324869bd402d059051139e298cedf6764e60dc646077805':raise ValueError('Expected native Qflex smoke checkpoint')
    previous=json.loads(Path(p['prior_result']['path']).read_text())
    claim=json.loads(Path(p['prior_claim']['path']).read_text())
    if (previous['status']!='integration_smoke_pass' or previous['training_transitions']!=64
        or previous['evaluation_transitions']!=5 or previous['task_failures']!=1 or len(previous['metrics'])!=3
        or claim['status']!='completed' or claim['process_exit']!=0 or claim['wall_limit']):
        raise ValueError('Exact prior cumulative history required')
    spec=importlib.util.spec_from_file_location('_qflex_native',ROOT/'scripts/train_qflex_native.py')
    native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
    base,case,_,_=native.load_packet(Path(p['base_packet']['path']))
    if p['prior_claim']['sha256']!=sha(p['prior_claim']['path']):raise ValueError('Prior claim changed during validation')
    return p,base,case


def run_worker(p,base,case,started):
    out=ROOT/'outputs/pilot_once';out.mkdir(exist_ok=False)
    state=PilotState(started);d=state.data
    d.update(contract_sha256=sha(ROOT/'pilot_contract.json'),checkpoint_lineage=p['checkpoint'],
        base_packet_sha256=p['base_packet']['sha256'],observation_schema='qflex_policy_physical_v1',
        physical_resume=False,algorithm_checkpoint_restored=True)
    ledger=out/'LEDGER.json'
    def save():
        d['elapsed_seconds']=time.monotonic()-started;durable_json(ledger,d)
    app=handle=collector=None;learner=None;last=None
    try:
        import torch
        torch.set_num_threads(1)
        from harvest_rl.training.acquisition_qflex import AcquisitionQflex
        from harvest_rl.training.qflex_dense import QflexDenseCollector
        from harvest_rl.training.multi_case_acquisition import MeasuredCaseFactory
        from harvest_rl.training.dense_acquisition_env import open_dense_episode
        from isaaclab.app import AppLauncher
        save()
        learner=AcquisitionQflex.load(p['checkpoint']['path'])
        if learner.updates!=3 or len(learner.replay)!=64:raise ValueError('Checkpoint state/history mismatch')
        # Compilation does not consume exploration RNG or simulator steps.
        import numpy as np
        learner.act(np.zeros((1,82),np.float32),deterministic=True)
        case['collection_authorization']=dict(approved=True,scope='bounded_acquisition_feasibility_only',
            human_review_reference=p['authorization_reference'],case_contract_sha256=case['contract_sha256'])
        def opener(*args,**kwargs):return open_dense_episode(*args,**kwargs,allow_robot_branch_contact=True)
        factory=MeasuredCaseFactory([case],out,p['authorization_reference'],opener=opener,path_maps=base['path_maps'])
        if state.stop_reason(new_episode=True):raise RuntimeError('Insufficient collection time before SDK')
        app=AppLauncher(headless=True,device='cpu',enable_cameras=False,
            kit_args=f'--portable-root {out}/kit --/log/file={out}/kit.log').app
        while True:
            reason=state.stop_reason(new_episode=True)
            if reason:break
            state.reserve('start');save()
            episode=d['starts']-1;handle=factory(episode,case)
            d['pending']=None;save()
            controls=min(128,512-d['transitions'])
            collector=QflexDenseCollector(handle,learner,out/f'episode{episode:04d}_collection.jsonl',max_controls=controls)
            last=None
            for _ in range(controls):
                reason=state.stop_reason()
                if reason:break
                state.reserve('step');save()
                last=collector.step();state.complete_step(last);save()
                reason=state.stop_reason()
                if reason and reason!='transition_budget':break
                if d['transitions']%32==0 and d['updates']<16:
                    state.reserve('update');save()
                    metrics=learner.update(32)
                    d['updates']+=1;d['metrics'].append(metrics);d['pending']=None
                    checkpoint=out/f'candidate_t{d["transitions"]:06d}_u{learner.updates:04d}.pkl'
                    learner.save(checkpoint)
                    d['latest_checkpoint']=dict(path=str(checkpoint),sha256=sha(checkpoint));save()
                if collector.ended:break
            d['episodes'].append(dict(episode=episode,controls=collector.step_count,
                ended=collector.ended,task_failure=bool(last and last['task_failure']),
                retained_extraction=bool(last and last['retained_extraction']),
                truncated=bool(last and last['truncated']),unexpected_contacts=last['unexpected_contacts'] if last else [],
                censored=not collector.ended))
            collector.close();collector=None;handle.close();handle=None;save()
            if reason:break
        d['stop_reason']=reason
        d['status']='human_inspection_required' if reason=='human_inspection_required_three_failures' else 'bounded_pilot_complete'
        path=out/'final_checkpoint.pkl';learner.save(path)
        d['final_checkpoint']=dict(path=str(path),sha256=sha(path))
        reloaded=AcquisitionQflex.load(path)
        if last is not None:
            np.testing.assert_array_equal(learner.act(last['next_policy_observation'],deterministic=True),
                                          reloaded.act(last['next_policy_observation'],deterministic=True))
        d['checkpoint_reload_pass']=True
    except BaseException as exc:
        d.update(status='infrastructure_stop_no_retry',error=repr(exc))
        raise
    finally:
        save()
        if collector is not None:collector.close()
        if handle is not None:handle.close()
        if app is not None:app.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--contract',type=Path,required=True)
    ap.add_argument('--execute',action='store_true')
    ap.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    ap.add_argument('--started',type=float,help=argparse.SUPPRESS)
    args=ap.parse_args();p,base,case=load_contract(args.contract)
    out=ROOT/'outputs';claim=out/'pilot_claim.json'
    if args.worker:
        if not claim.exists() or json.loads(claim.read_text()).get('status')!='claimed' or args.started is None:
            raise ValueError('Missing unique parent reservation')
        return run_worker(p,base,case,args.started)
    if not args.execute:
        print(json.dumps(dict(pre_sdk=True,bounds=BOUNDS,case_id=case['case_id'],prior_failures=1),indent=2));return 0
    from harvest_rl.dense_runtime_review import competing_trials
    with Path(base['lock_path']).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if competing_trials():raise RuntimeError('Competing trial; untouched')
        out.mkdir(exist_ok=True)
        with claim.open('x') as f:json.dump(dict(status='claimed',contract_sha256=sha(args.contract),automatic_retry=False),f)
        if competing_trials():raise RuntimeError('Competing trial at launch; untouched')
        started=time.monotonic();limit=False
        command=[sys.executable,'-B',str(Path(__file__).resolve()),'--contract',str(args.contract.resolve()),'--worker','--started',str(started)]
        with (out/'pilot_supervisor.log').open('x') as log:
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:code=child.wait(timeout=600)
            except subprocess.TimeoutExpired:
                limit=True;os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                code=child.returncode
        ledger=out/'pilot_once/LEDGER.json';status=json.loads(ledger.read_text()).get('status') if ledger.exists() else 'worker_failed'
        durable_json(claim,dict(status=status,process_exit=code,wall_limit=limit,elapsed_seconds=time.monotonic()-started,
            contract_sha256=sha(args.contract),automatic_retry=False))
        return 0 if code==0 and not limit else 1

if __name__=='__main__':sys.exit(main())
