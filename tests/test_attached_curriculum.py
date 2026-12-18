from pathlib import Path
import json, sys, unittest, tempfile
from collections import Counter
from types import SimpleNamespace as NS
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'harvest_rl'))
from harvest_rl.training import attached_curriculum as c, qflex_full_task as task
from harvest_rl.training.grasp_curriculum import end_to_end_binding
BANK=ROOT/'outputs/rehearsal_20261213/attached_grasp_check/attached_bank.json'


class ScreenTests(unittest.TestCase):
    def test_schedule(self):
        b=dict(schedule_seed=1000,episode_budget=2048)
        end_to_end_binding(b,json.loads((ROOT/'cases/comparison_manifest_v5.json').read_text()),
            json.loads((ROOT/'cases/bank.json').read_text()),ROOT/'configs/harvest_training/end_to_end_v1')
        s=c.TransferScreen(b,BANK)
        counts=Counter()
        for i in range(2048):
            code,row,kw=s.request(i)
            counts[code]+=1
            self.assertNotIn(row['scenario'], b['curriculum']['reserved'])
            self.assertEqual('entry' in row, code=='B')
            self.assertGreater(kw['collection_limit_controls'],0)
        self.assertEqual(counts,dict(B=1024,A=320,D=704))
        with self.assertRaises(ValueError):s.request(2048)

    def test_credit(self):
        for seq,expected in [([1]*6,2.),([1,0,1,1,1,1],0.),([0]*6,0.),([1,1,0,1],.2)]:
            d=task.ControlledDetach()
            total=0.
            for x in seq:
                prior=d.count
                d.update(detached=True,opposing=x,attached_grasp_seen=True)
                terms={}
                task.bridge_credit(terms,prior,d.count)
                total+=sum(terms.values())
            self.assertAlmostEqual(total,expected)
        for xs in ([1]*30,[1,0]*8,[1,0,0]):
            self.assertAlmostEqual(sum(.999**j*task.grip_delta(a,b,j==len(xs)-2)
                for j,(a,b) in enumerate(zip(xs,xs[1:]))),-.25)

    def test_gate(self):
        r=dict(start=0,controls=1024,stage='B',tree='x',physical_failure=False,unsafe_collision=False)
        self.assertEqual(c.transfer_gate([r]),'stop_no_controlled_break')
        r['controlled_detachment']=True
        self.assertEqual(c.transfer_gate([r]),'continue_to_2048')
        self.assertEqual(c.transfer_gate([r,dict(r,start=1024,tree='y')]),'stop_insufficient_transfer')
        self.assertEqual(c.transfer_gate([r,dict(r,start=1024,tree='y',stage='D')]),'probe_reserved_formation')

    def test_assisted_collector(self):
        import numpy as np
        for owner in ('ppo','qflex'):
            state=dict(apple_attached=[True],grasp_contact=[False],carried=[False],released=[False])
            env=NS(get_state=lambda:state,episode_length_buf=[1],dense_timeout_reached=False,active_target_id='15')
            flags=[]
            learner=NS(config={'obs_dim':88},algorithm_name=owner,record=lambda *a,**kw:flags.append(kw))
            obs=np.zeros((1,88))
            obs[0,64]=1
            pol=NS(last_observation={'policy':obs},last_raw=np.zeros((1,14)),last_executed=np.zeros((1,14)),unsafe_collision=False)
            pol.command=lambda x:pol.last_raw
            adapter=NS(task=NS(detached_seen=False,carried_seen=False),last_decision=None,
                       stopped=False,action=lambda:pol.last_observation,observation_view=None)
            def step(cmd):
                env.episode_length_buf[0]+=1
                n=env.episode_length_buf[0]
                state.update(apple_attached=[n<25],grasp_contact=[True])
                adapter.task.detached_seen=n>=25
                adapter.last_decision=NS(evidence=NS(sample=n,target_id='15',calibrated_contacts=True,
                    opposing_grasp=True,physical_detachment_verified=n>=25,released=False,inside_basket=False))
            def setup(*args):
                self.assertTrue(pol.defer_action)
                for _ in range(23):step(None)
                return pol.last_observation
            env.step=step
            with tempfile.TemporaryDirectory() as tmp, patch.object(task,'make_native_adapter',
                return_value=(adapter,pol,NS(events=[],deposited=set()))),patch.object(c,'handoff',side_effect=setup),patch.object(
                task,'reward_proximity',return_value=(0.,None)),patch.object(task,'terminal_observation',return_value=pol.last_observation):
                r=task.collect_episode(NS(env=env,reset_seed=1),learner,{'evaluation_target':'15'},{},
                    Path(tmp)/'trace',task_limit_controls=45,objective='controlled_detach_v1',reward_version='bridge_v6',
                    require_ungrasped=True,attached_entry={'controls':23,'source_episode':176})
                self.assertEqual((r['setup_controls'],len(flags),r['controls']),(23,6,6))
                self.assertTrue(r['controlled_detachment'])
                self.assertNotIn('grasp_contact',r['credited_milestones'])
                self.assertAlmostEqual(r['return_sum'],2.-.05-.25-.00125)

    def test_recorded_handoffs(self):
        import torch
        data=json.loads(BANK.read_bytes())
        by_id={x['source_episode']:x for x in data['verified']}
        trials=list(map(json.loads,(BANK.parent/'probe/trials.jsonl').read_text().splitlines()))
        self.assertEqual(len(trials),12)
        for t in trials:
            entry=by_id[t['source_episode']]
            frames=iter(t['frames'])
            env=NS(active_target_id=t['target'],episode_length_buf=[1],
                stem_break_force=[entry['handoff']['strength']],apple_external_force=torch.zeros(3))
            adapter=NS(stopped=False,task=NS(detached_seen=False,carried_seen=False),action=lambda:1)
            def step(cmd):
                frame=next(frames)
                self.assertEqual(cmd.tolist(),[entry['setup_only'][frame['step']-1]])
                env.episode_length_buf=[frame['sample']]
                env.get_state=lambda:{'apple_attached':[frame['attached']],**{
                    k:torch.tensor([v],dtype=torch.float64) for k,v in frame.items()}}
                adapter.last_decision=NS(evidence=NS(sample=frame['sample'],target_id=t['target'],
                    physical_detachment_verified=False,opposing_grasp=frame['verified'],calibrated_contacts=True))
            env.step=step
            policy=NS(command=lambda obs,warmup:warmup.sample(),unsafe_collision=False)
            c.handoff(adapter,policy,env,1,entry,t['target'],entry['seed'],task.reward_state)

    def test_automatic_stop(self):
        def episode(screen,used,*args):
            return dict(start=used,controls=32,setup_controls=20,stage='B')
        with tempfile.TemporaryDirectory() as d, patch.object(c,'collect_screen_episode',side_effect=episode):
            r=c.run_screen(None,None,None,Path(d)/'screen',None)
            self.assertEqual((r['decision'],r['learner_controls'],r['setup_controls']),
                             ('stop_no_controlled_break',1024,640))

    def test_mid_rollout_cut(self):
        import torch
        from harvest_rl.training.full_task_ppo import FullTaskPPO
        sys.path.insert(0,str(ROOT/'scripts'))
        from train_qflex_full_task import frozen_ppo_config
        learner=FullTaskPPO(**dict(frozen_ppo_config(0),rollout_steps=2,minibatches=1))
        obs=torch.zeros((1,86))
        learner.record(obs,learner.act(obs),2.,obs+1,truncated=True)
        expected=2.+.999*learner.policy.evaluate(obs+1).item()
        c.seal_rollout_cut(learner)
        learner.record(obs,learner.act(obs),-100.,obs,terminated=True)
        learner.alg.compute_returns(obs)
        self.assertAlmostEqual(learner.alg.storage.returns[0].item(),expected,places=5)
