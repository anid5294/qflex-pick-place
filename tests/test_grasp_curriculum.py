"""Reset-bank isolation, pairing and coverage without Isaac."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'harvest_rl/harvest_rl/training'))
from grasp_curriculum import CONTROLLED, balanced, digest, partition, pilot_binding


class TestCurriculum(unittest.TestCase):
    def setUp(self):
        cases = [dict(case_id=k,tree_id=k[0],target_id=k[1],split='train')
                 for k in ('a1','a1_alt','b2','c3')]
        self.manifest = dict(cases=cases+[dict(case_id='held',split='validation')])
        self.bank = dict(cases={})
        rows = []
        for c in cases:
            k = c['case_id']
            self.bank['cases'][k] = []
            for i in range(3):
                s = dict(scenario_id=k+str(i))
                self.bank['cases'][k].append(s)
                rows.append(dict(case_id=k,tree=c['tree_id'],fruit=c['target_id'],
                                 scenario=s['scenario_id'],parent=digest(s),stage='formation',
                                 passed=True,attached=True,touch=False,grasp=False,
                                 joints=dict.fromkeys(CONTROLLED,0.0)))
        self.data = dict(schema='grasp_reset_screen_v1',manifest=digest(self.manifest),
                         source='screen',rows=rows)

    def bind(self,profile='pilot',expected=None,budget=2048,interval=512):
        binding = dict(experiment_profile=profile,transition_budget=budget,episode_budget=budget,checkpoint_every=interval,schedule_seed=1000)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'screen.json'
            path.write_text(json.dumps(self.data))
            pilot_binding(binding,path,self.manifest,self.bank,'screen',
                          expected or hashlib.sha256(path.read_bytes()).hexdigest())
        return binding

    def test_extended_pilot_schedule(self):
        from grasp_curriculum import formation_checkpoints
        self.assertEqual(formation_checkpoints(32768), (2048,4096,8192,16384,32768))
        long = self.bind(budget=32768,interval=2048)
        self.assertEqual(len(long['training_scenario_ids']),32768)
        self.assertEqual(long['training_scenario_ids'][:2048],self.bind()['training_scenario_ids'])
        self.assertFalse(set(long['training_scenario_ids']) & set(long['curriculum']['reserved']))
        with self.assertRaises(ValueError): self.bind(budget=32768,interval=4096)
        with self.assertRaises(ValueError): self.bind(budget=3000)

    def test_acquisition86_pilot(self):
        from grasp_curriculum import formation_checkpoints
        root = Path(__file__).resolve().parents[1]/'configs/harvest_training'
        old = json.loads((root/'stage1_v4_32k.json').read_text())
        cfg = json.loads((root/'stage1_acquisition_86_180_v1.json').read_text())
        for field in ('learner', 'optimizer', 'evaluation'):
            self.assertEqual(cfg[field], old[field])
        self.assertEqual(cfg['training'], dict(old['training'], episode_limit_controls=180))
        profile = cfg['profiles']['pilot']
        self.assertFalse(profile['final_test'])
        self.assertEqual(profile['validation_transitions'], [8192,16384])
        self.assertEqual(list(formation_checkpoints(profile['transition_budget'])), [8192,16384])
        self.assertEqual(cfg['seed_pairs'], [dict(learner_seed=i,schedule_seed=1000) for i in (0,1)])
        shorter = self.bind(budget=16384,interval=2048)
        earlier = self.bind(budget=32768,interval=2048)
        self.assertEqual(shorter['training_scenario_ids'], earlier['training_scenario_ids'][:16384])
        self.assertEqual(shorter['curriculum'], earlier['curriculum'])

    def test_fruit_balance_and_separation(self):
        a = self.bind()
        self.assertEqual(a,self.bind())
        self.assertEqual(len(a['curriculum']['reserved']),3)
        self.assertFalse(set(a['training_scenario_ids']) & set(a['curriculum']['reserved']))
        for i in range(0,2046,3):
            self.assertEqual({x[:2] for x in a['training_case_ids'][i:i+3]}, {'a1','b2','c3'})

    def test_rejects_tamper_and_comparison_profile(self):
        with self.assertRaises(ValueError): self.bind(expected='bad')
        with self.assertRaises(ValueError): self.bind(profile='comparison')
        r = self.data['rows'][0]
        for key,value in [('case_id','held'),('parent','different'),('touch',True),('grasp',True),
                          ('attached',False),('joints',{}),('stage','reach')]:
            old = r[key]
            r[key] = value
            with self.assertRaises(ValueError): self.bind()
            r[key] = old

    def test_rejected_starts_are_excluded(self):
        self.data['rows'][-1]['passed'] = False
        self.assertNotIn('c32',self.bind()['training_scenario_ids'])
        self.data['rows'][-2]['passed'] = False
        with self.assertRaises(ValueError): self.bind()

    def test_progression_is_paired_and_returns_to_untouched_resets(self):
        from grasp_curriculum import ResetScheduler, progressive_binding
        b = self.bind()
        rows = [dict(r,stage=k) for r in self.data['rows'] for k in ('approach','reach')]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'backoff.json'
            path.write_text(json.dumps(dict(self.data,rows=rows)))
            progressive_binding(b,path,self.manifest,self.bank,'screen',
                                hashlib.sha256(path.read_bytes()).hexdigest())
        a,z = ResetScheduler(b),ResetScheduler(dict(b,algorithm='ppo'))
        stages = set()
        for i in range(2048):
            v = a.request(i,i)
            self.assertEqual(v,z.request(i,i))
            stages.add(v[2])
            if i>=1536:
                self.assertEqual(v[2:],('nominal',None))
            if v[2]!='nominal':
                self.assertNotIn(v[1],b['curriculum']['reserved'])
        self.assertEqual(stages,{'formation','approach','reach','nominal'})

    def test_all_progression_targets_must_pass(self):
        from grasp_curriculum import progressive_binding
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'backoff.json'
            path.write_text(json.dumps(dict(self.data,rows=[])))
            with self.assertRaises(ValueError):
                progressive_binding(self.bind(),path,self.manifest,self.bank,'screen',
                                    hashlib.sha256(path.read_bytes()).hexdigest())
