from test_vector_ppo import Fake, FullTaskPPO, frozen_ppo_config
import unittest
from types import SimpleNamespace
import torch
from train_mixed_ppo import schedule
from harvest_rl.training.vector_ppo import ContinuousRollout
from harvest_rl.training.mixed_ppo import sample_scene, mixed_update, next_rate


class Mixed(unittest.TestCase):
    def test_balanced(self):
        rows = [dict(tree=i,fruit=j) for i in range(3) for j in range(2)]
        plan = schedule(rows,22)
        for a,b in zip(plan[::2],plan[1::2]):
            self.assertEqual({r['tree'] for r in a},{0,1,2})
            self.assertCountEqual(a+b,rows)

    def test_real_target_counts(self):
        rows = [dict(tree=i,fruit=j) for i in range(3) for j in range(i+1)]
        plan = schedule(rows,6)
        for i in range(3):
            for j in range(i+1):
                self.assertEqual(sum(block[i]['fruit']==j for block in plan),6//(i+1))

    def test_schedule(self):
        self.assertEqual(next_rate(1e-4,.001),1e-4)
        self.assertEqual(next_rate(1e-5,.08),1e-5)
        self.assertLess(next_rate(1e-4,.021),1e-4)
        self.assertEqual(next_rate(1e-4,.01),1e-4)

    def test_pool(self):
        cfg = dict(frozen_ppo_config(0),epochs=2,learning_rate=.0001)
        master = FullTaskPPO(**cfg)
        streams = [ContinuousRollout(Fake(),FullTaskPPO(**cfg),16,detach=False) for _ in range(3)]
        stream = ContinuousRollout(SimpleNamespace(num_envs=6),master,16,detach=False)
        for i,s in enumerate(streams):
            s.learner._rng = torch.Generator().manual_seed(i).get_state()
        for v in range(2):
            for s in streams:
                s.learner.policy.load_state_dict(master.policy.state_dict())
            shards = [sample_scene(s.learner,s,v,i) for i,s in enumerate(streams)]
            self.assertTrue(all(s.learner.rollout_rows==0 for s in streams))
            with self.assertRaises(ValueError):
                mixed_update(master,stream,[shards[0]]*3)
            result = mixed_update(master,stream,shards)
            self.assertEqual(result['controls'],sum(s['stats']['controls'] for s in shards))
            self.assertEqual(result['updates'],v+1)
            self.assertTrue(torch.equal(master._next_observation,torch.cat([s['last'] for s in shards])))
            self.assertAlmostEqual(float(stream.storage.advantages[stream.storage.valid].mean()),0,places=5)
            self.assertGreater(result['actor_delta_l2'],0.)
            with self.assertRaises(ValueError):
                mixed_update(master,stream,shards)
