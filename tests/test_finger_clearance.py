import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'harvest_rl')]
from train_qflex_full_task import frozen_config, frozen_ppo_config
from harvest_rl.training.qflex_full_task import CLEARANCE_CONTRACT
from harvest_rl.training.full_task_ppo import FullTaskPPO
from harvest_rl.training.finger_clearance import FINGERS, FingerContacts, gaps, clearance_credit
from harvest_rl.mounted_native_telemetry import measured_safety, SafetyPolicy


class TestClearance(unittest.TestCase):
    def test_geometry(self):
        p = torch.tensor([[[.023,0.,.05]], [[.003,0.,.05]]])
        q = torch.tensor([[[0.,0.,0.,1.]]]).expand(2,-1,-1)
        seg = torch.tensor([[0.,0.,0.,0.,0.,.1,.003],[0.,0.,.1,.2,0.,.1,.01]])
        y = gaps(p,q,torch.zeros(1,3,3),torch.tensor([[.01]]),seg)
        torch.testing.assert_close(y,torch.tensor([[[.01,.03]],[[-.01,.03]]]))

    def test_credit(self):
        y = torch.zeros(2,106)
        y[:,92:] = .3
        held = torch.tensor([True, False])
        no = torch.zeros_like(held)
        a,p = clearance_credit(torch.zeros(2),y,held,no)
        self.assertAlmostEqual(float(a[0]),.24975)
        self.assertEqual(float(a[1]),0.)
        b,zero = clearance_credit(p,y,no,no)
        torch.testing.assert_close(a+.999*b,zero)
        y[:,93] = -.2
        c,_ = clearance_credit(p,y,held,no)
        self.assertLess(c[0],0)
        y[:,93] = .3
        d,end = clearance_credit(torch.zeros(2),y,held,held)
        self.assertGreater(d[0],0)
        self.assertFalse(end.any())

    def test_native_and_tensor_brush(self):
        wood = FingerContacts.__new__(FingerContacts)
        wood.ids = [0]
        wood.steps = torch.zeros(1,dtype=torch.long)
        wood.impulse = torch.zeros(1)
        wood.brush = torch.zeros(1,dtype=torch.bool)
        finger = FINGERS[-1]
        budget = dict(steps=0,impulse=0.)
        def native(load,actor=finger,partner='stem'):
            contact = NS(actor0=actor,actor1=partner,collider0=actor,collider1=partner,
                         physics_step=0, impulse_w_ns=(load/120,0.,0.))
            window = NS(sample=1,time_s=1.,duration_s=1/30,physics_steps=4,contacts=[contact])
            return measured_safety(window,robot_actors=[finger,'palm'],hand_actors=[finger,'palm'],
                fruit_actor='apple',basket_actor='basket',root_position_w_m=(0.,0.,1.),
                root_orientation_xyzw=(0.,0.,0.,1.),expected_root_height_m=1.,policy=SafetyPolicy(),
                collider_owners={actor:actor,partner:partner},branch_colliders=['branch'],
                target_stem_colliders=['stem'],brush_budget=budget)['unsafe_collision']
        for load,stop in [(.5,False),(.5,False),(.5,True)]:
            v = torch.tensor([[[load,0.,0.]]])
            self.assertEqual(bool(wood.classify(v,v[:,:,None],1/120).max()>.01),stop)
            self.assertEqual(native(load),stop)
        wood.reset([0])
        budget.update(steps=0,impulse=0.)
        self.assertTrue(native(.1,'palm'))
        self.assertTrue(native(.1,partner='trunk'))
        self.assertTrue(native(.1,partner='other_apple'))
        self.assertTrue(native(15.9))
        # A simultaneous unapproved contact is still detected.
        self.assertTrue(wood.classify(v*2,v[:,:,None],1/120).max()>.01)
        self.assertTrue(wood.classify(v*40,v[:,:,None]*40,1/120).max()>.01)

    def test_expansion(self):
        self.assertEqual(frozen_config(0,CLEARANCE_CONTRACT)['obs_dim'],106)
        a = FullTaskPPO(**frozen_ppo_config(0))
        b = FullTaskPPO(**frozen_ppo_config(0,CLEARANCE_CONTRACT))
        b.inherit_acquisition(a)
        x = torch.randn(8,106)
        for fn in ('act_inference','evaluate'):
            torch.testing.assert_close(getattr(a.policy,fn)(x[:,:86]),getattr(b.policy,fn)(x))

    def test_shared_plans(self):
        import tempfile
        from unittest.mock import patch
        import prepare_cases
        from run_qflex_experiment import build_plan
        from train_qflex_full_task import preflight
        directory = ROOT/'configs/harvest_training'
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            manifest = prepare_cases.relocate(base, selection_policy='fixed_budget_final')
            bindings = []
            def capture(*args, **kwargs):
                m, binding, learner = preflight(*args, **kwargs)
                self.assertEqual(learner['obs_dim'],expected)
                self.assertEqual(binding['curriculum']['contact_policy'],'finger_brush_v1')
                self.assertIn('finger_clearance_v1',binding['reward_contract'])
                if expected == 121:
                    self.assertEqual(binding['curriculum']['stabilization']['controls'],5)
                    self.assertIn('post_break_stability_v1',binding['reward_contract'])
                bindings.append(binding)
                return m, binding, learner
            for profile,expected in [('clearance',106),('grip',114),('stability',121)]:
                bindings.clear()
                cfg = directory/f'end_to_end_{profile}_v1.json'
                with patch('run_qflex_experiment.preflight',side_effect=capture):
                    for algorithm in ('ppo','qflex'):
                        build_plan(cfg,manifest,base/algorithm,profile='comparison',
                                   mode='cold',seed=0,algorithm=algorithm)
                self.assertEqual(bindings[0]['shared_protocol_sha256'],bindings[1]['shared_protocol_sha256'])

    def test_collectors(self):
        from harvest_rl.training.vector_qflex import extend, check_learner
        from harvest_rl.training.vector_ppo import Detachment
        from harvest_rl.training.qflex_full_task import stem_observation
        learner = NS(config=frozen_config(0,CLEARANCE_CONTRACT))
        dim = check_learner(learner)
        env = NS(cfg=NS(fruit=NS(stem_length=.03),policy_frame_yaw_deg=0),
                 _stem_anchor=torch.zeros(2,3),_stem_axis=torch.tensor([[0.,0.,1.]]*2),
                 fingers=NS(read=lambda e,y:torch.cat((y,torch.full((2,14),.3)),1)))
        st = dict(body_pos=torch.zeros(2,1,3), apple_lin_vel=torch.zeros(2,3),
                  body_lin_vel=torch.zeros(2,1,3))
        base = torch.zeros(2,86)
        obs = extend(dim,base,st,env)
        torch.testing.assert_close(obs,env.fingers.read(env,stem_observation(base,st,env)))
        t = Detachment(2)
        yes = torch.ones(2,dtype=torch.bool)
        no = ~yes
        e = dict(failed=no,acquired=yes,collision=no,attached=yes,grasp=yes,
                 verified_break=no,controlled=no,retained=no)
        reward = t.step(no,yes,obs,yes.float(),e,yes.float())[0]
        torch.testing.assert_close(reward,torch.full((2,),1.49+.24975))
        e.update(acquired=no,grasp=no,collision=yes,failed=yes)
        reward = t.step(no,yes,obs,yes.float(),e,yes.float())[0]
        torch.testing.assert_close(reward,torch.full((2,),-11.25))
