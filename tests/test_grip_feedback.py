import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'harvest_rl')]
from harvest_rl.training.qflex_full_task import GRIP_CONTRACT, grip_observation
from harvest_rl.training.full_task_ppo import FullTaskPPO
from train_qflex_full_task import frozen_config, frozen_ppo_config


class GripFeedback(unittest.TestCase):
    def test_force_and_release(self):
        x=torch.zeros(2,106)
        s=dict(finger_contact_force=torch.tensor([[5.,25.,100.,200.,0.,1.,2.]]*2),
               apple_attached=torch.tensor([True,False]),stem_tension=torch.tensor([8.,18.]))
        y=grip_observation(x,s)
        torch.testing.assert_close(y[:,:106],x)
        self.assertEqual(y.shape,(2,114))
        self.assertTrue((y[0,106:109]<y[0,107:110]).all())
        self.assertTrue(y[0,-1]>0 and y[1,-1]==0)
        s['finger_contact_force'][0,0]=float('nan')
        with self.assertRaises(ValueError):
            grip_observation(x,s)

    def test_vector_and_scalar(self):
        from harvest_rl.training.vector_qflex import extend,check_learner
        from harvest_rl.training.qflex_full_task import QflexOnlyPolicy
        conf=frozen_config(0,GRIP_CONTRACT)
        env=NS(cfg=NS(fruit=NS(stem_length=.02),policy_frame_yaw_deg=0),
               _stem_anchor=torch.zeros(1,3),_stem_axis=torch.tensor([[0.,0.,1.]]),
               fingers=NS(read=lambda e,y:torch.cat((y,torch.zeros(1,14)),1)),
               max_episode_length=900,episode_length_buf=[0])
        s=dict(finger_contact_force=torch.full((1,7),76.),apple_attached=torch.tensor([True]),
               stem_tension=torch.tensor([9.]),body_pos=torch.zeros(1,1,3),
               body_lin_vel=torch.zeros(1,1,3),apple_lin_vel=torch.zeros(1,3),
               carried=[False],released=[False],basket_supported=[False])
        learner=NS(config=conf)
        actor=QflexOnlyPolicy(learner).bind(NS(_env=env,get_state=lambda:s))
        actor.fingers=env.fingers
        x=torch.zeros(1,86)
        x[:,-1]=1
        torch.testing.assert_close(actor.observe(dict(policy=x[:,:82]))['policy'],
                                   extend(check_learner(learner),x,s,env))
        a=FullTaskPPO(**frozen_ppo_config(0))
        b=FullTaskPPO(**frozen_ppo_config(0,GRIP_CONTRACT))
        b.inherit_acquisition(a)
        x=torch.randn(4,114)
        for fn in ('act_inference','evaluate'):
            torch.testing.assert_close(getattr(a.policy,fn)(x[:,:86]),getattr(b.policy,fn)(x))
