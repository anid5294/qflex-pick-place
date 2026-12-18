import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'harvest_rl')]
from harvest_rl.training.qflex_full_task import (QflexOnlyPolicy, STABILITY_CONTRACT,
    stability_credit, tracking_observation)
from harvest_rl.training.tensor_bridge import Bridge
from harvest_rl.training.vector_ppo import Detachment
from harvest_rl.training.full_task_ppo import FullTaskPPO
from train_qflex_full_task import frozen_config, frozen_ppo_config


class StabilityTests(unittest.TestCase):
    def test_signed_arm_errors_and_collectors(self):
        from harvest_rl.training.vector_qflex import extend, check_learner
        env = NS(cfg=NS(fruit=NS(stem_length=.03), policy_frame_yaw_deg=0),
                 _stem_anchor=torch.zeros(1,3), _stem_axis=torch.tensor([[0.,0.,1.]]),
                 fingers=NS(read=lambda e,y:torch.cat((y,torch.zeros(1,14)),1)),
                 max_episode_length=900, episode_length_buf=[0])
        state = dict(finger_contact_force=torch.ones(1,7), apple_attached=torch.tensor([True]),
            stem_tension=torch.tensor([10.]), body_pos=torch.zeros(1,1,3),
            body_lin_vel=torch.zeros(1,1,3), apple_lin_vel=torch.zeros(1,3),
            carried=[False], released=[False], basket_supported=[False],
            ctrl_joint_target=torch.zeros(1,14),ctrl_joint_pos=torch.zeros(1,14))
        state['ctrl_joint_target'][0,0] = .3
        state['ctrl_joint_pos'][0,1] = .1
        state['ctrl_joint_target'][0,7:] = 1.
        learner = NS(config=frozen_config(0, STABILITY_CONTRACT))
        actor = QflexOnlyPolicy(learner).bind(NS(_env=env,get_state=lambda:state))
        actor.fingers = env.fingers
        x = torch.zeros(1,86)
        x[:,-1] = 1
        y = actor.observe(dict(policy=x[:,:82]))['policy']
        torch.testing.assert_close(y,extend(check_learner(learner),x,state,env))
        torch.testing.assert_close(y[:,:114],extend(114,x,state,env))
        torch.testing.assert_close(y[:,114:],torch.tensor([[3.,-1.,0.,0.,0.,0.,0.]]))
        state['ctrl_joint_pos'][0,0] = float('nan')
        with self.assertRaises(ValueError):
            tracking_observation(y[:,:114],state)

    def test_rigid_carry_and_slip(self):
        x = torch.zeros(4,121)
        x[:,57] = 1
        x[:,42] = .1
        y = x.clone()
        y[0,42:45] = torch.tensor([0.,.1,0.])
        y[0,54:58] = torch.tensor([0.,0.,1.,1.])/math.sqrt(2)
        y[0,58:61] = 1.  # absolute basket displacement is irrelevant
        y[1,43] = .005
        y[2,43] = .03
        y[3,64] = 1
        active = torch.tensor([True,True,True,False])
        torch.testing.assert_close(stability_credit(x,y,active),
            torch.tensor([.05,.05/math.e,.05*math.exp(-36),0.]))
        y[0,54:58] = 0
        with self.assertRaises(ValueError):
            stability_credit(x,y,active)

    def test_increment_only_on_five_consecutive_retained_steps(self):
        new, old, bridge = Detachment(3), Detachment(3), Bridge(3,'cpu')
        yes = torch.ones(3,dtype=torch.bool)
        no = ~yes
        x = torch.zeros(3,121)
        x[:,57] = 1
        x[:,64] = 1
        total = torch.zeros(3)
        for k in range(10):
            attached = yes if k == 0 else no
            grip = torch.tensor([True,k!=3,True])
            collision = torch.tensor([False,False,k==2])
            event = bridge.advance(attached,grip,collision,no)
            event.update(attached=attached,grasp=grip,collision=collision)
            y = x.clone()
            y[:,64] = attached.float()
            reward,done,*_ = new.step(no,yes,y,yes.float(),event,yes.float(),previous=x)
            baseline,legacy_done,*_ = old.step(no,yes,y[:,:114],yes.float(),event,yes.float())
            torch.testing.assert_close(done,legacy_done)
            expected = torch.tensor([.05 if 2<=k<=6 else 0.,.05 if k==2 else 0.,0.])
            torch.testing.assert_close(reward-baseline,expected)
            total += new.stability
            x = y
        torch.testing.assert_close(total,torch.tensor([.25,.05,0.]))

    def test_initial_policy_unchanged(self):
        source = FullTaskPPO(**frozen_ppo_config(0))
        extended = FullTaskPPO(**frozen_ppo_config(0,STABILITY_CONTRACT))
        extended.inherit_acquisition(source)
        x = torch.randn(8,121)
        for fn in ('act_inference','evaluate'):
            torch.testing.assert_close(getattr(source.policy,fn)(x[:,:86]),getattr(extended.policy,fn)(x))
