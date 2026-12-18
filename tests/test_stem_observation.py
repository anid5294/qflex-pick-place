import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'harvest_rl')]
from train_qflex_full_task import frozen_config, frozen_ppo_config
from harvest_rl.training import qflex_full_task as task
from harvest_rl.training.full_task_ppo import FullTaskPPO


class StemObservationTests(unittest.TestCase):
    def test_rotated_tip_and_slip(self):
        env = NS(_stem_anchor=torch.tensor([[0., .1, .3]]),
                 _stem_axis=torch.tensor([[0., 0., 1.]]),
                 cfg=NS(fruit=NS(stem_length=.1), policy_frame_yaw_deg=90),
                 episode_length_buf=[1], max_episode_length=900)
        state = dict(body_pos=torch.tensor([[[.1, 0., .2]]]),
                     body_lin_vel=torch.tensor([[[1., 0., 0.]]]),
                     apple_lin_vel=torch.tensor([[1., .5, 0.]]),
                     carried=[False], released=[False], basket_supported=[False])
        view = NS(_env=env, get_state=lambda: state)
        actor = task.QflexOnlyPolicy(NS(config=frozen_config(0, task.STEM_CONTRACT))).bind(view)
        y = actor.observe(dict(policy=torch.zeros(1,82)))['policy']
        torch.testing.assert_close(y[:,86:], torch.tensor([[-1.,-1.,0.,-.5,0.,0.]]))
        torch.testing.assert_close(y, task.stem_observation(y[:,:86], state, env))
        state['apple_lin_vel'][0,0] = float('nan')
        with self.assertRaises(ValueError):
            task.stem_observation(y[:,:86], state, env)

    def test_preserve_acquisition(self):
        old = FullTaskPPO(**frozen_ppo_config(0))
        new = FullTaskPPO(**frozen_ppo_config(0, task.STEM_CONTRACT))
        new.inherit_acquisition(old)
        x = torch.randn(32,92)
        for f in ('act_inference','evaluate'):
            torch.testing.assert_close(getattr(old.policy,f)(x[:,:86]), getattr(new.policy,f)(x))
