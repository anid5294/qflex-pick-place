import unittest,sys,tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'harvest_rl')]
from train_qflex_full_task import frozen_config, frozen_ppo_config, episode_settings
from harvest_rl.training import qflex_full_task as task
from harvest_rl.training.full_task_ppo import FullTaskPPO


class ReleaseTests(unittest.TestCase):
    def test_features(self):
        base=torch.zeros(2,86)
        st=dict(stem_tension=torch.tensor([8.,20.]),apple_attached=torch.tensor([True,False]),
                ctrl_joint_target=torch.zeros(2,14),ctrl_joint_pos=torch.zeros(2,14))
        st['ctrl_joint_target'][:,0]=.05
        st['ctrl_joint_pos'][:,1]=.5
        strength=torch.tensor([16.,16.])
        y=task.release_observation(base,st,strength)
        torch.testing.assert_close(y[:,86:89],torch.tensor([[.5,.5,-2.],[0.,.5,-2.]]))
        torch.testing.assert_close(y[:,:86],base)
        env=NS(stem_break_force=strength[:1],episode_length_buf=[1],max_episode_length=900)
        single={k:v[:1] for k,v in st.items()}
        single.update(carried=[False],released=[False],basket_supported=[False])
        view=NS(_env=env,get_state=lambda:single)
        learner=NS(config={'obs_dim':94})
        actor=task.QflexOnlyPolicy(learner).bind(view)
        obs=actor.observe(dict(policy=base[:1,:82]))['policy']
        torch.testing.assert_close(y[:1,86:],obs[:,86:])
        with self.assertRaises(ValueError):
            task.release_observation(base,st,strength*0)

    def test_expansion(self):
        old=FullTaskPPO(**frozen_ppo_config(0))
        new=FullTaskPPO(**frozen_ppo_config(0,task.RELEASE_CONTRACT))
        new.inherit_acquisition(old)
        x=torch.randn(32,94)
        for f in ('act_inference','evaluate'):
            torch.testing.assert_close(getattr(old.policy,f)(x[:,:86]),getattr(new.policy,f)(x))
        with tempfile.TemporaryDirectory() as d:
            chk=Path(d)/'policy.pt'
            new.save(chk)
            loaded=FullTaskPPO.load(chk)
            torch.testing.assert_close(new.policy.act_inference(x),loaded.policy.act_inference(x))
        new.policy.act_inference(x).sum().backward()
        self.assertGreater(float(new.policy.actor[0].weight.grad[:,86:].abs().sum()),0.)

    def test_cost(self):
        speed=torch.tensor([0.,.3,.65,1.,2.])
        torch.testing.assert_close(task.release_cost(speed),torch.tensor([0.,0.,.1,.2,.2]))
        for x in speed:
            self.assertAlmostEqual(task.release_cost(float(x)),float(task.release_cost(x)),places=6)
        for t,version in [(0,'v4'),(16384,'release_v8'),(32768,'release_v8')]:
            binding=dict(curriculum=dict(schema='end_to_end_v3',detachment_reward='release_v8'),
                         transition_budget=65536,episode_limit_controls=900)
            self.assertEqual(episode_settings(binding,t)['reward_version'],version)

    def test_qflex(self):
        from harvest_rl.training.acquisition_qflex import AcquisitionQflex
        config=frozen_config(0,task.RELEASE_CONTRACT)
        model=AcquisitionQflex(**config)
        self.assertEqual(model.act({'policy':torch.zeros(1,94)},deterministic=True).shape,(1,14))
        with self.assertRaises(ValueError):
            AcquisitionQflex(**dict(config,obs_dim=86))
