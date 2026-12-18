from test_detached_curriculum import World
from harvest_rl.training.extraction_reward import VERSION, RECOVERY
from test_vector_ppo import FullTaskPPO,frozen_ppo_config
from harvest_rl.training.hierarchical_ppo import Handoff,split_parent
from harvest_rl.training.vector_ppo import ContinuousRollout,collect
from harvest_rl.training.mixed_ppo import sample_scene,mixed_update
from types import SimpleNamespace
import torch,unittest


class HandoffWorld(World):
    def __init__(self):
        super().__init__()
        self.age=torch.zeros(32,dtype=torch.long)

    def reset_rows(self,ids):
        super().reset_rows(ids)
        self.age[ids]=0

    def get_state(self):
        state=super().get_state()
        state["grasp_contact"]=(self.age>=3)&(torch.arange(32)%2==1)
        return state

    def advance_commands(self,cmd):
        self.commands.append(cmd.clone())
        self.age+=1
        fail=(self.age==4)&(torch.arange(32)%2==0)
        grip=(self.age>=3)&(torch.arange(32)%2==1)
        self.attached=self.age<5
        no=fail & False
        e=self.bridge.advance(self.attached,grip,fail,no)
        e.update(attached=self.attached,grasp=grip,collision=fail,invalid=no,
                 collateral=no,native=no,limits=no,brush=no)
        obs=torch.zeros(32,86)
        obs[:,0]=self.age
        obs[:,57]=1
        obs[:,64]=self.attached
        obs[grip,65:72]=.1
        return obs,e


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.parent=FullTaskPPO(**dict(frozen_ppo_config(0),obs_dim=121,epochs=2,learning_rate=.0001))
        with torch.no_grad():
            self.parent.policy.actor[-1].bias.fill_(.9)
            self.parent.policy.critic[-1].bias.fill_(12.)
        frozen,self.child=split_parent(self.parent)
        self.switch=Handoff(frozen)

    def test_switch_equivalence(self):
        a,b=HandoffWorld(),HandoffWorld()
        x=collect(a,self.parent,evaluate=True,detach=True)
        y=collect(b,self.child,evaluate=True,detach=True,handoff=self.switch,shadow=True)
        self.assertTrue(torch.equal(torch.stack(a.commands),torch.stack(b.commands)))
        self.assertEqual(y["controlled"],16)
        self.assertEqual(y["extraction_controls"],16*7)
        self.assertEqual(x["controls"],y["extraction_controls"]+y["acquisition_controls"])
        for k in ("grasps","breaks","controlled","reward","collisions"):
            self.assertEqual(x[k],y[k])
        self.assertGreater(float(b.commands[3][1,0]),.35)

    def test_loading(self):
        baseline=collect(HandoffWorld(),self.child,evaluate=True,detach=True,handoff=self.switch)
        trial=collect(HandoffWorld(),self.child,evaluate=True,detach=True,handoff=self.switch,
                      reward_version=VERSION)
        self.assertAlmostEqual(trial['extraction_reward']-baseline['extraction_reward'],24.,4)
        self.assertEqual(trial['opposition_controls'],112)
        self.assertEqual(trial['loss_events'],0)

    def test_exclusive_rollout(self):
        self.assertFalse(self.child.alg.optimizer.state)
        self.assertFalse(torch.equal(self.child.policy.critic[-1].bias,self.parent.policy.critic[-1].bias))
        master=ContinuousRollout(SimpleNamespace(num_envs=96),self.child,8,detach=True)
        streams=[]
        for i in range(3):
            _,replica=split_parent(self.parent)
            stream=ContinuousRollout(HandoffWorld(),replica,8,detach=True)
            stream.handoff=self.switch
            streams.append(stream)
        for v in range(2):
            shards=[]
            for j,s in enumerate(streams):
                s.learner.policy.load_state_dict(self.child.policy.state_dict())
                shard=sample_scene(s.learner,s,v,j)
                self.assertFalse(shard["counts"][::2].any())
                if not v:
                    self.assertTrue((shard["counts"][1::2]==5).all())
                    self.assertEqual(shard["fields"]["observations"][0,1,0],3)
                else:
                    self.assertEqual(shard["fields"]["observations"][0,1,0],8)
                    self.assertTrue(shard["fields"]["dones"][1,1])
                shards.append(shard)
            result=mixed_update(self.child,master,shards)
            self.assertGreater(result["actor_delta_l2"],0)
            self.switch.verify()
        self.assertFalse(self.parent.alg.optimizer.state)

    def test_qflex_replay(self):
        import tempfile
        from pathlib import Path
        import numpy as np
        from harvest_rl.training import vector_qflex as q
        from train_qflex_full_task import frozen_config
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'source.pkl'
            source=q.AcquisitionQflex(**frozen_config(0,q.CONTRACTS[121]))
            source.save(path)
            frozen,child=q.split_acquisition(path)
            trainer=q.Trainer(child,learning_starts=512)
            z=np.zeros((32,121),dtype=np.float32)
            before=frozen(z,deterministic=True)
            np.testing.assert_allclose(before,trainer.policy(z,deterministic=True))
            stats=q.train_window(HandoffWorld(),trainer,blocks=2,ticks=5,detach=True,acquisition=frozen)
            self.assertEqual(stats["extraction_controls"],112)
            self.assertEqual(stats["acquisition_controls"],144)
            self.assertEqual(stats["terminals"],16)
            extra=q.train_window(HandoffWorld(),trainer,blocks=2,ticks=5,detach=True,
                                 acquisition=frozen,reward_version=VERSION)
            self.assertAlmostEqual(extra["extraction_reward"]-stats["extraction_reward"],24.,4)
            self.assertEqual(extra["opposition_controls"],112)
            new=q.train_window(HandoffWorld(),trainer,blocks=2,ticks=5,detach=True,
                               acquisition=frozen,reward_version=RECOVERY)
            matched=collect(HandoffWorld(),self.child,evaluate=True,detach=True,
                            handoff=self.switch,reward_version=RECOVERY)
            self.assertEqual(new['recovered_successes'],0)
            self.assertEqual(new['controlled'],16)
            self.assertAlmostEqual(new['extraction_reward'],matched['extraction_reward'],4)
            self.assertEqual(len(child.replay),336)
            self.assertEqual(len(frozen.learner.replay),0)
            self.assertTrue(all(x[0]>=3 for x,*_ in child.replay))
            np.testing.assert_array_equal(before,frozen(z,deterministic=True))
