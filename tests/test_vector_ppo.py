import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "harvest_rl")]
from train_qflex_full_task import frozen_ppo_config
from harvest_rl.training.full_task_ppo import FullTaskPPO
from harvest_rl.training.vector_ppo import Acquisition, collect, initialize, train_update


class Fake:
    num_envs = 2
    device = "cpu"
    stem_break_force = torch.ones(2)

    def __init__(self):
        self.k = torch.zeros(2, dtype=torch.long)
        self.commands = []

    def get_state(self):
        return dict(apple_pos=torch.zeros(2,3), body_pos=torch.zeros(2,1,3),
                    stem_tension=torch.zeros(2), grasp_contact=torch.zeros(2,dtype=torch.bool))

    def _grasp_point(self):
        return torch.zeros(2,3)

    def reset_rows(self, ids):
        self.k[ids] = 0

    def advance_commands(self, cmd):
        self.commands.append(cmd)
        self.k += 1
        obs = torch.zeros(2,86)
        obs[:,0] = self.k
        obs[:,64] = 1.
        failed = (self.k == torch.tensor([2,6])) & torch.tensor([True,False])
        return obs, dict(failed=failed, collision=failed, acquired=self.k==6,
                         attached=self.k>0, invalid=self.k<0)


class Tests(unittest.TestCase):
    def setUp(self):
        self.ppo = FullTaskPPO(**dict(frozen_ppo_config(0),rollout_steps=8))
        initialize(self.ppo,2,4)

    def test_scatter(self):
        env = Fake()
        stats = collect(env,self.ppo)
        buf = self.ppo.alg.storage
        self.assertEqual(stats["primes"],5)
        self.assertEqual(stats["idle"],3)
        self.assertEqual(buf.observations[:,:,0].tolist(), [[1.,i] for i in range(1,5)])
        self.assertEqual(self.ppo._next_observation[:,0].tolist(),[2.,5.])
        self.assertEqual(buf.dones.squeeze(-1).tolist(),[[1,0]]*4)
        self.assertEqual(buf.rewards.squeeze(-1).tolist(),[[-10.,0.]]*4)
        self.assertFalse(env.commands[0].any())
        self.assertFalse(env.commands[2][0].any())
        self.assertTrue(torch.equal(buf.actions[0,:,:7].clamp(-1,1)*.35,env.commands[1][:,:7]))

    def test_update(self):
        result = train_update(Fake(), self.ppo)
        self.assertGreater(result["actor_delta_l2"],0.)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"actor.pt"
            self.ppo.save(path)
            restored = FullTaskPPO.load(path)
            self.assertEqual(restored.transitions,8)
            stats = collect(Fake(), restored, evaluate=True)
            self.assertEqual((stats["grasps"],stats["failures"]),(1,1))
            self.assertEqual(restored.transitions,8)

    def test_progress(self):
        task = Acquisition(2)
        obs = torch.zeros(2,86)
        obs[0,65] = .01
        yes = torch.ones(2,dtype=torch.bool)
        no = ~yes
        task.advance(yes,no,obs,torch.ones(2),no,no)
        obs[:,65:72] = .01
        for i in range(5):
            r = task.advance(no,yes,obs,torch.ones(2),no,no)[0]
            self.assertTrue(torch.allclose(r,torch.tensor([.05,.07 if i==0 else .05]) if i<4 else torch.zeros(2)))
        task.steps[1] = 179
        self.assertEqual(task.advance(no,yes,obs,torch.ones(2),no,yes)[0].tolist(),[.5,-10.])

    def test_matched_256_update(self):
        # With one-step terminals, the flattened batch has identical GAE
        # under scalar and vector layouts. Reuse identical samples and RNG.
        cfg = frozen_ppo_config(0)
        self.assertEqual(cfg["rollout_steps"], 256)
        scalar, vector = FullTaskPPO(**cfg), FullTaskPPO(**cfg)
        initialize(vector, 2, 128)
        env = Fake()
        env.advance_commands_original = env.advance_commands

        def terminal(cmd):
            obs, flags = env.advance_commands_original(cmd)
            flags["acquired"] = (env.k == 2) & ~flags["failed"]
            return obs, flags

        env.advance_commands = terminal
        stats = collect(env, vector)
        self.assertEqual((stats["controls"], stats["failures"], stats["grasps"]), (256,128,128))
        buf, ref = vector.alg.storage, scalar.alg.storage
        for key in ("observations", "privileged_observations", "actions", "values",
                    "mu", "sigma", "actions_log_prob", "rewards", "dones"):
            dest = getattr(ref, key)
            dest.copy_(getattr(buf, key).reshape_as(dest))
        ref.step = scalar.transitions = 256
        scalar._next_observation = vector._next_observation[:1]
        scalar._rng = vector._rng.clone()
        scalar.update()
        vector.alg.compute_returns(vector._next_observation)
        torch.testing.assert_close(buf.returns.flatten(), ref.returns.flatten())
        with vector._private_rng():
            vector.alg.update()
        for a,b in zip(scalar.policy.parameters(), vector.policy.parameters()):
            torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_detachment_credit_and_reset(self):
        from harvest_rl.training.vector_ppo import Detachment
        from harvest_rl.training.tensor_bridge import Bridge
        task, bridge = Detachment(2), Bridge(2, 'cpu')
        yes = torch.ones(2,dtype=torch.bool)
        no = ~yes
        obs = torch.zeros(2,86)

        def step(attached, grasp, prime=no, collision=no):
            event = bridge.advance(attached,grasp,collision,no)
            event.update(collision=collision,attached=attached,grasp=grasp)
            return task.step(prime, ~prime, obs, yes.float(), event, yes.float())

        step(yes,no,yes)
        reward, done, _, _, marks = step(yes,yes)
        self.assertTrue(marks['grasps'].all() and not done.any())
        torch.testing.assert_close(reward,torch.full((2,),.49))
        for _ in range(4):
            reward, _, _, _, marks = step(yes,yes)
            torch.testing.assert_close(reward,torch.full((2,),-.01))
        self.assertTrue(marks['attached_hold5'].all())
        reward, done, _, _, marks = step(no,yes)
        self.assertTrue(marks['gripped_breaks'].all() and not done.any())
        torch.testing.assert_close(reward,torch.full((2,),.49))
        for i in range(5):
            reward, done, won, _, marks = step(no,torch.tensor([True, i!=0]))
            self.assertEqual(won.tolist(),[i==4,False])
        torch.testing.assert_close(reward,torch.tensor([1.5,-.01]))
        bridge.reset([0,1])
        step(yes,no,yes)
        reward, done, won, _, marks = step(no,yes,collision=yes)
        self.assertFalse(marks['breaks_after_grasp'].any())
        self.assertTrue(done.all() and not won.any())
        torch.testing.assert_close(reward,torch.full((2,),-11.))

    def test_rehearsal_and_gate(self):
        from train_vector_ppo import schedule, stop_reason
        pool = [dict(tree=0,fruit=i) for i in range(6)]
        rows = schedule(pool,1000,24,True)
        self.assertEqual(sum(d for _,d in rows),18)
        for flag in (True,False):
            self.assertEqual({r['fruit'] for r,d in rows if d==flag},set(range(6)))
        baseline = dict(grasps=12, controlled=0, gripped_breaks=1)
        batches = [dict(objective='controlled_detach_v1',controlled=0)]*6
        self.assertEqual(stop_reason(baseline,baseline,batches),'no_downstream_progress')
        self.assertIsNone(stop_reason(baseline,dict(baseline,gripped_breaks=2),batches))
        self.assertEqual(stop_reason(baseline,dict(baseline,grasps=3),batches),'acquisition_regression')

    def test_continuous_windows(self):
        from harvest_rl.training.vector_ppo import ContinuousRollout
        env = Fake()
        ppo = FullTaskPPO(**frozen_ppo_config(0))
        stream = ContinuousRollout(env,ppo,16,detach=False)
        prev = 0
        for _ in range(3):
            result = train_update(env,ppo,stream=stream)
            self.assertEqual(result["entering"],prev)
            self.assertEqual(result["idle"],0)
            self.assertEqual(result["primes"]+result["controls"],32)
            self.assertEqual(result["censored"],0)
            prev=result['continuing']
            buf=stream.storage
            self.assertEqual(int(buf.valid.sum()),result['controls'])
            self.assertTrue((buf.observations[buf.valid][:,0]>0).all())
            self.assertEqual(sum(len(b[0]) for b in buf.mini_batch_generator(8,1)),result['controls'])
            self.assertTrue(torch.equal(buf.returns[:,0][buf.valid[:,0]],
                                        torch.full_like(buf.returns[:,0][buf.valid[:,0]],-10.)))
        self.assertEqual(len(env.commands),48)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'live.pt'
            ppo.save(path)
            restored=FullTaskPPO.load(path)
            self.assertEqual(restored.transitions, sum(ppo.batch_sizes))
            self.assertEqual(restored.updates,3)

    def test_long_episode_crosses_update(self):
        from harvest_rl.training.vector_ppo import ContinuousRollout
        env = Fake()
        old = env.advance_commands
        def step(cmd):
            obs, flags = old(cmd)
            flags['failed'] = flags['collision'] = env.k < 0
            flags['acquired'] = env.k == 151
            return obs, flags
        env.advance_commands = step
        ppo = FullTaskPPO(**frozen_ppo_config(0))
        stream = ContinuousRollout(env,ppo,32,detach=False)
        history=[train_update(env,ppo,stream=stream) for _ in range(5)]
        self.assertEqual(sum(r['grasps'] for r in history),2)
        self.assertEqual(sum(r['primes'] for r in history),4)
        self.assertEqual(history[-1]['longest'],150)
        self.assertEqual(stream.storage.observations[1,0,0].item(),128)

    def test_gripped_break_spans_optimizer_boundary(self):
        from harvest_rl.training.vector_ppo import ContinuousRollout
        from harvest_rl.training.tensor_bridge import Bridge
        env = Fake()
        env.basket_pos = torch.ones(2,3)
        bridge = Bridge(2,"cpu")
        old_step, old_reset = env.advance_commands, env.reset_rows

        def step(cmd):
            obs,_ = old_step(cmd)
            attached, grip = env.k < 32, env.k >= 26
            zero = env.k < 0
            flags = bridge.advance(attached,grip,zero,zero)
            flags.update(attached=attached, grasp=grip, collision=zero, invalid=zero)
            return obs, flags

        def reset(ids):
            bridge.reset(ids)
            old_reset(ids)

        env.advance_commands, env.reset_rows = step, reset
        ppo = FullTaskPPO(**frozen_ppo_config(0))
        stream = ContinuousRollout(env,ppo,32,detach=True)
        first = train_update(env,ppo,stream=stream,detach=True)
        self.assertEqual((first['gripped_breaks'],first['controlled']),(2,0))
        self.assertFalse(stream.storage.dones.any())
        second = train_update(env,ppo,stream=stream,detach=True)
        self.assertEqual((second['grasps'],second['controlled']),(2,2))
        self.assertEqual(second['completed'],2)
        self.assertEqual(second['primes'],2)

    def test_continuous_spending_gate(self):
        from train_vector_ppo import continuous_gate
        panel = [dict(tree=i//2,fruit=i,deterministic=True,completed=2,censored=0,
                      objective="controlled_detach_v1",grasps=2,controlled=int(i<2)) for i in range(6)]
        self.assertFalse(continuous_gate(panel))
        panel[2]['controlled']=1
        self.assertTrue(continuous_gate(panel))
        panel[4]['grasps']=panel[5]['grasps']=0
        self.assertFalse(continuous_gate(panel))
        with self.assertRaises(ValueError):
            continuous_gate(panel[:-1])

    def test_training_checkpoint(self):
        from harvest_rl.training.vector_ppo import ContinuousRollout
        learner = FullTaskPPO(**frozen_ppo_config(0))
        env = Fake()
        stream = ContinuousRollout(env,learner,16,detach=False)
        train_update(env,learner,stream=stream)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'state.pt'
            learner.save(path,training_window=1)
            loaded=FullTaskPPO.load(path,restore_training=True)
            self.assertEqual(loaded.training_window,1)
            self.assertTrue(torch.equal(learner._rng,loaded._rng))
            for policy in (learner,loaded):
                sim = Fake()
                train_update(sim,policy,stream=ContinuousRollout(sim,policy,16,detach=False))
            for a,b in zip(learner.policy.parameters(),loaded.policy.parameters()):
                torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_interleaved_rehearsal(self):
        from harvest_rl.training.vector_ppo import ContinuousRollout
        from harvest_rl.training.tensor_bridge import Bridge
        env=Fake()
        env.num_envs=4
        env.k=torch.zeros(4,dtype=torch.long)
        env.stem_break_force=torch.ones(4)
        env.basket_pos=torch.zeros(4,3)
        env.get_state=lambda:dict(apple_pos=env.basket_pos,body_pos=torch.zeros(4,1,3),
            grasp_contact=env.k>1,stem_tension=torch.zeros(4))
        env._grasp_point=lambda:env.basket_pos
        bridge=Bridge(4,'cpu')
        def step(cmd):
            env.k+=1
            grip=env.k>1
            yes=env.k>0
            e=bridge.advance(yes,grip,~yes,~yes)
            e.update(grasp=grip,attached=yes,collision=~yes,invalid=~yes)
            return torch.zeros(4,86),e
        def reset(ids):
            self.assertEqual(ids.tolist(),[3])
            env.k[ids]=0
            bridge.reset(ids)
        env.advance_commands=step
        env.reset_rows=reset
        learner=FullTaskPPO(**dict(frozen_ppo_config(0),epochs=2,learning_rate=.0001))
        stream=ContinuousRollout(env,learner,16,detach=True,interleave=True)
        for i in range(2):
            r=train_update(env,learner,detach=True,stream=stream)
            self.assertEqual((r['rehearsal_controls'],r['rehearsal_grasps'],r['completed']),(8,8,8))
            self.assertEqual(r['grasps'],3 if not i else 0)
            b=stream.storage
            self.assertFalse(b.dones[:,:3].any())
            self.assertTrue(b.dones[-8:,3].all())
            self.assertTrue(torch.allclose(b.rewards[-8:,3],torch.full((8,1),.5)))
            self.assertAlmostEqual(r['learning_rate'],.0001)
            self.assertGreaterEqual(r['policy_kl'],0)

    def test_adaptive_restores_current_lr(self):
        from harvest_rl.training.vector_ppo import ContinuousRollout
        env=Fake()
        learner=FullTaskPPO(**dict(frozen_ppo_config(0),schedule='adaptive',desired_kl=.01))
        self.assertEqual(learner.alg.schedule,'adaptive')
        train_update(env,learner,stream=ContinuousRollout(env,learner,16,detach=False))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'state.pt'
            learner.save(path,training_window=1)
            loaded=FullTaskPPO.load(path,restore_training=True)
            self.assertEqual(loaded.alg.learning_rate,learner.alg.learning_rate)
            self.assertEqual(loaded.config,learner.config)
