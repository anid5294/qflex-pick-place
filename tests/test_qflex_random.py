"""Exercise the real random-to-policy transition and replay with simulated observations."""
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'harvest_rl')]
from train_qflex_full_task import execute, frozen_config, preflight, PROGRESS_CONTRACT, scheduled_updates
from harvest_rl.training import dense_acquisition_env, qflex_full_task as task, qflex_reset_variation
from harvest_rl.training.acquisition_qflex import AcquisitionQflex


class RandomCollectionTests(unittest.TestCase):
    def test_seed_and_exclusions(self):
        a,b,c = [task.RandomWarmup(2048,seed) for seed in (0,0,1)]
        np.testing.assert_array_equal(a.sample(),b.sample())
        self.assertFalse(np.array_equal(a.sample(),c.sample()))
        actor = NS(config={"obs_dim":89},algorithm_name="ppo")
        with self.assertRaisesRegex(ValueError,"Random collection"):
            task.collect_episode(None,actor,None,None,None,objective="acquisition_v1",
                                 reward_version="v4",task_limit_controls=180,warmup=a)
        with self.assertRaisesRegex(ValueError,"Random collection"):
            task.collect_episode(None,actor,None,None,None,deterministic=True,warmup=a)
        cfg=dict(mode="cold",seed=0,schedule_seed=1000,episodes=8192,
                 transition_budget=8192,update_interval=4,episode_limit_controls=180,
                 wall_seconds=3600,checkpoint_every=2048,observation_contract=PROGRESS_CONTRACT,
                 experiment_profile="pilot",formation_bank="unused",objective="acquisition_v1",
                 reward_version="v4",learning_starts=2052,random_steps=2048)
        for bad in [dict(algorithm="ppo"),dict(mode="actor_warm_start"),dict(learning_starts=2049),dict(learning_starts=2048,transition_budget=8191),
                    dict(random_steps=2047),dict(random_steps=-4)]:
            with self.assertRaisesRegex(ValueError,"[Rr]andom"):
                preflight(None,**dict(cfg,**bad))

    def test_full_budget_schedule(self):
        for version, first, last in (("v1",2052,8192),("v2",2048,8188)):
            cfg=json.loads((ROOT/f"configs/harvest_training/stage1_retention_{version}.json").read_text())
            options=dict(cfg["training"], random_steps=cfg["qflex_random_steps"],
                         transition_budget=cfg["profiles"]["pilot"]["transition_budget"])
            steps=scheduled_updates(options)
            self.assertEqual(steps,range(first,last+1,4))
            self.assertEqual(len(steps),1536)
            self.assertEqual(len(scheduled_updates(dict(transition_budget=8192,
                update_interval=256,learning_starts=256))),32)

    def test_2048_boundary_inside_episode(self):
        self.check_boundary("stage1_random_v1",2052)

    def test_update_before_first_policy_command(self):
        self.check_boundary("stage1_retention_v2",2048)

    def check_boundary(self, profile, first_update):
        import torch
        import jax
        config=json.loads((ROOT/f'configs/harvest_training/{profile}.json').read_text())
        binding=dict(config["training"],mode="cold",training_case_ids=["case"]*12,
                     random_steps=config["qflex_random_steps"],critic_guard=config["qflex_critic_guard"],
                     transition_budget=2052,checkpoint_every=2048,wall_seconds=3600)
        case=dict(case_id="case",target_id="3",native={},admission={"receipt_sha256":"a"*64})
        review=dict(evaluation_target="3",bounds=dict(per_pick_steps=900),initial_case={})
        app=ModuleType("isaaclab.app")
        app.AppLauncher=lambda **kwargs:NS(app=NS(close=lambda:None))
        def open_episode(*args,**kwargs):
            state=dict(apple_attached=[True],grasp_contact=[False],carried=[False],released=[False],
                       basket_supported=[False],apple_pos=torch.zeros(1,3),body_pos=torch.zeros(1,1,3),
                       stem_tension=[0.])
            env=NS(get_state=lambda:state,active_target_id="3",episode_length_buf=[0],
                   max_episode_length=900,dense_timeout_reached=False,device="cpu",stem_break_force=[1.])
            def step(action):
                env.episode_length_buf[0]+=1
            env.step=step
            return NS(env=env,reset_seed=42,close=lambda:None)
        def adapter(handle,learner,*args,**kwargs):
            env=handle.env
            policy=task.QflexOnlyPolicy(learner).bind(NS(_env=env,get_state=env.get_state))
            def obs():
                x=torch.zeros(1,82)
                x[0,64]=1.
                if env.episode_length_buf[0]==1:
                    x[0,65]=x[0,68]=.02
                return {"policy":x}
            a=NS(task=NS(detached_seen=False,carried_seen=False),last_decision=None,
                 action=lambda:policy(obs()),observation_view=None,stopped=False,obs=obs)
            return a,policy,NS(events=[],deposited=set())
        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict(sys.modules,{"isaaclab":ModuleType("isaaclab"),"isaaclab.app":app,
                                    "harvest_rl.orchard_env_cfg":NS(BASKET_WALL_HEIGHT=.10)}), \
             patch.object(dense_acquisition_env,"open_dense_episode",side_effect=open_episode), \
             patch.object(task,"make_native_adapter",side_effect=adapter), \
             patch.object(task,"reward_proximity",return_value=(0.,None)), \
             patch.object(task,"terminal_observation",side_effect=lambda a,p:p.observe(a.obs())), \
             patch.object(qflex_reset_variation,"load_bank",return_value=None), \
             patch.object(qflex_reset_variation,"resolve_inputs",return_value=(review,{"tree_id":"t"},42)):
            run=Path(tmp)/"run"
            result=execute({"cases":[case]},binding,frozen_config(0,PROGRESS_CONTRACT),run)
            self.assertEqual(result["policy_controls"],4)
            self.assertEqual(result["updates"],1)
            self.assertEqual(json.loads((run/'updates.jsonl').read_text())["transitions"],first_update)
            self.assertFalse((run/'critic_calibration.jsonl').exists())
            self.assertEqual(result["warmup"]["by_target"]["t/3"]["opposing_controls"],12)
            self.assertEqual(result["warmup"],json.loads((run/'warmup.json').read_text()))
            initial=AcquisitionQflex.load(result["checkpoints"][0]["path"])
            warm=AcquisitionQflex.load(result["checkpoints"][1]["path"])
            self.assertEqual((len(warm.replay),warm.updates),(2048,int(first_update==2048)))
            if first_update==2052:
                for a,b in zip(jax.tree.leaves(initial.algorithm.state),jax.tree.leaves(warm.algorithm.state)):
                    np.testing.assert_array_equal(a,b)
                np.testing.assert_array_equal(jax.random.key_data(initial.key),jax.random.key_data(warm.key))
                self.assertEqual(initial.rng.bit_generator.state,warm.rng.bit_generator.state)
            rows=[json.loads(line) for f in sorted(run.glob('episode????_qflex.jsonl'))
                  for line in f.read_text().splitlines()]
            self.assertEqual([r["action_source"] for r in rows],["random"]*2048+["policy"]*4)
            self.assertEqual(rows[2047]["next_observation"],rows[2048]["observation"])
            expected=np.vstack([r["raw_action"] for r in rows[:2048]])
            np.testing.assert_array_equal(expected,np.stack([row[1] for row in warm.replay]))
            self.assertTrue((abs(expected)<=1).all())
            self.assertTrue((expected.std(axis=0)>.5).all())
            executed=np.vstack([r["executed_action"] for r in rows[:2048]])
            np.testing.assert_allclose(executed[:,:7],expected[:,:7]*.35,atol=1e-7)
            np.testing.assert_array_equal(executed[:,7:],expected[:,7:])
            np.testing.assert_allclose(warm.act(np.array(rows[2048]["observation"])),rows[2048]["raw_action"])
