"""Stage 1 observation history, horizon, frozen scoring and replay calibration."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "harvest_rl")]
from train_qflex_full_task import frozen_config, frozen_ppo_config, preflight
from harvest_rl.training import qflex_full_task as task
from harvest_rl.training.grasp_curriculum import formation_checkpoints


class VisibleFormation(unittest.TestCase):
    def simulate(self, learner, *, frozen=False, cap=6, grasp=True,
                 hold_samples=None, detach_at=None, stale_at=None):
        import torch
        state = dict(basket_supported=[False], apple_attached=[True], grasp_contact=[False], carried=[False], released=[False])
        env = NS(get_state=lambda: state, episode_length_buf=[0], dense_timeout_reached=False,
                 active_target_id="15", max_episode_length=900)
        cycle = NS(deposited=set(), events=[])
        adapter = NS(task=NS(detached_seen=False, carried_seen=False), last_decision=None,
                     observation_view=None, stopped=False)
        policy = task.QflexOnlyPolicy(learner, deterministic=frozen).bind(NS(_env=env, get_state=env.get_state))
        def sample():
            x = torch.zeros(1,82)
            x[0,64] = 1
            n = env.episode_length_buf[0]
            if n in (1,2,3,5,6):
                x[0,65] = .02
            if n in (2,3,5,6):
                x[0,68] = .02
            return dict(policy=x)
        adapter.action = lambda: policy(sample())
        def command(obs):
            policy.last_observation = obs
            policy.last_raw = learner.act(obs, deterministic=frozen)
            policy.last_executed = policy.last_raw.copy()
            return policy.last_executed
        policy.command = command
        def step(action):
            self.assertEqual(action.shape, (1,14))
            env.episode_length_buf[0] += 1
            i = env.episode_length_buf[0]
            state["grasp_contact"][0] = (grasp and i == 6 if hold_samples is None else i in hold_samples)
            if i == detach_at:
                state["apple_attached"][0] = False
                adapter.task.detached_seen = True
            adapter.last_decision = NS(evidence=NS(calibrated_contacts=True, opposing_grasp=state["grasp_contact"][0],
                sample=i-1 if i == stale_at else i, target_id="15", physical_detachment_verified=i == detach_at))
        env.step = step
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(task, "make_native_adapter", return_value=(adapter, policy, cycle)), \
             patch.object(task, "reward_proximity", return_value=(0., None)), \
             patch.object(task, "terminal_observation", side_effect=lambda *_: policy.observe(sample())):
            f = Path(tmp)/"trace.jsonl"
            result = task.collect_episode(NS(env=env), learner, {"evaluation_target":"15"}, {}, f,
                task_limit_controls=900 if frozen else 180, collection_limit_controls=cap,
                objective="full_task" if frozen else (
                    "retention_v1" if hold_samples is not None else "acquisition_v1"),
                reward_version="v3" if frozen else "v4", deterministic=frozen)
            rows = list(map(json.loads, f.read_text().splitlines()))
        if learner.config["obs_dim"] == 86:
            self.assertEqual(len(rows[0]["observation"][0]), 86)
            self.assertAlmostEqual(rows[-1]["next_observation"][0][85], 1-len(rows)/900)
            return rows
        self.assertEqual(rows[0]["observation"][0][85:], [1,0,0,0])
        for prev, cur in zip(rows, rows[1:]):
            self.assertEqual(prev["next_observation"], cur["observation"])
        self.assertEqual([r["observation"][0][86:] for r in rows[:6]],
                         [[0,0,0],[1,0,0],[1,.25,.25],[1,.5,.5],[1,0,.5],[1,.25,.5]])
        if hold_samples is not None:
            return result, rows
        if frozen:
            self.assertTrue(all("first_touch" not in r["reward_terms"] for r in rows))
            self.assertFalse(result["acquisition_success"])
        elif grasp:
            self.assertTrue(result["acquisition_success"])
            self.assertEqual([r["reward"] for r in rows], [.02,.05,.05,0.,0.,.5])
        return rows

    def check_retention(self, learner):
        # First qualifying sample is followed by a gap and then five consecutive samples.
        hits = {6,8,9,10,11,12,13}
        result, rows = self.simulate(learner, cap=13, hold_samples=hits)
        self.assertTrue(result["retention_success"] and result["acquisition_success"])
        self.assertFalse(result["success"])
        self.assertEqual([r["attached_grasp_streak"] for r in rows[5:]], [1,0,1,2,3,4,5])
        self.assertEqual([r["reward"] for r in rows[5:]], [.25,0,0,0,0,0,.25])
        self.assertEqual([r["terminal"] for r in rows], [False]*11+[True])
        frozen, trace = self.simulate(learner, frozen=True, cap=13, hold_samples=hits)
        self.assertEqual(frozen["longest_attached_grasp"], 6)
        self.assertTrue(trace[-1]["administrative_cutoff"])
        self.assertEqual([r["reward"] for r in trace[5:]], [.5]+[0.]*7)

    def test_retention_qflex(self):
        from harvest_rl.training.acquisition_qflex import AcquisitionQflex
        learner = AcquisitionQflex(**frozen_config(0,task.PROGRESS_CONTRACT))
        self.check_retention(learner)
        self.assertEqual([r[3] for r in learner.replay], [0.]*11+[1.])

    @unittest.skipUnless(importlib.util.find_spec("rsl_rl"), "Optional RSL-RL PPO dependency")
    def test_retention_ppo(self):
        from harvest_rl.training.full_task_ppo import FullTaskPPO
        learner = FullTaskPPO(**frozen_ppo_config(0,task.PROGRESS_CONTRACT))
        self.check_retention(learner)
        self.assertEqual(learner.rollout_rows,12)
        self.assertEqual(learner.alg.storage.dones[:12,0,0].tolist(), [0]*11+[1])

    def test_retention_boundaries(self):
        learner = NS(config={"obs_dim":89}, act=lambda *a,**kw: np.zeros((1,14)),
                     record=lambda *a,**kw: None)
        for options in [dict(cap=9),dict(cap=10,detach_at=10),dict(cap=180)]:
            hits = range(176,181) if options["cap"]==180 else range(6,11)
            result, rows = self.simulate(learner, hold_samples=hits, **options)
            self.assertTrue(result["acquisition_success"])
            self.assertFalse(result["retention_success"])
            self.assertEqual(rows[-1]["reward"], 0. if options["cap"]==9 else -10.)
            self.assertEqual(rows[-1]["terminal"], options["cap"]!=9)
        with self.assertRaisesRegex(RuntimeError, "Stale"):
            self.simulate(learner, cap=10, hold_samples=range(6,11), stale_at=9)

    def test_real_replay_and_frozen_input(self):
        from harvest_rl.training.acquisition_qflex import AcquisitionQflex
        learner = AcquisitionQflex(**frozen_config(0,task.PROGRESS_CONTRACT))
        self.simulate(learner)
        self.simulate(learner,frozen=True)
        self.assertEqual(len(learner.replay),6)
        self.assertEqual(learner.replay[-1][0].shape,(89,))
        before = learner.rng.bit_generator.state
        self.assertEqual(learner.terminal_calibration()["other"]["count"],1)
        self.assertEqual(before,learner.rng.bit_generator.state)
        self.assertEqual(learner.updates,0)

    @unittest.skipUnless(importlib.util.find_spec("rsl_rl"), "Optional RSL-RL PPO dependency")
    def test_real_ppo_and_frozen_input(self):
        from harvest_rl.training.full_task_ppo import FullTaskPPO
        learner = FullTaskPPO(**frozen_ppo_config(0,task.PROGRESS_CONTRACT))
        rows = self.simulate(learner)
        self.simulate(learner,frozen=True)
        self.assertEqual(learner.rollout_rows,6)
        np.testing.assert_array_equal(learner.alg.storage.observations[:6].numpy(),
                                      [r["observation"] for r in rows])

    def test_deadline_and_cutoff(self):
        learner = NS(config={"obs_dim":89}, act=lambda *a,**kw: np.zeros((1,14)),
                     record=lambda *a,**kw: None)
        for cap in [179,180]:
            last = self.simulate(learner,cap=cap,grasp=False)[-1]
            self.assertEqual(last["administrative_cutoff"],cap==179)
            self.assertEqual(last["task_deadline"],cap==180)
            self.assertAlmostEqual(last["next_observation"][0][85],(180-cap)/180)
            self.assertEqual(last["reward"],-10. if cap==180 else 0.)

    def check_acquisition86(self, learner):
        # Exercise both sides of the training limit and frozen administrative cap.
        rows = self.simulate(learner, cap=180, grasp=False)
        self.assertEqual(len(rows), 180)
        self.assertTrue(rows[-1]["task_deadline"] and rows[-1]["terminal"])
        self.assertEqual(rows[-1]["reward"], -10.)
        self.assertFalse(rows[-1]["administrative_cutoff"])
        rows = self.simulate(learner, cap=1, grasp=False)
        self.assertTrue(rows[-1]["administrative_cutoff"])
        self.assertFalse(rows[-1]["terminal"])
        rows = self.simulate(learner, cap=180)
        self.assertEqual(len(rows), 6)
        self.assertTrue(rows[-1]["acquisition_success"])
        self.assertEqual([r["reward"] for r in rows], [.02,.05,.05,0.,0.,.5])
        frozen = self.simulate(learner, frozen=True, cap=180)
        self.assertEqual(len(frozen), 180)
        self.assertTrue(frozen[-1]["administrative_cutoff"])
        self.assertFalse(frozen[-1]["task_deadline"])
        self.assertNotIn("first_touch", frozen[0]["reward_terms"])

    def test_acquisition86_qflex(self):
        from harvest_rl.training.acquisition_qflex import AcquisitionQflex
        learner = AcquisitionQflex(**frozen_config(0))
        self.check_acquisition86(learner)
        self.assertEqual(len(learner.replay), 187)
        self.assertEqual([learner.replay[i][3] for i in (179,180,186)], [1.,0.,1.])

    @unittest.skipUnless(importlib.util.find_spec("rsl_rl"), "Optional PPO dependency")
    def test_acquisition86_ppo(self):
        from harvest_rl.training.full_task_ppo import FullTaskPPO
        learner = FullTaskPPO(**frozen_ppo_config(0))
        self.check_acquisition86(learner)
        self.assertEqual(learner.rollout_rows, 187)
        self.assertEqual(learner.alg.storage.dones[[179,180,186],0,0].tolist(), [1,0,1])

    def test_config_and_guards(self):
        cfg = json.loads((ROOT/'configs/harvest_training/stage1_visible_v4_8k.json').read_text())
        self.assertEqual(cfg["training"]["episode_limit_controls"],180)
        self.assertEqual(cfg["learner"]["contract_name"],task.PROGRESS_CONTRACT)
        pilot = cfg['profiles']['pilot']
        self.assertEqual(list(formation_checkpoints(pilot['transition_budget'])),pilot['validation_transitions'])
        with self.assertRaisesRegex(ValueError,"180-control"):
            preflight(None,mode="cold",seed=0,schedule_seed=1000,episodes=8192,
                      transition_budget=8192,update_interval=1,episode_limit_controls=900,
                      wall_seconds=3600,checkpoint_every=2048,observation_contract=task.PROGRESS_CONTRACT,
                      experiment_profile="pilot",formation_bank="unused",objective="acquisition_v1",reward_version="v4")
