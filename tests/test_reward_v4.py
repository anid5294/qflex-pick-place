"""Bounded, episode-local pressure rewards and real learner storage."""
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
from train_qflex_full_task import frozen_config, frozen_ppo_config
from harvest_rl.training import qflex_full_task as task


def sample(thumb=0., finger=0., attached=True):
    x = np.zeros(86, dtype=np.float32)
    x[64], x[67], x[71] = attached, thumb / 5, finger / 5
    return x


class RewardTests(unittest.TestCase):
    def test_streak_resets_but_paid_lengths_never_repeat(self):
        progress = task.GraspProgress()
        both = sample(.05, .05)
        inputs = [sample(.049, .049), sample(.05), sample(0., .05), both, both,
                  sample(), both, both, both, both, both, sample()] + [both] * 20
        rewards = [sum(progress.update(x, blocked=False).values()) for x in inputs]
        self.assertEqual(rewards[:12], [0., .02, 0., .05, .05, 0., 0., 0., .05, .05, 0., 0.])
        self.assertAlmostEqual(sum(rewards), .22)
        self.assertAlmostEqual(sum(task.GraspProgress().update(both, blocked=False).values()), .07)

    def test_no_prime_bonus_or_repeat_after_detach_or_grasp(self):
        p = task.GraspProgress()
        self.assertFalse(any(p.update(sample(.3), blocked=False, prime=True).values()))
        self.assertFalse(any(p.update(sample(.3), blocked=False).values()))
        for detached in (True, False):
            p = task.GraspProgress()
            self.assertFalse(any(p.update(sample(.3, .3, not detached), blocked=not detached).values()))
            self.assertFalse(any(p.update(sample(.3, .3), blocked=False).values()))

    def test_invalid_inputs_and_evaluation_override(self):
        for x in [sample(float('nan')), sample(-.1), sample(6.), sample()[:70]]:
            with self.assertRaises(ValueError):
                task.GraspProgress().update(x, blocked=False)
        for version in ("v4", "other"):
            with self.assertRaisesRegex(ValueError, "evaluation"):
                task.collect_episode(None, None, None, None, None, deterministic=True,
                                     reward_version=version)

    def collect(self, learner, stop="grasp"):
        state = dict(apple_attached=[True], grasp_contact=[False], carried=[False], released=[False])
        env = NS(get_state=lambda: state, episode_length_buf=[0], dense_timeout_reached=False,
                 active_target_id="15")
        cycle = NS(deposited=set(), events=[])
        adapter = NS(task=NS(detached_seen=False, carried_seen=False), last_decision=None,
                     observation_view=None, stopped=False)
        policy = NS()
        end = 6 if stop == "grasp" else 2
        def obs():
            n = env.episode_length_buf[0]
            return {"policy": sample(.1 if n else 0., .2 if n >= 2 else 0.)[None]}
        def command(observation):
            policy.last_raw = learner.act(observation)
            policy.last_executed = policy.last_raw.copy()
            return policy.last_executed
        policy.command = command
        def action():
            policy.last_observation = obs()
            if adapter.stopped:
                return None
            if getattr(learner, "algorithm_name", "") == "ppo":
                return policy.last_observation
            return command(policy.last_observation)
        adapter.action = action
        def step(_):
            env.episode_length_buf[0] += 1
            i = env.episode_length_buf[0]
            state["grasp_contact"][0] = i == 6
            adapter.stopped = stop == "failure" and i == end
            adapter.last_decision = NS(evidence=NS(calibrated_contacts=True, opposing_grasp=i == 6,
                sample=i, target_id="15", physical_detachment_verified=False))
        env.step = step
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(task, "make_native_adapter", return_value=(adapter, policy, cycle)), \
             patch.object(task, "reward_proximity", return_value=(0., None)), \
             patch.object(task, "terminal_observation", side_effect=lambda *_: obs()):
            f = Path(tmp)/"trace.jsonl"
            result = task.collect_episode(NS(env=env), learner, {"evaluation_target":"15"}, {}, f,
                task_limit_controls=end if stop == "deadline" else 10, collection_limit_controls=end,
                objective="acquisition_v1", reward_version="v4")
            rows = list(map(json.loads, f.read_text().splitlines()))
        self.assertTrue(all(x["reward_version"] == "v4" for x in rows))
        self.assertFalse(result["success"])
        self.assertEqual(result["acquisition_success"], stop == "grasp")
        self.assertEqual(rows[-1]["administrative_cutoff"], stop == "cutoff")
        self.assertEqual(rows[-1]["terminal"], stop != "cutoff")
        self.assertEqual([x["reward"] for x in rows], [.02]+[.05]*4+[.5] if stop == "grasp"
                         else [.02, .05 if stop == "cutoff" else -10.])

    def test_qflex_storage(self):
        from harvest_rl.training.acquisition_qflex import AcquisitionQflex
        learner = AcquisitionQflex(**frozen_config(0))
        self.collect(learner)
        np.testing.assert_allclose([r[2] for r in learner.replay], [.02]+[.05]*4+[.5])
        self.assertEqual([r[3] for r in learner.replay], [0]*5+[1])

    @unittest.skipUnless(importlib.util.find_spec("rsl_rl"), "Optional PPO dependency")
    def test_ppo_storage(self):
        from harvest_rl.training.full_task_ppo import FullTaskPPO
        learner = FullTaskPPO(**frozen_ppo_config(0))
        self.collect(learner)
        storage = learner.alg.storage
        np.testing.assert_allclose(storage.rewards[:6,0,0].numpy(), [.02]+[.05]*4+[.5])
        self.assertEqual(storage.dones[:6,0,0].tolist(), [0]*5+[1])

    def test_penalties_override_progress_and_cutoff_bootstraps(self):
        for stop in ("failure", "deadline", "cutoff"):
            learner = NS(act=lambda _: np.zeros((1,14)), record=lambda *a, **kw: None)
            self.collect(learner, stop)
