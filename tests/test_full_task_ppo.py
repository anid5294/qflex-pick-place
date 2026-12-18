"""PPO rollout, checkpoint, and shared collector regressions without Isaac."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "harvest_rl")]
from harvest_rl.training import qflex_full_task as task
from train_qflex_full_task import frozen_ppo_config


@unittest.skipUnless(importlib.util.find_spec("rsl_rl"), "Optional RSL-RL PPO dependency")
class FullTaskPPOTests(unittest.TestCase):
    def learner(self):
        import torch
        from harvest_rl.training.full_task_ppo import FullTaskPPO

        torch.set_num_threads(1)
        config = dict(frozen_ppo_config(0), rollout_steps=8, minibatches=2)
        return FullTaskPPO(**config)

    def test_actor_only_warm_start(self):
        import torch
        learner = self.learner()
        source = self.learner()
        with torch.no_grad():
            for parameter in source.policy.parameters():
                parameter.add_(.125)
        before = {k: v.clone() for k, v in learner.policy.state_dict().items()}
        rng = learner._rng.clone()
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "source.pt"
            source.save(checkpoint)
            learner.initialize_actor_from(checkpoint)
            for key, value in learner.policy.state_dict().items():
                want = source.policy.state_dict()[key] if key.startswith("actor.") else before[key]
                self.assertTrue(torch.equal(value, want), key)
            self.assertTrue(torch.equal(rng, learner._rng))
            self.assertFalse(learner.alg.optimizer.state)
            self.assertEqual((learner.transitions, learner.updates, learner.rollout_rows), (0, 0, 0))
            learner.act(np.zeros((1, 86), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "precede"):
                learner.initialize_actor_from(checkpoint)

    def test_shared_collector_updates_before_the_next_action(self):
        learner = self.learner()
        policy = task.QflexOnlyPolicy(learner)
        observation = {"policy": np.zeros((1, 86))}
        with patch.object(policy, "observe", return_value=observation), patch.object(policy, "command") as command:
            self.assertIs(policy(observation), observation)
            command.assert_not_called()
        milestones = dict(grasp_contact=False, detached=False, carried=False, released=False)
        state = dict(grasp_contact=[False], apple_attached=[True], carried=[False], released=[False])
        env = SimpleNamespace(get_state=lambda: state, episode_length_buf=[0], dense_timeout_reached=False)
        actions = []
        def step(command):
            actions.append(command.copy())
            env.episode_length_buf[0] += 1
        env.step = step
        sampled_update = []
        policy = SimpleNamespace()
        def command(observation):
            sampled_update.append(learner.updates)
            policy.last_raw = learner.act(observation)
            policy.last_executed = policy.last_raw.copy()
            return policy.last_executed
        policy.command = command
        def observe():
            policy.last_observation = {"policy": np.full((1, 86), env.episode_length_buf[0] / 10.)}
            return policy.last_observation
        adapter = SimpleNamespace(action=observe, last_decision=None, last_result=None,
                                  stopped=False, observation_view=None)
        cycle = SimpleNamespace(deposited=set(), events=[])
        def after_step(count):
            if count == 8:
                self.assertEqual(learner.rollout_rows, 8)
                learner.update()

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(task, "make_native_adapter", return_value=(adapter, policy, cycle)), \
             patch.object(task, "reward_state", return_value=milestones), \
             patch.object(task, "reward_proximity", return_value=(0., 0.)):
            trace = Path(directory) / "trace.jsonl"
            result = task.collect_episode(SimpleNamespace(env=env), learner,
                {"evaluation_target": "15"}, {}, trace, task_limit_controls=20,
                collection_limit_controls=9, after_step=after_step)
            rows = [json.loads(line) for line in trace.read_text().splitlines()]
        self.assertEqual(sampled_update, [0] * 8 + [1])
        self.assertEqual(len(actions), 9)
        self.assertEqual(learner.transitions, 9)
        self.assertEqual(learner.rollout_rows, 1)
        self.assertFalse(learner.alg.storage.dones[0, 0, 0])
        self.assertTrue(result["administrative_cutoff"])
        self.assertEqual(rows[-1]["owner"], "ppo")
        self.assertAlmostEqual(rows[-1]["next_observation"][0][0], .9)

    def test_raw_likelihood_storage_and_frozen_checkpoint(self):
        import torch
        from harvest_rl.training.full_task_ppo import FullTaskPPO

        learner = self.learner()
        obs = np.zeros((1, 86), dtype=np.float32)
        initial = learner.act(obs, deterministic=True)
        flags = (torch.get_rng_state().clone(), learner._rng.clone())
        for i in range(8):
            command = learner.act(obs)
            raw = learner.alg.transition.actions.clone()
            likelihood = learner.alg.transition.actions_log_prob.clone()
            with self.assertRaisesRegex(RuntimeError, "before sampling again"):
                learner.act(obs)
            learner.record(obs, command, float(command[0, 0]), obs, terminated=i == 0)
            torch.testing.assert_close(learner.alg.storage.actions[i], raw)
            torch.testing.assert_close(learner.alg.storage.actions_log_prob[i].flatten(), likelihood)
        self.assertTrue(learner.alg.storage.dones[0, 0, 0])
        self.assertTrue(torch.equal(torch.get_rng_state(), flags[0]))
        self.assertFalse(torch.equal(learner._rng, flags[1]))
        learner.update()
        self.assertEqual(learner.rollout_rows, 0)
        self.assertFalse(np.array_equal(initial, learner.act(obs, deterministic=True)))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "ppo.pt"
            learner.save(checkpoint)
            reloaded = FullTaskPPO.load(checkpoint)
            np.testing.assert_array_equal(reloaded.act(obs, deterministic=True), learner.act(obs, deterministic=True))
            self.assertEqual((reloaded.transitions, reloaded.updates, reloaded.rollout_rows), (8, 1, 0))

    def test_evaluator_loads_ppo_and_uses_frozen_shared_collection(self):
        from types import ModuleType
        from eval_qflex_full_task import execute, evaluation_result_present
        from harvest_rl.training import dense_acquisition_env, qflex_reset_variation
        from harvest_rl.training.qflex_comparison import canonical_sha256

        learner = self.learner()
        case = dict(case_id="case", tree_id="tree", target_id="15", native={},
                    admission={"receipt_sha256": "a" * 64})
        review = {"bounds": {"per_pick_steps": 900}, "initial_case": {}}
        handle = SimpleNamespace(env=SimpleNamespace(active_target_id="15"), close=lambda: None)
        binding = dict(mode="cold", algorithm="ppo", episode_limit_controls=900,
                       manifest_sha256="b" * 64, ppo_config_sha256=canonical_sha256(learner.config))

        def collect(handle, frozen, review, asset, trace, *, deterministic, task_limit_controls):
            self.assertTrue(deterministic)
            self.assertEqual(task_limit_controls, 900)
            self.assertEqual(trace.name, "case0000_ppo.jsonl")
            obs = np.zeros((1, 86), dtype=np.float32)
            np.testing.assert_array_equal(frozen.act(obs, deterministic=True),
                                          learner.act(obs, deterministic=True))
            return dict(success=False)

        app_module = ModuleType("isaaclab.app")
        app_module.AppLauncher = lambda **_: SimpleNamespace(app=SimpleNamespace(close=lambda: None))
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict(sys.modules, {"isaaclab": ModuleType("isaaclab"), "isaaclab.app": app_module}), \
             patch.object(dense_acquisition_env, "open_dense_episode", return_value=handle), \
             patch.object(qflex_reset_variation, "load_bank", return_value=None), \
             patch.object(qflex_reset_variation, "resolve_inputs", return_value=(review, {}, 42)), \
             patch.object(task, "collect_episode", side_effect=collect):
            checkpoint = Path(directory) / "ppo.pt"
            output = Path(directory) / "validation"
            learner.save(checkpoint)
            result = execute({"cases": [case]}, binding, ["case"], checkpoint, output)
            self.assertTrue(evaluation_result_present(output, checkpoint, binding))
            self.assertEqual((result["cases"], result["frozen_updates"], result["frozen_rollout_rows"]), (1, 0, 0))
