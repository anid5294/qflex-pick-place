"""Stage 1 uses real learner terminal masks and synthetic physical samples."""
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


class AcquisitionTests(unittest.TestCase):
    def episode(self, kind="attached", *, learner=None, objective="acquisition_v1", deterministic=False):
        state = dict(apple_attached=[True], grasp_contact=[kind == "primed"],
                     carried=[False], released=[False])
        env = NS(get_state=lambda: state, episode_length_buf=[0], dense_timeout_reached=False)
        cycle = NS(deposited=set(), events=[])
        adapter = NS(task=NS(detached_seen=False, carried_seen=False), last_decision=None,
                     observation_view=None, stopped=False)
        records = []
        if learner is None:
            learner = NS(act=lambda *a, **kw: np.zeros((1,14)),
                         record=lambda *a, **kw: records.append(kw))
        policy = NS()
        def command(obs):
            policy.last_raw = learner.act(obs, deterministic=deterministic)
            policy.last_executed = policy.last_raw.copy()
            return policy.last_executed
        policy.command = command
        def action():
            policy.last_observation = {"policy": np.full((1,86), env.episode_length_buf[0], dtype=np.float32)}
            if adapter.stopped:
                return None
            if getattr(learner, "algorithm_name", "") == "ppo" and not deterministic:
                return policy.last_observation
            return command(policy.last_observation)
        adapter.action = action
        def step(_):
            env.episode_length_buf[0] += 1
            state["grasp_contact"][0] = True
            state["apple_attached"][0] = kind != "detached"
            adapter.stopped = kind == "failure"
            adapter.last_decision = NS(evidence=NS(
                calibrated_contacts=kind != "uncalibrated", opposing_grasp=kind != "touch",
                sample=0 if kind == "stale" else env.episode_length_buf[0],
                target_id="12" if kind == "wrong" else "15",
                physical_detachment_verified=kind == "detached"))
        env.step = step
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(task, "make_native_adapter", return_value=(adapter,policy,cycle)), \
             patch.object(task, "reward_proximity", return_value=(0.,None)), \
             patch.object(task, "terminal_observation", return_value={"policy": np.ones((1,86))}):
            trace = Path(tmp)/"episode.jsonl"
            result = task.collect_episode(NS(env=env),learner,{"evaluation_target":"15"},{},trace,
                task_limit_controls=1 if kind=="deadline" else 10,
                collection_limit_controls=2 if kind=="continue" else 1,
                objective=objective,deterministic=deterministic)
            return result, [json.loads(line) for line in trace.read_text().splitlines()], records

    def test_first_verified_grasp_stops_without_placement_or_extra_credit(self):
        result, rows, flags = self.episode("continue")
        self.assertEqual(len(rows), 1)
        self.assertTrue(result["acquisition_success"])
        self.assertFalse(result["success"] or rows[0]["named_placement_success"])
        self.assertEqual(result["return_sum"], .5)
        self.assertEqual(result["stop_reason"], "verified_attached_grasp")
        self.assertEqual(flags, [dict(terminated=True, truncated=False)])

    def test_real_qflex_replay_at_budget_boundary(self):
        from harvest_rl.training.acquisition_qflex import AcquisitionQflex
        learner = AcquisitionQflex(**frozen_config(0))
        self.episode(learner=learner)
        self.assertEqual(len(learner.replay), 1)
        self.assertEqual(learner.replay[0][2:4], (.5,1.))

    @unittest.skipUnless(importlib.util.find_spec("rsl_rl"), "Optional PPO dependency")
    def test_real_ppo_rollout_at_budget_boundary(self):
        from harvest_rl.training.full_task_ppo import FullTaskPPO
        learner = FullTaskPPO(**frozen_ppo_config(0))
        self.episode(learner=learner)
        self.assertEqual(learner.rollout_rows, 1)
        self.assertTrue(learner.alg.storage.dones[0,0,0])
        self.assertEqual(learner.alg.storage.rewards[0,0,0].item(), .5)

    def test_physical_failure_and_deadline_win(self):
        for kind in ("failure","deadline"):
            result, rows, flags = self.episode(kind)
            self.assertFalse(result["acquisition_success"])
            self.assertEqual(rows[0]["reward"], -10.)
            self.assertEqual(flags, [dict(terminated=True,truncated=False)])

    def test_only_attached_verified_grasp_counts(self):
        for kind in ("touch","uncalibrated","detached"):
            result, _, flags = self.episode(kind)
            self.assertFalse(result["acquisition_success"])
            self.assertEqual(flags, [dict(terminated=False,truncated=True)])
        for kind in ("stale","wrong"):
            with self.assertRaisesRegex(RuntimeError,"acquisition evidence"):
                self.episode(kind)
        with self.assertRaisesRegex(ValueError,"ungrasped"):
            self.episode("primed")

    def test_full_task_continues_and_evaluation_is_frozen(self):
        with self.assertRaisesRegex(ValueError,"Evaluation"):
            self.episode(deterministic=True)
        for frozen in (False, True):
            result, rows, flags = self.episode("continue",objective="full_task",deterministic=frozen)
            self.assertEqual(len(rows), 2)
            self.assertFalse(result["acquisition_success"])
            self.assertEqual(result["return_sum"], .5)
            self.assertEqual(len(flags), 0 if frozen else 2)

    def test_only_formation_pilot_can_select_stage_one(self):
        for profile,formation,backoff in (("comparison","bank",None),("pilot",None,None),
                                          ("pilot","bank","backoff")):
            with self.assertRaisesRegex(ValueError,"formation-only"):
                preflight(None,mode="cold",seed=0,schedule_seed=1000,episodes=2048,
                    transition_budget=2048,update_interval=1,episode_limit_controls=900,
                    wall_seconds=21600,checkpoint_every=512,experiment_profile=profile,
                    formation_bank=formation,backoff_bank=backoff,objective="acquisition_v1")
