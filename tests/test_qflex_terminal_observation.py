"""Final-sample replay regressions without simulator or controller execution."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harvest_rl"))
from harvest_rl.training import qflex_full_task as task


class Tensor(np.ndarray):
    def new_tensor(self, values):
        return np.asarray(values).view(Tensor)


def tensor(values):
    return np.asarray(values).view(Tensor)


class TerminalObservationTests(unittest.TestCase):
    def test_current_sample_and_verified_support_without_an_action(self):
        for verified in (False, True):
            with self.subTest(verified=verified):
                state = {key: tensor([False]) for key in
                    ("basket_supported", "apple_settled_in_basket", "placed_steps", "success")}
                state["released"] = tensor([True])
                state["carried"] = tensor([True])
                env = SimpleNamespace(
                    episode_length_buf=tensor([7]), max_episode_length=10, active_target_id="15",
                    get_state=lambda: dict(state), scene=SimpleNamespace(env_origins=tensor([[0., 0., 0.]])),
                    _apple_center=tensor([[0., 0., 0.]]))
                frame = SimpleNamespace(sample=7, time_s=7/30, basket_id="basket",
                    calibrated_contacts=True, calibration_reference="physical",
                    basket=SimpleNamespace(position_w_m=(1., 2., 3.)))
                fruit = SimpleNamespace(target_id="15", released=True, inside_basket=True,
                    support_chain_verified=True, settled_samples=30,
                    physical_deposit_verified=True, spilled=False)
                result = SimpleNamespace(sample=7 if verified else 6, valid=True, fruits=(fruit,))

                def build(view):
                    # These values must come from current measured telemetry.
                    obs = tensor(np.zeros((1, 82)))
                    obs[0, :3] = view.basket_pos[0]
                    return {"policy": obs}

                policy = task.QflexOnlyPolicy(SimpleNamespace(config={"obs_dim": 86}))
                policy.bind(SimpleNamespace(_env=env))
                policy.latest_frame = frame
                policy.actions = 4
                before = policy.last_observation
                torch = SimpleNamespace(cat=lambda items, dim: tensor(np.concatenate(items, axis=dim)))
                with patch.dict(sys.modules, {"torch": torch}):
                    observation = task.terminal_observation(
                        SimpleNamespace(last_result=result, observation_builder=build), policy)["policy"]
                self.assertEqual(observation.shape, (1, 86))
                np.testing.assert_array_equal(observation[0, :3], [1., 2., 3.])
                self.assertAlmostEqual(observation[0, -1], .3)
                self.assertEqual(observation[0, -2], float(verified))
                self.assertEqual(observation[0, -3], float(verified))
                self.assertEqual(policy.actions, 4)
                self.assertIs(policy.last_observation, before)
                policy.latest_frame = SimpleNamespace(sample=6)
                with self.assertRaisesRegex(ValueError, "terminal telemetry"):
                    task.terminal_observation(SimpleNamespace(), policy)

    def test_collector_records_final_state_and_terminal_mask(self):
        for outcome in ("success", "failure", "deadline", "cutoff"):
            with self.subTest(outcome=outcome), tempfile.TemporaryDirectory() as directory:
                policy = SimpleNamespace(last_observation={"policy": np.zeros((1, 86))},
                    last_raw=np.zeros((1, 14)), last_executed=np.zeros((1, 14)))
                state = dict(grasp_contact=[False], apple_attached=[True],
                             carried=[False], released=[False])
                env = SimpleNamespace(get_state=lambda: state, episode_length_buf=[0],
                                      dense_timeout_reached=False)
                def step(action):
                    env.episode_length_buf[0] += 1
                env.step = step
                cycle = SimpleNamespace(deposited=set(), events=[])
                adapter = SimpleNamespace(stopped=False, last_decision=None, last_result=None,
                                          observation_view=None)
                calls = 0
                def action():
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        return np.zeros((1, 14))
                    policy.last_observation = {"policy": np.ones((1, 86))}
                    if outcome == "success":
                        cycle.deposited.add("15")
                        adapter.last_decision = SimpleNamespace(
                            evidence=SimpleNamespace(named_task_success=True))
                        adapter.last_result = SimpleNamespace(valid=True, retained_ids={"15"})
                    adapter.stopped = outcome in ("success", "failure")
                    return None if adapter.stopped else np.zeros((1, 14))
                adapter.action = action
                recorded = []
                learner = SimpleNamespace(record=lambda *args, **kwargs: recorded.append((args, kwargs)))
                milestones = dict(grasp_contact=False, detached=False, carried=False, released=False)
                trace = Path(directory) / "trace.jsonl"
                with patch.object(task, "make_native_adapter", return_value=(adapter, policy, cycle)), \
                     patch.object(task, "reward_state", return_value=milestones), \
                     patch.object(task, "reward_proximity", return_value=(0., 0.)), \
                     patch.object(task, "terminal_observation", return_value={"policy": np.full((1,86), 7.)}):
                    result = task.collect_episode(SimpleNamespace(env=env), learner,
                        {"evaluation_target": "15"}, {}, trace,
                        task_limit_controls=1 if outcome == "deadline" else 10,
                        collection_limit_controls=1)
                args, flags = recorded[0]
                terminal = outcome != "cutoff"
                np.testing.assert_array_equal(args[3], np.full((1,86), 7. if terminal else 1.))
                self.assertEqual(flags, dict(terminated=terminal, truncated=not terminal))
                row = json.loads(trace.read_text())
                self.assertEqual(row["next_observation"], args[3].tolist())
                self.assertEqual(result["controls"], 1)


if __name__ == "__main__":
    unittest.main()
