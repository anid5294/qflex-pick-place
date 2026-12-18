"""Full-task Qflex reward and controller-ownership invariants, SDK-free."""
import importlib.util
from pathlib import Path
import unittest
from types import SimpleNamespace


SOURCE = Path(__file__).resolve().parents[1] / "harvest_rl/harvest_rl/training/qflex_full_task.py"
SPEC = importlib.util.spec_from_file_location("qflex_full_task", SOURCE)
task = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(task)


class FullTaskRewardTests(unittest.TestCase):
    def test_transport_rewards_motion_and_ignores_eligibility_changes(self):
        def transport(distance, *, detached, grasp, released=False):
            env = SimpleNamespace(_grasp_point=lambda: [SimpleNamespace(tolist=lambda: [0., 0., 0.])])
            view = SimpleNamespace(basket_pos=[SimpleNamespace(tolist=lambda: [0., 0., 0.])])
            state = {"apple_pos": [SimpleNamespace(tolist=lambda: [distance, 0., 0.])]}
            milestones = dict(detached=detached, grasp_contact=grasp, released=released, carried=False)
            _, potential = task.reward_proximity(env, view, state, milestones)
            return potential

        attached = transport(.10, detached=False, grasp=True)
        first_held = transport(.10, detached=True, grasp=True)
        unheld = transport(.10, detached=True, grasp=False)
        regrasp = transport(.10, detached=True, grasp=True)
        near = transport(.05, detached=True, grasp=True)
        released = transport(.04, detached=True, grasp=False, released=True)

        self.assertIsNone(attached)
        self.assertIsNone(unheld)
        self.assertEqual(task.transport_delta(attached, first_held), 0.)
        self.assertEqual(task.transport_delta(first_held, unheld), 0.)
        self.assertEqual(task.transport_delta(unheld, regrasp), 0.)
        self.assertEqual(task.transport_delta(first_held, regrasp), 0.)
        self.assertGreater(task.transport_delta(regrasp, near), 0.)
        self.assertLess(task.transport_delta(near, regrasp), 0.)
        self.assertGreater(task.transport_delta(near, released), 0.)

    def test_initial_uncalibrated_contact_has_no_verified_milestones(self):
        adapter = SimpleNamespace(last_decision=None,
            task=SimpleNamespace(detached_seen=False, carried_seen=False))
        state = task.reward_state(adapter)
        self.assertFalse(any(state.values()))
        self.assertEqual(sum(task.stage_reward(set(), state).values()), 0.)

    def test_progress_is_signed_and_staying_still_pays_nothing(self):
        state = dict.fromkeys(("grasp_contact", "detached", "carried", "released"), False)
        far, near = task.proximity(.40), task.proximity(.10)
        approaching = task.stage_reward(set(), state, approach_progress=near-far)
        retreating = task.stage_reward(set(), state, approach_progress=far-near)
        self.assertGreater(approaching["approach_progress"], 0.)
        self.assertEqual(sum(approaching.values()) + sum(retreating.values()), 0.)
        self.assertEqual(sum(task.stage_reward(set(), state).values()), 0.)

    def test_detachment_and_grasp_are_not_task_success(self):
        before = dict(grasp_contact=False, detached=False, carried=False, released=False)
        after = dict(grasp_contact=True, detached=True, carried=False, released=False)
        paid = set()
        terms = task.stage_reward(paid, after)
        self.assertEqual(terms["grasp_contact"], .5)
        self.assertEqual(terms["detached"], 2.)
        self.assertEqual(terms["named_placement"], 0.)
        self.assertEqual(sum(task.stage_reward(paid, before).values()), 0.)
        self.assertEqual(sum(task.stage_reward(paid, after).values()), 0.)

    def test_release_requires_verified_carry_and_inside_basket_and_pays_once(self):
        evidence = SimpleNamespace(calibrated_contacts=True, opposing_grasp=False,
                                   released=True, inside_basket=False)
        adapter = SimpleNamespace(last_decision=SimpleNamespace(evidence=evidence),
            task=SimpleNamespace(detached_seen=True, carried_seen=True))
        paid = {"grasp_contact", "detached", "carried"}
        self.assertEqual(task.stage_reward(paid, task.reward_state(adapter))["released"], 0.)
        evidence.inside_basket = True
        self.assertEqual(task.stage_reward(paid, task.reward_state(adapter))["released"], 1.)
        evidence.released = False
        task.stage_reward(paid, task.reward_state(adapter))
        evidence.released = True
        self.assertEqual(task.stage_reward(paid, task.reward_state(adapter))["released"], 0.)

    def test_only_external_named_success_pays_terminal_bonus(self):
        state = dict(grasp_contact=True, detached=True, carried=True, released=True)
        self.assertEqual(task.stage_reward(set(), state, success=True)["named_placement"], 20.)
        for terminal in ("failure", "deadline"):
            paid = set()
            terms = task.stage_reward(paid, state, approach_progress=.5,
                                      transport_progress=.5, **{terminal: True})
            self.assertEqual(sum(terms.values()), -10.)
            self.assertFalse(paid)
        with self.assertRaises(ValueError):
            task.stage_reward(set(), state, success=True, failure=True)


if __name__ == "__main__":
    unittest.main()
