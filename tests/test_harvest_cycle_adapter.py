"""Pure/mock parked integration, not a physics or learned-policy rollout."""
import copy
from dataclasses import replace
import importlib.util
import math
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
PKG = '_parked_adapter_test'
package = types.ModuleType(PKG)
package.__path__ = [str(ROOT/'harvest_rl/harvest_rl')]
sys.modules[PKG] = package


def load(name):
    spec = importlib.util.spec_from_file_location(PKG+'.'+name, ROOT/'harvest_rl/harvest_rl'/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


A = load('harvest_cycle_adapter')
C = sys.modules[PKG+'.harvest_cycle']
V = sys.modules[PKG+'.mounted_basket_verifier']
TARGET = C.FruitTarget('A', 'tree1', 28, .16, 119, 'a'*64)


class Tensor:
    """Small recording tensor substitute; never imports torch."""
    def __init__(self, values): self.values = copy.deepcopy(values)
    def __getitem__(self, key):
        result = self.values[key]
        return Tensor(result) if isinstance(result, list) else result
    def tolist(self): return copy.deepcopy(self.values)
    def new_tensor(self, value): return Tensor(value)
    def clone(self): return Tensor(self.values)
    def __sub__(self, other):
        def sub(a, b): return [sub(x, y) for x, y in zip(a, b)] if isinstance(a, list) else a-b
        return Tensor(sub(self.values, other.values))


def native_env():
    state = {key: Tensor([False]) for key in ('basket_supported', 'apple_settled_in_basket', 'released', 'success')}
    state['success'] = Tensor([True])  # Old stationary flag must NOT leak into named success.
    state['placed_steps'] = Tensor([999])
    env = types.SimpleNamespace(num_envs=1, num_controlled_joints=14,
        cfg=types.SimpleNamespace(action_mode='delta'), _robot=types.SimpleNamespace(is_fixed_base=True),
        _apple_center=Tensor([[0., 0., 0.]]), scene=types.SimpleNamespace(env_origins=Tensor([[1., 0., 0.]])),
        mounted_task_contract=A.TASK_NAME, get_state=lambda: state)
    env._basket_pos = Tensor([[100., 100., 100.]])
    return env


def telemetry(i):
    t = i/30
    basket = V.PoseTwist(t, (2., 1., .7), (0., 0., 0., 1.))
    fruit = V.FruitObservation('A', 'apple', V.PoseTwist(t,
        (2., 1., .9 if i < 2 else .72), (0., 0., 0., 1.)))
    release = V.ReleaseObservation(t, 'A', 'apple', i >= 2, i < 2, .3 if i >= 2 else 0.)
    contacts = (V.ContactObservation(t, 'apple', 'floor', (0., 0., 1.6)),) if i >= 2 else ()
    frame = V.BasketFrame(i, t, 'basket', basket, (fruit,), (release,), contacts,
                           True, 'synthetic-not-runtime-calibration', True)
    signals = A.ParkedTaskSignals(i, t, 'A', attached=i == 0, sustained_grasp=i < 2,
        opposing_grasp=i < 2, carried=i >= 1, released=i >= 2, failure_code=0)
    return frame, signals


def verifier():
    return V.MountedBasketVerifier(V.BasketGeometry('basket', 'floor', ('w0', 'w1', 'w2', 'w3')),
        (V.FruitGeometry('A', 'apple', (.02, .02, .02), .16),), hand_body_ids=('thumb',))


class TaskPredicateTests(unittest.TestCase):
    def test_full_named_predicate_requires_executed_grasp_detach_carry_release_and_settle(self):
        task, v = A.MountedSingleFruitTask('A'), verifier()
        for i in range(33):
            f, s = telemetry(i)
            result = task.observe(s, f, v.observe(f, now_s=s.time_s))
            self.assertIsNone(result.stop_reason)
            self.assertEqual(result.evidence.named_task_success, i == 32)
        self.assertEqual(result.task_name, 'parked_mounted_single_fruit_harvest_v1')
        with self.assertRaises(ValueError):
            task.observe(s, f, v.observe(f, now_s=s.time_s))

    def test_preplaced_fruit_cannot_replace_physical_prefix(self):
        f, s = telemetry(3)
        result = A.MountedSingleFruitTask('A').observe(s, f, verifier().observe(f, now_s=s.time_s))
        self.assertEqual(result.stop_reason, 'detached_without_verified_grasp')
        self.assertFalse(result.evidence.named_task_success)

    def test_settled_feedback_can_enable_withdrawal_before_long_release_distance(self):
        task, v = A.MountedSingleFruitTask('A'), verifier()
        env = native_env(); view = A.MeasuredBasketEnvView(env)
        for i in range(33):
            f, s = telemetry(i)
            if i >= 2:s = replace(s, released=False)  # Native >18cm release not met until withdrawal.
            result = v.observe(f, now_s=s.time_s)
            decision = task.observe(s, f, result)
        view.refresh(f, result, decision)
        state = view.get_state()
        self.assertTrue(state['basket_supported'][0])
        self.assertTrue(state['apple_settled_in_basket'][0])
        self.assertFalse(state['released'][0])
        self.assertFalse(decision.evidence.named_task_success)
        f,s=telemetry(33)
        final=task.observe(s,f,v.observe(f,now_s=s.time_s))
        self.assertTrue(final.evidence.named_task_success)

    def test_native_failure_assistance_timeout_or_motion_stops_before_policy(self):
        for kwargs in ({'failure_code': 1}, {'extra_apple_assistance': True}, {'fallen': True},
                       {'unsafe_collision': True}, {'time_limit_reached': True}, {'base_linear_speed_m_s': .1}):
            f, s = telemetry(0)
            result = A.MountedSingleFruitTask('A').observe(replace(s, **kwargs), f,
                verifier().observe(f, now_s=s.time_s))
            self.assertIsNotNone(result.stop_reason)
            self.assertFalse(result.evidence.named_task_success)

    def test_tilt_or_moving_basket_rejected_for_legacy_world_axis_transfer(self):
        f, s = telemetry(0)
        for basket in (replace(f.basket, linear_velocity_w_m_s=(.1, 0., 0.)),
                       replace(f.basket, angular_velocity_w_rad_s=(0., 0., .1)),
                       replace(f.basket, orientation_xyzw=(math.sin(.1), 0., 0., math.cos(.1)))):
            f1 = replace(f, basket=basket)
            result = A.MountedSingleFruitTask('A').observe(s, f1, verifier().observe(f1, now_s=s.time_s))
            self.assertEqual(result.stop_reason, 'outside_parked_level_controller_contract')

    def test_stale_or_wrong_target_signals_rejected(self):
        f, s = telemetry(0)
        for bad in (replace(s, target_id='other'), replace(s, time_s=1.), replace(s, sample=1)):
            with self.assertRaises(ValueError):
                A.MountedSingleFruitTask('A').observe(bad, f, verifier().observe(f, now_s=f.time_s))

    def test_com_point_velocity_is_transformed_not_assumed(self):
        motion = A.motion_at_frame_origin(time_s=1., position_w_m=(0., 0., 0.),
            orientation_xyzw=(0., 0., 0., 1.), com_linear_velocity_w_m_s=(.2, 0., 0.),
            angular_velocity_w_rad_s=(0., 2., 0.), center_of_mass_b_m=(0., 0., .1))
        self.assertEqual(motion.linear_velocity_w_m_s, (0., 0., 0.))


class AdapterTests(unittest.TestCase):
    def setup_adapter(self, reader=None):
        env, cycle = native_env(), C.HarvestCycle((TARGET,))
        cycle.select('A', admitted=True, stance_stable=True)
        index = [0]
        def read(_env):
            value = telemetry(index[0]); index[0] += 1
            return value
        calls = []
        action = object()
        def skill(observation):
            calls.append(observation)
            return action
        factory = Mock(return_value=skill)
        def observations(view):
            return dict(basket=view.basket_pos.tolist(), state=view.get_state())
        adapter = A.HarvestCycleAdapter(env, types.SimpleNamespace(observation_dim=72, action_dim=14),
            cycle, verifier(), reader=reader or read, observation_builder=observations, hybrid_factory=factory)
        return adapter, env, cycle, calls, action, factory

    def test_real_measured_basket_point_reaches_policy_without_mutating_old_buffers(self):
        adapter, env, cycle, calls, action, factory = self.setup_adapter()
        self.assertIs(adapter.action(), action)
        self.assertEqual(calls[0]['basket'], [[1., 1., .7]])  # actual world point minus env origin
        self.assertEqual(env._basket_pos.tolist(), [[100., 100., 100.]])
        self.assertFalse(calls[0]['state']['success'][0])
        self.assertTrue(env.get_state()['success'][0])
        factory.assert_called_once()

    def test_one_named_harvest_credits_once_and_never_resets_world_or_changes_actions(self):
        adapter, env, cycle, calls, action, _ = self.setup_adapter()
        for i in range(33):
            result = adapter.action()
            self.assertIs(result, action if i < 32 else None)
        self.assertEqual(cycle.deposited, {'A'})
        self.assertEqual(cycle.phase, C.Phase.STOW)
        self.assertEqual(len(calls), 32)
        self.assertAlmostEqual(cycle.payload_kg, .16)
        with self.assertRaises(ValueError):
            adapter.action()
        self.assertEqual(cycle.failures, 0)

    def test_reader_error_stops_and_counts_once_without_retry(self):
        adapter, _, cycle, calls, _, _ = self.setup_adapter(Mock(side_effect=ValueError('missing physical contacts')))
        with self.assertRaisesRegex(ValueError, 'missing physical contacts'):
            adapter.action()
        self.assertEqual(cycle.failures, 1)
        self.assertFalse(calls)
        with self.assertRaises(ValueError):
            adapter.action()
        self.assertEqual(cycle.failures, 1)

    def test_replayed_step_stops_before_second_action(self):
        adapter, _, cycle, calls, _, _ = self.setup_adapter(lambda env: telemetry(0))
        adapter.action()
        with self.assertRaisesRegex(ValueError, 'rolled-back'):
            adapter.action()
        self.assertEqual(len(calls), 1)
        self.assertEqual(cycle.failures, 1)

    def test_motion_guard_emits_no_action_and_preserves_failure(self):
        def reader(env):
            f, s = telemetry(0)
            return f, replace(s, base_angular_speed_rad_s=.1)
        adapter, _, cycle, calls, _, _ = self.setup_adapter(reader)
        self.assertIsNone(adapter.action())
        self.assertEqual(cycle.phase, C.Phase.REVIEW)
        self.assertEqual(cycle.failures, 1)
        self.assertFalse(calls)

    def test_old_environment_or_stopped_group_never_constructs_controller(self):
        env = native_env()
        policy = types.SimpleNamespace(observation_dim=72, action_dim=14)
        cycle = C.HarvestCycle((TARGET,), prior_failures=3)
        factory = Mock()
        with self.assertRaises(ValueError):
            A.HarvestCycleAdapter(env, policy, cycle, verifier(), reader=Mock(), observation_builder=Mock(), hybrid_factory=factory)
        factory.assert_not_called()
        cycle = C.HarvestCycle((TARGET,)); cycle.select('A', admitted=True, stance_stable=True)
        env.mounted_task_contract = 'legacy'
        with self.assertRaisesRegex(ValueError, 'no-auto-reset'):
            A.HarvestCycleAdapter(env, policy, cycle, verifier(), reader=Mock(), observation_builder=Mock(), hybrid_factory=factory)
        factory.assert_not_called()

    def test_controller_phase_clock_starts_at_zero_after_declared_native_prime(self):
        env=native_env();env.episode_length_buf=Tensor([1])
        view=A.MeasuredBasketEnvView(env)
        self.assertEqual(view.episode_length_buf.tolist(),[0])
        self.assertEqual(env.episode_length_buf.tolist(),[1])
        env.episode_length_buf=Tensor([2])
        self.assertEqual(view.episode_length_buf.tolist(),[1])


if __name__ == '__main__':
    unittest.main()
