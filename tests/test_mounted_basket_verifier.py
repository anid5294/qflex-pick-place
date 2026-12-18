"""Synthetic contract tests only; no simulator, torch or physical-success claim."""
from dataclasses import replace
import importlib.util
import math
from pathlib import Path
import sys
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
PKG = "_mounted_basket_test"
package = types.ModuleType(PKG)
package.__path__ = [str(ROOT / "harvest_rl/harvest_rl")]
sys.modules[PKG] = package


def load(name):
    spec = importlib.util.spec_from_file_location(PKG + "." + name,
        ROOT / "harvest_rl/harvest_rl" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


M = load("mounted_basket_verifier")
C = load("harvest_cycle")
GEOMETRY = M.BasketGeometry("basket", "floor", ("wall0", "wall1", "wall2", "wall3"))
FRUIT = M.FruitGeometry("A", "appleA", (.02, .02, .02), .16)
POLICY = M.VerificationPolicy(min_settle_samples=3, min_settle_duration_s=.06)


def verifier(fruits=(FRUIT,), **kwargs):
    return M.MountedBasketVerifier(GEOMETRY, fruits, hand_body_ids=("thumb", "index"),
                                  policy=kwargs.pop("policy", POLICY), **kwargs)


def frame(sample, *, position=(0., 0., .02), fruits=None, releases=None,
          contacts=None, basket=None, deposited=()):
    t = sample / 30
    if basket is None:
        basket = M.PoseTwist(t, (0., 0., 0.), (0., 0., 0., 1.))
    if fruits is None:
        fruits = (M.FruitObservation("A", "appleA", M.PoseTwist(t, position, (0., 0., 0., 1.))),)
    if releases is None:
        releases = tuple(M.ReleaseObservation(t, f.target_id, f.body_id, True, False, .04) for f in fruits)
    if contacts is None:
        contacts = (M.ContactObservation(t, "appleA", "floor", (0., 0., 1.6)),)
    return M.BasketFrame(sample, t, "basket", basket, tuple(fruits), tuple(releases), tuple(contacts),
                         True, "synthetic-calibration-not-physical-evidence", True, deposited)


def observe(v, f):
    return v.observe(f, now_s=f.time_s)


def settle(v, make_frame=frame, start=0, count=3):
    results = [observe(v, make_frame(i)) for i in range(start, start + count)]
    return results[-1]


class FloorMeasurementTests(unittest.TestCase):
    def rotated(self, i, *, gap=(0., 0.), continuous=True, z=.02, x=0., load=1.6):
        t = i/30
        q = (math.sin(math.pi/8), 0., 0., math.cos(math.pi/8))
        apple = M.FruitObservation("A", "appleA", M.PoseTwist(t, (x, 0., z), q))
        bounds = None if gap is None else M.FloorContact(*gap, continuous)
        contact = M.ContactObservation(t, "appleA", "floor", (0., 0., load), bounds)
        return frame(i, fruits=(apple,), contacts=(contact,))

    def test_rotated_box_requires_loaded_direct_floor_measurement(self):
        self.assertFalse(settle(verifier(), lambda i: self.rotated(i, gap=None)).fruits[0].inside_basket)
        self.assertTrue(settle(verifier(), self.rotated).fruits[0].physical_deposit_verified)
        for change in (dict(continuous=False), dict(gap=(-.0021, 0.)), dict(gap=(0., .0041)),
                       dict(load=-2.), dict(load=.1), dict(z=-.01), dict(z=.06),
                       dict(z=.14), dict(x=.175)):
            with self.subTest(change=change):
                result = settle(verifier(), lambda i: self.rotated(i, **change))
                self.assertTrue(result.valid)
                self.assertFalse(result.fruits[0].physical_deposit_verified)

    def test_bad_measurements_cannot_fall_back_to_passing_box(self):
        for bounds in (M.FloorContact(-.003, 0., True), M.FloorContact(0., .005, True),
                       M.FloorContact(0., 0., False)):
            def make(i):
                f = frame(i)
                return replace(f, contacts=(replace(f.contacts[0], floor=bounds),))
            self.assertFalse(settle(verifier(), make).fruits[0].physical_deposit_verified)

    def test_wrong_collider_or_malformed_bounds_invalid(self):
        f = self.rotated(1)
        for bad in (replace(f.contacts[0], body_b="wall0"), self.rotated(1, gap=(.002, .001)).contacts[0],
                    self.rotated(1, gap=(math.nan, 0.)).contacts[0]):
            self.assertFalse(observe(verifier(), replace(f, contacts=(bad,))).valid)

    def test_interrupted_contact_restarts_settle_clock(self):
        v = verifier()
        settle(v, self.rotated, count=2)
        observe(v, self.rotated(2, continuous=False))
        self.assertFalse(settle(v, self.rotated, start=3, count=2).fruits[0].physical_deposit_verified)
        self.assertTrue(observe(v, self.rotated(5)).fruits[0].physical_deposit_verified)

    def test_native_decoder_separates_walls_and_preserves_worst_gap(self):
        telemetry = load("mounted_native_telemetry")
        from importlib import import_module
        raw = import_module(PKG + ".mounted_contact_reports")
        def row(i, actor_first, face, gap):
            actors = ("/apple", "/basket")
            colliders = ("/apple/mesh", face)
            sign = 1 if actor_first else -1
            return raw.RawContact(i, *actors[::sign], *colliders[::sign],
                                  (0., 0., sign*.01), (0., 0., 0.), gap)
        rows = [row(10, True, "/floor", -.0005), row(11, False, "/floor", .0001),
                row(11, True, "/wall", -.01)]
        def decode(records):
            contacts, _ = telemetry.contacts_from_window(
                raw.ContactWindow(1, .02, .02, 2, tuple(records)), fruit_actor="/apple",
                basket_actor="/basket", basket_colliders={"/floor", "/wall"}, floor_contact_id="/floor",
                collider_owners={"/apple/mesh": "/apple", "/floor": "/basket", "/wall": "/basket"},
                impulse_on_actor0_sign=1)
            return {c.body_b: c for c in contacts}
        decoded = decode(rows)
        self.assertEqual(decoded["/floor"].force_on_a_w_n[2], 1.)
        self.assertEqual(decoded["/floor"].floor, M.FloorContact(-.0005, .0001, True))
        self.assertIsNone(decoded["/wall"].floor)
        self.assertFalse(decode(rows[1:])["/floor"].floor.continuous)
        self.assertFalse(decode([rows[0], rows[0]])["/floor"].floor.continuous)


class MovingFrameTests(unittest.TestCase):
    def test_default_requires_samples_and_elapsed_contiguous_time(self):
        v = verifier(policy=M.VerificationPolicy())
        result = settle(v, count=30)
        self.assertFalse(result.fruits[0].physical_deposit_verified)
        result = observe(v, frame(30))
        self.assertTrue(result.fruits[0].physical_deposit_verified)
        self.assertEqual(result.fruits[0].settled_samples, 31)

    def test_fast_translation_can_settle_in_basket_coordinates(self):
        v = verifier()
        def moving(i):
            t = i/30
            basket = M.PoseTwist(t, (5+t, -2, 1), (0., 0., 0., 1.), (1., 0., 0.))
            fruit = M.FruitObservation("A", "appleA", M.PoseTwist(t, (5+t, -2, 1.02),
                                      (0., 0., 0., 1.), (1., 0., 0.)))
            return frame(i, basket=basket, fruits=(fruit,))
        result = settle(v, moving)
        self.assertTrue(result.fruits[0].physical_deposit_verified)
        self.assertAlmostEqual(result.fruits[0].position_b_m[2], .02)
        self.assertAlmostEqual(sum(x*x for x in result.fruits[0].relative_velocity_b_m_s), 0.)

    def test_world_stationary_fruit_in_translating_basket_is_not_settled(self):
        v = verifier()
        def moving(i):
            t = i/30
            basket = M.PoseTwist(t, (0., 0., 0.), (0., 0., 0., 1.), (.2, 0., 0.))
            return frame(i, basket=basket)
        result = settle(v, moving)
        self.assertIn("relative_motion", result.fruits[0].reasons)
        self.assertFalse(result.fruits[0].physical_deposit_verified)

    def test_rotation_subtracts_omega_cross_offset_and_angular_velocity(self):
        v = verifier()
        def spinning(i):
            t, angle = i/30, 2*i/30
            c, s = math.cos(angle), math.sin(angle)
            basket = M.PoseTwist(t, (2., 3., 1.), (0., 0., math.sin(angle/2), math.cos(angle/2)),
                                (.4, -.3, 0.), (0., 0., 2.))
            fruit = M.FruitObservation("A", "appleA", M.PoseTwist(t,
                (2+.1*c, 3+.1*s, 1.02), basket.orientation_xyzw,
                (.4-.2*s, -.3+.2*c, 0.), (0., 0., 2.)))
            return frame(i, basket=basket, fruits=(fruit,))
        result = settle(v, spinning)
        self.assertTrue(result.fruits[0].physical_deposit_verified)
        self.assertLess(M._norm(result.fruits[0].relative_velocity_b_m_s), 1e-12)
        self.assertLess(M._norm(result.fruits[0].relative_angular_velocity_b_rad_s), 1e-12)

    def test_omitting_rotational_point_velocity_cannot_pass(self):
        v = verifier()
        def spinning(i):
            t = i/30
            basket = M.PoseTwist(t, (0., 0., 0.), (0., 0., 0., 1.), angular_velocity_w_rad_s=(0., 0., 2.))
            return frame(i, position=(.1, 0., .02), basket=basket)
        result = settle(v, spinning)
        self.assertFalse(result.fruits[0].physical_deposit_verified)
        self.assertAlmostEqual(result.fruits[0].relative_velocity_b_m_s[1], -.2)

    def test_tilt_and_quaternion_sign_use_measured_basket_frame(self):
        for sign in (1, -1):
            with self.subTest(sign=sign):
                v = verifier()
                angle = math.pi/4
                q = tuple(sign*x for x in (0., math.sin(angle/2), 0., math.cos(angle/2)))
                def tilted(i):
                    t = i/30
                    basket = M.PoseTwist(t, (1., 2., 3.), q)
                    fruit = M.FruitObservation("A", "appleA", M.PoseTwist(t,
                        (1+.02*math.sin(angle), 2., 3+.02*math.cos(angle)), q))
                    return frame(i, basket=basket, fruits=(fruit,))
                result = settle(v, tilted)
                self.assertTrue(result.fruits[0].physical_deposit_verified)
                self.assertLess(abs(result.fruits[0].position_b_m[0]), 1e-12)

    def test_fruit_spin_relative_to_basket_rejects_settling(self):
        v = verifier()
        def spinning(i):
            f = frame(i)
            fruit = replace(f.fruits[0], motion=replace(f.fruits[0].motion,
                                                      angular_velocity_w_rad_s=(0., 0., 1.)))
            return replace(f, fruits=(fruit,))
        self.assertFalse(settle(v, spinning).fruits[0].physical_deposit_verified)

    def test_full_rotated_extent_not_only_centre_must_fit(self):
        fruit = replace(FRUIT, half_extents_m=(.01, .04, .02))
        for orientation, inside in (((0., 0., 0., 1.), True),
                                    ((0., 0., math.sqrt(.5), math.sqrt(.5)), False)):
            v = verifier((fruit,))
            f = frame(0, position=(.12, 0., .02))
            observation = replace(f.fruits[0], motion=replace(f.fruits[0].motion, orientation_xyzw=orientation))
            result = observe(v, replace(f, fruits=(observation,)))
            self.assertEqual(result.fruits[0].inside_basket, inside)


class PhysicalSupportTests(unittest.TestCase):
    def test_rim_outside_under_floor_and_above_opening_rejected(self):
        for position in ((.15, 0., .02), (0., .14, .02), (0., 0., .115), (0., 0., -.02)):
            with self.subTest(position=position):
                result = settle(verifier(), lambda i: frame(i, position=position))
                self.assertFalse(result.fruits[0].inside_basket)
                self.assertFalse(result.fruits[0].physical_deposit_verified)

    def test_held_closed_hand_close_surface_or_hand_force_rejected(self):
        for change in (dict(held=True), dict(hand_open=False), dict(minimum_hand_separation_m=.001), dict(force=True)):
            def held(i):
                f = frame(i)
                if change.get("force"):
                    return replace(f, contacts=f.contacts+(M.ContactObservation(f.time_s, "appleA", "thumb", (.1, 0., 0.)),))
                return replace(f, releases=(replace(f.releases[0], **change),))
            result = settle(verifier(), held)
            self.assertFalse(result.fruits[0].released)
            self.assertFalse(result.fruits[0].physical_deposit_verified)

    def test_missing_zero_wrong_direction_and_tiny_support_forces_rejected(self):
        for force in (None, (0., 0., 0.), (0., 0., -.16), (.8, 0., 0.), (0., 0., 1e-6)):
            def unsupported(i):
                f = frame(i)
                return replace(f, contacts=() if force is None else (replace(f.contacts[0], force_on_a_w_n=force),))
            result = settle(verifier(), unsupported)
            self.assertFalse(result.fruits[0].support_chain_verified)

    def test_reverse_pair_sign_is_handled(self):
        def reversed_pair(i):
            f = frame(i)
            return replace(f, contacts=(M.ContactObservation(f.time_s, "floor", "appleA", (0., 0., -1.6)),))
        self.assertTrue(settle(verifier(), reversed_pair).fruits[0].physical_deposit_verified)

    def test_floor_force_with_impossible_geometry_is_not_support(self):
        result = settle(verifier(), lambda i: frame(i, position=(0., 0., .075)))
        self.assertTrue(result.fruits[0].inside_basket)
        self.assertFalse(result.fruits[0].support_chain_verified)

    def test_wall_and_unclassified_compound_root_are_not_floor(self):
        for body in ("wall0", "basket_root"):
            def wall(i):
                f = frame(i)
                return replace(f, contacts=(M.ContactObservation(f.time_s, "appleA", body, (0., 0., 2.)),))
            result = settle(verifier(other_body_ids=("basket_root",)), wall)
            self.assertTrue(result.valid)
            self.assertFalse(result.fruits[0].support_chain_verified)

    def test_pile_support_requires_prior_receipt_and_live_path_to_floor(self):
        b = M.FruitGeometry("B", "appleB", (.02, .02, .02), .16)
        v = verifier((FRUIT, b))
        def pile(i, credited=False, floor=True, hand=False):
            t = i/30
            fruits = (M.FruitObservation("A", "appleA", M.PoseTwist(t, (0., 0., .02), (0., 0., 0., 1.))),
                      M.FruitObservation("B", "appleB", M.PoseTwist(t, (0., 0., .06), (0., 0., 0., 1.))))
            contacts = [M.ContactObservation(t, "appleB", "appleA", (0., 0., 1.6))]
            if floor:
                contacts.append(M.ContactObservation(t, "appleA", "floor", (0., 0., 3.2)))
            if hand:
                contacts.append(M.ContactObservation(t, "appleA", "thumb", (0., 0., 2.)))
            return frame(i, fruits=fruits, contacts=contacts, deposited=("A",) if credited else ())
        result = settle(v, pile)
        self.assertTrue(result.fruits[0].physical_deposit_verified)
        self.assertFalse(result.fruits[1].support_chain_verified)
        result = settle(v, lambda i: pile(i, credited=True), start=3)
        self.assertTrue(result.fruits[1].physical_deposit_verified)
        self.assertIn(("appleB", "appleA", "floor"), result.fruits[1].support_paths)
        result = observe(v, pile(6, credited=True, floor=False))
        self.assertFalse(result.fruits[1].support_chain_verified)
        result = observe(v, pile(7, credited=True, hand=True))
        self.assertFalse(result.fruits[1].support_chain_verified)

    def test_inventory_receipt_cannot_precede_physical_verification(self):
        result = observe(verifier(), replace(frame(0), deposited_target_ids=("A",)))
        self.assertFalse(result.valid)

    def test_wrongly_paired_pile_force_with_no_surface_adjacency_is_rejected(self):
        b = M.FruitGeometry("B", "appleB", (.02, .02, .02), .16)
        v = verifier((FRUIT, b))
        def misplaced(i, credited=False):
            t = i/30
            fruits = (M.FruitObservation("A", "appleA", M.PoseTwist(t, (0., 0., .02), (0., 0., 0., 1.))),
                      M.FruitObservation("B", "appleB", M.PoseTwist(t, (.1, 0., .06), (0., 0., 0., 1.))))
            contacts = (M.ContactObservation(t, "appleA", "floor", (0., 0., 3.2)),
                        M.ContactObservation(t, "appleB", "appleA", (0., 0., 1.6)))
            return frame(i, fruits=fruits, contacts=contacts, deposited=("A",) if credited else ())
        settle(v, misplaced)
        result = settle(v, lambda i: misplaced(i, True), start=3)
        self.assertTrue(result.valid)
        self.assertFalse(result.fruits[1].support_chain_verified)


class ContinuityAndIntegrationTests(unittest.TestCase):
    def test_invalid_incomplete_identity_or_stale_evidence_fails_closed(self):
        mutations = (
            lambda f: replace(f, schema="other"), lambda f: replace(f, basket_id="other"),
            lambda f: replace(f, contacts_complete=False), lambda f: replace(f, calibrated_contacts=False),
            lambda f: replace(f, calibration_reference=""), lambda f: replace(f, releases=()),
            lambda f: replace(f, fruits=()),
            lambda f: replace(f, fruits=(replace(f.fruits[0], body_id="other"),)),
            lambda f: replace(f, basket=replace(f.basket, orientation_xyzw=(0., 0., 0., 2.))),
            lambda f: replace(f, contacts=(replace(f.contacts[0], force_on_a_w_n=(0., 0., float("nan"))),)),
            lambda f: replace(f, contacts=(replace(f.contacts[0], body_b="unknown"),)),
            lambda f: replace(f, contacts=f.contacts+f.contacts),
            lambda f: replace(f, releases=(replace(f.releases[0], time_s=0.),)),
            lambda f: replace(f, contacts=(replace(f.contacts[0], time_s=0.),)),
            lambda f: replace(f, basket=replace(f.basket, time_s=0.)),
        )
        for mutate in mutations:
            v = verifier()
            observe(v, frame(0)); observe(v, frame(1))
            result = observe(v, mutate(frame(2)))
            self.assertFalse(result.valid)
            self.assertFalse(result.retained_ids)
            result = observe(v, frame(3))
            self.assertEqual(result.fruits[0].settled_samples, 1)

    def test_stale_future_replay_and_nonconsecutive_time_break_settling(self):
        for now in (-1., 1.):
            v = verifier()
            self.assertFalse(v.observe(frame(0), now_s=now).valid)
        v = verifier()
        observe(v, frame(0)); observe(v, frame(1))
        self.assertFalse(observe(v, frame(1)).valid)
        result = observe(v, frame(2))
        self.assertEqual(result.fruits[0].settled_samples, 1)
        result = observe(v, frame(4))
        self.assertEqual(result.fruits[0].settled_samples, 1)
        self.assertFalse(result.fruits[0].physical_deposit_verified)

    def test_motion_interruption_requires_new_full_settling_interval(self):
        v = verifier()
        observe(v, frame(0)); observe(v, frame(1))
        bad = frame(2)
        fruit = replace(bad.fruits[0], motion=replace(bad.fruits[0].motion, linear_velocity_w_m_s=(1., 0., 0.)))
        self.assertEqual(observe(v, replace(bad, fruits=(fruit,))).fruits[0].settled_samples, 0)
        result = settle(v, start=3)
        self.assertTrue(result.fruits[0].newly_verified_deposit)

    def test_one_deposit_event_then_latched_spill_without_recredit(self):
        v = verifier()
        results = [observe(v, frame(i)) for i in range(5)]
        self.assertEqual(sum(r.fruits[0].newly_verified_deposit for r in results), 1)
        result = observe(v, frame(5, position=(.3, 0., .02)))
        self.assertTrue(result.fruits[0].spilled)
        self.assertFalse(result.retained_ids)
        result = settle(v, start=6)
        self.assertTrue(result.fruits[0].spilled)
        self.assertFalse(result.fruits[0].newly_verified_deposit)
        self.assertFalse(result.fruits[0].physical_deposit_verified)

    def test_retention_gap_is_unknown_not_a_fabricated_spill_or_recredit(self):
        for invalid_frame in (False, True):
            v = verifier()
            self.assertTrue(settle(v).fruits[0].newly_verified_deposit)
            if invalid_frame:
                bad = replace(frame(3), calibrated_contacts=False)
                self.assertFalse(observe(v, bad).valid)
            result = observe(v, frame(4))
            self.assertFalse(result.fruits[0].spilled)
            self.assertFalse(result.retained_ids)
            self.assertIn("unobserved_retention_interval", result.fruits[0].reasons)
            self.assertFalse(settle(v, start=5).fruits[0].newly_verified_deposit)

    def test_adapter_never_creates_named_success_or_overwrites_task_flags(self):
        result = settle(verifier())
        task = C.PhysicalEvidence(2, "A", True, physical_detachment_verified=True, released=True,
                                  extra_apple_assistance=True, unsafe_collision=True)
        combined = M.to_physical_evidence(task, result)
        self.assertFalse(combined.named_task_success)
        self.assertTrue(combined.extra_apple_assistance)
        self.assertTrue(combined.unsafe_collision)
        self.assertTrue(combined.physical_detachment_verified)
        self.assertEqual(combined.settled_relative_samples, 3)
        bad = replace(result, valid=False, fruits=())
        self.assertFalse(M.to_physical_evidence(task, bad).calibrated_contacts)
        for task in (replace(task, sample=1), replace(task, target_id="unknown")):
            with self.assertRaises(ValueError):
                M.to_physical_evidence(task, result)

    def test_harvest_cycle_still_requires_named_success_and_no_double_credit(self):
        target = C.FruitTarget("A", "tree1", 28, .16, 119, "a"*64)
        cycle, v = C.HarvestCycle((target,)), verifier()
        cycle.select("A", admitted=True, stance_stable=True)
        for i in range(3):
            result = observe(v, frame(i))
            task = C.PhysicalEvidence(i, "A", True, opposing_grasp=i < 2,
                                     physical_detachment_verified=i >= 1, released=i >= 2)
            cycle.observe(M.to_physical_evidence(task, result))
        self.assertFalse(cycle.deposited)
        # The external task now supplies a named signal; the adapter cannot invent it.
        # HarvestCycle requires30 samples independently of this short synthetic policy.
        for i in range(3, 30):
            result = observe(v, frame(i))
        task = C.PhysicalEvidence(29, "A", True, physical_detachment_verified=True,
                                  released=True, named_task_success=True)
        cycle.observe(M.to_physical_evidence(task, result))
        self.assertEqual(cycle.deposited, {"A"})
        self.assertAlmostEqual(cycle.payload_kg, .16)
        with self.assertRaises(ValueError):
            cycle.observe(M.to_physical_evidence(task, result))


if __name__ == "__main__":
    unittest.main()
