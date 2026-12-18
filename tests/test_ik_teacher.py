"""Teacher progression tests use synthetic measurements, not physical success."""
from types import SimpleNamespace as NS
from pathlib import Path
import io
import sys
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'harvest_rl'))
from harvest_rl.training.ik_teacher import PlacementTeacher


class TeacherTests(unittest.TestCase):
    def setUp(self):
        self.e = NS(num_envs=1, num_controlled_joints=14, active_target_id="30",
                    cfg=NS(action_mode="delta", mounted_spec=NS(inner_size_m=(.36,.32,.15)),
                           fruit=NS(half_extents=(.04,)*3), case_branches=[]),
                    _robot=NS(is_fixed_base=True, body_names=["left_hand_palm_link"]),
                    tracked_body_ids=[0], ctrl_joint_names=list(range(14)),
                    _joint_targets=torch.zeros(1,14), _stem_axis=torch.tensor([[0.,0.,1.]]),
                    _apple_center=torch.tensor([[.4,0.,1.1]]))
        self.teacher = PlacementTeacher(self.e, "30",
            dict(palm_minus_apple_m=[0,0,0],palm_quaternion_xyzw=[0,0,0,1]),
            dict.fromkeys(range(7,14),0.), io.StringIO())
        self.s = dict(apple_pos=self.e._apple_center.clone(),body_pos=torch.tensor([[[.3,0.,1.1]]]),
                      body_quat=torch.tensor([[[0.,0.,0.,1.]]]), root_pos=torch.tensor([[0.,0.,.8]]),
                      apple_attached=[True],break_external_force=[0.],carried=[False],
                      apple_lin_vel=torch.zeros(1,3),opposing_contact=[True],
                      released=[False],hand_open=[False])
        self.basket = torch.tensor([.15,.2,.58])

    def update(self, held=True):
        self.teacher._advance(self.s, self.basket, held)
        return self.teacher.phase

    def pull(self):
        for i in range(14):
            self.assertEqual(self.update(), 'approach')
        self.assertEqual(self.update(), 'pull')
        self.assertEqual(self.teacher.axis.tolist(), [-1.,0.,0.])

    def test_interrupted_grasp_and_break(self):
        self.update()
        self.update(False)
        self.pull()
        self.s['apple_attached'] = [False]
        self.assertEqual(self.update(False), 'stopped')
        self.assertEqual(self.teacher.stop_reason, 'invalid_break')

    def test_assisted_break_rejected(self):
        self.pull()
        self.s.update(apple_attached=[False], break_external_force=[1.])
        self.assertEqual(self.update(), 'stopped')

    def test_progression_requires_carry_alignment_and_release(self):
        self.pull()
        self.s['apple_attached'] = [False]
        self.assertEqual(self.update(), 'extract')
        def move(pos):
            self.s['apple_pos'][0] = pos
            self.s['body_pos'][0,0] = pos - torch.tensor([.1,0,0])
        move(self.teacher.extract)
        self.assertEqual(self.update(), 'extract')
        self.assertIsNone(self.teacher.route["lift_goal"])
        self.s['carried'] = [True]
        self.assertEqual(self.update(), 'transport')
        move(self.basket + torch.tensor([0.,0.,.6]))
        self.assertEqual(self.update(), "transport")
        move(self.basket + torch.tensor([.1,0.,.23]))
        self.assertEqual(self.update(), 'transport')
        move(self.basket + torch.tensor([.075,0.,.23]))
        self.s["apple_lin_vel"][0,0] = .1
        self.assertEqual(self.update(), 'transport')
        self.s["apple_lin_vel"].zero_()
        self.assertEqual(self.update(False), 'transport')
        move(self.basket + torch.tensor([0.,0.,.36]))
        self.assertEqual(self.update(), "transport")
        move(self.basket + torch.tensor([0.,0.,.22]))
        self.assertEqual(self.update(), 'release')
        self.assertEqual(self.update(False), 'release')
        self.s.update(hand_open=[True],opposing_contact=[False])
        self.assertEqual(self.update(False), 'withdraw')
        self.s['released'] = [True]
        self.assertEqual(self.update(False), 'settle')

    def test_branch_rejects_pull_before_motion(self):
        self.e.cfg.case_branches = [dict(start=(.365,-.1,1.1), end=(.365,.1,1.1),
                                       radius_start=.006, radius_end=.006)]
        for _ in range(15):
            self.update()
        self.assertEqual(self.teacher.phase, "stopped")
        self.assertEqual(self.teacher.stop_reason, "blocked_pull_corridor")

    def test_pressure_loss_freezes_arm_but_limits_finger_correction(self):
        self.pull()
        self.teacher.solver = NS(update=lambda s, q, *, thumb_goal_n: (q + thumb_goal_n*.001, {}))
        self.s["finger_contact_force"] = torch.tensor([[0.,0.,0.,0.,15.,0.,8.]])
        self.teacher.velocity.fill_(.002)
        delta = self.teacher._transfer(self.s, self.basket)
        self.assertTrue(self.teacher.paused)
        self.assertFalse(bool(delta[:7].any()))
        self.assertFalse(bool(self.teacher.velocity.any()))
        self.assertTrue(torch.allclose(delta[7:], torch.full((7,), .003)))

    def test_stem_release_unloads_arm_only(self):
        self.pull()
        self.s['apple_attached']=[False]
        self.update()
        self.s['ctrl_joint_pos']=torch.zeros(1,14)
        self.e._joint_targets[0,:3]=torch.tensor([-.042,.031,.01])
        delta=self.teacher._transfer(self.s,self.basket)
        self.assertTrue(torch.allclose(delta[:3],torch.tensor([.022,-.011,0.])))
        self.assertFalse(delta[3:].any())

    def test_grip_after_break_ignores_force_dropout_and_pauses_on_slip(self):
        self.pull()
        self.s["apple_attached"] = [False]
        self.assertEqual(self.update(), "extract")
        self.s["finger_contact_force"] = torch.zeros(1, 7)
        self.teacher.age = 1
        self.teacher._arm = lambda *args, **kwargs: torch.ones(7) * .001
        self.update(False)
        delta = self.teacher._transfer(self.s, self.basket)
        self.assertFalse(self.teacher.paused)
        self.assertFalse(bool(delta[7:].any()))
        self.s["apple_pos"][0, 2] -= .025
        self.update(False)
        self.assertFalse(bool(self.teacher._transfer(self.s, self.basket).any()))
        self.assertTrue(self.teacher.paused)
        for _ in range(30):
            self.update(False)
        self.assertEqual(self.teacher.stop_reason, "lost_grip")


class TeacherGeometry(unittest.TestCase):
    def test_adduction(self):
        from harvest_rl.training.ik_teacher import approach_bounds
        lo=torch.tensor([-.6,-.4])
        for angle,expected in [(-.166,-.158),(-.14,-.15),(.4,-.15)]:
            limited=approach_bounds(['pitch','left_shoulder_roll_joint'],lo,torch.tensor([0.,angle]),.008)
            self.assertAlmostEqual(float(limited[1]),expected,6)
            self.assertTrue(torch.equal(lo,torch.tensor([-.6,-.4])))

    def test_direction_is_hand_relative(self):
        from harvest_rl.training.ik_teacher import pull_axis
        stem=torch.tensor([0.,0.,1.])
        q=torch.tensor([0.,0.,0.,1.])
        a=pull_axis(q,stem,torch.tensor([-.2,-1.,.2]))
        b=pull_axis(torch.tensor([0.,0.,2**-.5,2**-.5]),stem,torch.tensor([1.,-.2,.2]))
        self.assertTrue(torch.allclose(a,torch.tensor([-.548836,-.697855,0.])/.88784,atol=.0001))
        self.assertTrue(torch.allclose(b,torch.stack([-a[1],a[0],a[2]]),atol=1e-6))
        self.assertIsNone(pull_axis(q,stem,stem))
