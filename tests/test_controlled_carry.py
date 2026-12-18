"""Controlled displacement in the mounted comparison, with no simulator."""
import math
from pathlib import Path
import sys
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'harvest_rl'))
from harvest_rl.task_logic import HarvestTracker, HarvestParams


class ControlledCarryTests(unittest.TestCase):
    def setUp(self):
        self.t = HarvestTracker(1, HarvestParams(.038, .16, 1., (0., 0., .58), mounted_carry=True), "cpu")
        for _ in range(5):
            self.step(detached=False)
        self.step()

    def step(self, x=0., z=1., *, palm=None, q=(0.,0.,0.,1.), contact=True, detached=True):
        pos = torch.tensor([[x, 0., z]])
        force = torch.tensor([[float(contact)]])
        self.t.update(detached=torch.tensor([detached]), apple_pos=pos, apple_speed=torch.zeros(1),
            palm_pos=pos - torch.tensor([[.1,0.,0.]]) if palm is None else torch.tensor([palm]),
            palm_quat_xyzw=torch.tensor([q]), thumb_forces=force, finger_forces=force,
            basket_normal_force_z=torch.zeros(1), hand_joint_pos=torch.ones(1,7), finite=torch.tensor([True]))
        return bool(self.t.carried[0])

    def test_lateral_downward_and_upward(self):
        for x,z in ((.07,1.),(0.,.93),(0.,1.07)):
            self.setUp()
            for _ in range(9):
                self.assertFalse(self.step(x,z))
            self.assertTrue(self.step(x,z))
            self.assertTrue(self.step(contact=False))

    def test_detachment_origin_and_reset(self):
        self.t.reset([0])
        for _ in range(6):
            self.step(.12,1.10,detached=False)
        for _ in range(15):
            self.assertFalse(self.step(.12,1.10))
        for _ in range(10):
            self.step(.19,1.10)
        self.assertTrue(self.t.carried.item())
        self.t.reset([0])
        self.assertFalse(self.t.carried.item())
        self.assertFalse(self.t.tracking_grip.item())
        self.assertFalse(self.t.detach_position.any())

    def test_wrist_rotation_keeps_pocket(self):
        # Rotate the palm 90 degrees around z while translating the fruit.
        a = math.sqrt(.5)
        for _ in range(10):
            self.step(.08, palm=(.08,-.1,1.), q=(0.,0.,a,a))
        self.assertTrue(self.t.carried.item())

    def test_slip_drop_and_regrasp_without_transport(self):
        for _ in range(12):
            self.assertFalse(self.step(.07, palm=(-.1,0.,1.)))
        for _ in range(12):
            self.assertFalse(self.step(.07,.9,contact=False))
        for _ in range(15):
            self.assertFalse(self.step(.07,.9))
        for _ in range(10):
            self.step(.14,.9)
        self.assertTrue(self.t.carried.item())

    def test_gap_breaks_streak_and_oscillation_does_not_accumulate(self):
        for i in range(20):
            self.assertFalse(self.step(.03 if i%2 else -.03))
        for _ in range(9):
            self.assertFalse(self.step(.07))
        self.assertFalse(self.step(.07,contact=False))
        for _ in range(20):
            self.assertFalse(self.step(.07))

    def test_missing_grasp_at_break_cannot_be_repaired_by_motion(self):
        self.t.reset([0])
        self.step(contact=False)
        for i in range(30):
            self.assertFalse(self.step(i*.005))
        self.assertTrue(self.t.evidence_failure.item())
