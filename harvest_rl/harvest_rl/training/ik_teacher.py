"""Training-only measured IK teacher. Only the native collector can award a deposit."""
import json
import math

import torch

from ..bounded_ik import bounded_dls
from ..compat import as_torch
from ..extraction_corridor import select_corridor
from ..grasp_route import segment_distance
from ..finger_contact_ik import FingerContactIK, rotate


def pull_axis(orientation, stem, toward):
    """Keep the pull transverse to the stem and on the robot-facing side."""
    across = toward - torch.dot(stem, toward)*stem
    if abs(float(stem.norm())-1) > .001 or float(across.norm()) < .01:
        return None
    radial = across / across.norm()
    # Palm-frame direction measured at the first successful training pull
    # (teacher_collection_01, samples 145 to 151). Never use world coordinates.
    guide = rotate(orientation, orientation.new_tensor([-.548836, -.697855, -.460192]))
    guide = guide - torch.dot(stem, guide)*stem
    if float(guide.norm()) < .1:
        return radial
    guide = guide/guide.norm()
    # Keep a well-aligned radial pull. Do not extrapolate to lateral or
    # outward grasps far from the measured closing posture.
    alignment = float(torch.dot(guide, radial))
    if math.cos(math.radians(45)) <= alignment < math.cos(math.radians(5)):
        return guide
    return radial


def approach_bounds(names, lower, current, limit):
    """Limit shoulder adduction in teacher IK only. Never edit physical limits."""
    idx = list(names).index('left_shoulder_roll_joint')
    result = lower.clone()
    # Two approach impacts at -0.178 / -0.180 rad. Respect per-tick bounds
    # even when the screened initial pose already lies inside the margin.
    result[idx] = torch.maximum(lower[idx], (current[idx]+limit).clamp(max=-.15))
    return result


class PlacementTeacher:
    """One formation start. No reset, fruit writes, verifier overrides or RL updates."""

    algorithm_name = "scripted_reference"
    config = {"obs_dim": 86}

    def __init__(self, env, target_id, pose, fingers, stream):
        if (env.num_envs != 1 or env.cfg.action_mode != "delta" or env.num_controlled_joints != 14
                or not env._robot.is_fixed_base or set(env.ctrl_joint_names[7:]) != set(fingers)
                or env._robot.body_names[env.tracked_body_ids[0]] != "left_hand_palm_link"):
            raise ValueError("Expected fixed G1 with left palm and seven arm plus seven hand deltas")
        self.env, self.target_id, self.stream = env, str(target_id), stream
        tensor = env._joint_targets.new_tensor
        self.offset = tensor(pose["palm_minus_apple_m"])
        self.quat = tensor(pose["palm_quaternion_xyzw"])
        self.fingers = tensor([fingers[k] for k in env.ctrl_joint_names[7:]])
        self.phase = "approach"
        self.step = self.streak = self.lost = self.age = 0
        self.sample = None
        self.route = None
        self.stop_reason = None
        self.paused = False

    def _enter(self, phase):
        self.phase, self.age = phase, 0

    def _hold(self, reason):
        self.stop_reason = reason
        self._enter("stopped")

    def _arm(self, s, error, orientation, weight, *, offset=None, limit=.018):
        from ..hybrid_policy import _held_point_jacobian, _orientation_error_xyzw
        e = self.env
        jac = as_torch(e._robot.root_physx_view.get_jacobians())[
            0, int(e.tracked_body_ids[0])-1, :, e.ctrl_joint_ids[:7]].clone()
        if offset is not None:
            jac[:3] = _held_point_jacobian(jac, offset)
        jac[3:] *= weight
        angular = _orientation_error_xyzw(orientation, s["body_quat"][0, 0])
        residual = torch.cat((error.clamp(-.015, .015), weight * angular.clamp(-.15, .15)))
        measured = s["ctrl_joint_pos"][0, :7]
        current = e._joint_targets[0, :7]
        lo, hi = e._ctrl_lower[0, :7], e._ctrl_upper[0, :7]
        margin = .03 if self.phase == "approach" else .055
        reference = current.clamp(measured-margin, measured+margin).clamp(lo, hi)
        if self.phase == "approach" or (self.phase == "pull" and getattr(self, "constrained", False)):
            lo = approach_bounds(e.ctrl_joint_names[:7], lo, reference, limit)
        delta, _ = bounded_dls(jac, .35*residual, (lo-reference).clamp(-limit, limit),
                               (hi-reference).clamp(max=limit), damping=.03)
        return reference + delta - current

    def _acquire(self, s, held):
        change = torch.zeros_like(self.env._joint_targets[0])
        if held and not (getattr(self, "constrained", False) and self.step < 120):
            return change
        if self.step < 120:
            target = s["apple_pos"][0] + self.offset
            if self.step == 80:
                roll = list(self.env.ctrl_joint_names[:7]).index("left_shoulder_roll_joint")
                self.constrained = float(self.env._joint_targets[0, roll]) <= -.149
            if getattr(self, "constrained", False):
                # Track the fruit centre in the successful training grasp frame
                # while allowing wrist rotation at the adduction bound.
                offset = rotate(s["body_quat"][0, 0], target.new_tensor([.1343, -.0512, -.0054]))
                error = s["apple_pos"][0] - s["body_pos"][0, 0] - offset
                change[:7] = self._arm(s, error, self.quat, .035, offset=offset, limit=.008)
            else:
                change[:7] = self._arm(s, target-s["body_pos"][0, 0], self.quat, .2, limit=.008)
            change[7:] = (self.fingers-self.env._joint_targets[0, 7:]).clamp(-.012, .012)
        else:
            if self.phase == "approach":
                self._enter("close")
                self.solver = FingerContactIK(self.env)
            current = self.env._joint_targets[0, 7:]
            goal, _ = self.solver.update(s, current.clone())
            change[7:] = (goal-current).clamp(-.005, .005)
        return change

    def _start_pull(self, s):
        apple, palm = s["apple_pos"][0], s["body_pos"][0, 0]
        self.orientation = s["body_quat"][0, 0].clone()
        self.pocket = rotate(torch.cat((-self.orientation[:3], self.orientation[3:])), apple-palm)
        self.start = apple.clone()
        self.goal = apple.clone()
        self.velocity = torch.zeros_like(apple)
        # The fingers contact below the equator. Pull across the stem toward
        # the robot, loading the opposing fingers rather than sliding down.
        stem = self.env._stem_axis[0]
        toward = s["root_pos"][0] - apple
        self.axis = pull_axis(self.orientation, stem, toward)
        if self.axis is None:
            self._hold("undefined_pull_direction")
            return
        self.pull_distance = .070
        for point, radius in ((apple, max(self.env.cfg.fruit.half_extents)), (palm, .045)):
            start = point.tolist()
            end = (point+self.axis*self.pull_distance).tolist()
            for branch in self.env.cfg.case_branches:
                margin = segment_distance(start, end, branch["start"], branch["end"])
                if margin < radius + max(branch["radius_start"], branch["radius_end"]) + .003:
                    self._hold("blocked_pull_corridor")
                    return
        self._enter("pull")

    def _extract(self, s, basket):
        apple, palm = s["apple_pos"][0], s["body_pos"][0, 0]
        drop = basket + basket.new_tensor([0., 0., self.env.cfg.mounted_spec.inner_size_m[2]+.085])
        try:
            self.route = select_corridor(apple.tolist(), drop.tolist(), s["root_pos"][0].tolist(),
                self.env.cfg.case_branches, max(self.env.cfg.fruit.half_extents),
                None, (palm-apple).tolist())
        except ValueError as exc:
            self._hold(str(exc))
            return
        q = s["body_quat"][0, 0]
        self.pocket = rotate(torch.cat((-q[:3], q[3:])), apple-palm)
        self.extract = apple.new_tensor(self.route["extraction_goal"])
        self.goal = apple.clone()
        self.velocity.zero_()
        self._enter("extract")

    def _advance(self, s, basket, held):
        apple, palm = s["apple_pos"][0], s["body_pos"][0, 0]
        attached = bool(s["apple_attached"][0])
        if self.phase in ("approach", "close"):
            self.streak = self.streak+1 if attached and held else 0
            if not attached:
                self._hold("premature_detachment")
            elif self.streak >= 15 and (not getattr(self, "constrained", False) or self.step >= 120):
                self._start_pull(s)
            return
        if self.phase == "stopped":
            return
        if self.phase == "pull" and not attached:
            if not held or float(s["break_external_force"][0]) != 0:
                self._hold("invalid_break")
                return
            self._extract(s, basket)
            return
        if self.phase != "pull" and attached:
            self._hold("reattached")
            return
        if self.phase in ("pull", "extract", "transport"):
            self.lost = 0 if held else self.lost+1
            if self.phase == "pull" and self.age >= 200:
                self._hold("pull_limit")
                return
            if self.lost > 30 or float((apple-palm).norm()) > .19:
                self._hold("lost_grip")
                return
            if not held:
                return
        if (self.phase == "extract" and float((apple-self.extract).norm()) < .014
                and bool(s["carried"][0])):
            self._enter("transport")
        elif self.phase == "transport":
            # Open over the unobstructed interior while the grasp is stable.
            # Allow for fruit size and drift during free fall to the floor.
            width, depth, rim = self.env.cfg.mounted_spec.inner_size_m
            height = float(apple[2]-basket[2])
            clearance = min(width, depth)/2 - max(self.env.cfg.fruit.half_extents) - .03
            velocity = s["apple_lin_vel"][0]
            error = apple[:2]-basket[:2]
            landing = error + velocity[:2]*math.sqrt(2*max(height, 0.)/9.81)
            if (bool(s["carried"][0]) and rim+.060 <= height <= rim+.20
                    and float(velocity.norm()) < .12
                    and max(float(error.norm()), float(landing.norm())) <= min(.085, clearance)):
                self._enter("release")
        elif self.phase == "release" and bool(s["hand_open"][0]) and not bool(s["opposing_contact"][0]):
            self.goal = palm.clone()
            self.velocity.zero_()
            self.withdraw = palm + palm.new_tensor([0., 0., .14])
            self._enter("withdraw")
        elif self.phase == "withdraw" and bool(s["released"][0]):
            self._enter("settle")

    def _load_thumb(self, s, delta):
        e = self.env
        if not hasattr(self, "solver"):
            self.solver = FingerContactIK(e)
        current = e._joint_targets[0, 7:]
        # One thumb balances two opposing fingers under stem load.
        fingers, _ = self.solver.update(s, current.clone(),
            thumb_goal_n=22.)
        delta[7:] = (fingers-current).clamp(-.003, .003)
        forces = s["finger_contact_force"][0, :7]
        pressure = min(float(forces[:3].max()), float(forces[3:].max()))
        return bool(self.lost or pressure < 6.)

    def _transfer(self, s, basket):
        e = self.env
        delta = torch.zeros_like(e._joint_targets[0])
        if self.phase in ("release", "withdraw", "settle"):
            delta[7:] = (-e._joint_targets[0, 7:]).clamp(-.022, .022)
            if self.phase != "withdraw":
                return delta
        else:
            # Preserve the loaded posture after detachment. Individual contact
            # samples can chatter even while the fruit stays in the pocket.
            # Stop arm motion for actual slip, never integrate squeeze on noise.
            pocket = s["body_pos"][0, 0] + rotate(s["body_quat"][0, 0], self.pocket)
            self.paused = float((pocket-s["apple_pos"][0]).norm()) > .018
            if self.phase == "pull":
                self.paused = self._load_thumb(s, delta)
            if self.paused:
                self.velocity.zero_()
                self.goal = pocket
                return delta
        if self.phase == "extract" and self.age == 0:
            # Stem resistance has just vanished. Relax excess position error
            # through a bounded teacher command, keeping finger targets fixed.
            pending = e._joint_targets[0, :7] - s["ctrl_joint_pos"][0, :7]
            delta[:7] = pending.clamp(-.020, .020) - pending
            return delta
        if self.phase == "pull":
            target = self.start + self.axis * self.pull_distance
        elif self.phase == "extract":
            target = self.extract
        elif self.phase == "transport":
            # Descend on the way in, keeping the palm above the rim.
            target = basket + basket.new_tensor([0., 0., e.cfg.mounted_spec.inner_size_m[2]+.085])
            # Opening the grasp imparts lateral motion perpendicular to the
            # palm-to-fruit vector. Bias only the final descent toward centre.
            radial = rotate(s["body_quat"][0, 0], self.pocket)
            side = torch.stack((-radial[1], radial[0]))
            side = side / side.norm().clamp_min(.01)
            if float((self.goal[:2]-basket[:2]) @ side) < .02 and float(self.goal[2]-basket[2]) < .48:
                self.correct_release = True
            if getattr(self, "correct_release", False):
                target[:2] += .055 * side
        else:
            target = self.withdraw
        diff = target-self.goal
        distance = float(diff.norm())
        speed = .0006 if self.phase == "pull" else .003
        ramp = .00008 if self.phase == 'pull' else .0003
        desired = diff * min(1., min(speed, math.sqrt(2*ramp*distance))/max(distance, 1e-8))
        accel = desired-self.velocity
        self.velocity += accel * min(1., ramp/max(float(accel.norm()), 1e-8))
        self.goal += self.velocity
        # Track the point on the hand corresponding to the measured fruit center.
        # Relax orientation during descent so the wrist can turn toward the basket.
        palm = s["body_pos"][0, 0]
        offset = rotate(s["body_quat"][0, 0], self.pocket)
        if self.phase == "withdraw":
            offset = torch.zeros_like(offset)
        weight = .18 if self.phase in ("pull", "extract") else .035
        delta[:7] = self._arm(s, self.goal-palm-offset, self.orientation, weight, offset=offset)
        return delta

    @torch.no_grad()
    def act(self, observation, *, deterministic):
        e = self.env
        sample = int(e.episode_length_buf[0])
        if (not deterministic or str(e.active_target_id) != self.target_id or
                (self.sample is not None and sample != self.sample+1)):
            raise ValueError("Expected one fresh, deterministic, same-target teacher sample")
        self.sample = sample
        s = e.get_state()
        held = bool(s["grasp_contact"][0] and s["opposing_contact"][0])
        basket = e.basket_pos[0]
        self._advance(s, basket, held)
        if self.phase == "stopped":
            delta = torch.zeros_like(e._joint_targets[0])
        elif self.phase in ("approach", "close"):
            delta = self._acquire(s, held)
        else:
            delta = self._transfer(s, basket)
        action = (delta/e.cfg.action_scale).clamp(-1., 1.)
        if not torch.isfinite(action).all():
            raise ValueError("Nonfinite teacher command")
        row = dict(sample=sample, paused=self.paused, phase=self.phase, phase_age=self.age, reason=self.stop_reason,
                   apple=s["apple_pos"][0].tolist(), palm=s["body_pos"][0, 0].tolist(),
                   basket=basket.tolist(), goal=self.goal.tolist() if hasattr(self, "goal") else None,
                   attached=bool(s["apple_attached"][0]), held=held, carried=bool(s["carried"][0]),
                   tension=float(s["stem_tension"][0]), threshold=float(e.stem_break_force[0]),
                   break_tension=float(s["break_tension"][0]), external=float(s["break_external_force"][0]),
                   joints=s["ctrl_joint_pos"][0].tolist(), targets=e._joint_targets[0].tolist(),
                   quat=s["body_quat"][0, 0].tolist(), velocity=s["apple_lin_vel"][0].tolist(),
                   hand_open=bool(s["hand_open"][0]), released=bool(s["released"][0]),
                   forces=s["finger_contact_force"][0, :7].tolist())
        print(json.dumps(row, allow_nan=False), file=self.stream, flush=True)
        self.age += 1
        self.step += 1
        return action.unsqueeze(0).cpu().numpy().copy()
