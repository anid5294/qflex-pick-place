"""Single-policy, single-target dense mounted pick-and-place collection.

The existing dense verifier owns physical success. The learner owns every executed
manipulation action; no HybridHarvestPolicy, IK transfer or scripted
stow command is stepped.  Isaac and JAX are imported only inside runtime paths.
"""
from __future__ import annotations

import json
import math
from pathlib import Path


OBSERVATION_CONTRACT = "qflex_full_pick_place_86_v1"
STABILITY_CONTRACT = "harvest_stability_121_v1"
GRIP_CONTRACT = "harvest_grip_114_v1"
CLEARANCE_CONTRACT = "harvest_clearance_106_v1"
STEM_CONTRACT = "harvest_stem_92_v1"
RELEASE_CONTRACT = "harvest_release_94_v1"
REHEARSAL_CONTRACT = "harvest_objective_88_v1"
OBJECTIVE_BITS = {"acquisition_v1": (1., 0.), "controlled_detach_v1": (0., 1.),
                  "full_task": (0., 0.)}
PROGRESS_CONTRACT = "qflex_grasp_progress_89_v1"
FORMATION_LIMIT = 180
HOLD_CONTROLS = 5
FORMATION_OBJECTIVES = ("acquisition_v1", "retention_v1")
CONTACT_THRESHOLD = 0.009999999776482582  # float32 representation of 0.05 N / 5 N
REWARD_CONTRACT = "qflex_full_pick_place_reward_v3"


REWARD_CONTRACTS = {"v3": REWARD_CONTRACT, "v4": "qflex_full_pick_place_reward_v4"}


STABILITY_SIGMA_M = .005
STABILITY_BUDGET = .25


def stability_spec():
    return dict(name="post_break_stability_v1", sigma_m=STABILITY_SIGMA_M,
                maximum=STABILITY_BUDGET, controls=HOLD_CONTROLS, frame="palm")


def tracking_observation(base, state):
    """Append seven measured arm setpoint errors in units of 0.1 rad."""
    import torch
    if base.ndim != 2 or base.shape[1] != 114:
        raise ValueError("Expected the grip observation")
    target, actual = state["ctrl_joint_target"], state["ctrl_joint_pos"]
    if target.shape != (len(base), 14) or actual.shape != target.shape:
        raise ValueError("Invalid arm tracking dimensions")
    error = (target[:, :7] - actual[:, :7]) / .1
    if not torch.isfinite(error).all():
        raise ValueError("Invalid arm tracking error")
    return torch.cat((base, error.to(base)), dim=1)


def stability_credit(previous, following, retained):
    """Pay only for verified consecutive post-break transitions, never for the break.

    In the shared 86-field prefix, 42:45 is apple minus palm and 54:58
    is the palm orientation (xyzw), both in the same yaw-adjusted frame.
    Rotate each offset back to its own palm frame before differencing.
    """
    import torch
    if (following.ndim != 2 or following.shape[1] != 121 or previous.shape != following.shape
            or retained.shape != (len(following),) or retained.dtype != torch.bool):
        raise ValueError("Malformed stabilization transition")
    credit = following.new_zeros(len(following))
    if not retained.any():
        return credit

    def local(obs):
        rows = obs[retained]
        offset, q = rows[:, 42:45], rows[:, 54:58]
        length = q.norm(dim=1, keepdim=True)
        if (not torch.isfinite(offset).all() or not torch.isfinite(length).all()
                or ((length - 1.).abs() > .001).any() or (rows[:, 64] != 0).any()):
            raise ValueError("Invalid detached palm measurement")
        q = q / length
        v = -q[:, :3]
        t = 2 * torch.cross(v, offset, dim=1)
        return offset + q[:, 3:] * t + torch.cross(v, t, dim=1)

    delta = (local(following) - local(previous)) / STABILITY_SIGMA_M
    credit[retained] = (STABILITY_BUDGET / HOLD_CONTROLS) * torch.exp(-delta.square().sum(1))
    return credit


def grip_observation(base, state):
    """Append measured force magnitudes without exposing randomized break strength."""
    import torch
    if base.ndim != 2 or base.shape[1] != 106:
        raise ValueError("Expected the clearance observation")
    n = len(base)
    force = state["finger_contact_force"][:, :7]
    tension = state["stem_tension"]
    attached = state["apple_attached"]
    if force.shape != (n,7) or tension.shape != (n,) or attached.shape != (n,):
        raise ValueError("Invalid force channels")
    if (not torch.isfinite(force).all() or (force < 0).any()
            or not torch.isfinite(tension).all() or (tension < 0).any()):
        raise ValueError("Invalid force magnitudes")
    # Retain the sensitive 0-5 N channels. Compress the extra range smoothly.
    # Stem tension may still report the last attached substep on the snap frame.
    load = torch.where(attached.bool(), tension, 0.)
    extra = torch.cat((torch.log1p(force / 5.), torch.log1p(load[:,None] / 5.)), 1)
    return torch.cat((base, (extra / math.log(21.)).to(base)), 1)


def stem_observation(base, state, env):
    """Fixed cylinder tip relative to palm (decimetres), apple slip velocity (m/s)."""
    import torch
    from harvest_rl.policy_frame import rotate_vectors
    if base.ndim != 2 or base.shape[1] != 86:
        raise ValueError("Expected the original 86 fields")
    # Same env-local cylinder as orchard_dense_env_cfg, including after break.
    length = float(env.cfg.fruit.stem_length)
    tip = env._stem_anchor - env._stem_axis * length
    offset = tip - state["body_pos"][:, 0]
    slip = state["apple_lin_vel"] - state["body_lin_vel"][:, 0]
    extra = torch.stack((10. * offset, slip), dim=1)
    if extra.shape != (len(base), 2, 3) or not length > 0 or not torch.isfinite(extra).all():
        raise ValueError("Invalid measured stem geometry or relative velocity")
    frame = rotate_vectors(extra, env.cfg.policy_frame_yaw_deg)
    return torch.cat((base, frame.flatten(1).to(base)), dim=1)


def release_observation(base, state, strength):
    """Append current attached load fraction and seven signed arm servo errors.

    One error unit is 0.1 rad. No lookahead, target movement or action override.
    """
    import torch
    if base.ndim != 2 or base.shape[1] != 86:
        raise ValueError("Expected the original 86 fields")
    n = len(base)
    tension = state["stem_tension"]
    attached = state["apple_attached"]
    target, actual = state["ctrl_joint_target"], state["ctrl_joint_pos"]
    if (strength.shape != (n,) or tension.shape != (n,) or attached.shape != (n,)
            or target.shape != (n,14) or actual.shape != (n,14)
            or not torch.isfinite(strength).all() or not (strength > 0).all()
            or not torch.isfinite(tension).all() or (tension < 0).any()):
        raise ValueError("Invalid measured extraction state")
    load = torch.where(attached.bool(), tension/strength, 0.).clamp(0,1)
    error = (target[:,:7] - actual[:,:7]) / .1
    if not torch.isfinite(error).all():
        raise ValueError("Invalid arm tracking error")
    return torch.cat((base,load[:,None].to(base),error.clamp(-2,2).to(base)),dim=1)


def release_cost(speed):
    """Discount only the first safe gripped break, by at most 0.20 of 0.50."""
    import torch
    if isinstance(speed,torch.Tensor):
        if not torch.isfinite(speed).all() or (speed<0).any():
            raise ValueError("Invalid apple speed")
        return .20*((speed-.30)/.70).clamp(0,1)
    if not math.isfinite(speed) or speed<0:
        raise ValueError("Invalid apple speed")
    return .20*min(1.,max(0.,(speed-.30)/.70))


class ControlledDetach:
    """Require a continuous verified grasp from the break through five more actions."""
    def __init__(self):
        self.count = 0
        self.seen = False
        self.completed = False

    def update(self, *, detached, opposing, attached_grasp_seen):
        if not detached or self.completed:
            return False
        if not self.seen:
            self.seen = True
            self.count = int(opposing and attached_grasp_seen)
        elif self.count:
            self.count = self.count + 1 if opposing else 0
        self.completed = self.count == HOLD_CONTROLS + 1
        return self.completed


def controlled_reward(terms, *, terminal, collision, completed):
    # gamma=.999. A nonterminal cost of (1-gamma)*10 makes the discounted
    # time cost plus a -10 failure exactly -10 at any failure time.
    if collision and not terminal:
        raise ValueError("Unsafe collision must stop collection")
    terms["time_cost"] = 0. if terminal else -.01
    terms["unsafe_collision"] = -1. if collision else 0.
    # Budget the original +2 across the break and verified retention.
    terms["detached"] *= .25
    terms["controlled_detach"] = 1.5 if completed else 0.


def extraction_potential(attached_grip, load_fraction, consecutive):
    """Bounded training signal, shared by scalar and tensor collectors.

    Inputs are the current attached grasp, clipped tension/threshold and
    continuous opposing samples since the break (including the break).
    Never pay for load without contact, or for regrasp after a lost break.
    """
    return attached_grip * (.5 + .5 * load_fraction) + (consecutive > 0) * (1. + .15 * consecutive)


def extraction_credit(previous, following, completed):
    """Use zero following potential on true terminals only. Gamma is .999."""
    return .999 * following - previous + 2. * completed


def grip_delta(previous, current, terminal):
    """Discounted potential difference. True terminals have zero potential."""
    return .25 * (.999 * float(current and not terminal) - float(previous))


def bridge_credit(terms, before_count, after_count):
    """Replace the V5 break split only. No credit for a bare break or regrasp."""
    terms["detached"] = 0.
    terms["retained_after_break"] = .2 if before_count and after_count == before_count + 1 else 0.
    terms["controlled_detach"] = 1. if after_count == HOLD_CONTROLS + 1 and after_count > before_count else 0.


class GraspProgress:
    """Episode-local first touch and best opposing-pressure run before grasp."""

    def __init__(self):
        self.touched = self.closed = False
        self.streak = self.best = 0

    def augment(self, observation, count):
        """Append bounded post-sample memory before the next policy decision."""
        import torch
        base = observation["policy"]
        if tuple(base.shape) != (1, 86):
            raise ValueError("Progress requires a fresh 86-field observation")
        history = base.new_tensor([[float(self.touched), min(4, self.streak)/4., self.best/4.]])
        value = torch.cat((base, history), dim=-1)
        # The native simulator retains its 30 s safety clock. Present the
        # formation decision horizon, also on the matched 180-step probes.
        value[0, 85] = max(0., 1. - count / FORMATION_LIMIT)
        return {"policy": value}

    def update(self, observation, *, blocked, prime=False):
        # 86-D contract: target attachment, three thumb and four finger forces / 5 N.
        attached = float(observation[64])
        forces = tuple(float(x) for x in observation[65:72])
        if attached not in (0., 1.) or len(forces) != 7 or not all(0. <= f <= 1. for f in forces):
            raise ValueError("Invalid active-apple contact channels")
        self.closed = self.closed or blocked or not attached
        terms = dict(first_touch=0., opposition_progress=0.)
        if self.closed:
            return terms
        thumb = max(forces[:3]) >= CONTACT_THRESHOLD
        finger = max(forces[3:]) >= CONTACT_THRESHOLD
        if (thumb or finger) and not self.touched:
            self.touched = True
            if not prime:
                terms["first_touch"] = .02
        if not prime:
            self.streak = self.streak + 1 if thumb and finger else 0
            if self.best < self.streak <= 4:
                self.best = self.streak
                terms["opposition_progress"] = .05
        return terms


def stage_reward(paid, current, *, approach_progress=0., transport_progress=0.,
                 success=False, failure=False, deadline=False):
    """Pay verified milestones once and add signed changes in proximity."""
    if sum((success, failure, deadline)) > 1:
        raise ValueError("Success, failure and deadline are exclusive")
    milestones = (("grasp_contact", .5), ("detached", 2.),
                  ("carried", 1.), ("released", 1.))
    credit = not (failure or deadline)
    terms = {name: value if credit and current[name] and name not in paid else 0.
             for name, value in milestones}
    paid.update(name for name, _ in milestones if terms[name])
    terms["approach_progress"] = approach_progress if credit else 0.
    terms["transport_progress"] = 2. * transport_progress if credit else 0.
    terms["named_placement"] = 20. if success else 0.
    terms["physical_failure"] = -10. if failure else 0.
    terms["task_deadline"] = -10. if deadline else 0.
    return terms


def proximity(distance_m):
    """Bound proximity in [0, 1], with half credit at 20 cm."""
    if not math.isfinite(distance_m) or distance_m < 0.:
        raise ValueError("Invalid measured reward distance")
    return .20 / (.20 + distance_m)


def reward_state(adapter):
    """Use the existing mounted verifier for milestone eligibility."""
    evidence = adapter.last_decision.evidence if adapter.last_decision else None
    detached = adapter.task.detached_seen
    carried = adapter.task.carried_seen
    return dict(grasp_contact=bool(evidence and evidence.calibrated_contacts and evidence.opposing_grasp),
                detached=detached, carried=carried,
                released=bool(carried and evidence and evidence.released and evidence.inside_basket))


def reward_proximity(env, view, state, milestones):
    apple = state["apple_pos"][0]
    reach = proximity(math.dist(env._grasp_point()[0].tolist(), apple.tolist()))
    transport = None
    if milestones["detached"] and (milestones["grasp_contact"] or milestones["released"]):
        transport = proximity(math.dist(view.basket_pos[0].tolist(), apple.tolist()))
    return reach, transport


def transport_delta(previous, current):
    """Only credit movement between samples where transport is verified."""
    if previous is None or current is None:
        return 0.
    return current - previous


class RandomWarmup:
    """One action stream per training run, independent of policy, replay and reset RNGs."""

    def __init__(self, steps, seed):
        import numpy as np
        self.steps = steps
        self.seed = seed
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 0x51464C58]))
        self.actions = []
        self.by_target = {}

    @property
    def active(self):
        return len(self.actions) < self.steps

    def sample(self):
        import numpy as np
        if not self.active:
            raise RuntimeError("Random collection already complete")
        return self.rng.uniform(-1., 1., (1, 14)).astype(np.float32)

    def record(self, tree, target, raw, following, acquired):
        counts = self.by_target.setdefault(f"{tree}/{target}", dict(
            controls=0, touch_controls=0, opposing_controls=0, verified_grasps=0))
        thumb = max(following[65:68]) >= CONTACT_THRESHOLD
        finger = max(following[68:72]) >= CONTACT_THRESHOLD
        counts["controls"] += 1
        counts["touch_controls"] += int(thumb or finger)
        counts["opposing_controls"] += int(thumb and finger)
        counts["verified_grasps"] += int(acquired)
        self.actions.append(raw[0].copy())

    def summary(self):
        import numpy as np
        return dict(seed=self.seed, planned=self.steps, collected=len(self.actions),
                    by_target=self.by_target, raw_action_std=np.std(
                        self.actions, axis=0).tolist() if self.actions else [])


class QflexOnlyPolicy:
    """14-D actor facade for DenseHarvestCycleAdapter, with no controller handoff."""
    observation_dim = 82
    action_dim = 14
    geometry10 = True

    def __init__(self, learner, *, deterministic=False):
        if learner.config["obs_dim"] not in (86, 88, 89, 92, 94, 106, 114, 121):
            raise ValueError("Unsupported full-task observation size")
        self.objective = "full_task"
        self.learner, self.deterministic = learner, deterministic
        self.defer_action = (learner.config["obs_dim"] == 89 or
                             (getattr(learner, "algorithm_name", "qflex") == "ppo" and not deterministic))
        self.view = None
        self.actions = 0
        self.latest_frame = None
        self.last_observation = self.last_raw = self.last_executed = None

    def bind(self, view):
        if self.view is not None:
            raise ValueError("Qflex actor already bound to a physical episode")
        self.view = view
        return self

    def observe(self, observations, *, view=None):
        import torch
        if self.view is None:
            raise ValueError("Qflex actor has no measured physical view")
        view = self.view if view is None else view
        env = self.view._env
        state = view.get_state()
        remaining = max(0., 1. - float(env.episode_length_buf[0]) / float(env.max_episode_length))
        extra = observations["policy"].new_tensor([[
            float(state["carried"][0]), float(state["released"][0]),
            float(state["basket_supported"][0]), remaining]])
        value = torch.cat((observations["policy"], extra), dim=-1)
        if self.learner.config["obs_dim"] in (92, 106, 114, 121):
            value = stem_observation(value, state, env)
        if self.learner.config["obs_dim"] in (106, 114, 121):
            value = self.fingers.read(env, value)
        if self.learner.config["obs_dim"] in (114, 121):
            value = grip_observation(value, state)
        if self.learner.config["obs_dim"] == 121:
            value = tracking_observation(value, state)
        if self.learner.config["obs_dim"] == 94:
            value = release_observation(value, state, env.stem_break_force)
        if self.learner.config["obs_dim"] == 88:
            value = torch.cat((value, value.new_tensor([OBJECTIVE_BITS[self.objective]])), dim=-1)
        return {"policy": value}

    def __call__(self, observations):
        full_observation = self.observe(observations)
        if self.defer_action:
            # Sample only after the collector has attached current history
            # and any learner update from the prior transition has finished.
            self.last_observation = full_observation
            return full_observation
        return self.command(full_observation)

    def command(self, full_observation, *, warmup=None):
        import torch
        from ..hybrid_policy import _learned_arm_rate
        env = self.view._env
        raw = (warmup.sample() if warmup is not None else
               self.learner.act(full_observation, deterministic=self.deterministic))
        if tuple(raw.shape) != (1, 14):
            raise ValueError("Wrong Qflex action shape")
        state = env.get_state()
        distance = float(torch.linalg.norm(state["apple_pos"][0] - state["body_pos"][0, 0]))
        ratio = float(state["stem_tension"][0] / env.stem_break_force[0])
        scale = _learned_arm_rate(distance, ratio, bool(state["grasp_contact"][0]))
        if self.actions == 0:
            scale = min(scale, .35)
        executed = torch.as_tensor(raw.copy(), device=env.device).clamp(-1., 1.)
        executed[:, :7] *= scale
        self.last_observation = full_observation
        self.last_raw = raw.copy()
        self.last_executed = executed.detach().cpu().numpy().copy()
        self.actions += 1
        return executed


def terminal_observation(adapter, policy):
    """Read the final measured sample without advancing the policy or simulator."""
    from types import SimpleNamespace
    from ..harvest_cycle import PhysicalEvidence
    from ..harvest_cycle_adapter import MeasuredBasketEnvView
    from ..mounted_basket_verifier import BasketVerification, to_physical_evidence

    env = policy.view._env
    frame = policy.latest_frame
    if frame is None or frame.sample != int(env.episode_length_buf[0]):
        raise ValueError("Missing current terminal telemetry")
    result = adapter.last_result
    if result is None or result.sample != frame.sample:
        # An early safety stop can precede basket verification. Explicitly
        # unavailable support evidence must not reuse the previous sample.
        result = BasketVerification(frame.sample, frame.time_s, frame.basket_id,
            False, ("terminal_before_basket_verification",), (), frame.calibration_reference)
    state = env.get_state()
    evidence = to_physical_evidence(PhysicalEvidence(
        frame.sample, str(env.active_target_id),
        calibrated_contacts=bool(frame.calibrated_contacts),
        released=bool(state["released"][0])), result)
    view = MeasuredBasketEnvView(env)
    view.refresh(frame, result, SimpleNamespace(evidence=evidence))
    return policy.observe(adapter.observation_builder(view), view=view)


def make_native_adapter(handle, learner, review, manifest, *, deterministic=False):
    """Bind the existing full-inventory mounted verifier to the learner."""
    import torch
    from ..mounted_basket_verifier import BasketGeometry, FruitGeometry, MountedBasketVerifier
    from ..harvest_cycle import BasketProposal, FruitTarget, HarvestCycle
    from ..harvest_cycle_adapter import ParkedTaskSignals
    from ..dense_cycle_adapter import DenseHarvestCycleAdapter
    from ..orchard_mounted_basket import choose_empty_deposit_slot
    from ..baseline.pick_place_env import PickPlaceEnv
    from .dense_geometry_observations import append_dense_geometry

    env, native = handle.env, handle.native
    target_id = str(review["evaluation_target"])
    if str(env.active_target_id) != target_id or env.num_envs != 1:
        raise ValueError("Wrong active full-task target or environment count")
    by_id = {row["target_id"]: row for row in manifest["inventory"]}
    if target_id not in by_id or len(by_id) != 40:
        raise ValueError("Full physical target inventory required")
    plan = env._mounted_plan
    ids = plan["contact_ids"]
    geometry = BasketGeometry(plan["body_path"], ids["floor_contact_id"],
        tuple(ids["wall_contact_ids"]), tuple(env.cfg.mounted_spec.inner_size_m))
    fruits = env.dense_fruit_inventory()
    verifier = MountedBasketVerifier(geometry,
        [FruitGeometry(row["target_id"], row["body_id"],
                       tuple(row["half_extents_m"]), row["mass_kg"]) for row in fruits],
        hand_body_ids=native.hand_actor_ids,
        other_body_ids=tuple(x for x in native.other_actor_ids if x not in native.fruit_actors))
    row = by_id[target_id]
    target = FruitTarget(target_id, manifest["tree_id"], row["fruit_id"],
        row["fruit"]["mass"], row["parent_branch_id"], manifest["files"]["source_tree.json"])
    basket = env.cfg.mounted_spec
    cycle = HarvestCycle([target], basket=BasketProposal(
        inner_size_m=tuple(basket.inner_size_m), wall_thickness_m=basket.wall_thickness_m,
        dry_mass_kg=basket.dry_mass_kg, payload_limit_kg=.48))

    def read(e):
        frame, safety = e.read_mounted_telemetry()
        policy.latest_frame = frame
        policy.unsafe_collision = safety["unsafe_collision"]
        policy.brush = safety.get("finger_brush", False)
        state = e.get_state()
        flag = lambda name: bool(state[name][0])
        norm = lambda value: float(torch.linalg.norm(value[0]))
        collateral = [x["target_id"] for x in e.dense_fruit_inventory()
                      if x["target_id"] != target_id and not x["attached"]]
        if collateral:
            raise RuntimeError("Collateral fruit detached: " + ",".join(collateral))
        signals = ParkedTaskSignals(frame.sample, frame.time_s, target_id,
            flag("apple_attached"), flag("grasp_contact"), flag("opposing_contact"),
            flag("carried"), flag("released"), int(state["failure"][0]),
            extra_apple_assistance=norm(e.apple_external_force) > 0,
            fallen=safety["fallen"], unsafe_collision=safety["unsafe_collision"],
            base_linear_speed_m_s=norm(e._robot.data.root_lin_vel_w),
            base_angular_speed_rad_s=norm(e._robot.data.root_ang_vel_w),
            time_limit_reached=e.dense_timeout_reached)
        return frame, signals

    def observations(view):
        return append_dense_geometry(view, PickPlaceEnv._get_observations(view), geometry10=True)

    def slot(frame, verification, target):
        return choose_empty_deposit_slot(env.cfg.dense_capacity_plan, (),
            tuple(by_id[target]["fruit"]["half_extents"]))

    policy = QflexOnlyPolicy(learner, deterministic=deterministic)
    if learner.config["obs_dim"] in (106, 114, 121):
        from .finger_clearance import FingerGeometry
        policy.fingers = FingerGeometry(env, native.geometry["actor_bounds"])
        native.enable_finger_brushes()
    adapter = DenseHarvestCycleAdapter(env, policy, cycle, verifier,
        target_order=[target_id], reader=read, observation_builder=observations,
        slot_selector=slot, hybrid_factory=lambda view, actor: actor.bind(view),
        # The study stops at verified placement. No scripted stow is executed.
        stow_reader=lambda e, frame, result: (torch.zeros((1, 14), device=e.device), False, True),
        max_pick_steps=review["bounds"]["per_pick_steps"])
    return adapter, policy, cycle


def collect_episode(handle, learner, review, manifest, trace_path, *, deterministic=False,
                    task_limit_controls=None, collection_limit_controls=None,
                    after_step=None, objective="full_task", reward_version="v3", warmup=None,
                    require_ungrasped=False, attached_entry=None):
    """Run one physical episode; evaluation never adds rows to replay."""
    clearance = getattr(learner, "config", {}).get("obs_dim") in (106, 114, 121)
    if clearance and not deterministic and objective not in FORMATION_OBJECTIVES:
        if reward_version != "v5" or learner.config.get("gamma") != .999:
            raise ValueError("Finger clearance requires V5 with gamma .999")
        import torch
        from .finger_clearance import clearance_credit
        gap_potential = torch.zeros(1)
    bridge = objective == "controlled_detach_v1"
    release = reward_version == "release_v8"
    if release and (getattr(learner, "config", {}).get("obs_dim") != 94 or warmup is not None):
        raise ValueError("Learned release requires the shared 94-field observation")
    shaped = reward_version == "extraction_v7"
    potential = 0.
    if shaped and (not bridge or deterministic or warmup is not None or
                   getattr(learner, "config", {}).get("gamma", .999) != .999):
        raise ValueError("Extraction shaping requires training detachment with gamma .999")
    incremental = reward_version == "bridge_v6"
    assisted = attached_entry is not None
    if incremental and (not bridge or deterministic or warmup is not None):
        raise ValueError("Bridge reward is restricted to training detachment")
    if assisted and (not incremental or not require_ungrasped or task_limit_controls != 45):
        raise ValueError("Attached reset outside bounded training bridge")
    revised = reward_version == "v5" or incremental or shaped or release
    if bridge and not revised or revised and (deterministic or objective in FORMATION_OBJECTIVES):
        raise ValueError("Controlled detachment is a training-only V5 objective")
    if objective not in ("full_task", "controlled_detach_v1", *FORMATION_OBJECTIVES):
        raise ValueError("Unknown training objective")
    if (not revised and reward_version not in REWARD_CONTRACTS) or (deterministic and reward_version != "v3"):
        raise ValueError("Select a supported reward for training and v3 for frozen evaluation")
    visible = getattr(learner, "config", {}).get("obs_dim") == 89
    if warmup is not None and (deterministic or not visible or
                               getattr(learner, "algorithm_name", "qflex") != "qflex"):
        raise ValueError("Random collection requires Qflex formation training")
    if visible and not deterministic and (objective not in FORMATION_OBJECTIVES or reward_version != "v4"
                                          or task_limit_controls != FORMATION_LIMIT):
        raise ValueError("Progress training requires the 180-control V4 formation task")
    detach = ControlledDetach()
    progress = GraspProgress() if visible or shaped or release or reward_version in ("v4", "v5") else None
    acquisition = objective in FORMATION_OBJECTIVES
    retention = objective == "retention_v1"
    if retention and not visible:
        raise ValueError("Retention requires the 89-field formation observation")
    streak = longest = 0
    previous_grasp_sample = None
    if deterministic and acquisition:
        raise ValueError("Evaluation must use the full task")
    from .acquisition_qflex import array
    adapter, policy, cycle = make_native_adapter(handle, learner, review, manifest,
                                                  deterministic=deterministic)
    if getattr(learner, "config", {}).get("obs_dim") == 88:
        if objective not in OBJECTIVE_BITS or (deterministic and objective != "full_task"):
            raise ValueError("Invalid rehearsal objective")
        policy.objective = objective
    env = handle.env
    target_id = str(review["evaluation_target"])
    task_limit = (task_limit_controls if task_limit_controls is not None
                  else review["bounds"]["control_steps"] - 1)
    if collection_limit_controls is not None and (type(collection_limit_controls) is not int or collection_limit_controls < 1):
        raise ValueError("Positive collection control limit required")
    limit = min(task_limit, collection_limit_controls if collection_limit_controls is not None else task_limit)
    if type(task_limit) is not int or limit < 1:
        raise ValueError("Positive whole-episode control limit required")
    paid = set()
    total = 0.
    count = 0
    owner = getattr(learner, "algorithm_name", "qflex")
    deferred = visible or (owner == "ppo" and not deterministic)
    if assisted:
        policy.defer_action = True
    action = adapter.action()
    if action is None:
        raise RuntimeError("No first learner action after physical prime")
    state = env.get_state()
    current = reward_state(adapter)
    if (acquisition or revised or require_ungrasped) and (current["grasp_contact"] or current["detached"]
                        or not bool(state["apple_attached"][0]) or bool(state["grasp_contact"][0])):
        raise ValueError("Expected an attached, ungrasped start")
    if assisted:
        from .attached_curriculum import handoff
        action = handoff(adapter, policy, env, action, attached_entry, target_id,
                         handle.reset_seed, reward_state)
        policy.defer_action = deferred
        state = env.get_state()
        current = reward_state(adapter)
        if not deferred:
            action = policy.command(action)
    if progress is not None:
        progress.update(array(policy.last_observation["policy"])[0], prime=True,
                        blocked=current["grasp_contact"] or current["detached"])
    if visible:
        action = policy.last_observation = progress.augment(policy.last_observation, 0)
    initial_milestones = {name for name, reached in current.items() if reached}
    paid.update(initial_milestones)
    reach, transport = reward_proximity(env, adapter.observation_view, state, current)
    with Path(trace_path).open("x") as output:
        while count < limit:
            random_step = warmup is not None and warmup.active
            if random_step:
                action = policy.command(action, warmup=warmup)
            elif deferred:
                action = policy.command(action)
            before = array(policy.last_observation["policy"]).copy()
            raw = policy.last_raw.copy()
            executed = policy.last_executed.copy()
            prior_contact = current["grasp_contact"]
            env.step(action)
            count += 1
            action = adapter.action()
            success = bool(target_id in cycle.deposited and adapter.last_decision
                           and adapter.last_decision.evidence.named_task_success
                           and adapter.last_result and adapter.last_result.valid
                           and target_id in adapter.last_result.retained_ids)
            last_event = cycle.events[-1] if cycle.events else {}
            stop_reason = last_event.get("reason") if last_event.get("event") == "attempt_failed" else None
            deadline = bool(not success and (count >= task_limit or env.dense_timeout_reached
                or stop_reason in ("per_pick_timeout", "mounted_task_timeout")))
            failure = bool(adapter.stopped and not success and not deadline)
            state = env.get_state()
            current = reward_state(adapter)
            approach_progress = transport_progress = 0.
            if not (failure or deadline):
                next_reach, next_transport = reward_proximity(
                    env, adapter.observation_view, state, current)
                if "grasp_contact" not in paid:
                    approach_progress = next_reach - reach
                transport_progress = transport_delta(transport, next_transport)
                reach, transport = next_reach, next_transport
            terms = stage_reward(paid, current, approach_progress=approach_progress,
                                 transport_progress=transport_progress, success=success,
                                 failure=failure, deadline=deadline)
            # A repeated or stale sample must never advance a hold. Count only
            # live controls, even in full-task evaluation where holds never stop play.
            attached_grasp = False
            evidence = adapter.last_decision.evidence if adapter.last_decision else None
            if (current["grasp_contact"] and not current["detached"]
                    and not (success or failure or deadline)):
                if (evidence.sample != int(env.episode_length_buf[0]) or evidence.target_id != target_id
                        or (previous_grasp_sample is not None and evidence.sample <= previous_grasp_sample)):
                    raise RuntimeError("Stale or wrong-target acquisition evidence")
                previous_grasp_sample = evidence.sample
                attached_grasp = bool(state["apple_attached"][0]) and not evidence.physical_detachment_verified
            streak = streak + 1 if attached_grasp else 0
            longest = max(longest, streak)
            held = retention and streak == HOLD_CONTROLS
            acquired = acquisition and attached_grasp and bool(terms["grasp_contact"])
            premature = retention and not (success or failure or deadline) and (
                current["detached"] or not bool(state["apple_attached"][0])
                or bool(evidence and evidence.physical_detachment_verified))
            if retention:
                # Preserve the 0.5 acquisition budget. Pay half once at first
                # grasp and half at completion. No reward for breaking early.
                if premature:
                    terms = dict.fromkeys(terms, 0.)
                terms["grasp_contact"] = .25 if acquired else 0.
                terms["retention"] = .25 if held else 0.
                terms["early_detachment"] = -10. if premature else 0.
            was_completed = detach.completed
            before_count = detach.count
            completed = False
            if revised and current["detached"] and not (failure or deadline or success):
                if (evidence is None or evidence.sample != int(env.episode_length_buf[0])
                        or evidence.target_id != target_id or not evidence.physical_detachment_verified
                        or bool(state["apple_attached"][0])):
                    raise RuntimeError("Unverified or stale detached sample")
                completed = detach.update(detached=True, opposing=current["grasp_contact"],
                                          attached_grasp_seen=assisted or longest > 0)
            if bridge and completed:
                stop_reason = "controlled_detachment"
            elif premature:
                stop_reason = "detached_before_hold"
            elif held:
                stop_reason = "verified_attached_hold"
            elif acquired and not retention:
                stop_reason = "verified_attached_grasp"
            terminal = success or failure or deadline or premature or held or (acquired and not retention)
            if revised:
                terminal = terminal or (bridge and completed)
                controlled_reward(terms, terminal=terminal, collision=policy.unsafe_collision,
                                  completed=completed)
                if release:
                    safe_break = bool(terms["detached"] and detach.count == 1)
                    if terms["detached"] and not safe_break:
                        terms["detached"] = 0.
                    terms["release_speed_cost"] = (-release_cost(float(state["apple_lin_vel"][0].norm()))
                                                   if safe_break else 0.)
                if shaped:
                    # Only break-and-hold completes this objective. Basket
                    # progress belongs to the subsequent transport stage.
                    for name in ("detached", "controlled_detach", "transport_progress", "carried", "released"):
                        terms[name] = 0.
                    load = float(state["stem_tension"][0] / env.stem_break_force[0])
                    if not math.isfinite(load):
                        raise ValueError("Nonfinite normalized stem tension")
                    following_potential = 0. if terminal else extraction_potential(
                        attached_grasp, max(0., min(1., load)), detach.count)
                    terms["extraction"] = extraction_credit(potential, following_potential, completed)
                    potential = following_potential
                if incremental:
                    bridge_credit(terms, before_count, detach.count)
                    terms["grip_delta"] = grip_delta(prior_contact, current["grasp_contact"], terminal)
            administrative_cutoff = count >= limit and not terminal
            if not terminal and action is None:
                raise RuntimeError("No learner action or physical terminal after step")
            next_observation = (terminal_observation(adapter, policy) if terminal
                                else policy.last_observation)
            following = array(next_observation["policy"]).copy()
            if progress is not None:
                if str(env.active_target_id) != target_id:
                    raise RuntimeError("Active target changed during reward collection")
                bonus = progress.update(following[0], blocked=bool(
                    success or failure or deadline or current["detached"] or
                    current["grasp_contact"] or not state["apple_attached"][0]))
                if revised or reward_version == "v4":
                    terms.update(bonus)
                if visible:
                    action = policy.last_observation = progress.augment(next_observation, count)
                    following = array(action["policy"]).copy()
            if clearance and revised and not was_completed:
                eligible = (attached_grasp or detach.count > 0) and (not terminal or completed)
                credit, gap_potential = clearance_credit(gap_potential, torch.as_tensor(following),
                    torch.tensor([eligible]), torch.tensor([completed]))
                terms["clearance"] = float(credit.item())
                if learner.config["obs_dim"] == 121:
                    retained = before_count > 0 and detach.count == before_count + 1
                    terms["stability"] = float(stability_credit(
                        torch.as_tensor(before), torch.as_tensor(following),
                        torch.tensor([retained])).item())
            reward = sum(terms.values())
            total += reward
            if not deterministic:
                learner.record(before, raw, reward, following,
                               terminated=terminal, truncated=administrative_cutoff)
            if random_step:
                warmup.record(manifest["tree_id"], target_id, raw, following[0], acquired)
            output.write(json.dumps(dict(step=count, target_id=target_id, reward_version=reward_version,
                finger_brush=getattr(policy, "brush", False), observation=before.tolist(), raw_action=raw.tolist(),
                next_observation=following.tolist(),
                executed_action=executed.tolist(), reward=reward, reward_terms=terms,
                named_placement_success=success, physical_failure=failure,
                objective=objective, acquisition_success=acquired,
                attached_grasp_streak=streak, retention_success=streak == HOLD_CONTROLS,
                task_deadline=deadline, administrative_cutoff=administrative_cutoff,
                terminal=terminal, stop_reason=stop_reason,
                native_sample=int(env.episode_length_buf[0]),
                stage=dict(grasp_contact=bool(state["grasp_contact"][0]),
                           detached=not bool(state["apple_attached"][0]),
                           carried=bool(state["carried"][0]), released=bool(state["released"][0])),
                verified_stage=current, owner=owner,
                **({"action_source": "random" if random_step else "policy"} if warmup is not None else {})), allow_nan=False) + "\n")
            output.flush()
            if after_step is not None:
                after_step(count)
            if terminal or administrative_cutoff:
                return dict(success=success, physical_failure=failure, deadline=deadline,
                            objective=objective, acquisition_success=bool(longest) if retention else acquired,
                            **({"controlled_detachment": detach.completed,
                                "unsafe_collision": policy.unsafe_collision} if revised else {}),
                            **({"setup_controls": attached_entry["controls"],
                                "setup_episode": attached_entry["source_episode"]} if assisted else {}),
                            credited_milestones=sorted(paid - initial_milestones),
                            longest_attached_grasp=longest, retention_success=longest >= HOLD_CONTROLS,
                            administrative_cutoff=administrative_cutoff,
                            controls=count, return_sum=total, target_id=target_id,
                            stop_reason=stop_reason)
        raise RuntimeError("Episode loop exhausted without a terminal outcome")
