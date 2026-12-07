"""Qflex-only, single-target dense mounted pick-and-place collection.

The existing dense verifier owns physical success.  Qflex owns every executed
manipulation action; no HybridHarvestPolicy, PPO prefix, IK transfer or scripted
stow command is stepped.  Isaac and JAX are imported only inside runtime paths.
"""
from __future__ import annotations

import json
import math
from pathlib import Path


OBSERVATION_CONTRACT = "qflex_full_pick_place_86_v1"
REWARD_CONTRACT = "qflex_full_pick_place_reward_v2"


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
    transport = 0.
    if milestones["detached"] and (milestones["grasp_contact"] or milestones["released"]):
        transport = proximity(math.dist(view.basket_pos[0].tolist(), apple.tolist()))
    return reach, transport


class QflexOnlyPolicy:
    """14-D actor facade for DenseHarvestCycleAdapter, with no controller handoff."""
    observation_dim = 82
    action_dim = 14
    geometry10 = True

    def __init__(self, learner, *, deterministic=False):
        if learner.config["obs_dim"] != 86:
            raise ValueError("Full-task v1 requires measured 82D geometry plus four task fields")
        self.learner, self.deterministic = learner, deterministic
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
        return {"policy": torch.cat((observations["policy"], extra), dim=-1)}

    def __call__(self, observations):
        import torch
        from ..hybrid_policy import _learned_arm_rate
        full_observation = self.observe(observations)
        env = self.view._env
        raw = self.learner.act(full_observation, deterministic=self.deterministic)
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
    """Bind the existing full-inventory mounted verifier to a Qflex-only actor."""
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
    adapter = DenseHarvestCycleAdapter(env, policy, cycle, verifier,
        target_order=[target_id], reader=read, observation_builder=observations,
        slot_selector=slot, hybrid_factory=lambda view, actor: actor.bind(view),
        # The study stops at verified placement. No scripted stow is executed.
        stow_reader=lambda e, frame, result: (torch.zeros((1, 14), device=e.device), False, True),
        max_pick_steps=review["bounds"]["per_pick_steps"])
    return adapter, policy, cycle


def collect_episode(handle, learner, review, manifest, trace_path, *, deterministic=False,
                    task_limit_controls=None, collection_limit_controls=None,
                    after_step=None):
    """Run one physical episode; evaluation never adds rows to replay."""
    from .acquisition_qflex import array
    adapter, policy, cycle = make_native_adapter(handle, learner, review, manifest,
                                                  deterministic=deterministic)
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
    action = adapter.action()
    if action is None:
        raise RuntimeError("No first Qflex action after physical prime")
    state = env.get_state()
    current = reward_state(adapter)
    paid.update(name for name, reached in current.items() if reached)
    reach, transport = reward_proximity(env, adapter.observation_view, state, current)
    with Path(trace_path).open("x") as output:
        while count < limit:
            before = array(policy.last_observation["policy"]).copy()
            raw = policy.last_raw.copy()
            executed = policy.last_executed.copy()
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
            administrative_cutoff = bool(count >= limit and not success and not failure and not deadline)
            state = env.get_state()
            current = reward_state(adapter)
            approach_progress = transport_progress = 0.
            if not (failure or deadline):
                next_reach, next_transport = reward_proximity(
                    env, adapter.observation_view, state, current)
                if "grasp_contact" not in paid:
                    approach_progress = next_reach - reach
                transport_progress = next_transport - transport
                reach, transport = next_reach, next_transport
            terms = stage_reward(paid, current, approach_progress=approach_progress,
                                 transport_progress=transport_progress, success=success,
                                 failure=failure, deadline=deadline)
            reward = sum(terms.values())
            total += reward
            terminal = success or failure or deadline
            if not terminal and action is None:
                raise RuntimeError("No Qflex action or physical terminal after step")
            next_observation = (terminal_observation(adapter, policy) if terminal
                                else policy.last_observation)
            following = array(next_observation["policy"]).copy()
            if not deterministic:
                learner.record(before, raw, reward, following,
                               terminated=terminal, truncated=administrative_cutoff)
            output.write(json.dumps(dict(step=count, target_id=target_id,
                observation=before.tolist(), raw_action=raw.tolist(),
                next_observation=following.tolist(),
                executed_action=executed.tolist(), reward=reward, reward_terms=terms,
                named_placement_success=success, physical_failure=failure,
                task_deadline=deadline, administrative_cutoff=administrative_cutoff,
                terminal=terminal, stop_reason=stop_reason,
                native_sample=int(env.episode_length_buf[0]),
                stage=dict(grasp_contact=bool(state["grasp_contact"][0]),
                           detached=not bool(state["apple_attached"][0]),
                           carried=bool(state["carried"][0]), released=bool(state["released"][0])),
                verified_stage=current, owner="qflex"), allow_nan=False) + "\n")
            output.flush()
            if after_step is not None:
                after_step(count)
            if terminal or administrative_cutoff:
                return dict(success=success, physical_failure=failure, deadline=deadline,
                            administrative_cutoff=administrative_cutoff,
                            controls=count, return_sum=total, target_id=target_id,
                            stop_reason=stop_reason)
        raise RuntimeError("Episode loop exhausted without a terminal outcome")
