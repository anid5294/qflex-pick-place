"""Shared IK-teacher demonstration format for PPO and Qflex actor warm starts.

Training scenes only. Labels are the teacher's bounded 14-D command BEFORE the
shared arm-rate governor, which is exactly what both learners emit; the
governor belongs to the environment transition and must never be reapplied to
the label. Executed (post-governor) commands are kept for audit only.

Observations are copied from the native collector trace for the declared
policy contract. A trace collected under another contract is rejected; this
module never pads, truncates or synthesizes observation features.
"""
from dataclasses import dataclass, field
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .qflex_full_task import (OBSERVATION_CONTRACT, STEM_CONTRACT, RELEASE_CONTRACT,
                              REHEARSAL_CONTRACT, PROGRESS_CONTRACT, CLEARANCE_CONTRACT,
                              GRIP_CONTRACT, STABILITY_CONTRACT)

SCHEMA = "harvest_ik_demonstrations_v1"
CONTRACT_DIMS = {OBSERVATION_CONTRACT: 86, REHEARSAL_CONTRACT: 88, PROGRESS_CONTRACT: 89,
                 STEM_CONTRACT: 92, RELEASE_CONTRACT: 94, CLEARANCE_CONTRACT: 106,
                 GRIP_CONTRACT: 114, STABILITY_CONTRACT: 121}
ACTION_CONTRACT = dict(name="g1_left_arm7_hand7_delta_command_v1", dim=14,
                       semantics="bounded_pre_governor_command", range=[-1., 1.],
                       governor="shared arm-rate governor scales channels 0-6 inside the "
                                "environment transition; never reapply to labels")
MILESTONES = ("grasp_contact", "detached", "carried", "released")
TEACHER_OWNER = "scripted_reference"
ELIGIBILITY = ("placement_success", "all")


def contract_dim(name):
    if name not in CONTRACT_DIMS:
        raise ValueError("Unknown policy observation contract: " + str(name))
    return CONTRACT_DIMS[name]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def governor_scale(actions, executed):
    """Per-row arm scale s with executed = [s * arm, hand]; raises if not a single application."""
    arm, done = actions[:, :7], executed[:, :7]
    if not np.array_equal(actions[:, 7:], executed[:, 7:]):
        raise ValueError("Executed hand channels differ from labels; labels are not pre-governor")
    norm = np.square(arm).sum(1)
    scale = np.where(norm > 0, (arm * done).sum(1) / np.where(norm > 0, norm, 1.), 1.)
    if (not np.allclose(done, arm * scale[:, None], rtol=0, atol=1e-6)
            or (scale <= 0).any() or (scale > 1 + 1e-6).any()):
        raise ValueError("Executed arm channels are not one governor scaling of the labels")
    return scale


@dataclass
class Demonstrations:
    observations: np.ndarray      # [N, D] float32 policy observations
    actions: np.ndarray           # [N, 14] float32 pre-governor labels in [-1, 1]
    executed: np.ndarray          # [N, 14] float32 post-governor commands (audit)
    executed_available: np.ndarray  # [N] bool
    episode: np.ndarray           # [N] int64 index into meta["episodes"]
    step: np.ndarray              # [N] int64 control index within the episode, from 1
    milestones: np.ndarray        # [N, 4] bool verified stage after the control
    terminal: np.ndarray          # [N] bool
    meta: dict = field(default_factory=dict)

    @property
    def contract(self):
        return self.meta["observation_contract"]["name"]

    def validate(self):
        m = self.meta
        if m.get("schema") != SCHEMA or m.get("action_contract") != ACTION_CONTRACT:
            raise ValueError("Unknown demonstration schema or action contract")
        dim = contract_dim(m["observation_contract"]["name"])
        if m["observation_contract"]["dim"] != dim:
            raise ValueError("Observation contract dimension mismatch")
        n = len(self.observations)
        shapes = dict(observations=(n, dim), actions=(n, 14), executed=(n, 14),
                      executed_available=(n,), episode=(n,), step=(n,),
                      milestones=(n, len(MILESTONES)), terminal=(n,))
        if not n or any(getattr(self, k).shape != s for k, s in shapes.items()):
            raise ValueError("Inconsistent demonstration array shapes")
        if not (np.isfinite(self.observations).all() and np.isfinite(self.actions).all()
                and np.isfinite(self.executed[self.executed_available]).all()):
            raise ValueError("Nonfinite demonstration values")
        if (np.abs(self.actions) > 1).any():
            raise ValueError("Labels exceed the bounded command range")
        if self.executed_available.any():
            governor_scale(self.actions[self.executed_available], self.executed[self.executed_available])
        episodes = m["episodes"]
        if set(np.unique(self.episode).tolist()) != set(range(len(episodes))):
            raise ValueError("Episode index does not match episode table")
        for i, ep in enumerate(episodes):
            rows = np.flatnonzero(self.episode == i)
            if not np.array_equal(self.step[rows], np.arange(1, len(rows) + 1)):
                raise ValueError("Episode rows must be contiguous controls from step 1")
            if ep["split"] != "train" or ep["owner"] != TEACHER_OWNER:
                raise ValueError("Only training-split IK teacher episodes are admissible")
            if ep["controls"] != len(rows) or ep["success"] != (ep["termination"] == "placement_success"):
                raise ValueError("Episode summary disagrees with rows")
            if self.terminal[rows[:-1]].any():
                raise ValueError("Terminal before the last control of an episode")
        return self

    def select(self, eligibility):
        """Row indices for one eligibility rule; identical for both algorithms."""
        if eligibility not in ELIGIBILITY:
            raise ValueError("Unknown eligibility rule")
        keep = [i for i, ep in enumerate(self.meta["episodes"])
                if eligibility == "all" or ep["success"]]
        rows = np.flatnonzero(np.isin(self.episode, keep))
        if not len(rows):
            raise ValueError("No eligible demonstration rows")
        digest = hashlib.sha256(rows.astype(np.int64).tobytes()).hexdigest()
        return rows, dict(rule=eligibility, episodes=[self.meta["episodes"][i]["episode_id"] for i in keep],
                          rows=int(len(rows)), rows_sha256=digest)

    def save(self, path):
        self.validate()
        buffer = io.BytesIO()
        np.savez_compressed(buffer, meta=np.array(json.dumps(self.meta, sort_keys=True, allow_nan=False)),
                            **{k: getattr(self, k) for k in ("observations", "actions", "executed",
                               "executed_available", "episode", "step", "milestones", "terminal")})
        with Path(path).open("xb") as f:
            f.write(buffer.getvalue())
        return sha256(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files if k != "meta"}
            meta = json.loads(str(data["meta"]))
        return cls(**arrays, meta=meta).validate()


def episode_from_trace(trace, *, episode_id, case_id, scenario_id, tree, target_id, split,
                       contract, teacher_sha256, teacher_stop_reason=None, reservation_checked=False):
    """Convert one native collector trace (reference_qflex.jsonl rows) into episode arrays."""
    dim = contract_dim(contract)
    rows = [json.loads(line) for line in Path(trace).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("Empty teacher trace")
    if any(r["owner"] != TEACHER_OWNER for r in rows):
        raise ValueError("Trace contains non-teacher actions")
    if [r["step"] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("Trace controls are not contiguous")
    if str(rows[0]["target_id"]) != str(target_id) or not str(scenario_id).startswith(str(case_id)):
        raise ValueError("Trace target or scenario identity mismatch")
    obs = np.asarray([r["observation"][0] for r in rows], np.float32)
    if obs.shape != (len(rows), dim):
        raise ValueError(f"Trace observations have {obs.shape[1]} fields, contract {contract} needs {dim}; "
                         "collect demonstrations under the declared contract instead of converting")
    actions = np.asarray([r["raw_action"][0] for r in rows], np.float32)
    has = ["executed_action" in r for r in rows]
    executed = np.asarray([r["executed_action"][0] if h else [np.nan]*14 for r, h in zip(rows, has)], np.float32)
    milestones = np.asarray([[bool(r["verified_stage"][k]) for k in MILESTONES] for r in rows])
    terminal = np.asarray([bool(r["terminal"]) for r in rows])
    last = rows[-1]
    if last["named_placement_success"]:
        termination = "placement_success"
    elif last.get("physical_failure"):
        termination = "physical_failure"
    elif last.get("task_deadline"):
        termination = "task_deadline"
    elif last.get("administrative_cutoff"):
        termination = "administrative_cutoff"
    elif teacher_stop_reason:
        termination = "teacher_stop:" + str(teacher_stop_reason)
    else:
        termination = "incomplete"
    summary = dict(episode_id=str(episode_id), case_id=str(case_id), scenario_id=str(scenario_id),
                   tree=str(tree), target_id=str(target_id), split=str(split), owner=TEACHER_OWNER,
                   controls=len(rows), success=termination == "placement_success", termination=termination,
                   milestones={k: bool(milestones[:, i].any()) for i, k in enumerate(MILESTONES)},
                   acquisition_success=any(r.get("acquisition_success") for r in rows),
                   reward_version=rows[0].get("reward_version"), teacher_sha256=teacher_sha256,
                   trace_sha256=sha256(trace), reservation_checked=bool(reservation_checked))
    arrays = dict(observations=obs, actions=actions, executed=executed,
                  executed_available=np.asarray(has), step=np.arange(1, len(rows) + 1, dtype=np.int64),
                  milestones=milestones, terminal=terminal)
    return summary, arrays


def combine(episodes, *, contract, sources=None, collection=None):
    """Stack converted episodes into one validated dataset."""
    if not episodes:
        raise ValueError("No demonstration episodes")
    ids = [s["episode_id"] for s, _ in episodes]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate episode identifiers")
    keys = ("observations", "actions", "executed", "executed_available", "step", "milestones", "terminal")
    stacked = {k: np.concatenate([a[k] for _, a in episodes]) for k in keys}
    stacked["episode"] = np.concatenate([np.full(len(a["actions"]), i, np.int64)
                                         for i, (_, a) in enumerate(episodes)])
    meta = dict(schema=SCHEMA, observation_contract=dict(name=contract, dim=contract_dim(contract)),
                action_contract=ACTION_CONTRACT, episodes=[s for s, _ in episodes],
                sources=sources or [], collection=collection or {})
    return Demonstrations(**stacked, meta=meta).validate()
