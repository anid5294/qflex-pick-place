"""Simulator-independent episode evidence and joint-motion statistics."""

from __future__ import annotations

import math
from collections import Counter


STAGES = ("grasp_contact", "detached", "carried", "released", "basket_supported", "apple_settled_in_basket")


class EpisodeEvidence:
    """Accumulate control-rate samples for one environment until its reset."""

    def __init__(self):
        self.steps = 0
        self.seen = {name: False for name in STAGES}
        self.max_placed_steps = 0
        self.previous_q = None
        self.previous_target = None
        self.motion = {name: {"squared": 0.0, "absolute": 0.0, "max_abs": 0.0, "count": 0}
                       for name in ("joint_position", "joint_target")}

    def observe(self, *, q, target, stages, placed_steps):
        if len(q) != len(target):
            raise ValueError("Joint position and target dimensions differ")
        for name in STAGES:
            self.seen[name] |= bool(stages[name])
        self.max_placed_steps = max(self.max_placed_steps, int(placed_steps))
        for name, values, previous in (("joint_position", q, self.previous_q),
                                       ("joint_target", target, self.previous_target)):
            if previous is not None:
                stat = self.motion[name]
                for value, before in zip(values, previous):
                    delta = float(value) - float(before)
                    stat["squared"] += delta * delta
                    stat["absolute"] += abs(delta)
                    stat["max_abs"] = max(stat["max_abs"], abs(delta))
                    stat["count"] += 1
        self.previous_q = tuple(q)
        self.previous_target = tuple(target)
        self.steps += 1

    def finish(self, *, success, failure_code, failure_names, timed_out, detach_step, apple_start,
               basket_start, terminal_apple, terminal_basket):
        if self.steps == 0:
            raise ValueError("Cannot finish an episode without control samples")
        if not 0 <= failure_code < len(failure_names):
            raise ValueError(f"Unknown failure code: {failure_code}")
        if success and failure_code != 0:
            raise ValueError("Inconsistent terminal success state")
        failure = failure_names[failure_code]
        outcome = "success" if success else (failure if failure_code else "timeout" if timed_out else "incomplete")
        motion = {}
        for name, stat in self.motion.items():
            n = stat["count"]
            motion[name] = {
                "rms_increment_rad_per_step": math.sqrt(stat["squared"] / n) if n else None,
                "mean_absolute_increment_rad_per_step": stat["absolute"] / n if n else None,
                "max_absolute_increment_rad_per_step": stat["max_abs"] if n else None,
                "increments": n,
            }
        return {
            "outcome": outcome, "success_termination": bool(success), "failure": failure,
            "timed_out": bool(timed_out), "control_steps": self.steps,
            "detach_step": int(detach_step), "stages_seen": dict(self.seen),
            "max_placed_steps": self.max_placed_steps,
            "apple_start": list(apple_start), "basket_start": list(basket_start),
            "terminal_apple": list(terminal_apple), "terminal_basket": list(terminal_basket),
            "smoothness": motion,
        }


def summarize(episodes, requested):
    """Count exactly the recorded episodes, with success sourced only from the named gate."""
    outcomes = Counter(ep["outcome"] for ep in episodes)
    stages = {name: sum(bool(ep["stages_seen"][name]) for ep in episodes) for name in STAGES}
    completed = len(episodes)
    return {
        "requested_episodes": requested, "completed_episodes": completed,
        "complete": completed == requested,
        "successes": sum(bool(ep["success_termination"]) for ep in episodes),
        "success_rate": sum(bool(ep["success_termination"]) for ep in episodes) / completed if completed else None,
        "outcomes": dict(sorted(outcomes.items())), "stages_reached": stages,
    }
