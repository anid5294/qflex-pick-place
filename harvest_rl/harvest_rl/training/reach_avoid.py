"""Finite-horizon target-before-failure reward (arXiv:2608.17117, Sec. III).

Terminal-event implementation of the absorbing-state construction, gamma=1.
Administrative interruptions must preserve remaining time for continuation.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class ReachAvoidTransition:
    reward: float
    terminated: bool
    reason: str
    remaining_controls: int


class ReachAvoidEpisode:
    def __init__(self, horizon):
        if type(horizon) is not int or horizon <= 0:
            raise ValueError("Require a positive integer horizon")
        self.horizon = horizon
        self.remaining = horizon
        self.ended = False

    @property
    def normalized_remaining(self):
        return self.remaining / self.horizon

    def step(self, *, target, failure):
        if self.ended:
            raise RuntimeError("No transitions after target, failure or deadline")
        if type(target) is not bool or type(failure) is not bool:
            raise ValueError("Require measured boolean target and failure flags")
        self.remaining -= 1
        if failure:
            reward, reason = 0., "failure"
        elif target:
            reward, reason = 1., "target"
        elif self.remaining == 0:
            reward, reason = 0., "deadline"
        else:
            reward, reason = 0., "ongoing"
        self.ended = reason != "ongoing"
        return ReachAvoidTransition(reward, self.ended, reason, self.remaining)
