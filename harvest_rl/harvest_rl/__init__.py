"""Gymnasium registration for orchard simulation tasks.

Import after creating the Isaac application. Harvest-Orchard-v0 provides camera
observations. Harvest-Orchard-RL-v0 provides state observations for training."""

import gymnasium as gym

TASK_ID = "Harvest-Orchard-v0"
RL_TASK_ID = "Harvest-Orchard-RL-v0"

for _task, _cfg in ((TASK_ID, "OrchardEnvCfg"), (RL_TASK_ID, "OrchardRLEnvCfg")):
    if _task not in gym.registry:
        gym.register(
            id=_task,
            entry_point=f"{__name__}.orchard_env:OrchardEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": f"{__name__}.orchard_env_cfg:{_cfg}"},
        )
