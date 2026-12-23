from dataclasses import replace

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  hrp5p_flat_env_cfg,
  hrp5p_official_gains_flat_env_cfg,
  hrp5p_push_recovery_flat_env_cfg,
  hrp5p_rough_env_cfg,
)
from .rl_cfg import hrp5p_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-Velocity-Rough-HRP5P",
  env_cfg=hrp5p_rough_env_cfg(),
  play_env_cfg=hrp5p_rough_env_cfg(play=True),
  rl_cfg=hrp5p_ppo_runner_cfg(terrain="rough"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-HRP5P",
  env_cfg=hrp5p_flat_env_cfg(),
  play_env_cfg=hrp5p_flat_env_cfg(play=True),
  rl_cfg=hrp5p_ppo_runner_cfg(terrain="flat"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-HRP5P-OfficialGains",
  env_cfg=hrp5p_official_gains_flat_env_cfg(),
  play_env_cfg=hrp5p_official_gains_flat_env_cfg(play=True),
  rl_cfg=replace(
    hrp5p_ppo_runner_cfg(terrain="flat"),
    experiment_name="hrp5p_official_gains_velocity_flat",
  ),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-HRP5P-PushRecovery",
  env_cfg=hrp5p_push_recovery_flat_env_cfg(),
  play_env_cfg=hrp5p_push_recovery_flat_env_cfg(play=True),
  rl_cfg=replace(
    hrp5p_ppo_runner_cfg(terrain="flat"),
    experiment_name="hrp5p_push_recovery_velocity_flat",
  ),
  runner_cls=VelocityOnPolicyRunner,
)
