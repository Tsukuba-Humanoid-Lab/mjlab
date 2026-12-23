"""Horizontal pushes whose strength follows how well each robot copes with them."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


FOLLOW_WINDOW_S = 1.0
FOLLOW_SETTLE_S = 0.5  # Time to react to a new command before the window starts.
FOLLOW_ABS = 0.1  # m/s
FOLLOW_REL = 0.4


class adaptive_push:
  """Push a body for a short time, harder the better the robot recovers.

  Every environment has its own impulse limit. A push is a constant horizontal force
  at the body's center of mass, in a random direction, whose impulse is
  ``min_fraction`` to 1 times the limit. ``recovery_s`` later the push is judged:

  * The robot fell before that, or is up but does not follow its velocity command: the
    limit drops by ``step_down``.
  * It follows its command, and the push had at least ``promote_fraction`` of the limit:
    the limit rises by ``step_up``.
  * The episode timed out, or the command changed too recently to tell: no change.

  Following the command matters: a robot that stands braced survives the strongest
  pushes, so rewarding survival alone teaches it to stop walking. It counts as following
  if its velocity, averaged over the last ``FOLLOW_WINDOW_S``, is within
  ``FOLLOW_ABS + FOLLOW_REL * |command|`` of the command.

  Use with ``mode="step"``, and log the limit with :func:`push_limit`.
  """

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    p = cfg.params
    self._env = env
    self._asset: Entity = env.scene[p["asset_cfg"].name]
    self._body_ids = p["asset_cfg"].body_ids
    self._min_impulse, self._max_impulse = p["impulse_range"]
    self._interval_s: tuple[float, float] = p["interval_s"]
    self._recovery_s: float = p["recovery_s"]
    self._step_down: float = p["step_down"]
    self._command_name: str = p["command_name"]
    if self._interval_s[0] < self._recovery_s:
      raise ValueError("A push must not start before the last one is judged.")

    n, device = env.num_envs, env.device
    initial = p.get("initial_impulse", self._min_impulse)
    self.limit = torch.full((n,), float(initial), device=device)
    """Current impulse limit of each environment (N s)."""
    self._impulse = torch.zeros(n, device=device)
    self._force_left = torch.zeros(n, dtype=torch.long, device=device)
    self._judge_left = torch.zeros(n, device=device)
    self._next_push = self._sample_interval(n)
    self._command = torch.zeros(n, 2, device=device)
    self._command_age = torch.zeros(n, device=device)
    self._error_sum = torch.zeros(n, 2, device=device)
    self._error_steps = torch.zeros(n, device=device)

  def _sample_interval(self, n: int) -> torch.Tensor:
    low, high = self._interval_s
    return torch.rand(n, device=self._env.device) * (high - low) + low

  def _write_force(self, env_ids: torch.Tensor, force: torch.Tensor) -> None:
    self._asset.write_external_wrench_to_sim(
      force, torch.zeros_like(force), env_ids=env_ids, body_ids=self._body_ids
    )

  def _lower_limit(self, env_ids: torch.Tensor) -> None:
    self.limit[env_ids] = (self.limit[env_ids] - self._step_down).clamp(
      min=self._min_impulse
    )

  def _track_command(self, dt: float) -> None:
    """Average the velocity error over the end of the time a push is judged for."""
    command = self._env.command_manager.get_command(self._command_name)
    assert command is not None
    command = command[:, :2]
    changed = (command - self._command).norm(dim=1) > 0.1
    self._command_age = torch.where(changed, 0.0, self._command_age + dt)
    self._command = command.clone()
    window = (self._judge_left > 0) & (self._judge_left <= FOLLOW_WINDOW_S)
    error = command - self._asset.data.root_link_lin_vel_b[:, :2]
    self._error_sum += error * window.unsqueeze(1)
    self._error_steps += window

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    impulse_range: tuple[float, float],
    duration_s: float,
    interval_s: tuple[float, float],
    recovery_s: float,
    step_up: float,
    step_down: float,
    command_name: str,
    initial_impulse: float | None = None,
    min_fraction: float = 0.3,
    promote_fraction: float = 0.7,
  ) -> None:
    del env_ids, asset_cfg, impulse_range, interval_s, step_down  # Read at init.
    del command_name, initial_impulse
    dt = env.step_dt

    # End the pushes that have lasted long enough.
    pushing = self._force_left > 0
    self._force_left[pushing] -= 1
    ended = (pushing & (self._force_left == 0)).nonzero().squeeze(-1)
    if len(ended) > 0:
      self._write_force(ended, torch.zeros(len(ended), 1, 3, device=env.device))

    # Judge the pushes whose recovery time is over.
    self._track_command(dt)
    judging = self._judge_left > 0
    self._judge_left[judging] -= dt
    judged = judging & (self._judge_left <= 0)
    if judged.any():
      judged &= self._command_age >= FOLLOW_WINDOW_S + FOLLOW_SETTLE_S
      error = self._error_sum / self._error_steps.clamp(min=1).unsqueeze(1)
      allowed = FOLLOW_ABS + FOLLOW_REL * self._command.norm(dim=1)
      follows = error.norm(dim=1) <= allowed
      hard = self._impulse >= promote_fraction * self.limit
      raised = judged & follows & hard
      self.limit[raised] = (self.limit[raised] + step_up).clamp(max=self._max_impulse)
      self._lower_limit((judged & ~follows).nonzero().squeeze(-1))

    # Start new pushes.
    self._next_push -= dt
    ids = (self._next_push <= 0).nonzero().squeeze(-1)
    if len(ids) == 0:
      return
    n = len(ids)
    fraction = torch.rand(n, device=env.device) * (1.0 - min_fraction) + min_fraction
    impulse = fraction * self.limit[ids]
    angle = torch.rand(n, device=env.device) * 2.0 * math.pi
    steps = max(1, round(duration_s / dt))
    force = torch.zeros(n, 1, 3, device=env.device)
    force[:, 0, 0] = impulse / (steps * dt) * torch.cos(angle)
    force[:, 0, 1] = impulse / (steps * dt) * torch.sin(angle)
    self._write_force(ids, force)
    self._impulse[ids] = impulse
    self._force_left[ids] = steps
    self._judge_left[ids] = recovery_s
    self._error_sum[ids] = 0.0
    self._error_steps[ids] = 0.0
    self._next_push[ids] = self._sample_interval(n)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None or isinstance(env_ids, slice):
      env_ids = torch.arange(self._env.num_envs, device=self._env.device)[
        env_ids if env_ids is not None else slice(None)
      ]
    fell = env_ids[
      (self._judge_left[env_ids] > 0)
      & self._env.termination_manager.terminated[env_ids]
    ]
    self._lower_limit(fell)

    pushing = env_ids[self._force_left[env_ids] > 0]
    if len(pushing) > 0:
      self._write_force(
        pushing, torch.zeros(len(pushing), 1, 3, device=self._env.device)
      )
    self._impulse[env_ids] = 0.0
    self._force_left[env_ids] = 0
    self._judge_left[env_ids] = 0.0
    self._next_push[env_ids] = self._sample_interval(len(env_ids))
    self._command_age[env_ids] = 0.0


def push_limit(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor, event_name: str
) -> dict[str, torch.Tensor]:
  """Report the impulse limits of an :class:`adaptive_push` event (N s)."""
  del env_ids  # Logged over all environments.
  push = env.event_manager.get_term_cfg(event_name).func
  assert isinstance(push, adaptive_push)
  return {
    "mean": push.limit.mean(),
    "p10": torch.quantile(push.limit, 0.1),
    "p90": torch.quantile(push.limit, 0.9),
  }
