"""Tests for HRP-5P's adaptive pushes. They need no robot model."""

from typing import Any
from unittest.mock import Mock

import pytest
import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.config.hrp5p.env_cfgs import (
  hrp5p_push_recovery_flat_env_cfg,
)
from mjlab.tasks.velocity.config.hrp5p.push_curriculum import adaptive_push, push_limit

PARAMS: dict[str, Any] = {
  "asset_cfg": SceneEntityCfg("robot", body_ids=[1]),
  "impulse_range": (15.0, 60.0),
  "duration_s": 0.1,
  "interval_s": (2.0, 2.0),
  "recovery_s": 1.5,
  "command_name": "twist",
  "step_up": 10.0,
  "step_down": 20.0,
  "min_fraction": 1.0,
}


class World:
  """Two robots whose applied force is integrated like the simulator would."""

  def __init__(self, **overrides):
    self.params = {**PARAMS, **overrides}
    self.force = torch.zeros(2, 3)
    self.impulse = torch.zeros(2, 3)
    robot = Mock()
    self.command = torch.tensor([[0.3, 0.0, 0.0], [0.3, 0.0, 0.0]])
    self.velocity = self.command.clone()
    robot.data.root_link_lin_vel_b = self.velocity
    robot.write_external_wrench_to_sim = self._write
    self.env = Mock(num_envs=2, device="cpu", step_dt=0.02, scene={"robot": robot})
    self.env.termination_manager.terminated = torch.zeros(2, dtype=torch.bool)
    self.env.command_manager.get_command = lambda name: self.command
    self.push = adaptive_push(Mock(params=self.params), self.env)

  def _write(self, forces, torques, env_ids, body_ids):
    assert body_ids == [1] and not torques.any()
    self.force[env_ids] = forces[:, 0]

  def step(self, n=1):
    for _ in range(n):
      self.impulse += self.force * 0.02
      self.push(self.env, None, **self.params)

  def end_episode(self, env_id, fell):
    self.env.termination_manager.terminated[env_id] = fell
    self.push.reset(torch.tensor([env_id]))
    self.env.termination_manager.terminated[env_id] = False


def test_push_is_horizontal_and_has_the_sampled_impulse():
  w = World()
  w.step(99)
  assert not w.force.any()
  w.step(8)
  assert not w.force.any()  # Over after 0.1 s.
  torch.testing.assert_close(w.impulse[:, :2].norm(dim=1), torch.full((2,), 15.0))
  assert not w.impulse[:, 2].any()


def test_limit_rises_after_recovery_up_to_the_maximum():
  w = World()
  w.step(160)
  assert w.push.limit.tolist() == [15.0, 15.0]  # Not judged yet.
  w.step(20)
  assert w.push.limit.tolist() == [25.0, 25.0]
  w.step(900)
  assert w.push.limit.tolist() == [60.0, 60.0]


def test_standing_still_lowers_the_limit():
  w = World()
  w.push.limit[:] = 50.0
  w.velocity[0] = 0.0  # Up, but ignores its 0.3 m/s command.
  w.step(180)
  assert w.push.limit.tolist() == [30.0, 60.0]


def test_sway_around_the_command_counts_as_following():
  w = World()
  for k in range(180):
    w.velocity[:, 1] = 0.4 if k % 10 < 5 else -0.4
    w.step()
  assert w.push.limit.tolist() == [25.0, 25.0]


def test_recent_command_change_is_not_judged():
  w = World()
  w.step(160)
  w.command[0, 0] = -0.8  # The robot has not reacted yet.
  w.step(20)
  assert w.push.limit.tolist() == [15.0, 25.0]


def test_initial_limit():
  assert World(initial_impulse=40.0).push.limit.tolist() == [40.0, 40.0]


def test_weak_push_does_not_raise_the_limit():
  w = World(min_fraction=0.0, promote_fraction=1.1)
  w.step(500)
  assert w.push.limit.tolist() == [15.0, 15.0]


def test_fall_lowers_only_the_limit_of_the_robot_that_fell():
  w = World()
  w.push.limit[:] = 50.0
  w.step(102)
  assert w.force.any(dim=1).all()
  w.end_episode(0, fell=True)
  assert w.push.limit.tolist() == [30.0, 50.0]
  assert not w.force[0].any() and w.force[1].any()  # The push ends with the episode.


def test_fall_before_a_push_or_time_out_keeps_the_limit():
  w = World()
  w.push.limit[:] = 50.0
  w.end_episode(0, fell=True)
  w.step(102)
  w.end_episode(0, fell=False)
  w.end_episode(1, fell=False)
  assert w.push.limit.tolist() == [50.0, 50.0]


def test_limit_never_drops_below_the_minimum():
  w = World()
  w.step(102)
  w.end_episode(0, fell=True)
  assert w.push.limit[0] == 15.0


def test_overlapping_pushes_are_rejected():
  with pytest.raises(ValueError, match="judged"):
    World(interval_s=(0.2, 1.0))


def test_push_limit_reports_the_event():
  w = World()
  w.push.limit[:] = torch.tensor([20.0, 40.0])
  w.env.event_manager.get_term_cfg.return_value.func = w.push
  assert push_limit(w.env, torch.arange(2), "push_pelvis")["mean"] == 30.0


def test_task_replaces_the_velocity_kicks():
  train = hrp5p_push_recovery_flat_env_cfg()
  assert "push_pelvis" in train.events and "push_robot" not in train.events
  play = hrp5p_push_recovery_flat_env_cfg(play=True)
  assert "push_pelvis" not in play.events and "push_limit" not in play.curriculum
