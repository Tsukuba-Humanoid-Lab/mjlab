"""Export the actor of an RSL-RL checkpoint to a plain NumPy ``.npz``.

The archive holds only what is needed to run the policy outside mjlab, with no
torch dependency:

* ``w0..wN`` / ``b0..bN``: the actor MLP layers (ELU between hidden layers),
* ``obs_mean`` / ``obs_std``: the actor observation normalizer,
* ``joint_names``, ``default_joint_pos``: the robot joints and standing pose,
* ``action_joint_names``, ``action_scale``, ``action_offset``: the mapping from
  network output to joint position targets (``offset + scale * output``),
* ``dt``, ``decimation``: the physics step and control period in physics steps.

Run with:
  uv run python scripts/tools/export_policy_npz.py Mjlab-Velocity-Flat-HRP5P \\
    logs/rsl_rl/hrp5p_velocity_flat/<run>/model_<iter>.pt policies/flat/v1
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import torch

import mjlab.tasks  # noqa: F401  (registers all tasks)
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionAction
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg


def actor_arrays(checkpoint: Path) -> dict[str, np.ndarray]:
  """Read the actor MLP and observation normalizer from a checkpoint."""
  ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
  actor = {k: v.numpy() for k, v in ckpt["actor_state_dict"].items()}
  layers = sorted(
    int(m.group(1)) for k in actor if (m := re.fullmatch(r"mlp\.(\d+)\.weight", k))
  )
  out: dict[str, np.ndarray] = {}
  for i, layer in enumerate(layers):
    out[f"w{i}"] = actor[f"mlp.{layer}.weight"]
    out[f"b{i}"] = actor[f"mlp.{layer}.bias"]
  if "obs_normalizer._mean" in actor:
    out["obs_mean"] = actor["obs_normalizer._mean"].reshape(-1)
    out["obs_std"] = actor["obs_normalizer._std"].reshape(-1)
  else:
    n_obs = out["w0"].shape[1]
    out["obs_mean"] = np.zeros(n_obs, dtype=np.float32)
    out["obs_std"] = np.ones(n_obs, dtype=np.float32)
  return out


def env_arrays(task: str, device: str) -> dict[str, np.ndarray]:
  """Read the joint layout and action mapping from the task's environment."""
  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(cfg, device=device)
  try:
    robot = env.scene["robot"]
    assert isinstance(robot, Entity)
    (term_name,) = env.action_manager.active_terms
    term = env.action_manager.get_term(term_name)
    assert isinstance(term, JointPositionAction)
    n = term.action_dim

    def per_action(x: torch.Tensor | float) -> np.ndarray:
      if isinstance(x, torch.Tensor):
        return x[0].cpu().numpy().astype(np.float32)
      return np.full(n, x, dtype=np.float32)

    return {
      "joint_names": np.array(robot.joint_names),
      "default_joint_pos": robot.data.default_joint_pos[0].cpu().numpy(),
      "action_joint_names": np.array(term.target_names),
      "action_scale": per_action(term.scale),
      "action_offset": per_action(term.offset),
      "dt": np.array(cfg.sim.mujoco.timestep),
      "decimation": np.array(cfg.decimation),
      "actor_obs_dim": np.array(env.observation_manager.group_obs_dim["actor"][0]),
    }
  finally:
    env.close()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument(
    "task", help="Registered task id, e.g. Mjlab-Velocity-Flat-HRP5P."
  )
  parser.add_argument("checkpoint", type=Path, help="RSL-RL model_<iter>.pt file.")
  parser.add_argument("out_dir", type=Path, help="Directory to write params.npz to.")
  parser.add_argument("--device", default="cuda:0")
  args = parser.parse_args()

  activation = load_rl_cfg(args.task).actor.activation
  if activation != "elu":
    raise ValueError(f"Only ELU actors are supported, got {activation!r}.")

  params = actor_arrays(args.checkpoint)
  env = env_arrays(args.task, args.device)
  obs_dim = int(env.pop("actor_obs_dim"))
  if params["w0"].shape[1] != obs_dim:
    raise ValueError(
      f"Checkpoint expects {params['w0'].shape[1]} observations, but task "
      f"{args.task} produces {obs_dim}."
    )
  n_out = params[f"w{sum(k.startswith('w') for k in params) - 1}"].shape[0]
  if n_out != len(env["action_joint_names"]):
    raise ValueError(
      f"Checkpoint outputs {n_out} actions, task has {len(env['action_joint_names'])}."
    )
  params.update(env)
  params = {
    k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in params.items()
  }
  params["dt"] = np.array(float(params["dt"]))  # Keep the step exact.

  args.out_dir.mkdir(parents=True, exist_ok=True)
  out = args.out_dir / "params.npz"
  np.savez(out, **params)
  print(f"Wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
  main()
