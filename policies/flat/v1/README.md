# HRP-5P flat velocity policy, v1

- Task: `Mjlab-Velocity-Flat-HRP5P`
- Source checkpoint: `hrp5p_velocity/2026-11-27_11-20-05_flat_5080/model_2999.pt`
  (3000 PPO iterations, 4096 envs)
- Format: see `scripts/tools/export_policy_npz.py`. The network is an ELU MLP
  (117 → 512 → 256 → 128 → 35); the action is
  `action_offset + action_scale * output`, applied every `decimation` steps of
  `dt` seconds.

Regenerate with:

```sh
uv run python scripts/tools/export_policy_npz.py Mjlab-Velocity-Flat-HRP5P \
  logs/rsl_rl/hrp5p_velocity/2026-11-27_11-20-05_flat_5080/model_2999.pt \
  policies/flat/v1
```

Raw URL for consumers (e.g. the leaderboard):
`https://raw.githubusercontent.com/Tsukuba-Humanoid-Lab/mjlab/main/policies/flat/v1/params.npz`
