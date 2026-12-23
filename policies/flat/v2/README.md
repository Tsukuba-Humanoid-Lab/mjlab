# HRP-5P flat velocity policy, v2

Like [v1](../v1/README.md), but trained with the PD gains of HRP-5P's description,
which the humanoid leaderboard requires. Run it only with those gains.

- Task: `Mjlab-Velocity-Flat-HRP5P-OfficialGains`
- Source checkpoint: `hrp5p_official_gains_velocity_flat/2026-12-23_17-50-23_flat_v2/model_2999.pt`
  (3000 PPO iterations, 4096 envs), trained at commit
  `b2935c998206de449ae9d14cd6641633d6e8c37f`. SHA-256:
  `e58513562383ad92feed840e54a291a4ea60181cbf09325edf5db199c286f1e6`
- Format: the same as v1, including the action scale.

Simulated for 20 s in the task's play mode (512 envs, no pushes):

| Command | Falls, v2 | Falls, v1 | Velocity error, v2 | Velocity error, v1 | Yaw rate error, v2 | Yaw rate error, v1 |
| --- | --- | --- | --- | --- | --- | --- |
| Random | 0 | 0 | 0.116 m/s | 0.119 m/s | 0.081 rad/s | 0.051 rad/s |
| Straight, 0.3 m/s | 0 | 0 | 0.064 m/s | 0.078 m/s | 0.059 rad/s | 0.020 rad/s |
| Straight, 0.5 m/s | 0 | 0 | 0.060 m/s | 0.078 m/s | 0.072 rad/s | 0.025 rad/s |

v1 ran with the gains it was trained with.

Regenerate with:

```sh
uv run python scripts/tools/export_policy_npz.py Mjlab-Velocity-Flat-HRP5P-OfficialGains \
  logs/rsl_rl/hrp5p_official_gains_velocity_flat/2026-12-23_17-50-23_flat_v2/model_2999.pt \
  policies/flat/v2
```
