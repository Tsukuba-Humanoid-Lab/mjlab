# HRP-5P flat velocity policy, v3

[v2](../v2/README.md) trained further with strong pushes on the pelvis. Like v2, it
needs the PD gains of HRP-5P's description.

- Task: `Mjlab-Velocity-Flat-HRP5P-PushRecovery`
- Source checkpoint:
  `hrp5p_push_recovery_velocity_flat/2026-12-24_01-00-50_nokicks/model_4250.pt`
  (4096 envs). SHA-256:
  `8ff602458ced8f2a6bce92311ca7edc97fb3aad6e8eeb59554b4d45a9d510b27`
- Training: continued from v2's `model_2999.pt` for 1250 PPO iterations at commit
  `05483dd52e36fdca5f1b2dd2b4706ee4c0ae86f9`, with the `push_robot` event removed (the
  task now does this itself) and `initial_impulse` set to 150 N s for `push_pelvis`.
- Format: the same as v1, including the action scale.

It is one of 15 checkpoints (5 from each of 3 training variants), chosen by the push
test below and by how high it lifts its feet. The leaderboard scores 0 if a foot never
lifts 1 cm in a calm walk, and 4 of the 15 fail that at 0.3 m/s. v3 lifts its feet at
least 1.4 cm at 0.3 m/s and 2.1 cm at 0.5 m/s.

## Pushes

A local copy of the humanoid leaderboard's P0 test: a horizontal force on the pelvis for
0.1 s while walking, in 4 directions. Level n is 15 n N s. With 16 push timings per
direction (the leaderboard uses 4), at 0.3 and 0.5 m/s together:

| Level | Falls, v3 | Falls, v2 |
| --- | --- | --- |
| 15 (225 N s) | 0 of 128 | 16 of 128 |
| 17 (255 N s) | 0 of 128 | 36 of 128 |
| 19 (285 N s) | 0 of 128 | 49 of 128 |

v3 fell in 1 of the 1,920 pushes of levels 1 to 15 (level 13, 0.5 m/s, to the left).
The leaderboard's own scoring code, run on a CPU, gives v3 15/15 at both speeds and v2
its official 13/15 and 12/15.

## Walking

Simulated for 12 s in the official-gains task's play mode (64 envs, no pushes). v3
follows its commands less closely than v2:

| Command | Falls, v3 | Falls, v2 | Velocity error, v3 | Velocity error, v2 | Yaw rate error, v3 | Yaw rate error, v2 |
| --- | --- | --- | --- | --- | --- | --- |
| Random | 0 | 0 | 0.140 m/s | 0.122 m/s | 0.152 rad/s | 0.083 rad/s |
| Straight, 0.3 m/s | 0 | 0 | 0.074 m/s | 0.064 m/s | 0.084 rad/s | 0.058 rad/s |
| Straight, 0.5 m/s | 0 | 0 | 0.067 m/s | 0.059 m/s | 0.112 rad/s | 0.071 rad/s |

Regenerate with:

```sh
uv run python scripts/tools/export_policy_npz.py Mjlab-Velocity-Flat-HRP5P-PushRecovery \
  logs/rsl_rl/hrp5p_push_recovery_velocity_flat/2026-12-24_01-00-50_nokicks/model_4250.pt \
  policies/flat/v3
```
