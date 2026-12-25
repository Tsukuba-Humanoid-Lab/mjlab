# HRP-5P flat velocity policy, v4

[v3](../v3/README.md) trained further on an estimated base state instead of the exact
one, for robots that only have an IMU and joint encoders. Like v3, it needs the PD gains
of HRP-5P's description.

- Task: `Mjlab-Velocity-Flat-HRP5P-PushRecovery`, with the changes below
- Source checkpoint:
  `hrp5p_estimated_state_velocity_flat/2026-12-24_19-32-41_est/model_5750.pt`
  (4096 envs). SHA-256:
  `6ef757affdfcb70d32d6049c1878cabe803f9d1fea30431b27aadbc0ab8c7c52`
- Training: continued from v3's `model_4250.pt` for 1500 PPO iterations at commit
  `acb26c6d641516b0aca39a77c9bcf11857ff75f4`, with `initial_impulse` set to 150 N s for
  `push_pelvis`.
- Format: the same as v1, including the action scale.

Changes to the task:

- Each robot runs its own contact-aided invariant extended Kalman filter (InEKF) at every
  physics step, on a simulated IMU (Xsens MTi-1 noise) and joint encoders, both one
  physics step old.
- The actor observes the filter's base velocity and orientation, the measured angular
  velocity and the encoders. One robot in five keeps the exact state, so that v4 also
  walks on that. The critic always sees the exact state.
- The uniform noise on the actor's base state is scaled by 0.2, because the filter brings
  its own errors.

The training script is not in this repository: the filter comes from a private package.

v4 is one of 18 checkpoints (6 from each of 3 training variants), chosen by the push tests
below, by its true walking speed and by how it steps. 7 of the 18 fail the leaderboard's
walking check at 0.3 m/s.

## Pushes on the estimated state

A local copy of the humanoid leaderboard's S0 test: the policy walks on the same filter's
estimate and gets a horizontal force on the pelvis for 0.1 s, in 4 directions. Level n is
15 n N s. With 16 push timings per direction (the leaderboard uses 4) and 4 sensor-noise
seeds that were not used to shortlist v4 (6 of the 18), at 0.3 and 0.5 m/s together:

| Levels | Falls, v4 | Falls, v3 |
| --- | --- | --- |
| 1 to 10 | 0 of 5,120 | 48 of 5,120 |
| 11 to 13 | 0 of 1,536 | 175 of 1,536 |
| 14 and 15 | 1 of 1,024 | 335 of 1,024 |
| 16 to 20 | 61 of 2,560 | 1,141 of 2,560 |

The leaderboard's own scoring code, run on a CPU, gives v4 14/15 at both speeds with its
default noise seed and 15/15 at both speeds with two other seeds. v3's official S0 score
is 8/15 and 11/15.

v4 walks slower than v3 at the same command, but that is not why it falls less. At a true
speed of 0.53 m/s (command 0.6 m/s) it fell in 1 of 1,920 pushes of levels 1 to 15. v3 at
0.58 m/s (command 0.5 m/s) fell in 405 of 3,840.

## Pushes on the exact state

The leaderboard's P0 test. Its own scoring code, run on a CPU, gives v4 15/15 at both
speeds, like v3. With 16 push timings per direction, v4 and v3 both fell in 0 of the 1,920
pushes of levels 1 to 15. Beyond the leaderboard's levels v4 is slightly weaker: at levels
16 to 20 and six speeds from 0.3 to 0.7 m/s it fell in 31 of 1,920 pushes, v3 in 6.

## Walking

Simulated for 12 s in the official-gains task's play mode (64 envs, no pushes):

| State | Command | Falls, v4 | Falls, v3 | Velocity error, v4 | Velocity error, v3 | Yaw rate error, v4 | Yaw rate error, v3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Estimated | Random | 0 | 17 | 0.143 m/s | 0.374 m/s | 0.172 rad/s | 0.227 rad/s |
| Estimated | Straight, 0.3 m/s | 0 | 0 | 0.115 m/s | 0.085 m/s | 0.097 rad/s | 0.090 rad/s |
| Estimated | Straight, 0.5 m/s | 0 | 0 | 0.109 m/s | 0.197 m/s | 0.083 rad/s | 0.125 rad/s |
| Exact | Random | 0 | 0 | 0.139 m/s | 0.140 m/s | 0.157 rad/s | 0.152 rad/s |
| Exact | Straight, 0.3 m/s | 0 | 0 | 0.110 m/s | 0.074 m/s | 0.088 rad/s | 0.084 rad/s |
| Exact | Straight, 0.5 m/s | 0 | 0 | 0.093 m/s | 0.067 m/s | 0.077 rad/s | 0.112 rad/s |

Limits:

- v4 walks slower than commanded. In the leaderboard's simulation it reaches 0.24 and
  0.44 m/s on the estimated state for commands of 0.3 and 0.5 m/s, and 0.25 and 0.47 m/s on
  the exact state.
- It lifts its feet at least 1.1 cm at 0.3 m/s and 1.5 cm at 0.5 m/s on the exact state,
  less than v3. The leaderboard scores 0 if a foot never lifts 1 cm in a calm walk.
- It was trained and tested with one filter only, in simulation.

Regenerate with:

```sh
uv run python scripts/tools/export_policy_npz.py Mjlab-Velocity-Flat-HRP5P-PushRecovery \
  logs/rsl_rl/hrp5p_estimated_state_velocity_flat/2026-12-24_19-32-41_est/model_5750.pt \
  policies/flat/v4
```
