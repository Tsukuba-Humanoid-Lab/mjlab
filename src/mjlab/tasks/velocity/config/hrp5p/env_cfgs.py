"""AIST HRP-5P velocity environment configurations."""

from mjlab.asset_zoo.robots import (
  HRP5P_ACTION_SCALE,
  get_hrp5p_official_gains_robot_cfg,
  get_hrp5p_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  ObjRef,
  RayCastSensorCfg,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from .push_curriculum import adaptive_push, push_limit

# HRP-5P link names.
PELVIS = "Body"
TORSO = "Chest_Link2"
FOOT_BODIES = ("Lleg_Link5", "Rleg_Link5")
FOOT_SITES = ("left_foot", "right_foot")
FOOT_GEOMS = ("left_foot_collision", "right_foot_collision")


def hrp5p_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create HRP-5P rough terrain velocity configuration."""
  cfg = make_velocity_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.sim.nconmax = 70

  cfg.scene.entities = {"robot": get_hrp5p_robot_cfg()}

  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      assert isinstance(sensor.frame, ObjRef)
      sensor.frame.name = PELVIS
    elif sensor.name == "foot_height_scan":
      assert isinstance(sensor, TerrainHeightSensorCfg)
      sensor.frame = tuple(
        ObjRef(type="site", name=s, entity="robot") for s in FOOT_SITES
      )
      sensor.pattern = RingPatternCfg.single_ring(radius=0.05, num_samples=6)

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=rf"^({'|'.join(FOOT_BODIES)})$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern=PELVIS, entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern=PELVIS, entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    self_collision_cfg,
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = HRP5P_ACTION_SCALE

  cfg.viewer.body_name = TORSO
  cfg.viewer.distance = 4.0

  # HRP-5P is a large, heavy humanoid built for slow, careful walking, so the
  # command ranges are much narrower than the G1's.
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 1.6
  twist_cmd.ranges.lin_vel_x = (-0.5, 0.8)
  twist_cmd.ranges.lin_vel_y = (-0.3, 0.3)
  twist_cmd.ranges.ang_vel_z = (-0.5, 0.5)
  cfg.curriculum["command_vel"].params["velocity_stages"] = [
    {"step": 0, "lin_vel_x": (-0.5, 0.8), "ang_vel_z": (-0.5, 0.5)},
    {"step": 3000 * 24, "lin_vel_x": (-0.7, 1.2), "ang_vel_z": (-0.7, 0.7)},
  ]

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOMS
  cfg.events["base_com"].params["asset_cfg"].body_names = (TORSO,)

  # Joint name cheat sheet (L/R prefix for the two sides):
  #   CY/CR/CP = hip yaw/roll/pitch, KP = knee, AP/AR = ankle pitch/roll,
  #   WP/WR/WY = waist, HY/HP = head, SC = scapula, SP/SR/SY = shoulder,
  #   EP = elbow, WRY/WRR/WRP = wrist, HDY = hand yaw.
  cfg.rewards["pose"].params["std_standing"] = {".*": 0.05}
  cfg.rewards["pose"].params["std_walking"] = {
    # Lower body.
    r"[LR]CP": 0.3,
    r"[LR]CR": 0.15,
    r"[LR]CY": 0.15,
    r"[LR]KP": 0.35,
    r"[LR]AP": 0.25,
    r"[LR]AR": 0.1,
    # Waist and head.
    r"WY": 0.2,
    r"WR": 0.08,
    r"WP": 0.1,
    r"H[YP]": 0.1,
    # Arms.
    r"[LR]SC": 0.1,
    r"[LR]SP": 0.15,
    r"[LR]SR": 0.15,
    r"[LR]SY": 0.1,
    r"[LR]EP": 0.15,
    r"[LR](WRY|WRR|WRP|HDY)": 0.3,
  }
  cfg.rewards["pose"].params["std_running"] = {
    # Lower body.
    r"[LR]CP": 0.5,
    r"[LR]CR": 0.2,
    r"[LR]CY": 0.2,
    r"[LR]KP": 0.6,
    r"[LR]AP": 0.35,
    r"[LR]AR": 0.15,
    # Waist and head.
    r"WY": 0.3,
    r"WR": 0.08,
    r"WP": 0.2,
    r"H[YP]": 0.1,
    # Arms.
    r"[LR]SC": 0.15,
    r"[LR]SP": 0.5,
    r"[LR]SR": 0.2,
    r"[LR]SY": 0.15,
    r"[LR]EP": 0.35,
    r"[LR](WRY|WRR|WRP|HDY)": 0.3,
  }

  cfg.rewards["upright"].params["asset_cfg"].body_names = (TORSO,)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = (TORSO,)

  for reward_name in ["foot_clearance", "foot_slip"]:
    cfg.rewards[reward_name].params["asset_cfg"].site_names = FOOT_SITES

  # HRP-5P weighs ~3x the G1, so its angular momentum and landing forces are
  # proportionally larger. Scale those penalties down to keep them comparable.
  cfg.rewards["body_ang_vel"].weight = -0.05
  cfg.rewards["angular_momentum"].weight = -0.005
  cfg.rewards["soft_landing"].weight = -3e-6
  cfg.rewards["air_time"].weight = 0.0

  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": self_collision_cfg.name, "force_threshold": 10.0},
  )

  if play:
    # Effectively infinite episode length.
    cfg.episode_length_s = int(1e9)

    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )

    if cfg.scene.terrain is not None:
      if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.scene.terrain.terrain_generator.num_cols = 5
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def hrp5p_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create HRP-5P flat terrain velocity configuration."""
  cfg = hrp5p_rough_env_cfg(play=play)

  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  # Switch to flat terrain.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  # Remove raycast sensor and height scan (no terrain to scan).
  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
  )
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]

  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.curriculum.pop("terrain_levels", None)

  if play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-0.7, 1.2)
    twist_cmd.ranges.ang_vel_z = (-0.7, 0.7)

  return cfg


def hrp5p_official_gains_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create HRP-5P flat terrain velocity configuration with the official PD gains.

  The action scale stays that of the default gains: although some official gains are
  several times stiffer, half and a quarter of it learned more slowly.
  """
  cfg = hrp5p_flat_env_cfg(play=play)
  cfg.scene.entities = {"robot": get_hrp5p_official_gains_robot_cfg()}
  return cfg


def hrp5p_push_recovery_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the official-gains flat configuration with pushes of growing strength.

  The pushes are those of the humanoid leaderboard: a horizontal force on the pelvis for
  0.1 s. Its level n is an impulse of 15 n N s, up to n = 15 (225 N s). They replace the
  velocity kicks of the other flat tasks.
  """
  cfg = hrp5p_official_gains_flat_env_cfg(play=play)
  if play:
    return cfg
  cfg.events.pop("push_robot", None)
  cfg.events["push_pelvis"] = EventTermCfg(
    func=adaptive_push,
    mode="step",
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=(PELVIS,)),
      "command_name": "twist",
      "impulse_range": (15.0, 240.0),
      "duration_s": 0.1,
      "interval_s": (4.0, 8.0),
      "recovery_s": 3.0,
      "step_up": 7.5,
      "step_down": 30.0,
    },
  )
  cfg.curriculum["push_limit"] = CurriculumTermCfg(
    func=push_limit, params={"event_name": "push_pelvis"}
  )
  return cfg
