"""AIST HRP-5P humanoid constants.

The MJCF and meshes come from the private isri-aist/hrp5p_mj_description
repository and are not bundled with mjlab. Run ``scripts/tools/download_hrp5p.sh``
to fetch them, unmodified, into ``xmls/``, ``meshes/`` and ``pdgains/``. All mjlab-specific
changes (removing the finger joints and torque motors, adding IMU sensors, naming
the collision geoms) are applied programmatically in :func:`get_spec`.
"""

import re
from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg, XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec import create_position_actuator
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets.
##

HRP5P_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "hrp5p" / "xmls" / "HRP5Pmain.xml"
)

# The robot's official PD gains (mc_mujoco's simulation gains): one "kp kd" line per
# joint of HRP5Pmain.xml, in its order. Private like the model, so never copied here.
HRP5P_PD_GAINS: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "hrp5p" / "pdgains" / "PDgains_sim.dat"
)

# Finger joints (index, middle, thumb on both hands). They are removed so the
# fingers become rigidly attached to the hand: they don't matter for walking and
# would add 20 tiny, stiff DoFs.
FINGER_JOINT_PATTERN = re.compile(r"^[LR](I|M|T)(MP|PIP|DIP)$")

# Body names of the feet (6th link of each leg).
FOOT_BODIES = {"Lleg_Link5": "left", "Rleg_Link5": "right"}


def get_spec() -> mujoco.MjSpec:
  if not HRP5P_XML.exists():
    raise FileNotFoundError(
      f"HRP-5P model not found at {HRP5P_XML}. "
      "Run scripts/tools/download_hrp5p.sh to download it."
    )
  spec = mujoco.MjSpec.from_file(str(HRP5P_XML))

  # The original model drives joints with torque motors fed by an external PD
  # controller (mc_mujoco). mjlab adds its own position actuators instead.
  for act in list(spec.actuators):
    spec.delete(act)
  # Replace the original sensors with the ones the velocity task expects.
  for sensor in list(spec.sensors):
    spec.delete(sensor)
  # Scene lights and the skybox are provided by mjlab.
  for light in list(spec.lights):
    spec.delete(light)
  for tex in list(spec.textures):
    if tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
      spec.delete(tex)

  # Reset the solver/size options tuned for mc_mujoco to MuJoCo defaults. mjlab
  # configures the simulation through MujocoCfg, and leaving non-default values
  # here only triggers attach-conflict warnings.
  default_spec = mujoco.MjSpec()
  spec.option.timestep = default_spec.option.timestep
  spec.option.tolerance = default_spec.option.tolerance
  spec.option.iterations = default_spec.option.iterations
  spec.option.jacobian = default_spec.option.jacobian
  spec.visual.map.zfar = default_spec.visual.map.zfar
  spec.njmax = default_spec.njmax
  spec.nconmax = default_spec.nconmax
  spec.nuser_actuator = default_spec.nuser_actuator

  for joint in list(spec.joints):
    if FINGER_JOINT_PATTERN.match(joint.name):
      spec.delete(joint)

  # Name the collision geoms and move them out of geom group 0, which mjlab
  # reserves for terrain (raycast sensors only hit group 0). Visual geoms go to
  # group 2, matching the other robots in the asset zoo.
  for body in spec.bodies:
    collision_geoms = [g for g in body.geoms if g.contype or g.conaffinity]
    for i, geom in enumerate(collision_geoms):
      if body.name in FOOT_BODIES:
        geom.name = f"{FOOT_BODIES[body.name]}_foot_collision"
      else:
        suffix = "" if i == 0 else f"_{i}"
        geom.name = f"{body.name}{suffix}_collision"
      geom.group = 3
    for geom in body.geoms:
      if not (geom.contype or geom.conaffinity):
        geom.group = 2

  # Foot sites at the center of the sole (the original F/T sensor sites).
  spec.site("rf_force").name = "right_foot"
  spec.site("lf_force").name = "left_foot"

  # IMU and momentum sensors used by the velocity task observations/rewards.
  spec.add_sensor(
    name="imu_ang_vel",
    type=mujoco.mjtSensor.mjSENS_GYRO,
    objtype=mujoco.mjtObj.mjOBJ_SITE,
    objname="imu",
  )
  spec.add_sensor(
    name="imu_lin_vel",
    type=mujoco.mjtSensor.mjSENS_VELOCIMETER,
    objtype=mujoco.mjtObj.mjOBJ_SITE,
    objname="imu",
  )
  spec.add_sensor(
    name="root_angmom",
    type=mujoco.mjtSensor.mjSENS_SUBTREEANGMOM,
    objtype=mujoco.mjtObj.mjOBJ_BODY,
    objname="Body",
  )
  return spec


##
# Actuator config.
##

# Per joint: (regex, reflected inertia [kg m^2], torque limit [Nm]).
# Reflected inertia is the joint armature from HRP5Pmain.xml. Torque limits are
# ``ctrlrange * gear`` of the original <motor> elements.
_JOINT_SPECS: tuple[tuple[str, float, float], ...] = (
  # Legs.
  (r"[LR]CY", 0.110085, 250.9),  # Hip yaw.
  (r"[LR]CR", 0.317033, 602.2),  # Hip roll.
  (r"[LR]CP", 0.317033, 602.2),  # Hip pitch.
  (r"[LR]KP", 1.174335, 1419.4),  # Knee pitch.
  (r"[LR]AP", 0.161700, 304.1),  # Ankle pitch.
  (r"[LR]AR", 0.112300, 253.4),  # Ankle roll.
  # Waist.
  (r"W[PR]", 0.782890, 946.3),
  (r"WY", 0.158516, 301.1),
  # Head.
  (r"H[YP]", 0.023936, 52.2),
  # Arms.
  (r"[LR]SC", 0.110085, 250.9),  # Scapula.
  (r"[LR]SP", 0.391445, 473.1),  # Shoulder pitch.
  (r"[LR]SR", 0.277301, 398.2),  # Shoulder roll.
  (r"[LR]SY", 0.110085, 250.9),  # Shoulder yaw.
  (r"[LR]EP", 0.325195, 431.2),  # Elbow pitch.
  (r"[LR]WRY", 0.164700, 382.5),  # Wrist yaw.
  (r"[LR]WRR", 0.164700, 359.1),  # Wrist roll.
  (r"[LR]WRP", 0.168010, 158.8),  # Wrist pitch.
  (r"[LR]HDY", 0.164610, 33.9),  # Hand yaw.
)

# PD gains follow the same recipe as the other robots in the asset zoo: treat
# each joint as a 2nd-order system around its reflected inertia with the
# given natural frequency and damping ratio. HRP-5P is ~100 kg, so it uses a
# stiffer target (15 Hz) than the G1 (10 Hz) to hold its own weight.
NATURAL_FREQ = 15 * 2.0 * 3.1415926535
DAMPING_RATIO = 2.0

HRP5P_ACTUATORS: tuple[BuiltinPositionActuatorCfg, ...] = tuple(
  BuiltinPositionActuatorCfg(
    target_names_expr=(expr,),
    stiffness=armature * NATURAL_FREQ**2,
    damping=2.0 * DAMPING_RATIO * armature * NATURAL_FREQ,
    effort_limit=effort,
  )
  for expr, armature, effort in _JOINT_SPECS
)

##
# Official-gains variant.
##


def read_official_gains() -> dict[str, tuple[float, float]]:
  """Read the official ``(kp, kd)`` of every joint, fingers included."""
  if not HRP5P_PD_GAINS.exists():
    raise FileNotFoundError(
      f"HRP-5P PD gains not found at {HRP5P_PD_GAINS}. "
      "Run scripts/tools/download_hrp5p.sh to download them."
    )
  lines = [
    line.split("#")[0].split() for line in HRP5P_PD_GAINS.read_text().split("\n")
  ]
  gains = [(float(line[0]), float(line[1])) for line in lines if line]
  spec = mujoco.MjSpec.from_file(str(HRP5P_XML))
  joints = [j.name for j in spec.joints if j.type != mujoco.mjtJoint.mjJNT_FREE]
  if len(joints) != len(gains):
    raise ValueError(
      f"{HRP5P_PD_GAINS} has {len(gains)} gains for {len(joints)} joints."
    )
  return dict(zip(joints, gains, strict=True))


def get_official_gains_spec() -> mujoco.MjSpec:
  """HRP-5P with a position actuator per joint that has its official PD gains.

  The gains are private, so they only ever exist in this spec, not in a config.
  """
  spec = get_spec()
  gains = read_official_gains()
  joints = [j.name for j in spec.joints if j.type != mujoco.mjtJoint.mjJNT_FREE]
  for expr, _, effort in _JOINT_SPECS:
    for name in joints:
      if re.fullmatch(expr, name):
        kp, kd = gains[name]
        create_position_actuator(
          spec, name, stiffness=kp, damping=kd, effort_limit=effort
        )
  return spec


HRP5P_OFFICIAL_GAINS_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(XmlActuatorCfg(target_names_expr=(".*",), command_field="position"),),
  soft_joint_pos_limit_factor=0.9,
)

##
# Keyframe config.
##

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.80),
  joint_pos={
    "[LR]CP": -0.40,
    "[LR]KP": 0.80,
    "[LR]AP": -0.40,
    "[LR]SP": 0.20,
    "RSR": -0.20,
    "LSR": 0.20,
    "[LR]EP": -0.60,
  },
  joint_vel={".*": 0.0},
)

##
# Collision config.
##

# Feet get condim=3 with friction, every other geom collides with condim=1.
# Self-collisions are enabled (MuJoCo already skips parent/child pairs and the
# XML excludes a few more).
FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1,
  conaffinity=1,
  condim={r"^(left|right)_foot_collision$": 3, ".*_collision": 1},
  priority={r"^(left|right)_foot_collision$": 1, ".*": 0},
  friction={r"^(left|right)_foot_collision$": (0.6,)},
)

##
# Final config.
##

HRP5P_ARTICULATION = EntityArticulationInfoCfg(
  actuators=HRP5P_ACTUATORS,
  soft_joint_pos_limit_factor=0.9,
)


def get_hrp5p_robot_cfg() -> EntityCfg:
  """Get a fresh HRP-5P robot configuration instance."""
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=HRP5P_ARTICULATION,
  )


def get_hrp5p_official_gains_robot_cfg() -> EntityCfg:
  """Get a fresh HRP-5P configuration that uses the official PD gains."""
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_official_gains_spec,
    articulation=HRP5P_OFFICIAL_GAINS_ARTICULATION,
  )


HRP5P_ACTION_SCALE: dict[str, float] = {}
for _a in HRP5P_ARTICULATION.actuators:
  assert isinstance(_a, BuiltinPositionActuatorCfg)
  assert _a.effort_limit is not None
  for _n in _a.target_names_expr:
    HRP5P_ACTION_SCALE[_n] = 0.25 * _a.effort_limit / _a.stiffness


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_hrp5p_robot_cfg())

  viewer.launch(robot.spec.compile())
