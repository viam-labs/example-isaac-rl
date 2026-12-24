"""The training environment: a Franka Panda arm on the ground, a 4 cm cube in front of it, and a target point in the air.
The policy learns to reach the cube, grasp it and lift it to the target.

This is an Isaac Lab manager-based environment, structured like Isaac Lab's own Lift task (BSD-3, see NOTICE), and set up
to match the simulated Viam cell the `run` model plays the policy in (config/machine-sandbox.json). Every value the two
must agree on is listed in docs/CONTRACT.md.

The rewards are not here: they are in training/rewards.py, which is the file you edit.
"""

from __future__ import annotations

import os
import sys

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg
from isaaclab.utils.configclass import configclass
from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG
from isaaclab_physx.physics import PhysxCfg

from task import metrics
from task import observations as obs

# Your rewards: training/rewards.py (the folder is added to the path so its RewardsCfg can be imported by name).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training"))
from rewards import RewardsCfg  # noqa: E402

# NVIDIA's published Isaac Sim 5.0 assets. Two reasons to name them here: the Viam simulation sandbox ships Isaac Lab 3.0 on
# Isaac Sim 6.0.1-rc.7, whose default asset folder (Assets/Isaac/6.0) is not published yet and returns 404; and the cell the
# policy runs in (viam-labs:isaac-sim, on Isaac Sim 5.0) loads its Franka from this same folder, so training uses the very
# same robot file (masses, inertias, joint limits) as the cell.
ASSETS = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.0"
ROBOT_USD = f"{ASSETS}/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"    # the cell's `asset: "franka"`

# The cube, as in the cell's config (config/machine-sandbox.json: sim-world props "cube").
CUBE_SIZE_M = 0.04
CUBE_MASS_KG = 0.05
CUBE_START = (0.5, 0.0, CUBE_SIZE_M / 2)   # metres, robot base frame: 0.5 m in front of the arm, resting on the ground

# The policy acts 20 times a second: physics at 100 Hz, one action every 5 physics steps (the run model's rate).
PHYSICS_DT_S = 0.01
DECIMATION = 5


@configclass
class SceneCfg(InteractiveSceneCfg):
    """The arm, the cube, the floor and a light."""

    robot: ArticulationCfg = FRANKA_PANDA_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=FRANKA_PANDA_CFG.spawn.replace(usd_path=ROBOT_USD),
    )
    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        init_state=RigidObjectCfg.InitialStateCfg(pos=CUBE_START),
        spawn=sim_utils.CuboidCfg(
            size=(CUBE_SIZE_M,) * 3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=16, solver_velocity_iteration_count=1,
                                                         max_depenetration_velocity=5.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=CUBE_MASS_KG),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
        ),
    )
    # Where the gripper's fingertips meet: 10.34 cm past the hand frame. The reach reward measures from here.
    ee_frame = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_link0",
        target_frames=[FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/Robot/panda_hand", name="end_effector",
                                                    offset=OffsetCfg(pos=(0.0, 0.0, 0.1034)))],
    )
    floor = AssetBaseCfg(prim_path="/World/Floor", spawn=GroundPlaneCfg(usd_path=f"{ASSETS}/Isaac/Environments/Grid/default_environment.usd"))
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0))


@configclass
class CommandsCfg:
    """The target: a point the cube should be lifted to, drawn again every episode."""

    target = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name="panda_hand",
        resampling_time_range=(5.0, 5.0),
        debug_vis=False,
        ranges=mdp.UniformPoseCommandCfg.Ranges(pos_x=(0.4, 0.6), pos_y=(-0.25, 0.25), pos_z=(0.25, 0.5),
                                                roll=(0.0, 0.0), pitch=(0.0, 0.0), yaw=(0.0, 0.0)),
    )


@configclass
class ActionsCfg:
    """8 numbers: 7 arm joint targets (offsets from the start pose, x0.5, radians) and 1 gripper open/close."""

    arm = mdp.JointPositionActionCfg(asset_name="robot", joint_names=["panda_joint.*"], scale=0.5, use_default_offset=True)
    gripper = mdp.BinaryJointPositionActionCfg(asset_name="robot", joint_names=["panda_finger.*"],
                                               open_command_expr={"panda_finger_.*": 0.04},
                                               close_command_expr={"panda_finger_.*": 0.0})


@configclass
class ObservationsCfg:
    """36 numbers, in this order (the run model builds the same list from the cell: src/obs.py)."""

    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)                           # 9: joint positions minus the start pose
        joint_vel = ObsTerm(func=obs.joint_vel_from_positions)                # 9: their change per second (finite difference)
        cube_position = ObsTerm(func=obs.cube_position_in_robot_frame)        # 3: cube center, robot base frame (m)
        target = ObsTerm(func=mdp.generated_commands, params={"command_name": "target"})   # 7: target position + orientation
        last_action = ObsTerm(func=mdp.last_action)                           # 8: the previous action

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    """At the start of each episode: everything back to its start pose, and the cube moved somewhere new."""

    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_cube = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {"x": (-0.1, 0.1), "y": (-0.25, 0.25), "z": (0.0, 0.0)}, "velocity_range": {},
                "asset_cfg": SceneEntityCfg("cube")},
    )


@configclass
class TerminationsCfg:
    """An episode ends after 5 s, or early if the cube falls off the world."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    cube_dropped = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("cube")})


@configclass
class CurriculumCfg:
    """Later in training, the smoothness penalties in training/rewards.py grow, so the policy learns to move calmly."""

    action_rate = CurrTerm(func=mdp.modify_reward_weight, params={"term_name": "action_rate", "weight": -1e-1, "num_steps": 10000})
    joint_vel = CurrTerm(func=mdp.modify_reward_weight, params={"term_name": "joint_vel", "weight": -1e-1, "num_steps": 10000})


@configclass
class LiftCubeEnvCfg(ManagerBasedRLEnvCfg):
    """The whole environment. train.py makes it with `ManagerBasedRLEnv(LiftCubeEnvCfg())`."""

    scene: SceneCfg = SceneCfg(num_envs=2048, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        # Not a reward (it returns 0): records the success rate (task/metrics.py). A non-zero weight keeps Isaac Lab calling it.
        self.rewards.success = RewTerm(func=metrics.success_tracker, weight=1e-6)
        self.decimation = DECIMATION
        self.episode_length_s = 5.0
        self.sim.dt = PHYSICS_DT_S
        self.sim.render_interval = self.decimation
        self.sim.physics = PhysxCfg(bounce_threshold_velocity=0.01, gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4,
                                    gpu_total_aggregate_pairs_capacity=16 * 1024, friction_correlation_distance=0.00625)
