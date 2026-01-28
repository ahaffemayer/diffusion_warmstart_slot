"""
Trajectory Prediction with Slot Attention and Diffusion Model

This script demonstrates robot trajectory prediction using:
- Slot attention for scene understanding
- Diffusion transformer for trajectory generation
- Optimal Control Problem (OCP) for trajectory refinement
"""

import json
import random
import time
from pathlib import Path
from typing import Tuple, List

import hppfcl
import matplotlib.pyplot as plt
import numpy as np
import pinocchio as pin
import torch
from natsort import natsorted

from diffusion_warmstart_slot.diffusion_transformer.inference.trajectory_predictor_with_slot_attention import (
    TrajectoryPredictorWithSlotAttention,
)
from diffusion_warmstart_slot.slot_attention.slot_attention_wrapper import SlotEncoderWrapper
from diffusion_warmstart_slot.utils.panda.create_shelf import ShelfEnv
from diffusion_warmstart_slot.utils.panda.ocp import OCP
from diffusion_warmstart_slot.utils.panda.panda_wrapper import load_reduced_panda, robot_links
from diffusion_warmstart_slot.utils.panda.params_parser import ParamParser
from diffusion_warmstart_slot.utils.panda.visualizer import (
    create_viewer,
    add_sphere_to_viewer,
)

# Constants
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_LENGTH = 49
BATCH_SIZE = 1
NUM_SLOTS = 6
MAX_SAMPLING_TRIALS = 100
SPHERE_RADIUS_GOAL = 0.04
SPHERE_RADIUS_VIS = 0.05
NUM_MAX_OBSTACLES = 5

assert NUM_MAX_OBSTACLES < 6, "Maximum number of obstacles must be less than 6 for the Slot Attention Algorithm to work well."

class ConfigurationSampler:
    """Handles sampling of valid robot configurations and goals."""
    
    def __init__(self, rmodel, rdata, cmodel, cdata):
        self.rmodel = rmodel
        self.rdata = rdata
        self.cmodel = cmodel
        self.cdata = cdata
    
    def is_collision_free(self, q: np.ndarray) -> bool:
        """Check if configuration is collision-free."""
        pin.updateGeometryPlacements(self.rmodel, self.rdata, self.cmodel, self.cdata, q)
        return pin.computeCollisions(
            self.rmodel, self.rdata, self.cmodel, self.cdata, q, 
            stop_at_first_collision=True
        )
    
    def sample_valid_configuration(self) -> np.ndarray:
        """Sample a valid collision-free configuration."""
        for _ in range(MAX_SAMPLING_TRIALS):
            q = pin.randomConfiguration(self.rmodel)
            if not self.is_collision_free(q):
                return q
            print("Initial config in collision, resampling...")
        raise RuntimeError("Failed to sample a collision-free initial configuration.")
    
    def sample_valid_goal(self) -> np.ndarray:
        """Sample a valid collision-free goal position."""
        sphere = hppfcl.Sphere(SPHERE_RADIUS_GOAL)
        
        for _ in range(MAX_SAMPLING_TRIALS):
            goal = np.array([
                np.random.uniform(0.3, 0.6),   # X
                np.random.uniform(-0.2, 0.2),  # Y
                np.random.uniform(0.1, 0.4),   # Z
            ])
            
            sphere_tf = pin.SE3(np.eye(3), goal)
            
            # Check collision with all geometry objects
            collision_detected = False
            for geom in self.cmodel.geometryObjects:
                req = hppfcl.DistanceRequest()
                res = hppfcl.DistanceResult()
                dist = hppfcl.distance(
                    geom.geometry, geom.placement, 
                    sphere, sphere_tf, req, res
                )
                if dist < 0:
                    collision_detected = True
                    break
            
            if not collision_detected:
                return goal
        
        raise RuntimeError("Failed to sample a collision-free goal.")
    
    def sample_valid_initial_and_goal(self) -> Tuple[np.ndarray, np.ndarray]:
        """Sample both valid initial configuration and goal."""
        q0 = self.sample_valid_configuration()
        goal = self.sample_valid_goal()
        return q0, goal


class TrajectoryVisualizer:
    """Handles visualization of trajectories."""
    
    @staticmethod
    def compute_ee_trajectories(
        trajectories: List[np.ndarray],
        rmodel,
        rdata,
        frame_name: str = "panda_hand_tcp"
    ) -> np.ndarray:
        """Compute end-effector trajectories from joint configurations."""
        ee_trajectories = []
        
        for traj in trajectories:
            traj_ee = []
            for q in traj:
                pin.framesForwardKinematics(rmodel, rdata, q)
                ee_pos = rdata.oMf[rmodel.getFrameId(frame_name)].translation
                traj_ee.append(ee_pos.copy())
            ee_trajectories.append(traj_ee)
        
        return np.array(ee_trajectories)  # Shape: (num_trajs, seq_length, 3)
    
    @staticmethod
    def plot_ee_trajectories(
        ee_trajectories: np.ndarray,
        initial_pos: np.ndarray,
        goal_pos: np.ndarray,
        seq_length: int
    ):
        """Plot end-effector trajectories in X, Y, Z coordinates."""
        fig, axes = plt.subplots(3, 1, figsize=(10, 14), sharex=True)
        axes_titles = ["End-Effector X", "End-Effector Y", "End-Effector Z"]
        
        for i, ax in enumerate(axes):
            # Plot all trajectories
            for traj in ee_trajectories:
                ax.plot(traj[:, i], alpha=0.7)
            
            # Plot initial and goal positions
            ax.plot([initial_pos[i]] * seq_length, 
                   color="red", linestyle="--", label="Initial")
            ax.plot([goal_pos[i]] * seq_length, 
                   color="blue", linestyle="--", label="Goal")
            
            ax.set_ylabel(axes_titles[i])
            ax.grid(True)
            ax.legend()
        
        axes[-1].set_xlabel("Timestep")
        plt.suptitle("End-Effector Position Over Time (X, Y, Z)")
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def display_trajectory_interactive(
        vis,
        trajectory: np.ndarray,
        message: str = "Step displayed. Press Enter for next..."
    ):
        """Display trajectory interactively in viewer."""
        for q in trajectory:
            vis.display(np.array(q))
            input(message)


def setup_paths() -> dict:
    """Setup file paths for data, config, and checkpoints."""
    data_dir = Path(__file__).parent.parent / "ressources" / "shelf_example"
    
    return {
        "data_dir": data_dir,
        "trajectories": data_dir / "trajectories" / "trajectories_data_shelf.json",
        "config": data_dir / "config" / "scenes.yaml",
        "diffusion_checkpoint": data_dir / "slot_attention" / "diffusion" / 
                               "lightning_logs" / "version_19045852" / "checkpoints",
        "slot_attention_checkpoint": data_dir / "slot_attention" / 
                                     "model_slot_attention" / "slot_attention_shelf.ckpt",
    }


def load_models(paths: dict, device: torch.device) -> Tuple:
    """Load all necessary models."""
    # Get latest diffusion checkpoint
    checkpoint_path = natsorted(paths["diffusion_checkpoint"].glob("*.ckpt"))[-1]
    print(f"Loading diffusion model from {checkpoint_path}")
    
    # Create slot encoder
    slot_encoder = SlotEncoderWrapper(
        model_dir=str(paths["slot_attention_checkpoint"]), 
        num_slots=NUM_SLOTS
    )
    
    # Load diffusion transformer predictor
    predictor = TrajectoryPredictorWithSlotAttention(
        diffusion_ckpt_path=checkpoint_path,
        slot_attention_ckpt_path=paths["slot_attention_checkpoint"],
        device=device,
    )
    
    return slot_encoder, predictor


def setup_environment(cmodel, vmodel):
    """Setup shelf environment with obstacles."""
    shelf_env = ShelfEnv()
    
    # Add shelf to collision model
    cmodel_shelf, vmodel_shelf, rmodel_shelf, cmodel, vmodel = \
        shelf_env.create_model_with_shelf(cmodel, vmodel)
    
    # Add random obstacles
    num_obstacles = random.randint(1, NUM_MAX_OBSTACLES)
    cmodel, cmodel_shelf = shelf_env.add_random_obstacles(
        cmodel, cmodel_shelf, num_obstacles
    )
    
    # Add collision pairs
    shelf_env.add_collision_pairs_with_shelf(cmodel, robot_links)
    shelf_env.add_collision_pairs_with_obstacles(cmodel, robot_links)
    
    return shelf_env, cmodel_shelf, vmodel_shelf, rmodel_shelf, cmodel, vmodel


def run_ocp_refinement(
    rmodel,
    cmodel,
    q0: np.ndarray,
    goal: np.ndarray,
    trajectory: np.ndarray,
    pp: ParamParser
) -> List[np.ndarray]:
    """Run Optimal Control Problem refinement on trajectory."""
    # Create OCP
    ocp_creator = OCP(
        rmodel, cmodel,
        TARGET_POSE=pin.SE3(np.eye(3), goal),
        x0=np.concatenate((q0, np.zeros(rmodel.nv))),
        pp=pp,
        with_callbacks=True
    )
    ocp = ocp_creator.create_OCP()
    
    # Initialize with predicted trajectory
    X_init = [np.concatenate((q0, np.zeros(rmodel.nv)))]
    for q in trajectory:
        X_init.append(np.concatenate((q, np.zeros(rmodel.nv))))
    
    # Solve OCP
    U_init = ocp.problem.quasiStatic(X_init[:-1])
    ocp.solve(X_init, U_init, 100)
    
    # Extract refined configurations
    return [xs[:rmodel.nq] for xs in ocp.xs]


def main():
    """Main execution function."""
    print("Starting trajectory prediction pipeline...")
    
    # Setup paths
    paths = setup_paths()
    
    # Load trajectory data
    with open(paths["trajectories"], "r") as f:
        trajs = json.load(f)
    print(f"Loaded {len(trajs)} trajectories")
    
    # Load config
    pp = ParamParser(str(paths["config"]), 2)
    
    # Load models
    slot_encoder, predictor = load_models(paths, DEVICE)
    
    # Create robot
    rmodel, cmodel, vmodel = load_reduced_panda()
    
    # Setup environment
    shelf_env, cmodel_shelf, vmodel_shelf, rmodel_shelf, cmodel, vmodel = \
        setup_environment(cmodel, vmodel)
    
    cdata = cmodel.createData()
    rdata = rmodel.createData()
    
    # Sample initial and goal from data
    rand1 = random.randint(0, len(trajs) - 1)
    rand2 = random.randint(0, len(trajs) - 1)
    q0_np = np.array(trajs[rand1]["q0"])
    goal_np = np.array(trajs[rand2]["target"])
    
    print(f"Initial pose: {q0_np}")
    print(f"Goal: {goal_np}")
    
    # Convert to tensors
    initial_pose = torch.tensor(q0_np, dtype=torch.float32).to(DEVICE)
    goal = torch.tensor(goal_np, dtype=torch.float32).to(DEVICE)
    
    # Setup viewer and capture image
    q_neutral = pin.neutral(rmodel)
    pin.framesForwardKinematics(rmodel, rmodel.createData(), q_neutral)
    
    vis_shelf = create_viewer(rmodel_shelf, cmodel_shelf, vmodel_shelf)
    shelf_env.setup_cam(vis_shelf)
    vis_shelf.display(q_neutral)
    img = vis_shelf.viewer.get_image().convert("RGB")
    
    # Run inference
    print("Running trajectory prediction...")
    start_time = time.time()
    predicted_trajectories = predictor.predict(
        image=img,
        initial_pose=initial_pose,
        goal=goal,
        seq_length=SEQ_LENGTH,
        configuration_size=rmodel.nq,
        bs=BATCH_SIZE,
    )
    end_time = time.time()
    print(f"Inference completed in {end_time - start_time:.2f} seconds")
    print(f"Predicted trajectory shape: {predicted_trajectories[0].shape}")
    
    # Compute initial end-effector position
    pin.framesForwardKinematics(rmodel, rdata, q0_np)
    p0 = rdata.oMf[rmodel.getFrameId("panda_hand_tcp")].translation.copy()
    
    # Visualize trajectories
    visualizer = TrajectoryVisualizer()
    ee_trajectories = visualizer.compute_ee_trajectories(
        predicted_trajectories, rmodel, rdata
    )
    visualizer.plot_ee_trajectories(
        ee_trajectories, p0, goal_np, SEQ_LENGTH
    )
    
    # Setup visualization with goal and initial position markers
    vis = create_viewer(rmodel, cmodel, vmodel)
    add_sphere_to_viewer(vis, "goal", SPHERE_RADIUS_VIS, goal_np, color=0x006400)
    add_sphere_to_viewer(vis, "p0", SPHERE_RADIUS_VIS, p0, color=0xFF0000)
    
    # Run OCP refinement
    print("\nRunning OCP refinement...")
    refined_trajectory = run_ocp_refinement(
        rmodel, cmodel, q0_np, goal_np, 
        predicted_trajectories[0], pp
    )
    
    # Interactive visualization
    print("\nDisplaying predicted trajectories...")
    for i, traj in enumerate(predicted_trajectories):
        visualizer.display_trajectory_interactive(vis, traj)
        print(f"Trajectory {i} complete. Press Enter to continue...")
        input()
    
    print("\nDisplaying refined trajectory...")
    visualizer.display_trajectory_interactive(vis, refined_trajectory)
    
    print("\nPipeline complete!")


if __name__ == "__main__":
    main()