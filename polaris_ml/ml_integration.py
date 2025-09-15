"""
Machine Learning Integration Module
==================================

This module provides PyTorch-based machine learning capabilities for the robot simulation,
including reinforcement learning environments, neural network controllers, and data utilities.

CUSTOMIZATION GUIDE:
-------------------

1. REINFORCEMENT LEARNING:
   - Modify observation/action spaces for different tasks
   - Add custom reward functions
   - Implement different RL algorithms (PPO, SAC, TD3)

2. NEURAL NETWORKS:
   - Design custom architectures for control
   - Add different input modalities (vision, proprioception)
   - Implement model-based vs model-free approaches

3. DATA COLLECTION:
   - Add custom metrics and logging
   - Implement data preprocessing pipelines
   - Include visualization tools

4. TRAINING INFRASTRUCTURE:
   - Distributed training support
   - Hyperparameter optimization
   - Model checkpointing and evaluation
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional, Any, Union
import json
from pathlib import Path
import matplotlib.pyplot as plt
from dataclasses import dataclass
from collections import deque
import random

from .robots import FourBarRobot
from .simulation import BaseSimulator


@dataclass
class TrainingConfig:
    """
    Configuration for machine learning training.
    
    CUSTOMIZATION EXAMPLES:
    ----------------------
    # Reinforcement learning config
    config = TrainingConfig(
        algorithm='PPO',
        learning_rate=3e-4,
        batch_size=256,
        n_epochs=1000,
        device='cuda'
    )
    
    # Supervised learning config  
    config = TrainingConfig(
        algorithm='supervised',
        learning_rate=1e-3,
        batch_size=64,
        n_epochs=100
    )
    """
    # Training algorithm
    algorithm: str = 'PPO'  # 'PPO', 'SAC', 'TD3', 'supervised', 'imitation'
    
    # Learning parameters
    learning_rate: float = 3e-4
    batch_size: int = 256
    n_epochs: int = 1000
    max_steps_per_episode: int = 1000
    
    # Network architecture
    hidden_sizes: List[int] = None
    activation: str = 'relu'  # 'relu', 'tanh', 'leaky_relu'
    
    # Training infrastructure
    device: str = 'cpu'  # 'cpu', 'cuda', 'mps'
    save_interval: int = 100
    eval_interval: int = 50
    
    # RL-specific parameters
    gamma: float = 0.99  # Discount factor
    gae_lambda: float = 0.95  # GAE parameter
    clip_epsilon: float = 0.2  # PPO clipping
    entropy_coefficient: float = 0.01
    value_loss_coefficient: float = 0.5
    
    def __post_init__(self):
        if self.hidden_sizes is None:
            self.hidden_sizes = [256, 256]


class RobotEnvironment:
    """
    OpenAI Gym-style environment for fourbar robot.
    
    This creates a standardized interface for reinforcement learning
    with customizable observation/action spaces and reward functions.
    
    CUSTOMIZATION EXAMPLES:
    ----------------------
    # Position control task
    env = RobotEnvironment(
        task_type='position_control',
        observation_type='joints_and_target',
        action_type='joint_velocities'
    )
    
    # Trajectory tracking task
    env = RobotEnvironment(
        task_type='trajectory_tracking',
        trajectory_params={'type': 'circle', 'radius': 0.15},
        reward_weights={'tracking_error': -10, 'smoothness': -0.1}
    )
    """
    
    def __init__(self, 
                 robot: FourBarRobot,
                 simulator: BaseSimulator,
                 task_type: str = 'position_control',
                 observation_type: str = 'full_state',
                 action_type: str = 'joint_velocities',
                 **kwargs):
        """
        Initialize robot learning environment.
        
        Parameters:
        -----------
        robot : FourBarRobot
            Robot instance for simulation
        simulator : BaseSimulator  
            Simulation backend
        task_type : str
            Learning task ('position_control', 'trajectory_tracking', 'manipulation')
        observation_type : str
            Observation space definition ('joints_only', 'full_state', 'visual')
        action_type : str
            Action space definition ('joint_positions', 'joint_velocities', 'joint_torques')
            
        CUSTOMIZATION:
        -------------
        Add custom task types, observation spaces, action spaces:
        - Visual observations from cameras
        - Force/torque feedback
        - Multi-objective tasks
        - Hierarchical action spaces
        """
        self.robot = robot
        self.simulator = simulator
        self.task_type = task_type
        self.observation_type = observation_type
        self.action_type = action_type
        
        # Load robot into simulator
        self.robot_id = simulator.load_robot(robot)
        
        # Task-specific parameters (CUSTOMIZE for your tasks)
        self.task_params = kwargs.get('task_params', {})
        self.reward_weights = kwargs.get('reward_weights', {})
        
        # Define observation and action spaces
        self._setup_spaces()
        
        # Initialize task-specific components
        self._setup_task()
        
        # Episode tracking
        self.episode_steps = 0
        self.episode_reward = 0.0
        self.episode_data = []
        
    def _setup_spaces(self):
        """
        Define observation and action spaces.
        
        MATHEMATICAL FORMULATION:
        ------------------------
        Observation space O ⊆ ℝⁿ where n depends on observation type:
        - 'joints_only': O ∈ ℝ⁶ (3 positions + 3 velocities)
        - 'full_state': O ∈ ℝ¹² (joints + end effector + target)
        - 'visual': O ∈ ℝʰˣʷˣᶜ (image observations)
        
        Action space A ⊆ ℝᵐ where m depends on action type:
        - 'joint_positions': A ∈ ℝ¹ (only actuated joint)
        - 'joint_velocities': A ∈ ℝ¹ 
        - 'joint_torques': A ∈ ℝ¹
        
        CUSTOMIZATION:
        -------------
        Add custom observation/action spaces:
        - Multi-modal observations (vision + proprioception)
        - Hierarchical actions (high-level + low-level)
        - Continuous vs discrete actions
        - Normalized vs raw spaces
        """
        # Observation space setup
        if self.observation_type == 'joints_only':
            # Joint angles [θ1, θ2, θ3] + velocities [θ̇1, θ̇2, θ̇3]
            self.observation_dim = 6
            self.obs_low = np.array([-np.pi] * 3 + [-10.0] * 3)  # rad, rad/s
            self.obs_high = np.array([np.pi] * 3 + [10.0] * 3)
            
        elif self.observation_type == 'full_state':
            # Joints + end effector position + target position + velocities
            self.observation_dim = 12
            self.obs_low = np.array([-np.pi] * 3 + [-0.5] * 2 + [-0.5] * 2 + [-10.0] * 3 + [-2.0] * 2)
            self.obs_high = np.array([np.pi] * 3 + [0.5] * 2 + [0.5] * 2 + [10.0] * 3 + [2.0] * 2)
            
        elif self.observation_type == 'visual':
            # Image observations (CUSTOMIZE resolution)
            self.observation_dim = (64, 64, 3)  # H x W x C
            self.obs_low = np.zeros(self.observation_dim)
            self.obs_high = np.ones(self.observation_dim) * 255
            
        # Action space setup
        if self.action_type == 'joint_positions':
            self.action_dim = 1  # Only actuated joint (θ1)
            self.action_low = np.array([-np.pi])
            self.action_high = np.array([np.pi])
            
        elif self.action_type == 'joint_velocities':
            self.action_dim = 1  # Angular velocity of actuated joint
            max_vel = np.radians(self.robot.params.max_joint_velocities[0])
            self.action_low = np.array([-max_vel])
            self.action_high = np.array([max_vel])
            
        elif self.action_type == 'joint_torques':
            self.action_dim = 1  # Torque on actuated joint
            max_torque = self.robot.params.max_joint_torques[0]
            self.action_low = np.array([-max_torque])
            self.action_high = np.array([max_torque])
            
    def _setup_task(self):
        """
        Initialize task-specific components.
        
        CUSTOMIZATION:
        -------------
        Add custom task initialization:
        - Target generation strategies
        - Obstacle configurations
        - Multi-robot setups
        - Dynamic environments
        """
        if self.task_type == 'position_control':
            # Random target positions within workspace
            self.target_pos = np.array([0.2, 0.1])  # Default target [x, y] meters
            self.position_tolerance = self.task_params.get('tolerance', 0.02)  # 2cm tolerance
            
        elif self.task_type == 'trajectory_tracking':
            # Trajectory following parameters
            traj_params = self.task_params.get('trajectory', {'type': 'circle', 'radius': 0.15})
            self.trajectory_type = traj_params['type']
            self.trajectory_radius = traj_params.get('radius', 0.15)
            self.trajectory_period = traj_params.get('period', 5.0)
            self.trajectory_center = traj_params.get('center', [0.2, 0.0])
            
        # Set default reward weights if not provided
        default_weights = {
            'tracking_error': -10.0,    # Penalty for position error
            'velocity_penalty': -0.1,   # Penalty for high velocities
            'acceleration_penalty': -0.01,  # Penalty for high accelerations
            'success_reward': 10.0,     # Reward for reaching target
            'step_penalty': -0.01       # Small penalty per step
        }
        
        for key, default_val in default_weights.items():
            if key not in self.reward_weights:
                self.reward_weights[key] = default_val
                
    def reset(self) -> np.ndarray:
        """
        Reset environment to initial state.
        
        Returns:
        --------
        np.ndarray : Initial observation
        
        CUSTOMIZATION:
        -------------
        Add custom reset procedures:
        - Random initial configurations
        - Curriculum learning (progressively harder)
        - Domain randomization
        - Multi-task initialization
        """
        # Reset simulation
        self.simulator.reset_state()
        
        # Generate new target (CUSTOMIZE target generation)
        if self.task_type == 'position_control':
            self._generate_random_target()
        elif self.task_type == 'trajectory_tracking':
            self.trajectory_start_time = self.simulator.simulation_time
            
        # Reset episode tracking
        self.episode_steps = 0
        self.episode_reward = 0.0
        self.episode_data = []
        
        # Get initial observation
        observation = self._get_observation()
        
        return observation
        
    def _generate_random_target(self):
        """
        Generate random target position within workspace.
        
        CUSTOMIZATION:
        -------------
        Add intelligent target generation:
        - Reachability-aware sampling
        - Difficulty progression
        - Task-specific constraints
        """
        # Simple random target within approximate workspace
        workspace_x = [0.05, 0.4]  # CUSTOMIZE based on robot workspace
        workspace_y = [-0.2, 0.2]
        
        self.target_pos = np.array([
            np.random.uniform(*workspace_x),
            np.random.uniform(*workspace_y)
        ])
        
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute one environment step.
        
        Parameters:
        -----------
        action : np.ndarray
            Action to execute
            
        Returns:
        --------
        tuple : (observation, reward, done, info)
        
        CUSTOMIZATION:
        -------------
        Modify action processing and reward calculation:
        - Action filtering/smoothing
        - Safety constraints
        - Multi-step actions
        - Reward shaping techniques
        """
        # Clip action to valid range
        action = np.clip(action, self.action_low, self.action_high)
        
        # Convert action to simulator command
        command = self._action_to_command(action)
        
        # Send command to robot
        self.simulator.set_robot_command(self.robot_id, command)
        
        # Step simulation
        self.simulator.step_simulation()
        
        # Get new observation
        observation = self._get_observation()
        
        # Calculate reward
        reward = self._calculate_reward(action)
        
        # Check if episode is done
        done = self._check_done()
        
        # Collect additional info
        info = self._get_info()
        
        # Update episode tracking
        self.episode_steps += 1
        self.episode_reward += reward
        self.episode_data.append({
            'step': self.episode_steps,
            'action': action.copy(),
            'observation': observation.copy(),
            'reward': reward,
            'info': info.copy()
        })
        
        return observation, reward, done, info
        
    def _action_to_command(self, action: np.ndarray) -> Dict[str, Any]:
        """
        Convert action array to simulator command.
        
        CUSTOMIZATION:
        -------------
        Add action preprocessing:
        - Action scaling/normalization
        - Action filtering
        - Action sequences
        """
        if self.action_type == 'joint_positions':
            return {'type': 'position', 'joint1': float(action[0])}
        elif self.action_type == 'joint_velocities':
            return {'type': 'velocity', 'joint1': float(action[0])}
        elif self.action_type == 'joint_torques':
            return {'type': 'torque', 'joint1': float(action[0])}
            
    def _get_observation(self) -> np.ndarray:
        """
        Get current observation from simulation.
        
        CUSTOMIZATION:
        -------------
        Add custom observation processing:
        - Sensor noise models
        - Observation delays
        - Multi-modal observations
        - Feature engineering
        """
        # Get robot state from simulation
        state = self.simulator.get_robot_state(self.robot_id)
        
        if self.observation_type == 'joints_only':
            # Joint angles and velocities
            joint_states = state['joint_states']
            positions = [joint_states.get(f'joint{i}', {}).get('position', 0.0) for i in range(1, 4)]
            velocities = [joint_states.get(f'joint{i}', {}).get('velocity', 0.0) for i in range(1, 4)]
            
            observation = np.array(positions + velocities)
            
        elif self.observation_type == 'full_state':
            # Full state including end effector and target
            joint_states = state['joint_states']
            positions = [joint_states.get(f'joint{i}', {}).get('position', 0.0) for i in range(1, 4)]
            velocities = [joint_states.get(f'joint{i}', {}).get('velocity', 0.0) for i in range(1, 4)]
            
            # End effector position
            ee_pos = state.get('end_effector', {}).get('position', [0, 0])[:2]  # x, y only
            
            # Target position (task-specific)
            if self.task_type == 'position_control':
                target = self.target_pos
            elif self.task_type == 'trajectory_tracking':
                target = self._get_current_trajectory_target()
            else:
                target = [0, 0]
                
            # End effector velocity
            ee_vel = state.get('end_effector', {}).get('velocity', [0, 0])[:2]
            
            observation = np.array(positions + list(ee_pos) + list(target) + velocities + list(ee_vel))
            
        elif self.observation_type == 'visual':
            # CUSTOMIZE: Implement camera-based observations
            observation = np.zeros(self.observation_dim)  # Placeholder
            
        # Normalize observation (CUSTOMIZE normalization strategy)
        observation = np.clip(observation, self.obs_low, self.obs_high)
        
        return observation.astype(np.float32)
        
    def _get_current_trajectory_target(self) -> np.ndarray:
        """Get current target position for trajectory tracking."""
        if self.trajectory_type == 'circle':
            t = self.simulator.simulation_time - self.trajectory_start_time
            angle = 2 * np.pi * t / self.trajectory_period
            
            x = self.trajectory_center[0] + self.trajectory_radius * np.cos(angle)
            y = self.trajectory_center[1] + self.trajectory_radius * np.sin(angle)
            
            return np.array([x, y])
        else:
            return np.array(self.trajectory_center)
            
    def _calculate_reward(self, action: np.ndarray) -> float:
        """
        Calculate reward for current state and action.
        
        MATHEMATICAL FORMULATION:
        ------------------------
        Reward function R(s, a) combines multiple terms:
        
        R(s, a) = w₁ * R_tracking(s) + w₂ * R_velocity(a) + w₃ * R_success(s) + ...
        
        Where:
        - R_tracking(s) = -||p_ee - p_target||² (tracking error)
        - R_velocity(a) = -||a||² (action penalty)
        - R_success(s) = δ(||p_ee - p_target|| < ε) (success bonus)
        
        CUSTOMIZATION:
        -------------
        Add custom reward components:
        - Obstacle avoidance
        - Energy efficiency
        - Smoothness penalties
        - Multi-objective rewards
        """
        reward = 0.0
        
        # Get current state
        state = self.simulator.get_robot_state(self.robot_id)
        ee_pos = np.array(state.get('end_effector', {}).get('position', [0, 0])[:2])
        
        # Get target position
        if self.task_type == 'position_control':
            target = self.target_pos
        elif self.task_type == 'trajectory_tracking':
            target = self._get_current_trajectory_target()
        else:
            target = np.array([0, 0])
            
        # Tracking error reward
        tracking_error = np.linalg.norm(ee_pos - target)
        reward += self.reward_weights['tracking_error'] * tracking_error
        
        # Velocity penalty (encourage smooth motion)
        velocity_penalty = np.linalg.norm(action)
        reward += self.reward_weights['velocity_penalty'] * velocity_penalty
        
        # Success reward
        if tracking_error < self.position_tolerance:
            reward += self.reward_weights['success_reward']
            
        # Step penalty (encourage efficiency)
        reward += self.reward_weights['step_penalty']
        
        # CUSTOMIZATION: Add more reward components
        # - Joint limit penalties
        # - Acceleration penalties  
        # - Energy consumption
        # - Workspace utilization
        
        return float(reward)
        
    def _check_done(self) -> bool:
        """
        Check if episode should terminate.
        
        CUSTOMIZATION:
        -------------
        Add custom termination conditions:
        - Success criteria
        - Safety violations
        - Time limits
        - Performance thresholds
        """
        # Maximum episode length
        if self.episode_steps >= 1000:  # CUSTOMIZE: Max episode length
            return True
            
        # Success termination (position control)
        if self.task_type == 'position_control':
            state = self.simulator.get_robot_state(self.robot_id)
            ee_pos = np.array(state.get('end_effector', {}).get('position', [0, 0])[:2])
            error = np.linalg.norm(ee_pos - self.target_pos)
            
            if error < self.position_tolerance:
                return True
                
        # Safety termination (CUSTOMIZE safety checks)
        # - Joint limits exceeded
        # - Collision detection
        # - Velocity limits exceeded
        
        return False
        
    def _get_info(self) -> Dict[str, Any]:
        """
        Get additional episode information.
        
        CUSTOMIZATION:
        -------------
        Add custom info tracking:
        - Performance metrics
        - Debug information
        - Task-specific data
        """
        state = self.simulator.get_robot_state(self.robot_id)
        ee_pos = np.array(state.get('end_effector', {}).get('position', [0, 0])[:2])
        
        if self.task_type == 'position_control':
            target = self.target_pos
        elif self.task_type == 'trajectory_tracking':
            target = self._get_current_trajectory_target()
        else:
            target = np.array([0, 0])
            
        info = {
            'episode_step': self.episode_steps,
            'tracking_error': float(np.linalg.norm(ee_pos - target)),
            'end_effector_pos': ee_pos.tolist(),
            'target_pos': target.tolist(),
            'simulation_time': self.simulator.simulation_time
        }
        
        return info


class PolicyNetwork(nn.Module):
    """
    Neural network policy for robot control.
    
    This implements a policy network for reinforcement learning or
    supervised learning of robot control policies.
    
    CUSTOMIZATION EXAMPLES:
    ----------------------
    # Simple feedforward policy
    policy = PolicyNetwork(
        input_dim=12,
        output_dim=1,
        hidden_sizes=[256, 256],
        activation='relu'
    )
    
    # Recurrent policy for sequential tasks
    policy = PolicyNetwork(
        input_dim=12,
        output_dim=1,
        hidden_sizes=[256],
        use_lstm=True
    )
    """
    
    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 hidden_sizes: List[int] = [256, 256],
                 activation: str = 'relu',
                 use_lstm: bool = False,
                 output_activation: Optional[str] = None):
        """
        Initialize policy network.
        
        Parameters:
        -----------
        input_dim : int
            Dimension of input observations
        output_dim : int
            Dimension of output actions
        hidden_sizes : list
            Sizes of hidden layers
        activation : str
            Activation function ('relu', 'tanh', 'leaky_relu')
        use_lstm : bool
            Whether to use LSTM layers
        output_activation : str
            Final layer activation ('tanh', 'sigmoid', None)
            
        CUSTOMIZATION:
        -------------
        Add custom architectures:
        - Convolutional layers for visual inputs
        - Attention mechanisms
        - Residual connections
        - Normalization layers
        """
        super(PolicyNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.use_lstm = use_lstm
        
        # Activation function selection
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'leaky_relu':
            self.activation = nn.LeakyReLU()
        else:
            raise ValueError(f"Unknown activation: {activation}")
            
        # Build network layers
        layers = []
        layer_sizes = [input_dim] + hidden_sizes
        
        # Hidden layers
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            layers.append(self.activation)
            
        # Remove last activation
        if layers:
            layers = layers[:-1]
            
        self.hidden_layers = nn.Sequential(*layers)
        
        # LSTM layer (optional)
        if use_lstm:
            self.lstm = nn.LSTM(hidden_sizes[-1], hidden_sizes[-1], batch_first=True)
            self.hidden_state = None
            
        # Output layer
        final_input_size = hidden_sizes[-1] if hidden_sizes else input_dim
        self.output_layer = nn.Linear(final_input_size, output_dim)
        
        # Output activation
        if output_activation == 'tanh':
            self.output_activation = nn.Tanh()
        elif output_activation == 'sigmoid':
            self.output_activation = nn.Sigmoid()
        else:
            self.output_activation = None
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through network.
        
        CUSTOMIZATION:
        -------------
        Add custom forward pass logic:
        - Skip connections
        - Multi-head outputs
        - Stochastic layers
        """
        # Hidden layers
        x = self.hidden_layers(x)
        
        # LSTM (if used)
        if self.use_lstm:
            if len(x.shape) == 2:  # Add sequence dimension
                x = x.unsqueeze(1)
                
            x, self.hidden_state = self.lstm(x, self.hidden_state)
            x = x.squeeze(1)  # Remove sequence dimension
            
        # Output layer
        x = self.output_layer(x)
        
        # Output activation
        if self.output_activation:
            x = self.output_activation(x)
            
        return x
        
    def reset_lstm_state(self):
        """Reset LSTM hidden state."""
        if self.use_lstm:
            self.hidden_state = None


class RobotDataset(Dataset):
    """
    Dataset class for robot learning tasks.
    
    This provides data loading and preprocessing for supervised learning,
    imitation learning, and offline reinforcement learning.
    
    CUSTOMIZATION:
    -------------
    Add custom data preprocessing:
    - Data augmentation
    - Temporal modeling
    - Multi-modal data handling
    """
    
    def __init__(self, data_file: str, transform=None):
        """
        Initialize robot dataset.
        
        Parameters:
        -----------
        data_file : str
            Path to data file (JSON, NPZ, etc.)
        transform : callable
            Optional data transformation function
        """
        self.data_file = Path(data_file)
        self.transform = transform
        
        # Load data
        self._load_data()
        
    def _load_data(self):
        """Load data from file."""
        if self.data_file.suffix == '.json':
            with open(self.data_file, 'r') as f:
                data = json.load(f)
                
            self.observations = np.array(data['observations'])
            self.actions = np.array(data['actions'])
            self.rewards = np.array(data.get('rewards', []))
            
        elif self.data_file.suffix == '.npz':
            data = np.load(self.data_file)
            
            self.observations = data['observations']
            self.actions = data['actions']
            self.rewards = data.get('rewards', np.array([]))
            
        else:
            raise ValueError(f"Unsupported data file format: {self.data_file.suffix}")
            
    def __len__(self):
        return len(self.observations)
        
    def __getitem__(self, idx):
        observation = self.observations[idx]
        action = self.actions[idx]
        
        if self.transform:
            observation = self.transform(observation)
            
        return torch.FloatTensor(observation), torch.FloatTensor(action)


class PPOTrainer:
    """
    Proximal Policy Optimization (PPO) trainer for robot control.
    
    This implements the PPO algorithm for training robot control policies
    with extensive customization options.
    
    CUSTOMIZATION:
    -------------
    - Add different policy architectures
    - Implement custom value functions
    - Add curriculum learning
    - Include domain randomization
    """
    
    def __init__(self, 
                 env: RobotEnvironment,
                 config: TrainingConfig):
        """
        Initialize PPO trainer.
        
        Parameters:
        -----------
        env : RobotEnvironment
            Training environment
        config : TrainingConfig
            Training configuration
        """
        self.env = env
        self.config = config
        
        # Set device
        self.device = torch.device(config.device)
        
        # Initialize networks
        self.policy = PolicyNetwork(
            input_dim=env.observation_dim,
            output_dim=env.action_dim,
            hidden_sizes=config.hidden_sizes,
            activation=config.activation,
            output_activation='tanh'  # For continuous control
        ).to(self.device)
        
        self.value_network = PolicyNetwork(
            input_dim=env.observation_dim,
            output_dim=1,
            hidden_sizes=config.hidden_sizes,
            activation=config.activation
        ).to(self.device)
        
        # Optimizers
        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=config.learning_rate)
        self.value_optimizer = optim.Adam(self.value_network.parameters(), lr=config.learning_rate)
        
        # Training data storage
        self.rollout_buffer = deque(maxlen=config.batch_size * 4)
        
        # Tracking
        self.episode_rewards = []
        self.training_stats = {'policy_loss': [], 'value_loss': [], 'kl_divergence': []}
        
    def train(self):
        """
        Main training loop.
        
        CUSTOMIZATION:
        -------------
        Add training enhancements:
        - Curriculum learning
        - Multi-task training
        - Distributed training
        - Advanced logging
        """
        print(f"Starting PPO training for {self.config.n_epochs} epochs...")
        
        for epoch in range(self.config.n_epochs):
            # Collect rollouts
            episode_rewards = self._collect_rollouts()
            
            # Update policy
            if len(self.rollout_buffer) >= self.config.batch_size:
                policy_loss, value_loss = self._update_policy()
                
                self.training_stats['policy_loss'].append(policy_loss)
                self.training_stats['value_loss'].append(value_loss)
                
            # Logging
            if epoch % self.config.eval_interval == 0:
                avg_reward = np.mean(episode_rewards) if episode_rewards else 0
                print(f"Epoch {epoch}: Avg Reward = {avg_reward:.2f}")
                
            # Save model
            if epoch % self.config.save_interval == 0:
                self._save_model(epoch)
                
        print("Training completed!")
        
    def _collect_rollouts(self) -> List[float]:
        """Collect training data from environment."""
        episode_rewards = []
        
        for _ in range(4):  # Collect multiple episodes per epoch
            obs = self.env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                # Get action from policy
                with torch.no_grad():
                    obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                    action = self.policy(obs_tensor).cpu().numpy().flatten()
                    
                    # Add exploration noise (CUSTOMIZE exploration strategy)
                    action += np.random.normal(0, 0.1, action.shape)
                    
                # Step environment
                next_obs, reward, done, info = self.env.step(action)
                
                # Store transition
                self.rollout_buffer.append({
                    'obs': obs.copy(),
                    'action': action.copy(),
                    'reward': reward,
                    'next_obs': next_obs.copy(),
                    'done': done
                })
                
                obs = next_obs
                episode_reward += reward
                
            episode_rewards.append(episode_reward)
            
        return episode_rewards
        
    def _update_policy(self) -> Tuple[float, float]:
        """Update policy and value networks using PPO."""
        # Sample batch from rollout buffer
        batch = random.sample(self.rollout_buffer, min(len(self.rollout_buffer), self.config.batch_size))
        
        # Convert to tensors
        obs = torch.FloatTensor([t['obs'] for t in batch]).to(self.device)
        actions = torch.FloatTensor([t['action'] for t in batch]).to(self.device)
        rewards = torch.FloatTensor([t['reward'] for t in batch]).to(self.device)
        next_obs = torch.FloatTensor([t['next_obs'] for t in batch]).to(self.device)
        dones = torch.FloatTensor([t['done'] for t in batch]).to(self.device)
        
        # Calculate advantages using GAE
        with torch.no_grad():
            values = self.value_network(obs).squeeze()
            next_values = self.value_network(next_obs).squeeze()
            
            # Compute targets and advantages (simplified)
            targets = rewards + self.config.gamma * next_values * (1 - dones)
            advantages = targets - values
            
        # Policy update
        old_log_probs = self._get_log_probs(obs, actions).detach()
        
        for _ in range(4):  # PPO update epochs
            new_log_probs = self._get_log_probs(obs, actions)
            ratio = torch.exp(new_log_probs - old_log_probs)
            
            # PPO clipped objective
            clipped_ratio = torch.clamp(ratio, 1 - self.config.clip_epsilon, 1 + self.config.clip_epsilon)
            policy_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()
            
            # Update policy
            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            self.policy_optimizer.step()
            
        # Value network update
        value_predictions = self.value_network(obs).squeeze()
        value_loss = F.mse_loss(value_predictions, targets)
        
        self.value_optimizer.zero_grad()
        value_loss.backward()
        self.value_optimizer.step()
        
        return policy_loss.item(), value_loss.item()
        
    def _get_log_probs(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Get log probabilities for continuous actions (simplified)."""
        predicted_actions = self.policy(obs)
        
        # Simplified: assume Gaussian policy with fixed variance
        variance = 0.1
        log_probs = -0.5 * ((actions - predicted_actions) ** 2) / variance
        
        return log_probs.sum(dim=1)
        
    def _save_model(self, epoch: int):
        """Save trained models."""
        save_dir = Path('models')
        save_dir.mkdir(exist_ok=True)
        
        torch.save({
            'epoch': epoch,
            'policy_state_dict': self.policy.state_dict(),
            'value_state_dict': self.value_network.state_dict(),
            'policy_optimizer_state_dict': self.policy_optimizer.state_dict(),
            'value_optimizer_state_dict': self.value_optimizer.state_dict(),
            'config': self.config,
            'training_stats': self.training_stats
        }, save_dir / f'ppo_model_epoch_{epoch}.pth')
        
        print(f"Model saved: epoch {epoch}")


# CUSTOMIZATION EXAMPLE: Supervised learning trainer
class SupervisedTrainer:
    """
    Supervised learning trainer for robot control.
    
    This trains control policies using expert demonstrations or
    collected trajectory data.
    """
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device(config.device)
        
    def train_from_data(self, dataset: RobotDataset):
        """
        Train policy from supervised dataset.
        
        CUSTOMIZATION:
        -------------
        Add training enhancements:
        - Data augmentation
        - Regularization
        - Transfer learning
        - Multi-task learning
        """
        # Create data loader
        dataloader = DataLoader(
            dataset, 
            batch_size=self.config.batch_size,
            shuffle=True
        )
        
        # Initialize network
        policy = PolicyNetwork(
            input_dim=dataset.observations.shape[1],
            output_dim=dataset.actions.shape[1],
            hidden_sizes=self.config.hidden_sizes,
            activation=self.config.activation
        ).to(self.device)
        
        # Optimizer and loss
        optimizer = optim.Adam(policy.parameters(), lr=self.config.learning_rate)
        criterion = nn.MSELoss()
        
        # Training loop
        policy.train()
        for epoch in range(self.config.n_epochs):
            epoch_loss = 0.0
            
            for batch_obs, batch_actions in dataloader:
                batch_obs = batch_obs.to(self.device)
                batch_actions = batch_actions.to(self.device)
                
                # Forward pass
                predicted_actions = policy(batch_obs)
                loss = criterion(predicted_actions, batch_actions)
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                
            # Logging
            if epoch % 50 == 0:
                avg_loss = epoch_loss / len(dataloader)
                print(f"Epoch {epoch}: Loss = {avg_loss:.6f}")
                
        return policy
