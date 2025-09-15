#!/usr/bin/env python3
"""
Machine Learning Training Example
=================================

This example demonstrates how to train neural network controllers for the fourbar robot
using reinforcement learning (PPO) and supervised learning approaches.

CUSTOMIZATION INSTRUCTIONS:
---------------------------

1. TRAINING ALGORITHM:
   Choose and configure ML algorithm:
   - PPO: Proximal Policy Optimization for RL
   - Supervised: Learn from expert demonstrations
   - Imitation: Learn from recorded trajectories

2. TASK CONFIGURATION:
   Modify learning tasks:
   - Position control: Reach random targets
   - Trajectory tracking: Follow predefined paths
   - Manipulation: Complex multi-step tasks

3. NETWORK ARCHITECTURE:
   Customize neural networks:
   - Hidden layer sizes: [64, 64] vs [256, 256]
   - Activation functions: ReLU, Tanh, LeakyReLU
   - Recurrent layers: LSTM for memory

4. REWARD FUNCTIONS:
   Design custom rewards:
   - Dense vs sparse rewards
   - Multi-objective optimization
   - Curriculum learning

5. TRAINING PARAMETERS:
   Tune hyperparameters:
   - Learning rates, batch sizes
   - Exploration strategies
   - Training duration

Run this example:
    python examples/ml_training.py --algorithm ppo --task position_control --episodes 1000
    python examples/ml_training.py --algorithm supervised --data-file expert_demos.json
"""

import sys
import argparse
import numpy as np
import torch
import json
import time
from pathlib import Path
import matplotlib.pyplot as plt

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from polaris_ml.robots import FourBarRobot, LinkageParameters, RobotParameters
from polaris_ml.simulation import PyBulletSimulator
from polaris_ml.ml_integration import (
    RobotEnvironment, PolicyNetwork, PPOTrainer, SupervisedTrainer,
    TrainingConfig, RobotDataset
)


def create_training_environment(task_type: str = 'position_control', **kwargs) -> RobotEnvironment:
    """
    Create training environment for machine learning.
    
    CUSTOMIZATION:
    -------------
    Add custom task configurations:
    
    # High-precision positioning task
    if task_type == 'precision_control':
        env = RobotEnvironment(
            robot=robot,
            simulator=simulator,
            task_type='position_control',
            observation_type='full_state',
            action_type='joint_velocities',
            task_params={'tolerance': 0.005},  # 5mm precision
            reward_weights={
                'tracking_error': -100,    # High penalty for error
                'velocity_penalty': -0.01, # Small velocity penalty
                'success_reward': 50      # Large success bonus
            }
        )
    
    # Dynamic tracking task
    elif task_type == 'dynamic_tracking':
        env = RobotEnvironment(
            robot=robot,
            simulator=simulator,
            task_type='trajectory_tracking',
            observation_type='full_state',
            action_type='joint_velocities',
            trajectory_params={
                'type': 'figure_8',
                'amplitude': 0.1,
                'period': 3.0
            },
            reward_weights={
                'tracking_error': -20,
                'smoothness': -0.1,
                'step_penalty': -0.001
            }
        )
    """
    
    print(f"Creating training environment: {task_type}")
    
    # Set up robot (optimized for learning)
    robot_params = RobotParameters(
        link_masses=[0.3, 0.6, 0.4, 0.0],        # Moderate mass
        max_joint_velocities=[180, 90, 90],       # Reasonable speeds
        max_joint_torques=[30, 60, 45],           # Moderate torques
        joint_friction=[0.05, 0.05, 0.05],       # Low friction
        end_effector_mass=0.1,
        end_effector_offset=40.0
    )
    
    kinematics_params = LinkageParameters(
        link1=80.0,   # Good for learning
        link2=160.0,
        link3=120.0,
        link4=200.0
    )
    
    robot = FourBarRobot(kinematics_params, robot_params, name="LearningRobot")
    
    # Set up simulator (headless for training speed)
    sim_params = {
        'gui': kwargs.get('gui', False),      # Usually headless for training
        'time_step': 1/240,                   # Good balance of speed/accuracy
        'realtime': False,                    # Maximum training speed
        'gravity': -9.81
    }
    
    simulator = PyBulletSimulator(sim_params)
    simulator.initialize()
    
    # Create environment based on task type
    if task_type == 'position_control':
        env = RobotEnvironment(
            robot=robot,
            simulator=simulator,
            task_type='position_control',
            observation_type='full_state',        # Rich observations
            action_type='joint_velocities',       # Smooth control
            task_params={
                'tolerance': kwargs.get('tolerance', 0.02)  # 2cm default tolerance
            },
            reward_weights=kwargs.get('reward_weights', {
                'tracking_error': -10.0,
                'velocity_penalty': -0.1,
                'success_reward': 10.0,
                'step_penalty': -0.01
            })
        )
        
    elif task_type == 'trajectory_tracking':
        trajectory_params = kwargs.get('trajectory_params', {
            'type': 'circle',
            'radius': 0.12,        # 12cm radius
            'period': 5.0,         # 5 second period
            'center': [0.15, 0.0]  # Centered in workspace
        })
        
        env = RobotEnvironment(
            robot=robot,
            simulator=simulator,
            task_type='trajectory_tracking',
            observation_type='full_state',
            action_type='joint_velocities',
            task_params={'trajectory': trajectory_params},
            reward_weights=kwargs.get('reward_weights', {
                'tracking_error': -20.0,
                'velocity_penalty': -0.05,
                'acceleration_penalty': -0.01,
                'step_penalty': -0.001
            })
        )
        
    elif task_type == 'workspace_exploration':
        # Custom task for exploring robot workspace
        env = RobotEnvironment(
            robot=robot,
            simulator=simulator,
            task_type='position_control',
            observation_type='full_state',
            action_type='joint_velocities',
            task_params={'tolerance': 0.03},
            reward_weights={
                'tracking_error': -5.0,     # Lower penalty
                'exploration_bonus': 2.0,   # Reward for visiting new areas
                'velocity_penalty': -0.02,
                'step_penalty': -0.005
            }
        )
        
    else:
        raise ValueError(f"Unknown task type: {task_type}")
        
    print(f"✓ Environment created with observation dim: {env.observation_dim}, action dim: {env.action_dim}")
    
    return env


def train_ppo_agent(env: RobotEnvironment, config: TrainingConfig):
    """
    Train PPO agent on the robot environment.
    
    CUSTOMIZATION:
    -------------
    Modify training process:
    - Add curriculum learning
    - Implement domain randomization
    - Include multi-task training
    - Add advanced logging
    """
    
    print("Starting PPO training...")
    print(f"Configuration: {config.algorithm}")
    print(f"Episodes: {config.n_epochs}")
    print(f"Learning rate: {config.learning_rate}")
    print(f"Device: {config.device}")
    
    # Create trainer
    trainer = PPOTrainer(env, config)
    
    # Track training progress
    episode_rewards = []
    success_rates = []
    training_start_time = time.time()
    
    try:
        # Custom training loop with monitoring
        for epoch in range(config.n_epochs):
            # Collect episodes
            epoch_rewards = []
            epoch_successes = 0
            
            for episode in range(4):  # Multiple episodes per epoch
                obs = env.reset()
                episode_reward = 0
                episode_success = False
                done = False
                step = 0
                
                while not done and step < config.max_steps_per_episode:
                    # Get action from policy
                    with torch.no_grad():
                        obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(trainer.device)
                        action = trainer.policy(obs_tensor).cpu().numpy().flatten()
                        
                        # Add exploration noise (decreasing over time)
                        noise_scale = max(0.1, 0.5 * (1 - epoch / config.n_epochs))
                        action += np.random.normal(0, noise_scale, action.shape)
                        
                        # Clip to action bounds
                        action = np.clip(action, env.action_low, env.action_high)
                    
                    # Step environment
                    next_obs, reward, done, info = env.step(action)
                    
                    # Store transition
                    trainer.rollout_buffer.append({
                        'obs': obs.copy(),
                        'action': action.copy(),
                        'reward': reward,
                        'next_obs': next_obs.copy(),
                        'done': done
                    })
                    
                    obs = next_obs
                    episode_reward += reward
                    step += 1
                    
                    # Check for task success
                    if info.get('tracking_error', float('inf')) < env.position_tolerance:
                        episode_success = True
                        
                epoch_rewards.append(episode_reward)
                if episode_success:
                    epoch_successes += 1
                    
            # Update policy
            if len(trainer.rollout_buffer) >= config.batch_size:
                policy_loss, value_loss = trainer._update_policy()
                
                trainer.training_stats['policy_loss'].append(policy_loss)
                trainer.training_stats['value_loss'].append(value_loss)
                
            # Track progress
            avg_reward = np.mean(epoch_rewards)
            success_rate = epoch_successes / len(epoch_rewards)
            
            episode_rewards.append(avg_reward)
            success_rates.append(success_rate)
            
            # Logging
            if epoch % config.eval_interval == 0:
                elapsed_time = time.time() - training_start_time
                print(f"Epoch {epoch:4d} | Reward: {avg_reward:7.2f} | Success: {success_rate:5.1%} | Time: {elapsed_time:6.1f}s")
                
            # Save model periodically
            if epoch % config.save_interval == 0 and epoch > 0:
                trainer._save_model(epoch)
                
        # Final save
        trainer._save_model(config.n_epochs)
        
    except KeyboardInterrupt:
        print("\n⚠ Training interrupted by user")
        trainer._save_model(config.n_epochs)
        
    # Final evaluation
    print("\nTraining completed!")
    print(f"Final average reward: {np.mean(episode_rewards[-10:]):.2f}")
    print(f"Final success rate: {np.mean(success_rates[-10:]):.1%}")
    
    return trainer, episode_rewards, success_rates


def train_supervised_agent(data_file: str, config: TrainingConfig):
    """
    Train agent using supervised learning from expert demonstrations.
    
    CUSTOMIZATION:
    -------------
    Add supervised learning enhancements:
    - Data augmentation techniques
    - Transfer learning from related tasks
    - Multi-modal learning (vision + proprioception)
    - Regularization techniques
    """
    
    print("Starting supervised learning...")
    print(f"Data file: {data_file}")
    print(f"Learning rate: {config.learning_rate}")
    print(f"Epochs: {config.n_epochs}")
    
    # Load dataset
    if not Path(data_file).exists():
        print(f"⚠ Data file {data_file} not found!")
        print("Generate data first using: python basic_simulation.py --collect-data --save-data")
        return None, None
        
    dataset = RobotDataset(data_file)
    print(f"✓ Loaded dataset: {len(dataset)} samples")
    print(f"  Observation dim: {dataset.observations.shape[1]}")
    print(f"  Action dim: {dataset.actions.shape[1]}")
    
    # Create trainer
    trainer = SupervisedTrainer(config)
    
    # Train policy
    policy = trainer.train_from_data(dataset)
    
    # Save trained model
    save_path = f"models/supervised_policy_{int(time.time())}.pth"
    Path("models").mkdir(exist_ok=True)
    
    torch.save({
        'model_state_dict': policy.state_dict(),
        'config': config,
        'dataset_info': {
            'file': data_file,
            'samples': len(dataset),
            'obs_dim': dataset.observations.shape[1],
            'action_dim': dataset.actions.shape[1]
        }
    }, save_path)
    
    print(f"✓ Model saved to {save_path}")
    
    return policy, dataset


def evaluate_trained_agent(model_path: str, env: RobotEnvironment, n_episodes: int = 10):
    """
    Evaluate trained agent in the environment.
    
    CUSTOMIZATION:
    -------------
    Add evaluation metrics:
    - Task completion rates
    - Trajectory quality measures
    - Energy efficiency
    - Robustness to disturbances
    """
    
    print(f"Evaluating trained agent: {model_path}")
    
    # Load model
    checkpoint = torch.load(model_path, map_location='cpu')
    
    # Reconstruct policy network
    config = checkpoint.get('config', TrainingConfig())
    policy = PolicyNetwork(
        input_dim=env.observation_dim,
        output_dim=env.action_dim,
        hidden_sizes=config.hidden_sizes,
        activation=config.activation,
        output_activation='tanh'
    )
    
    policy.load_state_dict(checkpoint['model_state_dict'])
    policy.eval()
    
    # Evaluation metrics
    episode_rewards = []
    success_count = 0
    tracking_errors = []
    episode_lengths = []
    
    print(f"Running {n_episodes} evaluation episodes...")
    
    for episode in range(n_episodes):
        obs = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        max_error = 0
        
        while not done:
            # Get action from policy (no exploration)
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                action = policy(obs_tensor).numpy().flatten()
                
            # Step environment
            next_obs, reward, done, info = env.step(action)
            
            obs = next_obs
            episode_reward += reward
            episode_length += 1
            
            # Track performance
            error = info.get('tracking_error', 0)
            max_error = max(max_error, error)
            
            # Check success
            if error < env.position_tolerance:
                success_count += 1
                break
                
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        tracking_errors.append(max_error)
        
        if episode % max(1, n_episodes // 10) == 0:
            print(f"  Episode {episode+1}/{n_episodes}: Reward = {episode_reward:.2f}, Error = {max_error:.4f}m")
            
    # Summary statistics
    print("\nEvaluation Results:")
    print(f"  Average reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"  Success rate: {success_count}/{n_episodes} ({success_count/n_episodes:.1%})")
    print(f"  Average episode length: {np.mean(episode_lengths):.1f} steps")
    print(f"  Average tracking error: {np.mean(tracking_errors):.4f}m")
    
    return {
        'rewards': episode_rewards,
        'success_rate': success_count / n_episodes,
        'tracking_errors': tracking_errors,
        'episode_lengths': episode_lengths
    }


def plot_training_progress(episode_rewards: list, success_rates: list, save_path: str = None):
    """
    Plot training progress and performance metrics.
    
    CUSTOMIZATION:
    -------------
    Add custom visualizations:
    - Loss curves
    - Policy entropy over time
    - Learning rate schedules
    - Comparison plots
    """
    
    print("Generating training progress plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Training Progress', fontsize=16)
    
    episodes = range(len(episode_rewards))
    
    # Episode rewards
    axes[0, 0].plot(episodes, episode_rewards, 'b-', alpha=0.7)
    
    # Add moving average
    if len(episode_rewards) > 20:
        window = min(50, len(episode_rewards) // 4)
        moving_avg = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')
        axes[0, 0].plot(range(window-1, len(episode_rewards)), moving_avg, 'r-', linewidth=2, label=f'Moving Average ({window})')
        axes[0, 0].legend()
        
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Episode Reward')
    axes[0, 0].set_title('Episode Rewards')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Success rates
    axes[0, 1].plot(episodes, [r * 100 for r in success_rates], 'g-', linewidth=2)
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Success Rate (%)')
    axes[0, 1].set_title('Task Success Rate')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_ylim(0, 100)
    
    # Reward distribution (recent episodes)
    recent_rewards = episode_rewards[-min(100, len(episode_rewards)):]
    axes[1, 0].hist(recent_rewards, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    axes[1, 0].set_xlabel('Episode Reward')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Recent Reward Distribution')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Learning curve (smoothed)
    if len(episode_rewards) > 10:
        # Smooth with exponential moving average
        alpha = 0.1
        smoothed = [episode_rewards[0]]
        for reward in episode_rewards[1:]:
            smoothed.append(alpha * reward + (1 - alpha) * smoothed[-1])
            
        axes[1, 1].plot(episodes, smoothed, 'purple', linewidth=2, label='Exponential MA')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Smoothed Reward')
        axes[1, 1].set_title('Learning Curve')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Training plots saved to {save_path}")
    else:
        plt.show()


def main():
    """Main entry point with argument parsing."""
    
    parser = argparse.ArgumentParser(
        description='Train machine learning controllers for fourbar robot',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # PPO reinforcement learning
  python ml_training.py --algorithm ppo --task position_control --episodes 500 --gpu
  
  # Trajectory tracking with PPO
  python ml_training.py --algorithm ppo --task trajectory_tracking --episodes 1000
  
  # Supervised learning from demonstrations
  python ml_training.py --algorithm supervised --data-file trajectory_data.json --epochs 200
  
  # Evaluate trained model
  python ml_training.py --evaluate models/ppo_model_epoch_500.pth --task position_control
        """
    )
    
    # Algorithm selection
    parser.add_argument('--algorithm', choices=['ppo', 'supervised'], default='ppo',
                       help='Machine learning algorithm to use')
    
    # Task configuration
    parser.add_argument('--task', choices=['position_control', 'trajectory_tracking', 'workspace_exploration'],
                       default='position_control', help='Learning task type')
    
    # Training parameters
    parser.add_argument('--episodes', type=int, default=500,
                       help='Number of training episodes (for RL)')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs (for supervised)')
    parser.add_argument('--learning-rate', type=float, default=3e-4,
                       help='Learning rate')
    parser.add_argument('--batch-size', type=int, default=256,
                       help='Batch size for training')
    parser.add_argument('--hidden-sizes', nargs='+', type=int, default=[256, 256],
                       help='Hidden layer sizes for neural networks')
    
    # Hardware options
    parser.add_argument('--gpu', action='store_true',
                       help='Use GPU for training (if available)')
    parser.add_argument('--device', default=None,
                       help='Specific device to use (cpu, cuda, mps)')
    
    # Data options
    parser.add_argument('--data-file', default='trajectory_data.json',
                       help='Data file for supervised learning')
    parser.add_argument('--save-interval', type=int, default=100,
                       help='Model save interval (episodes)')
    
    # Evaluation options
    parser.add_argument('--evaluate', metavar='MODEL_PATH',
                       help='Evaluate trained model instead of training')
    parser.add_argument('--eval-episodes', type=int, default=10,
                       help='Number of episodes for evaluation')
    
    # Visualization options
    parser.add_argument('--plot', action='store_true',
                       help='Generate training progress plots')
    parser.add_argument('--gui', action='store_true',
                       help='Show simulation GUI during training')
    
    args = parser.parse_args()
    
    # Device selection
    if args.device:
        device = args.device
    elif args.gpu and torch.cuda.is_available():
        device = 'cuda'
    elif args.gpu and torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
        
    print("=" * 60)
    print("POLARIS ML - Robot Learning")
    print("=" * 60)
    print(f"Algorithm: {args.algorithm}")
    print(f"Task: {args.task}")
    print(f"Device: {device}")
    
    # Evaluation mode
    if args.evaluate:
        env = create_training_environment(args.task, gui=args.gui)
        results = evaluate_trained_agent(args.evaluate, env, args.eval_episodes)
        env.simulator.close()
        return
        
    # Training configuration
    config = TrainingConfig(
        algorithm=args.algorithm,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        n_epochs=args.episodes if args.algorithm == 'ppo' else args.epochs,
        hidden_sizes=args.hidden_sizes,
        device=device,
        save_interval=args.save_interval
    )
    
    if args.algorithm == 'ppo':
        # Reinforcement learning
        env = create_training_environment(args.task, gui=args.gui)
        
        try:
            trainer, episode_rewards, success_rates = train_ppo_agent(env, config)
            
            # Plot results
            if args.plot:
                plot_path = f"training_progress_{args.task}_{int(time.time())}.png"
                plot_training_progress(episode_rewards, success_rates, plot_path)
                
        finally:
            env.simulator.close()
            
    elif args.algorithm == 'supervised':
        # Supervised learning
        policy, dataset = train_supervised_agent(args.data_file, config)
        
        if policy and args.plot:
            # Could add supervised learning plots here
            print("Supervised learning plots not implemented yet")
            
    print("\n✓ Training completed successfully!")


if __name__ == '__main__':
    main()
