
"""
Basic Robot Simulation Example
==============================

This example demonstrates how to set up and run a basic fourbar robot simulation
with both PyBullet and Gazebo backends.

CUSTOMIZATION INSTRUCTIONS:
---------------------------

1. ROBOT CONFIGURATION:
   Change robot parameters in the setup_robot() function:
   - Link lengths: modify LinkageParameters
   - Physical properties: modify RobotParameters  
   - Control parameters: modify PID gains, limits

2. SIMULATION SETTINGS:
   Modify simulation parameters:
   - Physics timestep: sim_params['time_step']
   - Visualization: sim_params['gui']
   - Real-time: sim_params['realtime']

3. CONTROL COMMANDS:
   Add custom control sequences in the control_robot() function:
   - Position control: set target joint angles
   - Velocity control: set target velocities
   - Trajectory following: define waypoints

4. DATA LOGGING:
   Enable data collection in run_simulation():
   - Joint states over time
   - End effector trajectories
   - Control inputs and errors

Run this example:
    python examples/basic_simulation.py --simulator pybullet --gui
    python examples/basic_simulation.py --simulator gazebo --duration 30
"""

import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from polaris_ml.robots import FourBarRobot, LinkageParameters, RobotParameters
from polaris_ml.simulation import PyBulletSimulator, BaseSimulator
from polaris_ml.kinematics import FourBarKinematics

# Try importing Gazebo simulator
try:
    from polaris_ml.simulation import GazeboSimulator
    GAZEBO_AVAILABLE = True
except ImportError:
    GAZEBO_AVAILABLE = False


def setup_robot(robot_type: str = 'standard') -> FourBarRobot:
    """
    Set up robot with different configurations.
    
    CUSTOMIZATION:
    -------------
    Add your own robot configurations:
    
    # High-speed robot
    if robot_type == 'high_speed':
        kinematics_params = LinkageParameters(
            link1=40,    # Short crank for speed
            link2=120,   # Long coupler
            link3=80,    # Medium rocker
            link4=100    # Ground link
        )
        robot_params = RobotParameters(
            link_masses=[0.2, 0.5, 0.3, 0.0],        # Lightweight
            max_joint_velocities=[360, 180, 180],     # High speed
            max_joint_torques=[20, 40, 30]           # Moderate torque
        )
    
    # Heavy-duty robot
    elif robot_type == 'heavy_duty':
        kinematics_params = LinkageParameters(
            link1=80,    # Larger links
            link2=200,
            link3=120,
            link4=180
        )
        robot_params = RobotParameters(
            link_masses=[1.0, 2.5, 1.5, 0.0],        # Heavy links
            max_joint_velocities=[90, 45, 45],        # Slower motion
            max_joint_torques=[100, 200, 150]        # High torque
        )
    """
    
    if robot_type == 'standard':
        # Standard fourbar robot configuration
        kinematics_params = LinkageParameters(
            link1=100.0,  # Crank length [mm]
            link2=200.0,  # Coupler length [mm]
            link3=150.0,  # Rocker length [mm]
            link4=250.0   # Ground length [mm]
        )
        
        robot_params = RobotParameters(
            link_masses=[0.5, 1.0, 0.7, 0.0],           # kg
            max_joint_velocities=[180, 90, 90],          # deg/s
            max_joint_torques=[50, 100, 75],             # Nm
            end_effector_mass=0.2,                       # kg
            end_effector_offset=50.0                     # mm
        )
        
    elif robot_type == 'compact':
        # Compact robot for small workspace
        kinematics_params = LinkageParameters(
            link1=50.0,   # Small crank
            link2=100.0,  # Short coupler
            link3=75.0,   # Small rocker  
            link4=125.0   # Short ground
        )
        
        robot_params = RobotParameters(
            link_masses=[0.2, 0.4, 0.3, 0.0],
            max_joint_velocities=[360, 180, 180],        # Higher speeds possible
            max_joint_torques=[20, 40, 30],
            end_effector_mass=0.1,
            end_effector_offset=25.0
        )
        
    elif robot_type == 'precise':
        # High-precision robot with fine control
        kinematics_params = LinkageParameters(
            link1=75.0,
            link2=150.0,
            link3=100.0,
            link4=175.0
        )
        
        robot_params = RobotParameters(
            link_masses=[0.8, 1.5, 1.0, 0.0],           # More mass for stability
            max_joint_velocities=[60, 30, 30],           # Slower for precision
            max_joint_torques=[80, 160, 120],            # High torque for control
            joint_friction=[0.05, 0.05, 0.05],          # Low friction
            end_effector_mass=0.3,
            end_effector_offset=40.0
        )
        
    else:
        raise ValueError(f"Unknown robot type: {robot_type}")
        
    # Create robot instance
    robot = FourBarRobot(kinematics_params, robot_params, name=f"FourBar_{robot_type}")
    
    print(f"✓ Created {robot_type} robot:")
    print(f"  - Link lengths: {[kinematics_params.link1, kinematics_params.link2, kinematics_params.link3, kinematics_params.link4]} mm")
    print(f"  - Total mass: {sum(robot_params.link_masses):.1f} kg")
    print(f"  - Max workspace reach: ~{robot._calculate_max_reach():.0f} mm")
    
    return robot


def setup_simulator(simulator_type: str = 'pybullet', **sim_params) -> BaseSimulator:
    """
    Set up simulation environment.
    
    CUSTOMIZATION:
    -------------
    Modify simulation parameters:
    
    # High-fidelity physics
    sim_params = {
        'time_step': 1/1000,      # 1kHz physics
        'solver_iterations': 100,  # High accuracy
        'gui': True,
        'gravity': -9.81
    }
    
    # Fast training mode
    sim_params = {
        'time_step': 1/60,        # 60Hz physics
        'solver_iterations': 20,   # Lower accuracy
        'gui': False,             # Headless
        'realtime': False         # Maximum speed
    }
    """
    
    # Default simulation parameters
    default_params = {
        'gui': True,
        'gravity': -9.81,
        'time_step': 1/240,
        'solver_iterations': 50,
        'realtime': False
    }
    
    # Update with user parameters
    default_params.update(sim_params)
    
    if simulator_type.lower() == 'pybullet':
        simulator = PyBulletSimulator(default_params)
        print("✓ Using PyBullet simulator")
        
    elif simulator_type.lower() == 'gazebo':
        if not GAZEBO_AVAILABLE:
            raise ValueError("Gazebo simulator not available. Check ROS installation.")
        simulator = GazeboSimulator(default_params)
        print("✓ Using Gazebo simulator")
        
    else:
        raise ValueError(f"Unknown simulator: {simulator_type}")
        
    # Initialize simulator
    simulator.initialize()
    
    return simulator


def control_robot(robot_id: str, simulator: BaseSimulator, control_sequence: str = 'position'):
    """
    Execute control commands on the robot.
    
    CUSTOMIZATION:
    -------------
    Add your own control sequences:
    
    # Sine wave motion
    elif control_sequence == 'sine_wave':
        for t in np.linspace(0, 10, 1000):
            target_angle = np.radians(45 * np.sin(2 * np.pi * 0.2 * t))
            simulator.set_robot_command(robot_id, {
                'type': 'position',
                'joint1': target_angle
            })
            simulator.step_simulation()
    
    # Square wave motion
    elif control_sequence == 'square_wave':
        positions = [np.radians(-30), np.radians(30)]
        for cycle in range(5):
            for pos in positions:
                for _ in range(100):  # Hold position
                    simulator.set_robot_command(robot_id, {
                        'type': 'position', 
                        'joint1': pos
                    })
                    simulator.step_simulation()
    """
    
    print(f"Executing control sequence: {control_sequence}")
    
    if control_sequence == 'position':
        # Simple position control sequence
        target_positions = [0, 45, -45, 90, -90, 0]  # degrees
        
        for target_deg in target_positions:
            target_rad = np.radians(target_deg)
            print(f"  Moving to {target_deg}°...")
            
            # Hold position for 2 seconds
            for _ in range(int(2.0 / simulator.params['time_step'])):
                simulator.set_robot_command(robot_id, {
                    'type': 'position',
                    'joint1': target_rad
                })
                simulator.step_simulation()
                
    elif control_sequence == 'velocity':
        # Velocity control sequence
        velocities = [30, -30, 60, -60, 0]  # deg/s
        
        for vel_deg in velocities:
            vel_rad = np.radians(vel_deg)
            print(f"  Setting velocity to {vel_deg}°/s...")
            
            # Apply velocity for 2 seconds
            for _ in range(int(2.0 / simulator.params['time_step'])):
                simulator.set_robot_command(robot_id, {
                    'type': 'velocity',
                    'joint1': vel_rad
                })
                simulator.step_simulation()
                
    elif control_sequence == 'continuous_rotation':
        # Continuous rotation at constant velocity
        rotation_speed = np.radians(45)  # 45 deg/s
        
        print(f"  Continuous rotation at {np.degrees(rotation_speed)}°/s...")
        
        # Rotate for 10 seconds
        for _ in range(int(10.0 / simulator.params['time_step'])):
            simulator.set_robot_command(robot_id, {
                'type': 'velocity',
                'joint1': rotation_speed
            })
            simulator.step_simulation()
            
    elif control_sequence == 'workspace_demo':
        # Demonstrate workspace by moving through full range
        print("  Demonstrating workspace...")
        
        for angle_deg in range(0, 360, 10):
            angle_rad = np.radians(angle_deg)
            
            # Hold each position briefly
            for _ in range(int(0.1 / simulator.params['time_step'])):
                simulator.set_robot_command(robot_id, {
                    'type': 'position',
                    'joint1': angle_rad
                })
                simulator.step_simulation()
                
    else:
        print(f"Unknown control sequence: {control_sequence}")


def collect_trajectory_data(robot_id: str, simulator: BaseSimulator, duration: float = 10.0) -> dict:
    """
    Collect robot trajectory data during simulation.
    
    CUSTOMIZATION:
    -------------
    Add custom data collection:
    - Joint torques and forces
    - Power consumption
    - Tracking errors
    - Performance metrics
    
    Returns data dictionary that can be saved for analysis.
    """
    
    print(f"Collecting trajectory data for {duration}s...")
    
    # Data storage
    trajectory_data = {
        'time': [],
        'joint_positions': [],
        'joint_velocities': [], 
        'joint_torques': [],
        'end_effector_pos': [],
        'end_effector_vel': [],
        'simulation_time': []
    }
    
    # Collection parameters
    dt = simulator.params['time_step']
    steps = int(duration / dt)
    save_interval = max(1, steps // 1000)  # Save ~1000 data points
    
    # Execute simple motion while collecting data
    for step in range(steps):
        # Simple sinusoidal motion
        t = step * dt
        target_angle = np.radians(45 * np.sin(2 * np.pi * 0.2 * t))
        
        simulator.set_robot_command(robot_id, {
            'type': 'position',
            'joint1': target_angle
        })
        simulator.step_simulation()
        
        # Collect data at intervals
        if step % save_interval == 0:
            state = simulator.get_robot_state(robot_id)
            
            trajectory_data['time'].append(t)
            trajectory_data['simulation_time'].append(state.get('simulation_time', t))
            
            # Joint data
            joint_states = state.get('joint_states', {})
            positions = [joint_states.get(f'joint{i}', {}).get('position', 0) for i in range(1, 4)]
            velocities = [joint_states.get(f'joint{i}', {}).get('velocity', 0) for i in range(1, 4)]
            torques = [joint_states.get(f'joint{i}', {}).get('applied_torque', 0) for i in range(1, 4)]
            
            trajectory_data['joint_positions'].append(positions)
            trajectory_data['joint_velocities'].append(velocities)
            trajectory_data['joint_torques'].append(torques)
            
            # End effector data
            ee_state = state.get('end_effector', {})
            ee_pos = ee_state.get('position', [0, 0, 0])[:2]  # x, y only
            ee_vel = ee_state.get('velocity', [0, 0, 0])[:2]
            
            trajectory_data['end_effector_pos'].append(ee_pos)
            trajectory_data['end_effector_vel'].append(ee_vel)
            
    print(f"✓ Collected {len(trajectory_data['time'])} data points")
    
    return trajectory_data


def plot_trajectory_data(trajectory_data: dict, save_path: str = None):
    """
    Plot collected trajectory data.
    
    CUSTOMIZATION:
    -------------
    Add custom plots:
    - 3D workspace visualization
    - Frequency analysis
    - Performance metrics
    - Comparison plots
    """
    
    print("Generating trajectory plots...")
    
    # Convert data to numpy arrays
    time = np.array(trajectory_data['time'])
    joint_pos = np.array(trajectory_data['joint_positions'])
    joint_vel = np.array(trajectory_data['joint_velocities'])
    ee_pos = np.array(trajectory_data['end_effector_pos'])
    
    # Create subplot figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Robot Trajectory Analysis', fontsize=16)
    
    # Joint positions
    axes[0, 0].plot(time, np.degrees(joint_pos[:, 0]), 'r-', label='θ₁ (Crank)')
    axes[0, 0].plot(time, np.degrees(joint_pos[:, 1]), 'g-', label='θ₂ (Coupler)')
    axes[0, 0].plot(time, np.degrees(joint_pos[:, 2]), 'b-', label='θ₃ (Rocker)')
    axes[0, 0].set_xlabel('Time [s]')
    axes[0, 0].set_ylabel('Joint Angle [deg]')
    axes[0, 0].set_title('Joint Positions')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Joint velocities
    axes[0, 1].plot(time, np.degrees(joint_vel[:, 0]), 'r-', label='ω₁')
    axes[0, 1].plot(time, np.degrees(joint_vel[:, 1]), 'g-', label='ω₂')
    axes[0, 1].plot(time, np.degrees(joint_vel[:, 2]), 'b-', label='ω₃')
    axes[0, 1].set_xlabel('Time [s]')
    axes[0, 1].set_ylabel('Joint Velocity [deg/s]')
    axes[0, 1].set_title('Joint Velocities')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # End effector trajectory (2D)
    axes[1, 0].plot(ee_pos[:, 0], ee_pos[:, 1], 'b-', linewidth=2, label='Trajectory')
    axes[1, 0].plot(ee_pos[0, 0], ee_pos[0, 1], 'go', markersize=8, label='Start')
    axes[1, 0].plot(ee_pos[-1, 0], ee_pos[-1, 1], 'ro', markersize=8, label='End')
    axes[1, 0].set_xlabel('X Position [m]')
    axes[1, 0].set_ylabel('Y Position [m]')
    axes[1, 0].set_title('End Effector Trajectory')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_aspect('equal')
    
    # End effector position vs time
    axes[1, 1].plot(time, ee_pos[:, 0], 'r-', label='X position')
    axes[1, 1].plot(time, ee_pos[:, 1], 'b-', label='Y position')
    axes[1, 1].set_xlabel('Time [s]')
    axes[1, 1].set_ylabel('Position [m]')
    axes[1, 1].set_title('End Effector Position vs Time')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Plot saved to {save_path}")
    else:
        plt.show()


def run_simulation(args):
    """
    Main simulation runner.
    
    CUSTOMIZATION:
    -------------
    Add custom simulation scenarios:
    - Multi-robot simulations
    - Dynamic environments
    - Disturbance testing
    - Performance benchmarks
    """
    
    print("=" * 60)
    print("POLARIS ML - Fourbar Robot Simulation")
    print("=" * 60)
    
    # Set up robot
    robot = setup_robot(args.robot_type)
    
    # Set up simulator
    sim_params = {
        'gui': args.gui,
        'time_step': 1/args.frequency,
        'realtime': args.realtime
    }
    simulator = setup_simulator(args.simulator, **sim_params)
    
    # Load robot into simulation
    robot_id = simulator.load_robot(robot, initial_pose={
        'position': [0, 0, 0.1],  # Slightly above ground
        'orientation': [0, 0, 0]   # No rotation
    })
    
    print(f"✓ Robot loaded with ID: {robot_id}")
    
    try:
        if args.collect_data:
            # Collect trajectory data
            trajectory_data = collect_trajectory_data(robot_id, simulator, args.duration)
            
            # Save data if requested
            if args.save_data:
                import json
                data_file = f"trajectory_data_{args.robot_type}_{int(time.time())}.json"
                
                # Convert numpy arrays to lists for JSON serialization
                json_data = {}
                for key, value in trajectory_data.items():
                    if isinstance(value, np.ndarray):
                        json_data[key] = value.tolist()
                    elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], np.ndarray):
                        json_data[key] = [v.tolist() for v in value]
                    else:
                        json_data[key] = value
                
                with open(data_file, 'w') as f:
                    json.dump(json_data, f, indent=2)
                print(f"✓ Data saved to {data_file}")
            
            # Plot data if requested
            if args.plot:
                plot_path = f"trajectory_plot_{args.robot_type}.png" if args.save_data else None
                plot_trajectory_data(trajectory_data, plot_path)
                
        else:
            # Execute control sequence
            control_robot(robot_id, simulator, args.control)
            
            # Run simulation for specified duration
            if args.duration > 0:
                print(f"Running simulation for {args.duration}s...")
                if args.realtime:
                    simulator.run_simulation(args.duration, real_time=True)
                else:
                    # Manual stepping for more control
                    steps = int(args.duration / simulator.params['time_step'])
                    for _ in range(steps):
                        simulator.step_simulation()
                        
    except KeyboardInterrupt:
        print("\n⚠ Simulation interrupted by user")
        
    finally:
        # Clean up
        simulator.close()
        print("✓ Simulation completed")


def main():
    """Main entry point with argument parsing."""
    
    parser = argparse.ArgumentParser(
        description='Run fourbar robot simulation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic PyBullet simulation with GUI
  python basic_simulation.py --simulator pybullet --gui
  
  # Gazebo simulation without GUI  
  python basic_simulation.py --simulator gazebo --no-gui --duration 30
  
  # Data collection mode
  python basic_simulation.py --collect-data --save-data --plot --duration 20
  
  # Different robot configurations
  python basic_simulation.py --robot-type compact --control workspace_demo
  python basic_simulation.py --robot-type precise --control continuous_rotation
        """
    )
    
    # Simulation parameters
    parser.add_argument('--simulator', choices=['pybullet', 'gazebo'], default='pybullet',
                       help='Simulation backend to use')
    parser.add_argument('--robot-type', choices=['standard', 'compact', 'precise'], default='standard',
                       help='Robot configuration type')
    parser.add_argument('--duration', type=float, default=10.0,
                       help='Simulation duration in seconds')
    parser.add_argument('--frequency', type=float, default=240.0,
                       help='Physics simulation frequency in Hz')
    
    # Visualization options
    parser.add_argument('--gui', action='store_true', default=True,
                       help='Show simulation GUI')
    parser.add_argument('--no-gui', action='store_false', dest='gui',
                       help='Run without GUI (headless)')
    parser.add_argument('--realtime', action='store_true',
                       help='Run simulation in real-time')
    
    # Control options
    parser.add_argument('--control', choices=['position', 'velocity', 'continuous_rotation', 'workspace_demo'], 
                       default='position', help='Control sequence to execute')
    
    # Data collection options
    parser.add_argument('--collect-data', action='store_true',
                       help='Collect trajectory data during simulation')
    parser.add_argument('--save-data', action='store_true',
                       help='Save collected data to file')
    parser.add_argument('--plot', action='store_true',
                       help='Generate plots of trajectory data')
    
    args = parser.parse_args()
    
    # Run simulation
    run_simulation(args)


if __name__ == '__main__':
    main()
