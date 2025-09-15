"""
PyBullet Fourbar Linkage Demo with Visual Replay
===============================================

This demo showcases the complete PyBullet integration with:
1. 3D physics simulation of fourbar linkage
2. Real-time PyBullet GUI visualization  
3. 2D kinematic animation replay
4. Comprehensive data logging and telemetry
5. Jumping robot physics testing

USAGE:
------
python examples/pybullet_fourbar_demo.py

FEATURES:
---------
- Interactive 3D PyBullet visualization
- Real-time joint control with GUI sliders
- Physics simulation with gravity
- 2D linkage animation replay  
- Data logging with telemetry export
- Multiple robot configurations
- Jumping dynamics testing

CUSTOMIZATION:
--------------
- Modify robot parameters in setup_robot()
- Change physics settings in setup_simulation()
- Add custom control sequences in control_demo()
- Adjust visualization in create_replay_animation()
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from pathlib import Path
import time
import json
from typing import Dict, List, Tuple

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from polaris_ml.robots import FourBarRobot, LinkageParameters, RobotParameters
from polaris_ml.simulation import PyBulletSimulator
from polaris_ml.kinematics import FourBarKinematics
from polaris_ml.data_logger import DataLogger
import pybullet as p


class PyBulletFourBarDemo:
    """
    Complete PyBullet fourbar demonstration with visualization and replay.
    
    This class demonstrates the full capabilities of the POLARIS ML framework
    including 3D physics simulation, data logging, and animation replay.
    """
    
    def __init__(self):
        """Initialize the demonstration."""
        print("🤖 Initializing PyBullet Fourbar Demo...")
        
        # Setup components
        self.robot = None
        self.simulator = None
        self.data_logger = None
        self.robot_id = None
        
        # Demo data storage
        self.demo_data = []
        self.trajectory_data = []
        
        print("✓ Demo initialized")
        
    def setup_robot(self, robot_type: str = 'demo') -> FourBarRobot:
        """
        Setup robot configuration for the demo.
        
        CUSTOMIZATION:
        -------------
        Add your own robot configurations for different demos:
        
        # High-speed demonstration
        if robot_type == 'speed_demo':
            kinematics_params = LinkageParameters(
                link1=50,    # Fast short crank
                link2=120,   # Long coupler for workspace
                link3=80,    # Medium rocker
                link4=150    # Compact ground link
            )
            
        # Precision demonstration  
        elif robot_type == 'precision_demo':
            kinematics_params = LinkageParameters(
                link1=80,    # Slower for precision
                link2=160,   # Longer for reach
                link3=100,   # Stable rocker
                link4=200    # Wide base
            )
        """
        
        if robot_type == 'demo':
            # Demonstration fourbar robot optimized for visualization
            kinematics_params = LinkageParameters(
                link1=100.0,  # Crank length [mm] - good for visualization
                link2=250.0,  # Coupler length [mm] - creates nice workspace
                link3=180.0,  # Rocker length [mm] - balanced motion
                link4=300.0   # Ground length [mm] - stable base
            )
            
            robot_params = RobotParameters(
                link_masses=[0.8, 1.5, 1.2, 0.0],           # kg - realistic masses
                max_joint_velocities=[120, 60, 60],          # deg/s - smooth motion
                max_joint_torques=[100, 200, 150],           # Nm - powerful actuators
                joint_friction=[0.02, 0.02, 0.02],          # Low friction for smooth demo
                end_effector_mass=0.5,                       # kg - payload capability
                end_effector_offset=80.0                     # mm - tool extension
            )
            
        elif robot_type == 'jumping':
            # Jumping robot configuration for ballistic demonstrations
            kinematics_params = LinkageParameters(
                link1=60.0,   # Short crank for high angular velocity
                link2=180.0,  # Medium coupler
                link3=120.0,  # Compact rocker
                link4=200.0   # Stable ground link
            )
            
            robot_params = RobotParameters(
                link_masses=[0.3, 0.8, 0.5, 0.0],           # Lightweight for jumping
                max_joint_velocities=[360, 180, 180],        # High speed capability
                max_joint_torques=[150, 300, 200],           # High torque for jumping
                joint_friction=[0.01, 0.01, 0.01],          # Minimal friction
                end_effector_mass=0.2,                       # Light payload
                end_effector_offset=40.0                     # Compact design
            )
            
        else:
            raise ValueError(f"Unknown robot type: {robot_type}")
            
        # Create robot instance
        self.robot = FourBarRobot(kinematics_params, robot_params, name=f"Demo_{robot_type}")
        
        print(f"✓ Created {robot_type} robot configuration:")
        print(f"  - Link lengths: {[kinematics_params.link1, kinematics_params.link2, kinematics_params.link3, kinematics_params.link4]} mm")
        print(f"  - Total mass: {sum(robot_params.link_masses):.1f} kg")
        print(f"  - Workspace analysis: Computing...")
        
        # Quick workspace analysis
        workspace_points = self._analyze_workspace()
        print(f"  - Workspace area: ~{len(workspace_points)*0.01:.2f} m²")
        print(f"  - Max reach: ~{np.max(np.linalg.norm(workspace_points, axis=1)):.3f} m")
        
        return self.robot
        
    def _analyze_workspace(self) -> np.ndarray:
        """Quick workspace analysis for robot setup."""
        workspace_points = []
        
        # Sample crank angles
        for theta1 in np.linspace(0, 2*np.pi, 36):  # Every 10 degrees
            try:
                result = self.robot.kinematics.forward_kinematics(theta1)
                if result['valid']:
                    # Convert mm to meters for workspace calculation
                    pos = np.array(result['end_effector_position']) / 1000.0
                    workspace_points.append(pos)
            except:
                continue
                
        return np.array(workspace_points) if workspace_points else np.array([[0, 0]])
        
    def _ensure_robot_initialized(self):
        """Ensure robot is properly initialized before use."""
        if self.robot is None:
            print("⚠️ Robot not initialized - setting up demo robot...")
            self.setup_robot('demo')
        
    def setup_simulation(self, gui: bool = True, physics_params: Dict = None) -> PyBulletSimulator:
        """
        Setup PyBullet simulation environment.
        
        CUSTOMIZATION:
        -------------
        Modify physics parameters for different demonstrations:
        
        # High-fidelity physics
        physics_params = {
            'gravity': -9.81,
            'time_step': 1/1000,        # 1kHz simulation
            'solver_iterations': 100,    # High accuracy
            'contact_damping': 0.1,     # Contact modeling
            'contact_stiffness': 1000   # Stiff contacts
        }
        
        # Fast demonstration mode
        physics_params = {
            'gravity': -9.81,
            'time_step': 1/60,          # 60Hz simulation
            'solver_iterations': 20,     # Faster computation
            'realtime': True            # Synchronized with wall clock
        }
        """
        
        # Default physics parameters optimized for demonstration
        default_params = {
            'gui': gui,
            'gravity': -9.81,           # Earth gravity
            'time_step': 1/240,         # 240Hz physics (smooth)
            'solver_iterations': 50,     # Good accuracy/speed balance
            'realtime': False,          # Allow faster than realtime
            'debug_visualization': True  # Show joint axes, etc.
        }
        
        # Update with user parameters
        if physics_params:
            default_params.update(physics_params)
            
        # Create and initialize simulator
        self.simulator = PyBulletSimulator(default_params)
        self.simulator.initialize()
        
        # Load robot into simulation
        self.robot_id = self.simulator.load_robot(self.robot)
        
        print("✓ PyBullet simulation initialized:")
        print(f"  - GUI enabled: {gui}")
        print(f"  - Physics timestep: {default_params['time_step']*1000:.1f}ms")
        print(f"  - Gravity: {default_params['gravity']} m/s²")
        print(f"  - Robot loaded with ID: {self.robot_id}")
        
        return self.simulator
        
    def setup_data_logging(self, experiment_name: str = "pybullet_demo") -> DataLogger:
        """Setup comprehensive data logging for the demonstration."""
        
        self.data_logger = DataLogger(
            experiment_name=experiment_name,
            buffer_size=5000,           # Store 5000 data points
            auto_save_interval=30.0     # Auto-save every 30 seconds
        )
        
        # Start logging
        self.data_logger.start_logging()
        
        print("✓ Data logging initialized:")
        print(f"  - Experiment: {experiment_name}")
        print(f"  - Output directory: {self.data_logger.output_dir}")
        print(f"  - Auto-save interval: 30s")
        
        return self.data_logger
        
    def run_interactive_demo(self, duration: float = 60.0):
        """
        Run interactive demonstration with PyBullet GUI.
        
        This creates an interactive demo where users can:
        - Control robot joints with GUI sliders
        - See real-time 3D visualization
        - Observe physics simulation
        - Record data for later replay
        
        CUSTOMIZATION:
        -------------
        Add custom interactive controls:
        - Additional GUI sliders for parameters
        - Keyboard controls for different modes
        - Mouse interaction for target points
        - Real-time plotting of trajectories
        """
        
        print(f"🎮 Starting interactive demo (duration: {duration}s)")
        print("Controls:")
        print("  - Use PyBullet GUI sliders to control joints")
        print("  - Press 'q' to quit early")
        print("  - Data is being logged automatically")
        
        start_time = time.time()
        step_count = 0
        
        # Add GUI sliders for joint control (if GUI enabled)
        if self.simulator.params.get('gui', False):
            # Create debug parameter sliders
            joint1_slider = p.addUserDebugParameter("Joint 1 Angle (deg)", -180, 180, 0)
            joint_speed_slider = p.addUserDebugParameter("Movement Speed", 0.1, 5.0, 1.0)
            gravity_slider = p.addUserDebugParameter("Gravity", -20, 0, -9.81)
            
        # Main simulation loop
        while time.time() - start_time < duration:
            current_time = time.time() - start_time
            
            # Get GUI input (if available)
            if self.simulator.params.get('gui', False):
                joint1_target = np.radians(p.readUserDebugParameter(joint1_slider))
                speed_factor = p.readUserDebugParameter(joint_speed_slider)
                new_gravity = p.readUserDebugParameter(gravity_slider)
                
                # Update gravity if changed
                p.setGravity(0, 0, new_gravity)
                
                # Send joint command
                command = {
                    'type': 'position',
                    'joint1': joint1_target,
                    'speed_factor': speed_factor
                }
                
                self.simulator.set_robot_command(self.robot_id, command)
            
            else:
                # Automatic sinusoidal motion for headless demo
                joint1_target = np.radians(45 * np.sin(2 * np.pi * 0.2 * current_time))
                command = {
                    'type': 'position',
                    'joint1': joint1_target
                }
                self.simulator.set_robot_command(self.robot_id, command)
            
            # Step physics simulation
            self.simulator.step_simulation()
            
            # Collect data every 10 steps (for performance)
            if step_count % 10 == 0:
                robot_state = self.simulator.get_robot_state(self.robot_id)
                
                # Log comprehensive data
                data_point = {
                    'time': current_time,
                    'joint_positions': [
                        robot_state['joint_states'].get('joint1', {}).get('position', 0),
                        robot_state['joint_states'].get('joint2', {}).get('position', 0),
                        robot_state['joint_states'].get('joint3', {}).get('position', 0)
                    ],
                    'joint_velocities': [
                        robot_state['joint_states'].get('joint1', {}).get('velocity', 0),
                        robot_state['joint_states'].get('joint2', {}).get('velocity', 0),
                        robot_state['joint_states'].get('joint3', {}).get('velocity', 0)
                    ],
                    'joint_torques': [
                        robot_state['joint_states'].get('joint1', {}).get('torque', 0),
                        robot_state['joint_states'].get('joint2', {}).get('torque', 0),
                        robot_state['joint_states'].get('joint3', {}).get('torque', 0)
                    ],
                    'end_effector_position': robot_state.get('end_effector', {}).get('position', [0, 0, 0]),
                    'end_effector_velocity': robot_state.get('end_effector', {}).get('velocity', [0, 0, 0])
                }
                
                # Store for replay animation
                self.demo_data.append(data_point)
                
                # Log to data logger
                self.data_logger.log_data(self.robot_id, data_point, 
                                        metadata={'demo_type': 'interactive', 'step': step_count})
            
            step_count += 1
            
            # Small delay for realtime mode
            if self.simulator.params.get('realtime', False):
                time.sleep(self.simulator.params['time_step'])
        
        print(f"✓ Interactive demo completed:")
        print(f"  - Duration: {time.time() - start_time:.1f}s")
        print(f"  - Steps simulated: {step_count}")
        print(f"  - Data points collected: {len(self.demo_data)}")
        
    def run_jumping_demo(self, gravity_scenarios: List[float] = [-9.81, -1.62, -3.71]):
        """
        Demonstrate jumping robot capabilities in different gravity environments.
        
        Tests the robot's jumping performance in:
        - Earth gravity (-9.81 m/s²)
        - Moon gravity (-1.62 m/s²)  
        - Mars gravity (-3.71 m/s²)
        
        CUSTOMIZATION:
        -------------
        Add custom jumping sequences:
        - Different jump heights and angles
        - Varying force profiles
        - Landing impact analysis
        - Energy efficiency comparisons
        """
        
        print("🚀 Running jumping robot demonstration...")
        
        # Switch to jumping robot configuration
        original_robot = self.robot
        self.setup_robot('jumping')
        self.robot_id = self.simulator.load_robot(self.robot)
        
        jump_results = {}
        
        for gravity in gravity_scenarios:
            gravity_name = {-9.81: "Earth", -1.62: "Moon", -3.71: "Mars"}.get(gravity, f"Custom ({gravity})")
            print(f"\n🌍 Testing jumps in {gravity_name} gravity ({gravity} m/s²)")
            
            # Set gravity
            p.setGravity(0, 0, gravity)
            
            # Reset robot position
            self.simulator.reset_state()
            
            # Execute jumping sequence
            jump_data = self._execute_jump_sequence(gravity_name)
            jump_results[gravity_name] = jump_data
            
            # Log data
            for i, data_point in enumerate(jump_data):
                self.data_logger.log_data(
                    self.robot_id, 
                    data_point,
                    metadata={
                        'demo_type': 'jumping',
                        'gravity': gravity,
                        'gravity_name': gravity_name,
                        'sequence_step': i
                    }
                )
        
        # Restore original robot
        self.robot = original_robot
        self.robot_id = self.simulator.load_robot(self.robot)
        
        # Print jump analysis
        self._analyze_jump_results(jump_results)
        
        return jump_results
        
    def _execute_jump_sequence(self, gravity_name: str) -> List[Dict]:
        """Execute a single jump sequence and record data."""
        
        jump_data = []
        
        # Phase 1: Preparation (crouch)
        print(f"  Phase 1: Preparation...")
        for t in np.linspace(0, 1, 60):  # 1 second preparation
            crouch_angle = np.radians(-30 * np.sin(np.pi * t))  # Crouch motion
            
            command = {'type': 'position', 'joint1': crouch_angle}
            self.simulator.set_robot_command(self.robot_id, command)
            self.simulator.step_simulation()
            
            # Record data
            robot_state = self.simulator.get_robot_state(self.robot_id)
            data_point = {
                'time': t,
                'phase': 'preparation',
                'joint_positions': [robot_state['joint_states'].get(f'joint{i}', {}).get('position', 0) for i in range(1, 4)],
                'end_effector_position': robot_state.get('end_effector', {}).get('position', [0, 0, 0]),
                'end_effector_velocity': robot_state.get('end_effector', {}).get('velocity', [0, 0, 0])
            }
            jump_data.append(data_point)
        
        # Phase 2: Launch (explosive extension)
        print(f"  Phase 2: Launch...")
        for t in np.linspace(0, 0.5, 30):  # 0.5 second launch
            launch_angle = np.radians(90 * t / 0.5)  # Rapid extension
            
            command = {'type': 'position', 'joint1': launch_angle}
            self.simulator.set_robot_command(self.robot_id, command)
            self.simulator.step_simulation()
            
            # Record data
            robot_state = self.simulator.get_robot_state(self.robot_id)
            data_point = {
                'time': 1.0 + t,
                'phase': 'launch',
                'joint_positions': [robot_state['joint_states'].get(f'joint{i}', {}).get('position', 0) for i in range(1, 4)],
                'end_effector_position': robot_state.get('end_effector', {}).get('position', [0, 0, 0]),
                'end_effector_velocity': robot_state.get('end_effector', {}).get('velocity', [0, 0, 0])
            }
            jump_data.append(data_point)
            
        # Phase 3: Flight and landing
        print(f"  Phase 3: Flight and landing...")
        for t in np.linspace(0, 3, 180):  # 3 second flight/landing
            # Maintain extended position during flight
            command = {'type': 'position', 'joint1': np.radians(60)}
            self.simulator.set_robot_command(self.robot_id, command)
            self.simulator.step_simulation()
            
            # Record data
            robot_state = self.simulator.get_robot_state(self.robot_id)
            data_point = {
                'time': 1.5 + t,
                'phase': 'flight_landing',
                'joint_positions': [robot_state['joint_states'].get(f'joint{i}', {}).get('position', 0) for i in range(1, 4)],
                'end_effector_position': robot_state.get('end_effector', {}).get('position', [0, 0, 0]),
                'end_effector_velocity': robot_state.get('end_effector', {}).get('velocity', [0, 0, 0])
            }
            jump_data.append(data_point)
            
        return jump_data
        
    def _analyze_jump_results(self, jump_results: Dict):
        """Analyze and display jump performance results."""
        
        print("\n📊 JUMP ANALYSIS RESULTS")
        print("=" * 50)
        
        for gravity_name, data in jump_results.items():
            print(f"\n{gravity_name} Gravity:")
            
            # Find maximum height
            heights = [point['end_effector_position'][2] for point in data]
            max_height = max(heights) - min(heights)  # Relative to starting position
            
            # Find maximum velocity
            velocities = [np.linalg.norm(point['end_effector_velocity']) for point in data]
            max_velocity = max(velocities)
            
            # Find launch phase data
            launch_data = [point for point in data if point['phase'] == 'launch']
            if launch_data:
                launch_velocity = np.linalg.norm(launch_data[-1]['end_effector_velocity'])
            else:
                launch_velocity = 0
                
            print(f"  - Max height achieved: {max_height:.3f} m")
            print(f"  - Max velocity: {max_velocity:.2f} m/s")
            print(f"  - Launch velocity: {launch_velocity:.2f} m/s")
            print(f"  - Flight time: ~{len([p for p in data if p['phase'] == 'flight_landing'])*self.simulator.params['time_step']:.2f} s")
        
        print("\n✓ Jump analysis complete")
        
    def create_replay_animation(self, data: List[Dict] = None, save_path: str = None) -> animation.FuncAnimation:
        """
        Create 2D animation replay of the fourbar linkage motion.
        
        This creates a beautiful 2D visualization showing:
        - Fourbar linkage mechanism animation
        - End effector trajectory trace
        - Joint angle plots
        - Velocity and acceleration graphs
        - Telemetry data overlay
        
        CUSTOMIZATION:
        -------------
        Add custom visualization elements:
        - Force/torque vector displays
        - Workspace boundary visualization
        - Multiple viewpoints (side, top, isometric)
        - Performance metrics overlay
        - Comparison between different scenarios
        """
        
        if data is None:
            data = self.demo_data
            
        if not data:
            print("⚠ No data available for animation")
            return None
            
        print(f"🎬 Creating replay animation with {len(data)} frames...")
        
        # Setup figure with subplots
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # Main linkage animation (large subplot)
        ax_main = fig.add_subplot(gs[0:2, 0:2])
        ax_main.set_title("Fourbar Linkage Animation", fontsize=14, fontweight='bold')
        ax_main.set_xlabel("X Position (m)")
        ax_main.set_ylabel("Y Position (m)")
        ax_main.grid(True, alpha=0.3)
        ax_main.set_aspect('equal')
        
        # Joint angles plot
        ax_joints = fig.add_subplot(gs[0, 2])
        ax_joints.set_title("Joint Angles", fontsize=12)
        ax_joints.set_xlabel("Time (s)")
        ax_joints.set_ylabel("Angle (deg)")
        ax_joints.grid(True, alpha=0.3)
        
        # End effector trajectory
        ax_traj = fig.add_subplot(gs[1, 2])
        ax_traj.set_title("End Effector Trajectory", fontsize=12)
        ax_traj.set_xlabel("X Position (m)")
        ax_traj.set_ylabel("Y Position (m)")
        ax_traj.grid(True, alpha=0.3)
        ax_traj.set_aspect('equal')
        
        # Velocity plot
        ax_vel = fig.add_subplot(gs[2, 0])
        ax_vel.set_title("End Effector Velocity", fontsize=12)
        ax_vel.set_xlabel("Time (s)")
        ax_vel.set_ylabel("Velocity (m/s)")
        ax_vel.grid(True, alpha=0.3)
        
        # Telemetry data
        ax_telemetry = fig.add_subplot(gs[2, 1:])
        ax_telemetry.set_title("System Telemetry", fontsize=12)
        ax_telemetry.axis('off')
        
        # Initialize animation elements
        # Linkage lines
        link_lines = []
        for i in range(4):  # 4 links in fourbar
            line, = ax_main.plot([], [], 'o-', linewidth=3, markersize=8, 
                                label=f'Link {i+1}')
            link_lines.append(line)
            
        # End effector trace
        ee_trace, = ax_main.plot([], [], 'r--', alpha=0.7, linewidth=2, 
                                label='End Effector Trace')
        
        # Joint angle lines
        joint_lines = []
        colors = ['red', 'green', 'blue']
        for i in range(3):
            line, = ax_joints.plot([], [], color=colors[i], linewidth=2, 
                                  label=f'Joint {i+1}')
            joint_lines.append(line)
        
        # Trajectory trace
        traj_line, = ax_traj.plot([], [], 'b-', linewidth=2, alpha=0.8)
        traj_current, = ax_traj.plot([], [], 'ro', markersize=8)
        
        # Velocity line
        vel_line, = ax_vel.plot([], [], 'purple', linewidth=2)
        
        # Telemetry text
        telemetry_text = ax_telemetry.text(0.05, 0.8, '', transform=ax_telemetry.transAxes,
                                         fontsize=10, verticalalignment='top',
                                         fontfamily='monospace')
        
        # Add legends
        ax_main.legend(loc='upper right')
        ax_joints.legend(loc='upper right')
        
        # Pre-compute kinematics for all frames
        print("  Computing kinematics for all frames...")
        frame_data = []
        
        for point in data:
            theta1 = point['joint_positions'][0]
            try:
                result = self.robot.kinematics.forward_kinematics(theta1)
                if result['valid']:
                    # Convert mm to meters
                    linkage_positions = [[pos[0]/1000, pos[1]/1000] for pos in result['joint_positions']]
                    ee_pos = [result['end_effector_position'][0]/1000, result['end_effector_position'][1]/1000]
                else:
                    # Fallback for invalid configurations
                    linkage_positions = [[0, 0], [0.1, 0], [0.2, 0.1], [0.3, 0]]
                    ee_pos = [0.35, 0.05]
            except:
                # Emergency fallback
                linkage_positions = [[0, 0], [0.1, 0], [0.2, 0.1], [0.3, 0]]
                ee_pos = [0.35, 0.05]
                
            frame_data.append({
                'time': point['time'],
                'joint_positions': point['joint_positions'],
                'linkage_positions': linkage_positions,
                'ee_position': ee_pos,
                'ee_velocity': point.get('end_effector_velocity', [0, 0, 0])
            })
        
        # Pre-compute plot data
        times = [frame['time'] for frame in frame_data]
        joint_angles = [[np.degrees(frame['joint_positions'][i]) for frame in frame_data] for i in range(3)]
        ee_positions = [[frame['ee_position'][i] for frame in frame_data] for i in range(2)]
        ee_velocities = [np.linalg.norm(frame['ee_velocity'][:2]) for frame in frame_data]
        
        # Set axis limits
        all_x = [pos[0] for frame in frame_data for pos in frame['linkage_positions']] + ee_positions[0]
        all_y = [pos[1] for frame in frame_data for pos in frame['linkage_positions']] + ee_positions[1]
        
        margin = 0.1
        ax_main.set_xlim(min(all_x) - margin, max(all_x) + margin)
        ax_main.set_ylim(min(all_y) - margin, max(all_y) + margin)
        
        ax_joints.set_xlim(0, max(times))
        ax_joints.set_ylim(min(min(angles) for angles in joint_angles) - 10,
                          max(max(angles) for angles in joint_angles) + 10)
        
        ax_traj.set_xlim(min(ee_positions[0]) - 0.05, max(ee_positions[0]) + 0.05)
        ax_traj.set_ylim(min(ee_positions[1]) - 0.05, max(ee_positions[1]) + 0.05)
        
        ax_vel.set_xlim(0, max(times))
        ax_vel.set_ylim(0, max(ee_velocities) * 1.1 if ee_velocities else 1)
        
        def animate(frame_idx):
            """Animation function for each frame."""
            if frame_idx >= len(frame_data):
                return link_lines + [ee_trace] + joint_lines + [traj_line, traj_current, vel_line, telemetry_text]
                
            frame = frame_data[frame_idx]
            current_time = frame['time']
            
            # Update linkage visualization
            positions = frame['linkage_positions']
            
            # Draw links as connected segments
            link_segments = [
                [positions[0], positions[1]],  # Crank
                [positions[1], positions[2]],  # Coupler  
                [positions[2], positions[3]],  # Rocker
                [positions[3], positions[0]]   # Ground
            ]
            
            colors = ['red', 'blue', 'green', 'black']
            for i, (line, segment) in enumerate(zip(link_lines, link_segments)):
                x_data = [segment[0][0], segment[1][0]]
                y_data = [segment[0][1], segment[1][1]]
                line.set_data(x_data, y_data)
                line.set_color(colors[i])
            
            # Update end effector trace
            trace_end = min(frame_idx + 1, len(ee_positions[0]))
            ee_trace.set_data(ee_positions[0][:trace_end], ee_positions[1][:trace_end])
            
            # Update joint angles
            for i, line in enumerate(joint_lines):
                trace_end = min(frame_idx + 1, len(times))
                line.set_data(times[:trace_end], joint_angles[i][:trace_end])
            
            # Update trajectory
            traj_line.set_data(ee_positions[0][:trace_end], ee_positions[1][:trace_end])
            traj_current.set_data([frame['ee_position'][0]], [frame['ee_position'][1]])
            
            # Update velocity
            vel_line.set_data(times[:trace_end], ee_velocities[:trace_end])
            
            # Update telemetry
            telemetry_info = f"""TIME: {current_time:.2f} s
            
JOINT ANGLES:
  θ₁: {np.degrees(frame['joint_positions'][0]):6.1f}°
  θ₂: {np.degrees(frame['joint_positions'][1]):6.1f}°  
  θ₃: {np.degrees(frame['joint_positions'][2]):6.1f}°
  
END EFFECTOR:
  X:  {frame['ee_position'][0]:6.3f} m
  Y:  {frame['ee_position'][1]:6.3f} m
  |V|: {np.linalg.norm(frame['ee_velocity'][:2]):6.3f} m/s
  
FRAME: {frame_idx+1:4d} / {len(frame_data)}"""
            
            telemetry_text.set_text(telemetry_info)
            
            return link_lines + [ee_trace] + joint_lines + [traj_line, traj_current, vel_line, telemetry_text]
        
        # Create animation
        print("  Creating animation object...")
        anim = animation.FuncAnimation(
            fig, animate, frames=len(frame_data),
            interval=50,  # 50ms between frames (20 FPS)
            blit=True, repeat=True
        )
        
        # Save animation if requested
        if save_path:
            print(f"  Saving animation to {save_path}...")
            try:
                anim.save(save_path, writer='pillow', fps=20)
                print(f"✓ Animation saved to {save_path}")
            except Exception as e:
                print(f"⚠ Could not save animation: {e}")
        
        print("✓ Animation created successfully!")
        return anim
        
    def export_telemetry_data(self, filename: str = None):
        """
        Export comprehensive telemetry data in multiple formats.
        
        Exports:
        - JSON for human readability and web integration
        - CSV for Excel/spreadsheet analysis  
        - NPZ for scientific computing (NumPy)
        - Summary statistics and analysis
        """
        
        if not self.demo_data:
            print("⚠ No data to export")
            return
            
        self._ensure_robot_initialized()
            
        if filename is None:
            timestamp = int(time.time())
            filename = f"pybullet_demo_telemetry_{timestamp}"
            
        output_dir = Path("demo_output")
        output_dir.mkdir(exist_ok=True)
        
        print(f"📊 Exporting telemetry data to {output_dir}/{filename}.*...")
        
        # Prepare data for export
        export_data = {
            'metadata': {
                'experiment_name': 'PyBullet Fourbar Demo',
                'robot_configuration': {
                    'link_lengths_mm': [
                        self.robot.kinematics.params.link1,
                        self.robot.kinematics.params.link2, 
                        self.robot.kinematics.params.link3,
                        self.robot.kinematics.params.link4
                    ],
                    'link_masses_kg': self.robot.params.link_masses,
                    'max_velocities_deg_s': self.robot.params.max_joint_velocities,
                    'max_torques_nm': self.robot.params.max_joint_torques
                },
                'simulation_parameters': self.simulator.params if self.simulator else {},
                'total_duration_s': max(point['time'] for point in self.demo_data),
                'total_samples': len(self.demo_data)
            },
            'timeseries_data': self.demo_data
        }
        
        # Export JSON
        json_path = output_dir / f"{filename}.json"
        with open(json_path, 'w') as f:
            json.dump(export_data, f, indent=2, default=str)
        print(f"  ✓ JSON: {json_path}")
        
        # Export CSV
        csv_path = output_dir / f"{filename}.csv"
        import csv
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Header
            header = ['time', 'joint1_pos', 'joint2_pos', 'joint3_pos',
                     'joint1_vel', 'joint2_vel', 'joint3_vel',  
                     'joint1_torque', 'joint2_torque', 'joint3_torque',
                     'ee_x', 'ee_y', 'ee_z', 'ee_vx', 'ee_vy', 'ee_vz']
            writer.writerow(header)
            
            # Data rows
            for point in self.demo_data:
                row = [
                    point['time'],
                    *point['joint_positions'],
                    *point['joint_velocities'], 
                    *point['joint_torques'],
                    *point['end_effector_position'],
                    *point['end_effector_velocity']
                ]
                writer.writerow(row)
        print(f"  ✓ CSV: {csv_path}")
        
        # Export NPZ (NumPy)
        npz_path = output_dir / f"{filename}.npz"
        arrays = {}
        for key in ['time', 'joint_positions', 'joint_velocities', 'joint_torques', 
                   'end_effector_position', 'end_effector_velocity']:
            if key == 'time':
                arrays[key] = np.array([point[key] for point in self.demo_data])
            else:
                arrays[key] = np.array([point[key] for point in self.demo_data])
        
        np.savez(npz_path, **arrays)
        print(f"  ✓ NPZ: {npz_path}")
        
        # Generate summary statistics
        summary_path = output_dir / f"{filename}_summary.txt"
        with open(summary_path, 'w') as f:
            f.write("PYBULLET FOURBAR DEMO - TELEMETRY SUMMARY\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Experiment Duration: {export_data['metadata']['total_duration_s']:.2f} seconds\n")
            f.write(f"Total Data Points: {export_data['metadata']['total_samples']}\n")
            f.write(f"Sampling Rate: {export_data['metadata']['total_samples']/export_data['metadata']['total_duration_s']:.1f} Hz\n\n")
            
            # Joint statistics
            f.write("JOINT ANGLE STATISTICS (degrees):\n")
            for i in range(3):
                angles = [np.degrees(point['joint_positions'][i]) for point in self.demo_data]
                f.write(f"  Joint {i+1}: min={min(angles):6.1f}°, max={max(angles):6.1f}°, "
                       f"mean={np.mean(angles):6.1f}°, std={np.std(angles):6.1f}°\n")
            
            f.write("\nEND EFFECTOR STATISTICS:\n")
            ee_x = [point['end_effector_position'][0] for point in self.demo_data]
            ee_y = [point['end_effector_position'][1] for point in self.demo_data]
            ee_speeds = [np.linalg.norm(point['end_effector_velocity'][:2]) for point in self.demo_data]
            
            f.write(f"  X Position: min={min(ee_x):6.3f}m, max={max(ee_x):6.3f}m, range={max(ee_x)-min(ee_x):6.3f}m\n")
            f.write(f"  Y Position: min={min(ee_y):6.3f}m, max={max(ee_y):6.3f}m, range={max(ee_y)-min(ee_y):6.3f}m\n")
            f.write(f"  Speed: min={min(ee_speeds):6.3f}m/s, max={max(ee_speeds):6.3f}m/s, mean={np.mean(ee_speeds):6.3f}m/s\n")
            
        print(f"  ✓ Summary: {summary_path}")
        
        print(f"✓ Telemetry export complete! Files saved to {output_dir}/")
        
    def cleanup(self):
        """Clean up resources and finalize demonstration."""
        
        print("🧹 Cleaning up demo resources...")
        
        # Stop data logging
        if self.data_logger:
            self.data_logger.stop_logging()
            print("  ✓ Data logging stopped")
        
        # Disconnect PyBullet
        if self.simulator:
            try:
                p.disconnect()  # Direct PyBullet disconnect
            except:
                pass
            print("  ✓ PyBullet disconnected")
        
        print("✓ Cleanup complete")


def main():
    """
    Main demonstration function.
    
    This runs a comprehensive demonstration of the PyBullet integration
    including interactive control, jumping robot testing, data logging,
    and animation replay generation.
    """
    
    print("🤖 POLARIS ML - PyBullet Fourbar Demonstration")
    print("=" * 60)
    
    # Create demo instance
    demo = PyBulletFourBarDemo()
    
    try:
        # Setup robot and simulation
        demo.setup_robot('demo')
        demo.setup_simulation(gui=True, physics_params={'gravity': -9.81})
        demo.setup_data_logging('pybullet_fourbar_demo')
        
        print("\n🎮 Starting demonstrations...")
        
        # Run interactive demo
        print("\n1. Interactive Control Demo")
        demo.run_interactive_demo(duration=30.0)  # 30 second interactive demo
        
        # Run jumping demo
        print("\n2. Jumping Robot Demo")
        jump_results = demo.run_jumping_demo()
        
        print("\n🎬 Creating visualizations...")
        
        # Create replay animation
        anim = demo.create_replay_animation(
            save_path="demo_output/fourbar_replay_animation.gif"
        )
        
        # Export telemetry
        demo.export_telemetry_data()
        
        print("\n✅ DEMONSTRATION COMPLETE!")
        print("\nGenerated files:")
        print("  - demo_output/fourbar_replay_animation.gif (2D animation)")
        print("  - demo_output/pybullet_demo_telemetry_*.* (data files)")
        print("  - data/ (comprehensive data logs)")
        
        # Show the animation
        if anim:
            print("\n🎬 Displaying animation (close window to continue)...")
            plt.show()
        
    except KeyboardInterrupt:
        print("\n⚠ Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Always cleanup
        demo.cleanup()


if __name__ == "__main__":
    main()
