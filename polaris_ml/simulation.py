"""
Simulation Interface Module
==========================

This module provides abstract interfaces and concrete implementations for different
robot simulation backends (PyBullet, Gazebo/ROS).

CUSTOMIZATION GUIDE:
-------------------

1. SIMULATION BACKENDS:
   - Add new simulators by inheriting from BaseSimulator
   - Implement required abstract methods
   - Add simulator-specific features

2. PHYSICS PARAMETERS:
   - Modify gravity, friction, collision properties
   - Add custom physics solvers
   - Include environmental effects

3. VISUALIZATION:
   - Custom rendering options
   - Real-time plotting
   - Data logging and analysis

4. INTEGRATION:
   - ROS message handling
   - External control interfaces
   - Multi-robot coordination
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any, Union
import time
from pathlib import Path

# Try importing simulation libraries
try:
    import pybullet as p
    import pybullet_data
    PYBULLET_AVAILABLE = True
except ImportError:
    PYBULLET_AVAILABLE = False
    # Create dummy module for type checking
    class DummyPyBullet:
        def __getattr__(self, name):
            raise ImportError(f"PyBullet not available. Install with: conda install -c conda-forge pybullet")
    
    p = DummyPyBullet()
    pybullet_data = DummyPyBullet()
    print("PyBullet not available. Install with: conda install -c conda-forge pybullet")

try:
    # ROS imports
    import rospy
    from geometry_msgs.msg import Twist, Pose, Vector3
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64
    ROS_AVAILABLE = True
except ImportError:
    ROS_AVAILABLE = False
    # Create dummy module for type checking
    class DummyROS:
        def __getattr__(self, name):
            raise ImportError("ROS not available. Install ROS packages for Gazebo integration")
    
    rospy = DummyROS()
    print("ROS not available. Install ROS packages for Gazebo integration")

from .robots import FourBarRobot


class BaseSimulator(ABC):
    """
    Abstract base class for robot simulators.
    
    This defines the common interface that all simulation backends must implement.
    
    CUSTOMIZATION:
    -------------
    When implementing a new simulator:
    1. Inherit from BaseSimulator
    2. Implement all abstract methods  
    3. Add simulator-specific initialization
    4. Handle coordinate system conversions
    """
    
    def __init__(self, simulation_params: Optional[Dict] = None):
        """
        Initialize base simulator.
        
        Parameters:
        -----------
        simulation_params : dict
            Simulator-specific parameters
            
        CUSTOMIZATION:
        -------------
        Add common initialization:
        - Logging setup
        - Performance monitoring
        - Safety checks
        """
        self.params = simulation_params or {}
        self.robots = {}  # Dictionary of loaded robots
        self.simulation_time = 0.0
        self.is_running = False
        self.step_count = 0
        
        # Performance tracking
        self.performance_stats = {
            'avg_step_time': 0.0,
            'max_step_time': 0.0,
            'total_steps': 0
        }
        
    @abstractmethod
    def initialize(self):
        """Initialize the simulation environment."""
        pass
        
    @abstractmethod
    def load_robot(self, robot: FourBarRobot, initial_pose: Optional[Dict] = None) -> str:
        """
        Load a robot into the simulation.
        
        Parameters:
        -----------
        robot : FourBarRobot
            Robot to load into simulation
        initial_pose : dict
            Initial position and orientation
            
        Returns:
        --------
        str : Robot identifier in simulation
        """
        pass
        
    @abstractmethod
    def step_simulation(self, dt: float = 0.001):
        """
        Advance simulation by one time step.
        
        Parameters:
        -----------
        dt : float
            Time step size [seconds]
        """
        pass
        
    @abstractmethod
    def get_robot_state(self, robot_id: str) -> Dict[str, Any]:
        """Get current state of robot in simulation."""
        pass
        
    @abstractmethod
    def set_robot_command(self, robot_id: str, command: Dict[str, Any]):
        """Send control command to robot in simulation."""
        pass
        
    @abstractmethod
    def close(self):
        """Clean up and close simulation."""
        pass
        
    def run_simulation(self, duration: float, dt: float = 0.001, 
                      real_time: bool = False):
        """
        Run simulation for specified duration.
        
        CUSTOMIZATION:
        -------------
        Add simulation loop customizations:
        - Data logging
        - Visualization updates  
        - Control callbacks
        - Performance monitoring
        """
        self.is_running = True
        steps = int(duration / dt)
        
        start_time = time.time()
        
        for step in range(steps):
            step_start = time.time()
            
            # Step simulation
            self.step_simulation(dt)
            self.simulation_time += dt
            self.step_count += 1
            
            # Performance tracking
            step_time = time.time() - step_start
            self._update_performance_stats(step_time)
            
            # Real-time simulation pacing
            if real_time:
                elapsed = time.time() - start_time
                target_time = step * dt
                if elapsed < target_time:
                    time.sleep(target_time - elapsed)
                    
            # Check for early termination
            if not self.is_running:
                break
                
        self.is_running = False
        
    def stop_simulation(self):
        """Stop the simulation loop."""
        self.is_running = False
        
    def _update_performance_stats(self, step_time: float):
        """Update performance statistics."""
        self.performance_stats['total_steps'] += 1
        
        # Update average
        n = self.performance_stats['total_steps']
        current_avg = self.performance_stats['avg_step_time']
        self.performance_stats['avg_step_time'] = ((n-1) * current_avg + step_time) / n
        
        # Update maximum
        if step_time > self.performance_stats['max_step_time']:
            self.performance_stats['max_step_time'] = step_time


class PyBulletSimulator(BaseSimulator):
    """
    PyBullet-based physics simulation.
    
    Provides high-fidelity physics simulation with collision detection,
    dynamics, and visualization.
    
    CUSTOMIZATION EXAMPLES:
    ----------------------
    # Basic setup
    sim = PyBulletSimulator()
    
    # Custom physics parameters
    sim = PyBulletSimulator({
        'gravity': -9.81,
        'time_step': 0.001,
        'solver_iterations': 50,
        'gui': True
    })
    
    # Headless mode for ML training
    sim = PyBulletSimulator({'gui': False, 'realtime': False})
    """
    
    def __init__(self, simulation_params: Optional[Dict] = None):
        """
        Initialize PyBullet simulator.
        
        CUSTOMIZATION:
        -------------
        simulation_params options:
        - 'gui': True/False for visualization
        - 'gravity': Gravity acceleration [m/s²]
        - 'time_step': Physics time step [s]  
        - 'solver_iterations': Constraint solver iterations
        - 'realtime': Real-time simulation flag
        """
        if not PYBULLET_AVAILABLE:
            raise ImportError("PyBullet not available. Install with: pip install pybullet")
            
        super().__init__(simulation_params)
        
        # Default parameters (CUSTOMIZE for your application)
        self.default_params = {
            'gui': True,                    # Show GUI
            'gravity': -9.81,               # Gravity [m/s²]  
            'time_step': 1/240,             # Physics timestep [s]
            'solver_iterations': 50,        # Solver iterations
            'realtime': False,              # Real-time simulation
            'plane_texture': True,          # Add ground plane
            'debug_lines': False            # Show debug visualization
        }
        
        # Merge with user parameters
        for key, default_value in self.default_params.items():
            if key not in self.params:
                self.params[key] = default_value
                
        self.physics_client = None
        self.robot_bodies = {}  # Maps robot_id to PyBullet body IDs
        self.ground_plane = None
        
    def initialize(self):
        """
        Initialize PyBullet physics simulation.
        
        CUSTOMIZATION:
        -------------
        Add custom initialization:
        - Load environment models
        - Set up cameras
        - Configure rendering
        - Add obstacles/workspace
        """
        # Connect to PyBullet
        if self.params['gui']:
            self.physics_client = p.connect(p.GUI)
            print("✓ PyBullet GUI started")
        else:
            self.physics_client = p.connect(p.DIRECT)
            print("✓ PyBullet headless mode started")
            
        # Set gravity
        p.setGravity(0, 0, self.params['gravity'])
        
        # Configure physics engine
        p.setPhysicsEngineParameter(
            fixedTimeStep=self.params['time_step'],
            numSolverIterations=self.params['solver_iterations']
        )
        
        # Set real-time simulation
        p.setRealTimeSimulation(self.params['realtime'])
        
        # Add ground plane
        if self.params['plane_texture']:
            p.setAdditionalSearchPath(pybullet_data.getDataPath())
            self.ground_plane = p.loadURDF("plane.urdf")
            
        # Configure camera (CUSTOMIZE for your viewpoint)
        if self.params['gui']:
            p.resetDebugVisualizerCamera(
                cameraDistance=1.5,      # Distance from target
                cameraYaw=45,            # Horizontal angle
                cameraPitch=-30,         # Vertical angle  
                cameraTargetPosition=[0, 0, 0]  # Look at origin
            )
            
        print("✓ PyBullet simulation initialized")
        
    def load_robot(self, robot: FourBarRobot, initial_pose: Optional[Dict] = None) -> str:
        """
        Load fourbar robot into PyBullet simulation.
        
        This creates the robot's URDF representation and loads it into physics simulation.
        
        Parameters:
        -----------
        robot : FourBarRobot
            Robot to load
        initial_pose : dict
            Initial position {'position': [x,y,z], 'orientation': [roll,pitch,yaw]}
            
        Returns:
        --------
        str : Robot identifier for simulation control
        
        CUSTOMIZATION:
        -------------
        1. URDF Generation:
           - Modify link geometries (boxes, cylinders, meshes)
           - Add visual/collision properties
           - Include joint specifications
           
        2. Material Properties:
           - Custom friction coefficients
           - Restitution (bounciness)
           - Contact parameters
           
        3. Actuator Models:
           - Motor dynamics
           - Gear ratios
           - Control limits
        """
        robot_id = f"fourbar_{len(self.robots)}"
        
        # Generate URDF for robot (CUSTOMIZE geometry here)
        urdf_content = self._generate_robot_urdf(robot)
        
        # Save temporary URDF file
        urdf_path = Path(f"/tmp/{robot_id}.urdf")
        with open(urdf_path, 'w') as f:
            f.write(urdf_content)
            
        # Set initial pose
        if initial_pose is None:
            initial_pose = {
                'position': [0, 0, 0.1],     # Slightly above ground
                'orientation': [0, 0, 0]     # No rotation
            }
            
        # Load robot into simulation
        start_pos = initial_pose['position']
        start_orientation = p.getQuaternionFromEuler(initial_pose['orientation'])
        
        robot_body_id = p.loadURDF(
            str(urdf_path),
            basePosition=start_pos,
            baseOrientation=start_orientation
        )
        
        # Store robot information
        self.robot_bodies[robot_id] = {
            'body_id': robot_body_id,
            'robot': robot,
            'joint_indices': self._get_joint_indices(robot_body_id),
            'initial_pose': initial_pose
        }
        
        self.robots[robot_id] = robot
        
        # Configure joint properties (CUSTOMIZE for your actuators)
        self._configure_robot_joints(robot_id)
        
        # Add constraint to close the fourbar loop
        self._add_fourbar_constraint(robot_id)
        
        print(f"✓ Robot '{robot.name}' loaded as '{robot_id}'")
        return robot_id
        
    def _generate_robot_urdf(self, robot: FourBarRobot) -> str:
        """
        Generate URDF description for fourbar robot.
        
        MATHEMATICAL REPRESENTATION:
        ----------------------------
        URDF (Unified Robot Description Format) defines:
        - Links: Physical bodies with mass, inertia, geometry
        - Joints: Connections between links with motion constraints
        - Materials: Visual and collision properties
        
        CUSTOMIZATION:
        -------------
        1. Link Geometry:
           - Change from boxes to cylinders: <cylinder radius="R" length="L"/>
           - Use mesh files: <mesh filename="robot_link.dae"/>
           - Add complex shapes: <convex_hull points="..."/>
           
        2. Visual Properties:
           - Colors: <color rgba="r g b a"/>
           - Textures: <texture filename="texture.png"/>
           - Transparency: <material name="transparent"/>
           
        3. Physics Properties:
           - Mass distribution: <inertial><mass value="m"/><inertia ixx="..."/>
           - Collision shapes: Different from visual for performance
           - Contact parameters: <contact><...>
        """
        urdf_template = '''<?xml version="1.0"?>
<robot name="fourbar_robot">
    
    <!-- Materials (CUSTOMIZE colors and properties) -->
    <material name="crank_material">
        <color rgba="1.0 0.2 0.2 1.0"/>  <!-- Red for crank -->
    </material>
    <material name="coupler_material">
        <color rgba="0.2 0.2 1.0 1.0"/>  <!-- Blue for coupler -->
    </material>
    <material name="rocker_material">
        <color rgba="0.2 1.0 0.2 1.0"/>  <!-- Green for rocker -->
    </material>
    <material name="ground_material">
        <color rgba="0.5 0.5 0.5 1.0"/>  <!-- Gray for ground -->
    </material>
    
    <!-- Base link (ground link) -->
    <link name="base_link">
        <visual>
            <geometry>
                <box size="{ground_length:.3f} 0.02 0.01"/>
            </geometry>
            <material name="ground_material"/>
        </visual>
        <collision>
            <geometry>
                <box size="{ground_length:.3f} 0.02 0.01"/>
            </geometry>
        </collision>
        <inertial>
            <mass value="0.1"/>
            <inertia ixx="0.001" iyy="0.001" izz="0.001" ixy="0" ixz="0" iyz="0"/>
        </inertial>
    </link>
    
    <!-- Link 1 (Crank) -->
    <link name="link1">
        <visual>
            <geometry>
                <box size="{link1_length:.3f} 0.02 0.01"/>
            </geometry>
            <origin xyz="{link1_center:.3f} 0 0"/>
            <material name="crank_material"/>
        </visual>
        <collision>
            <geometry>
                <box size="{link1_length:.3f} 0.02 0.01"/>
            </geometry>
            <origin xyz="{link1_center:.3f} 0 0"/>
        </collision>
        <inertial>
            <mass value="{link1_mass:.3f}"/>
            <origin xyz="{link1_center:.3f} 0 0"/>
            <inertia ixx="{link1_ixx:.6f}" iyy="{link1_iyy:.6f}" izz="{link1_izz:.6f}" 
                     ixy="0" ixz="0" iyz="0"/>
        </inertial>
    </link>
    
    <!-- Link 2 (Coupler) -->
    <link name="link2">
        <visual>
            <geometry>
                <box size="{link2_length:.3f} 0.02 0.01"/>
            </geometry>
            <origin xyz="{link2_center:.3f} 0 0"/>
            <material name="coupler_material"/>
        </visual>
        <collision>
            <geometry>
                <box size="{link2_length:.3f} 0.02 0.01"/>
            </geometry>
            <origin xyz="{link2_center:.3f} 0 0"/>
        </collision>
        <inertial>
            <mass value="{link2_mass:.3f}"/>
            <origin xyz="{link2_center:.3f} 0 0"/>
            <inertia ixx="{link2_ixx:.6f}" iyy="{link2_iyy:.6f}" izz="{link2_izz:.6f}" 
                     ixy="0" ixz="0" iyz="0"/>
        </inertial>
    </link>
    
    <!-- Link 3 (Rocker) -->
    <link name="link3">
        <visual>
            <geometry>
                <box size="{link3_length:.3f} 0.02 0.01"/>
            </geometry>
            <origin xyz="{link3_center:.3f} 0 0"/>
            <material name="rocker_material"/>
        </visual>
        <collision>
            <geometry>
                <box size="{link3_length:.3f} 0.02 0.01"/>
            </geometry>
            <origin xyz="{link3_center:.3f} 0 0"/>
        </collision>
        <inertial>
            <mass value="{link3_mass:.3f}"/>
            <origin xyz="{link3_center:.3f} 0 0"/>
            <inertia ixx="{link3_ixx:.6f}" iyy="{link3_iyy:.6f}" izz="{link3_izz:.6f}" 
                     ixy="0" ixz="0" iyz="0"/>
        </inertial>
    </link>
    
    <!-- End effector link -->
    <link name="end_effector">
        <visual>
            <geometry>
                <sphere radius="0.01"/>
            </geometry>
            <material name="crank_material"/>
        </visual>
        <collision>
            <geometry>
                <sphere radius="0.01"/>
            </geometry>
        </collision>
        <inertial>
            <mass value="{ee_mass:.3f}"/>
            <inertia ixx="0.0001" iyy="0.0001" izz="0.0001" ixy="0" ixz="0" iyz="0"/>
        </inertial>
    </link>
    
    <!-- Joints (CUSTOMIZE joint types and limits) -->
    
    <!-- Joint 1: Base to Crank (Actuated revolute joint) -->
    <joint name="joint1" type="revolute">
        <parent link="base_link"/>
        <child link="link1"/>
        <origin xyz="0 0 0" rpy="0 0 0"/>
        <axis xyz="0 0 1"/>
        <limit lower="-3.14159" upper="3.14159" effort="{max_torque1:.1f}" velocity="{max_vel1:.1f}"/>
        <dynamics damping="{joint_damping:.3f}" friction="{joint_friction:.3f}"/>
    </joint>
    
    <!-- Joint 2: Crank to Coupler (Passive revolute joint) -->
    <joint name="joint2" type="revolute">
        <parent link="link1"/>
        <child link="link2"/>
        <origin xyz="{link1_length:.3f} 0 0" rpy="0 0 0"/>
        <axis xyz="0 0 1"/>
        <limit lower="-3.14159" upper="3.14159" effort="0" velocity="10"/>
        <dynamics damping="{joint_damping:.3f}" friction="{joint_friction:.3f}"/>
    </joint>
    
    <!-- Joint 3: Coupler to Rocker (Passive revolute joint) -->
    <joint name="joint3" type="revolute">
        <parent link="link2"/>
        <child link="link3"/>
        <origin xyz="{link2_length:.3f} 0 0" rpy="0 0 0"/>
        <axis xyz="0 0 1"/>
        <limit lower="-3.14159" upper="3.14159" effort="0" velocity="10"/>
        <dynamics damping="{joint_damping:.3f}" friction="{joint_friction:.3f}"/>
    </joint>
    
    <!-- Note: Joint 4 (rocker to base) is closed via constraint, not URDF joint -->
    
    <!-- End effector joint -->
    <joint name="ee_joint" type="fixed">
        <parent link="link2"/>
        <child link="end_effector"/>
        <origin xyz="{ee_offset:.3f} {ee_lateral:.3f} 0" rpy="0 0 0"/>
    </joint>
    
</robot>'''
        
        # Extract robot parameters
        params = robot.kinematics.params
        props = robot.link_properties
        robot_params = robot.params
        
        # Convert dimensions to meters
        link_lengths = [
            params.link1 / 1000,  # Convert mm to m
            params.link2 / 1000,
            params.link3 / 1000,
            params.link4 / 1000
        ]
        
        # Calculate link centers (for geometry placement)
        link_centers = [length / 2 for length in link_lengths]
        
        # Format URDF with robot parameters
        urdf_content = urdf_template.format(
            # Link dimensions
            ground_length=link_lengths[3],
            link1_length=link_lengths[0],
            link2_length=link_lengths[1], 
            link3_length=link_lengths[2],
            
            # Link centers
            link1_center=link_centers[0],
            link2_center=link_centers[1],
            link3_center=link_centers[2],
            
            # Masses (CUSTOMIZE: Use robot.link_properties for actual values)
            link1_mass=props[0]['mass'] if len(props) > 0 else 0.5,
            link2_mass=props[1]['mass'] if len(props) > 1 else 1.0,
            link3_mass=props[2]['mass'] if len(props) > 2 else 0.7,
            ee_mass=robot_params.end_effector_mass,
            
            # Inertias (CUSTOMIZE: Calculate from geometry)
            link1_ixx=props[0]['I_joint'] if len(props) > 0 else 0.001,
            link1_iyy=props[0]['I_joint'] if len(props) > 0 else 0.001,
            link1_izz=0.001,
            link2_ixx=props[1]['I_joint'] if len(props) > 1 else 0.002,
            link2_iyy=props[1]['I_joint'] if len(props) > 1 else 0.002,
            link2_izz=0.001,
            link3_ixx=props[2]['I_joint'] if len(props) > 2 else 0.0015,
            link3_iyy=props[2]['I_joint'] if len(props) > 2 else 0.0015,
            link3_izz=0.001,
            
            # Joint parameters
            max_torque1=robot_params.max_joint_torques[0],
            max_vel1=np.radians(robot_params.max_joint_velocities[0]),
            joint_damping=robot_params.joint_friction[0] * 0.1,  # CUSTOMIZE
            joint_friction=robot_params.joint_friction[0],
            
            # End effector
            ee_offset=robot_params.end_effector_offset / 1000,  # Convert to m
            ee_lateral=0.0  # CUSTOMIZE: Lateral offset
        )
        
        return urdf_content
        
    def _get_joint_indices(self, body_id: int) -> Dict[str, int]:
        """Get PyBullet joint indices for the robot."""
        joint_indices = {}
        
        for i in range(p.getNumJoints(body_id)):
            joint_info = p.getJointInfo(body_id, i)
            joint_name = joint_info[1].decode('utf-8')
            joint_indices[joint_name] = i
            
        return joint_indices
        
    def _configure_robot_joints(self, robot_id: str):
        """
        Configure joint properties for simulation.
        
        CUSTOMIZATION:
        -------------
        Add joint-specific configurations:
        - PID control parameters
        - Force/torque limits  
        - Joint damping/friction
        - Position/velocity control modes
        """
        robot_info = self.robot_bodies[robot_id]
        body_id = robot_info['body_id']
        robot = robot_info['robot']
        
        # Enable force/torque sensors (CUSTOMIZE which joints)
        joint_indices = robot_info['joint_indices']
        
        if 'joint1' in joint_indices:
            # Configure actuated joint (joint1)
            joint_idx = joint_indices['joint1']
            
            # Set control mode to velocity control initially
            p.setJointMotorControl2(
                body_id,
                joint_idx,
                p.VELOCITY_CONTROL,
                targetVelocity=0,
                force=robot.params.max_joint_torques[0]
            )
            
            # Enable force/torque sensing
            p.enableJointForceTorqueSensor(body_id, joint_idx, True)
            
        # Configure passive joints (let physics handle them)
        for joint_name in ['joint2', 'joint3', 'joint4']:
            if joint_name in joint_indices:
                joint_idx = joint_indices[joint_name]
                
                # Disable motor to allow free motion
                p.setJointMotorControl2(
                    body_id,
                    joint_idx,
                    p.VELOCITY_CONTROL,
                    targetVelocity=0,
                    force=0  # No active control
                )
        
    def step_simulation(self, dt: float = 0.001):
        """
        Step PyBullet physics simulation.
        
        CUSTOMIZATION:
        -------------
        Add simulation step customizations:
        - Data collection
        - State monitoring
        - Control updates
        - Visualization updates
        """
        p.stepSimulation()
        
        # Update simulation time
        self.simulation_time += dt
        
        # CUSTOMIZATION: Add data logging, control updates, etc.
        if self.params['debug_lines']:
            self._draw_debug_info()
            
    def _draw_debug_info(self):
        """Draw debug visualization lines and text."""
        # CUSTOMIZE: Add robot state visualization
        for robot_id, robot_info in self.robot_bodies.items():
            body_id = robot_info['body_id']
            
            # Draw joint axes
            for joint_idx in range(p.getNumJoints(body_id)):
                joint_info = p.getJointInfo(body_id, joint_idx)
                if joint_info[2] == p.JOINT_REVOLUTE:  # Revolute joint
                    # Get joint position
                    link_state = p.getLinkState(body_id, joint_idx)
                    pos = link_state[0]
                    
                    # Draw axis line
                    axis_end = [pos[0], pos[1], pos[2] + 0.05]
                    p.addUserDebugLine(pos, axis_end, [1, 0, 0], 2, 0.1)
    
    def get_robot_state(self, robot_id: str) -> Dict[str, Any]:
        """
        Get current robot state from PyBullet simulation.
        
        Returns:
        --------
        dict : Robot state including positions, velocities, forces
        
        CUSTOMIZATION:
        -------------
        Add additional state information:
        - Contact forces
        - Link velocities
        - Sensor readings
        - Custom state variables
        """
        if robot_id not in self.robot_bodies:
            raise ValueError(f"Robot '{robot_id}' not found in simulation")
            
        robot_info = self.robot_bodies[robot_id]
        body_id = robot_info['body_id']
        joint_indices = robot_info['joint_indices']
        
        # Get joint states
        joint_states = {}
        
        for joint_name, joint_idx in joint_indices.items():
            joint_state = p.getJointState(body_id, joint_idx)
            
            joint_states[joint_name] = {
                'position': joint_state[0],      # radians
                'velocity': joint_state[1],      # rad/s
                'reaction_force': joint_state[2], # Force/torque
                'applied_torque': joint_state[3]  # Applied motor torque
            }
        
        # Get base link state
        base_pos, base_orn = p.getBasePositionAndOrientation(body_id)
        base_vel, base_ang_vel = p.getBaseVelocity(body_id)
        
        # Get end effector state
        ee_state = None
        if 'ee_joint' in joint_indices:
            ee_link_idx = joint_indices['ee_joint']  
            ee_link_state = p.getLinkState(body_id, ee_link_idx, computeLinkVelocity=1)
            
            ee_state = {
                'position': ee_link_state[0],
                'orientation': ee_link_state[1], 
                'velocity': ee_link_state[6],
                'angular_velocity': ee_link_state[7]
            }
        
        return {
            'simulation_time': self.simulation_time,
            'base_pose': {'position': base_pos, 'orientation': base_orn},
            'base_velocity': {'linear': base_vel, 'angular': base_ang_vel},
            'joint_states': joint_states,
            'end_effector': ee_state,
            'robot_id': robot_id
        }
        
    def set_robot_command(self, robot_id: str, command: Dict[str, Any]):
        """
        Send control command to robot in PyBullet.
        
        Parameters:
        -----------
        robot_id : str
            Robot identifier
        command : dict
            Control command with format:
            {
                'type': 'position'/'velocity'/'torque',
                'joint1': value,
                'joint2': value,  # Optional for passive joints
                ...
            }
            
        CUSTOMIZATION:
        -------------
        Add different control modes:
        - Trajectory following
        - Impedance control
        - Force control
        - Hybrid position/force control
        """
        if robot_id not in self.robot_bodies:
            raise ValueError(f"Robot '{robot_id}' not found in simulation")
            
        robot_info = self.robot_bodies[robot_id]
        body_id = robot_info['body_id']
        joint_indices = robot_info['joint_indices']
        robot = robot_info['robot']
        
        command_type = command.get('type', 'position')
        
        if command_type == 'position':
            self._execute_position_command(robot_id, command)
        elif command_type == 'velocity':
            self._execute_velocity_command(robot_id, command)
        elif command_type == 'torque':
            self._execute_torque_command(robot_id, command)
        else:
            raise ValueError(f"Unknown command type: {command_type}")
            
    def _execute_position_command(self, robot_id: str, command: Dict[str, Any]):
        """Execute position control command."""
        robot_info = self.robot_bodies[robot_id]
        body_id = robot_info['body_id']
        joint_indices = robot_info['joint_indices']
        
        # Control joint1 (actuated joint)
        if 'joint1' in command and 'joint1' in joint_indices:
            target_position = command['joint1']  # radians
            joint_idx = joint_indices['joint1']
            
            p.setJointMotorControl2(
                body_id,
                joint_idx,
                p.POSITION_CONTROL,
                targetPosition=target_position,
                force=robot_info['robot'].params.max_joint_torques[0]
            )
            
    def _execute_velocity_command(self, robot_id: str, command: Dict[str, Any]):
        """Execute velocity control command.""" 
        robot_info = self.robot_bodies[robot_id]
        body_id = robot_info['body_id']
        joint_indices = robot_info['joint_indices']
        
        if 'joint1' in command and 'joint1' in joint_indices:
            target_velocity = command['joint1']  # rad/s
            joint_idx = joint_indices['joint1']
            
            p.setJointMotorControl2(
                body_id,
                joint_idx,
                p.VELOCITY_CONTROL,
                targetVelocity=target_velocity,
                force=robot_info['robot'].params.max_joint_torques[0]
            )
            
    def _execute_torque_command(self, robot_id: str, command: Dict[str, Any]):
        """Execute torque control command."""
        robot_info = self.robot_bodies[robot_id]
        body_id = robot_info['body_id']
        joint_indices = robot_info['joint_indices']
        
        if 'joint1' in command and 'joint1' in joint_indices:
            target_torque = command['joint1']  # Nm
            joint_idx = joint_indices['joint1']
            
            p.setJointMotorControl2(
                body_id,
                joint_idx,
                p.TORQUE_CONTROL,
                force=target_torque
            )
            
    def close(self):
        """Clean up PyBullet simulation."""
        if self.physics_client is not None:
            p.disconnect()
            self.physics_client = None
            print("✓ PyBullet simulation closed")
    
    def _add_fourbar_constraint(self, robot_id: str):
        """
        Add constraint to close the fourbar linkage loop.
        
        MATHEMATICAL FOUNDATION:
        -----------------------
        Since URDF can't handle kinematic loops directly, we use a PyBullet 
        constraint to maintain the fourbar closure condition:
        
        The constraint ensures that the end of link3 (rocker) stays connected
        to the base at the correct position, effectively closing the loop.
        
        CUSTOMIZATION:
        -------------
        Constraint types:
        - POINT_TO_POINT: Pin connection
        - GEAR: Gear coupling
        - SLIDER: Prismatic constraint
        """
        robot_info = self.robot_bodies[robot_id]
        body_id = robot_info['body_id']
        robot = robot_info['robot']
        joint_indices = robot_info['joint_indices']
        
        # Get the link3 index (rocker)
        if 'joint3' in joint_indices:
            link3_idx = joint_indices['joint3']  # This is the joint connecting to link3
            
            # Get robot parameters
            params = robot.kinematics.params
            link3_length = params.link3 / 1000  # Convert mm to m
            
            # Create point-to-point constraint from end of link3 to base
            # The constraint connects the end of link3 back to the base
            constraint_id = p.createConstraint(
                parentBodyUniqueId=body_id,
                parentLinkIndex=link3_idx,  # Link3 (rocker)
                childBodyUniqueId=body_id, 
                childLinkIndex=-1,  # Base link
                jointType=p.JOINT_POINT2POINT,
                jointAxis=[0, 0, 0],
                parentFramePosition=[link3_length, 0, 0],  # End of link3
                childFramePosition=[params.link4 / 1000, 0, 0],  # Ground link position
                parentFrameOrientation=[0, 0, 0, 1],
                childFrameOrientation=[0, 0, 0, 1]
            )
            
            # Store constraint ID for later reference
            robot_info['fourbar_constraint'] = constraint_id
            
            print(f"✓ Fourbar constraint added for robot '{robot_id}'")


# CUSTOMIZATION: Gazebo/ROS Simulator Implementation
class GazeboSimulator(BaseSimulator):
    """
    Gazebo simulation with ROS integration.
    
    This simulator interfaces with Gazebo through ROS topics and services
    for high-fidelity simulation with sensor models.
    
    NOTE: Requires ROS installation and Gazebo setup.
    
    CUSTOMIZATION:
    -------------
    - Add custom sensor models
    - Implement world loading
    - Add multi-robot coordination
    - Include advanced physics plugins
    """
    
    def __init__(self, simulation_params: Optional[Dict] = None):
        if not ROS_AVAILABLE:
            raise ImportError("ROS not available for Gazebo integration")
            
        super().__init__(simulation_params)
        
        # ROS interface setup
        self.node_name = "fourbar_robot_sim"
        self.publishers = {}
        self.subscribers = {}
        
        # Default parameters
        self.default_params = {
            'world_file': 'empty.world',
            'robot_namespace': '/fourbar_robot',
            'use_sim_time': True,
            'paused': False,
            'gui': True
        }
        
        for key, default_value in self.default_params.items():
            if key not in self.params:
                self.params[key] = default_value
                
    def initialize(self):
        """Initialize ROS node and Gazebo connection."""
        # Initialize ROS node
        rospy.init_node(self.node_name, anonymous=True)
        
        # Set simulation time usage
        if self.params['use_sim_time']:
            rospy.set_param('/use_sim_time', True)
            
        print("✓ Gazebo/ROS simulator initialized")
        
    def load_robot(self, robot: FourBarRobot, initial_pose: Optional[Dict] = None) -> str:
        """Load robot into Gazebo simulation."""
        # Implementation would involve:
        # 1. Generate robot URDF/SDF
        # 2. Spawn robot in Gazebo
        # 3. Set up ROS topics for control
        # 4. Configure joint controllers
        
        robot_id = f"fourbar_{len(self.robots)}"
        
        # CUSTOMIZE: Implement Gazebo robot spawning
        print(f"✓ Robot loaded in Gazebo as '{robot_id}'")
        return robot_id
        
    def step_simulation(self, dt: float = 0.001):
        """Step Gazebo simulation (handled by Gazebo internally)."""
        # Gazebo handles simulation stepping
        # This method would handle ROS message processing
        pass
        
    def get_robot_state(self, robot_id: str) -> Dict[str, Any]:
        """Get robot state from ROS topics."""
        # CUSTOMIZE: Implement ROS topic subscription for state
        return {}
        
    def set_robot_command(self, robot_id: str, command: Dict[str, Any]):
        """Send command via ROS topics."""
        # CUSTOMIZE: Implement ROS publishing for commands
        pass
        
    def close(self):
        """Shutdown ROS node."""
        rospy.signal_shutdown("Simulation finished")
        print("✓ Gazebo/ROS simulation closed")


# CUSTOMIZATION EXAMPLE: Custom simulation environment
class TrajectoryTrackingSimulator(PyBulletSimulator):
    """
    Specialized simulator for trajectory tracking experiments.
    
    This demonstrates how to extend the base simulator for specific
    research applications.
    """
    
    def __init__(self, trajectory_params: Optional[Dict] = None):
        """
        Initialize trajectory tracking simulator.
        
        Parameters:
        -----------
        trajectory_params : dict
            Trajectory definition and tracking parameters
        """
        super().__init__()
        
        self.trajectory_params = trajectory_params or {
            'trajectory_type': 'circle',
            'radius': 0.15,          # m
            'period': 5.0,           # seconds
            'center': [0.2, 0.0]     # m
        }
        
        self.trajectory_data = []
        self.tracking_errors = []
        
    def generate_reference_trajectory(self, duration: float, dt: float) -> List[Tuple[float, float]]:
        """
        Generate reference trajectory for tracking.
        
        CUSTOMIZATION:
        -------------
        Add different trajectory types:
        - Figure-8 patterns
        - Polynomial paths
        - User-defined waypoints
        - Optimal trajectories
        """
        times = np.arange(0, duration, dt)
        trajectory = []
        
        if self.trajectory_params['trajectory_type'] == 'circle':
            radius = self.trajectory_params['radius']
            period = self.trajectory_params['period']
            center = self.trajectory_params['center']
            
            for t in times:
                angle = 2 * np.pi * t / period
                x = center[0] + radius * np.cos(angle)
                y = center[1] + radius * np.sin(angle)
                trajectory.append((x, y))
                
        return trajectory
        
    def run_tracking_experiment(self, robot_id: str, duration: float, 
                               controller_params: Optional[Dict] = None):
        """
        Run trajectory tracking experiment.
        
        CUSTOMIZATION:
        -------------
        Add different controllers:
        - PID control
        - Model predictive control
        - Learning-based controllers
        - Adaptive control
        """
        dt = self.params['time_step']
        trajectory = self.generate_reference_trajectory(duration, dt)
        robot_info = self.robot_bodies[robot_id]
        robot = robot_info['robot']
        
        # Simple tracking controller (CUSTOMIZE)
        kp = controller_params.get('kp', 10.0) if controller_params else 10.0
        
        for i, target_pos in enumerate(trajectory):
            # Get current robot state
            state = self.get_robot_state(robot_id)
            
            if state['end_effector']:
                current_pos = state['end_effector']['position'][:2]  # x, y only
                
                # Calculate tracking error
                error = np.array(target_pos) - np.array(current_pos)
                error_magnitude = np.linalg.norm(error)
                
                # Simple inverse kinematics control
                try:
                    theta1_solutions = robot.kinematics.inverse_kinematics(target_pos)
                    if theta1_solutions:
                        target_theta1 = np.radians(theta1_solutions[0])
                        
                        # Send position command
                        self.set_robot_command(robot_id, {
                            'type': 'position',
                            'joint1': target_theta1
                        })
                        
                except ValueError:
                    pass  # Target unreachable
                    
                # Log data
                self.trajectory_data.append({
                    'time': i * dt,
                    'target': target_pos,
                    'actual': current_pos,
                    'error': error_magnitude
                })
                
            # Step simulation
            self.step_simulation(dt)
            
        print(f"✓ Tracking experiment completed. Average error: {np.mean([d['error'] for d in self.trajectory_data]):.4f} m")
