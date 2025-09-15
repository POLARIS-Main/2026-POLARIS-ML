"""
Robot Definition Module
======================

This module defines the FourBarRobot class that combines kinematics with physical properties
and provides interfaces for simulation backends.

CUSTOMIZATION GUIDE:
-------------------

1. PHYSICAL PROPERTIES:
   - Modify mass, inertia, material properties in RobotParameters
   - Add custom link geometries and collision shapes
   - Include actuator specifications (motors, sensors)

2. ROBOT CONFIGURATION:
   - Change robot mounting and orientation
   - Add multiple linkage systems
   - Include additional degrees of freedom

3. SIMULATION INTERFACES:
   - Implement custom control interfaces
   - Add sensor models (encoders, force sensors)
   - Include actuator dynamics (motor models)

4. CONTROL SYSTEMS:
   - Add PID controllers for position/velocity control
   - Implement trajectory following
   - Include feedforward/feedback control
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from .kinematics import FourBarKinematics, LinkageParameters


@dataclass
class RobotParameters:
    """
    Physical and geometric parameters for the fourbar robot.
    
    CUSTOMIZATION EXAMPLES:
    ----------------------
    # Lightweight robot for fast motion
    params = RobotParameters(
        link_masses=[0.1, 0.2, 0.15, 0.0],  # kg
        link_densities=[2700, 2700, 2700, 0],  # Aluminum
        max_joint_velocities=[360, 180, 180]   # deg/s
    )
    
    # Heavy-duty industrial robot  
    params = RobotParameters(
        link_masses=[2.0, 5.0, 3.0, 0.0],     # kg
        link_densities=[7800, 7800, 7800, 0], # Steel
        max_joint_torques=[100, 200, 150]     # Nm
    )
    """
    # Link physical properties
    link_masses: List[float] = field(default_factory=lambda: [0.5, 1.0, 0.7, 0.0])  # kg (ground link has 0 mass)
    link_densities: List[float] = field(default_factory=lambda: [2700, 2700, 2700, 0])  # kg/m³ (aluminum)
    link_cross_sections: List[Tuple[float, float]] = field(default_factory=lambda: [(0.02, 0.01)] * 4)  # m (width, height)
    
    # Joint specifications  
    max_joint_velocities: List[float] = field(default_factory=lambda: [180, 90, 90])  # deg/s
    max_joint_torques: List[float] = field(default_factory=lambda: [50, 100, 75])    # Nm
    joint_friction: List[float] = field(default_factory=lambda: [0.1, 0.1, 0.1])    # Friction coefficients
    
    # Actuator properties (CUSTOMIZE for your motors)
    motor_gear_ratios: List[float] = field(default_factory=lambda: [100, 1, 1])     # Only crank is actuated typically
    motor_max_speeds: List[float] = field(default_factory=lambda: [3000, 0, 0])     # RPM
    motor_max_torques: List[float] = field(default_factory=lambda: [5.0, 0, 0])     # Nm
    
    # End effector properties
    end_effector_mass: float = 0.2  # kg
    end_effector_offset: float = 50.0  # mm from coupler link
    end_effector_orientation: float = 0.0  # degrees relative to coupler
    
    # Material properties for simulation
    restitution: float = 0.3  # Bounce coefficient
    static_friction: float = 0.7
    dynamic_friction: float = 0.5


class FourBarRobot:
    """
    Complete fourbar robot with kinematics, dynamics, and simulation interfaces.
    
    This class combines the kinematic model with physical properties and provides
    standardized interfaces for different simulation backends.
    
    USAGE EXAMPLES:
    --------------
    # Basic robot setup
    robot = FourBarRobot()
    
    # Custom configuration
    kinematics_params = LinkageParameters(link1=75, link2=150, link3=100, link4=175)
    robot_params = RobotParameters(link_masses=[0.3, 0.8, 0.5, 0.0])
    robot = FourBarRobot(kinematics_params, robot_params)
    
    # Calculate robot state
    state = robot.get_robot_state(theta1=45.0, theta1_dot=30.0)
    """
    
    def __init__(self, 
                 kinematics_params: Optional[LinkageParameters] = None,
                 robot_params: Optional[RobotParameters] = None,
                 name: str = "FourBarRobot"):
        """
        Initialize fourbar robot with kinematic and dynamic properties.
        
        Parameters:
        -----------
        kinematics_params : LinkageParameters
            Geometric parameters for the linkage
        robot_params : RobotParameters  
            Physical parameters for simulation
        name : str
            Robot identifier for multi-robot systems
            
        CUSTOMIZATION:
        -------------
        1. Add custom validation:
           - Check physical property consistency
           - Validate actuator specifications
           
        2. Initialize additional subsystems:
           - Sensor models
           - Control systems
           - Safety monitors
        """
        self.name = name
        self.kinematics = FourBarKinematics(kinematics_params)
        self.params = robot_params or RobotParameters()
        
        # Initialize robot state
        self.reset_state()
        
        # Calculate derived properties
        self._calculate_inertia_properties()
        self._setup_control_interfaces()
        
        # Validate robot configuration
        self._validate_robot_configuration()
        
    def reset_state(self):
        """
        Reset robot to initial state.
        
        CUSTOMIZATION:
        -------------
        Modify initial conditions:
        - Default joint angles
        - Initial velocities  
        - Home position definition
        """
        self.current_state = {
            'joint_angles': [0.0, 0.0, 0.0],      # degrees [theta1, theta2, theta3]
            'joint_velocities': [0.0, 0.0, 0.0],  # deg/s
            'joint_accelerations': [0.0, 0.0, 0.0], # deg/s²
            'joint_torques': [0.0, 0.0, 0.0],     # Nm
            'end_effector_pos': np.array([0.0, 0.0]), # mm
            'end_effector_vel': np.array([0.0, 0.0]), # mm/s
            'timestamp': 0.0                        # seconds
        }
        
    def _calculate_inertia_properties(self):
        """
        Calculate mass and inertia properties for each link.
        
        MATHEMATICAL FORMULATION:
        ------------------------
        For rectangular cross-section links:
        - Mass = density × volume = ρ × length × width × height
        - Moment of inertia = (1/12) × mass × (width² + height²) for rotation about center
        - Parallel axis theorem for rotation about joint
        
        CUSTOMIZATION:
        -------------
        1. Different cross-sections:
           - Circular: I = (1/4) × mass × radius²
           - I-beam: Custom calculation
           - Complex geometries: Use CAD data
           
        2. Add point masses:
           - Motors, sensors, payload
           - Off-center mass distributions
        """
        self.link_properties = []
        
        for i, (mass, (width, height)) in enumerate(zip(self.params.link_masses, 
                                                        self.params.link_cross_sections)):
            if i < 3:  # Skip ground link
                link_length = [self.kinematics.params.link1, 
                              self.kinematics.params.link2,
                              self.kinematics.params.link3][i] / 1000  # Convert mm to m
                
                # Calculate moment of inertia about center of mass
                I_cm = (1/12) * mass * (width**2 + height**2)
                
                # Moment of inertia about joint (parallel axis theorem)
                I_joint = I_cm + mass * (link_length/2)**2
                
                properties = {
                    'mass': mass,
                    'length': link_length,
                    'width': width,
                    'height': height,
                    'I_cm': I_cm,           # About center of mass
                    'I_joint': I_joint,     # About joint
                    'volume': link_length * width * height,
                    'center_of_mass': link_length / 2  # Distance from joint
                }
                
                self.link_properties.append(properties)
                
        # Add end effector properties
        self.end_effector_properties = {
            'mass': self.params.end_effector_mass,
            'offset': self.params.end_effector_offset / 1000,  # Convert to m
            'orientation': self.params.end_effector_orientation
        }
        
    def _setup_control_interfaces(self):
        """
        Initialize control system interfaces.
        
        CUSTOMIZATION:
        -------------
        1. Add PID controllers:
           - Position control for each joint
           - Velocity control modes
           - Torque control interfaces
           
        2. Trajectory planning:
           - Point-to-point motion
           - Continuous path following
           - Optimal trajectory generation
           
        3. Safety systems:
           - Joint limit monitoring
           - Collision detection
           - Emergency stop functionality
        """
        # Initialize control modes (CUSTOMIZE for your application)
        self.control_modes = {
            'position': True,   # Position control available
            'velocity': True,   # Velocity control available  
            'torque': False,    # Torque control (requires force sensors)
            'impedance': False  # Impedance control (advanced)
        }
        
        # PID controller parameters (CUSTOMIZE for your system)
        self.pid_params = {
            'theta1': {'kp': 10.0, 'ki': 0.1, 'kd': 0.5},
            'theta2': {'kp': 8.0, 'ki': 0.05, 'kd': 0.3},  # Passive joint
            'theta3': {'kp': 8.0, 'ki': 0.05, 'kd': 0.3}   # Passive joint
        }
        
        # Initialize PID state
        self.pid_state = {
            joint: {'error_integral': 0.0, 'last_error': 0.0}
            for joint in self.pid_params.keys()
        }
        
    def _validate_robot_configuration(self):
        """
        Validate robot configuration for simulation compatibility.
        
        CUSTOMIZATION:
        -------------
        Add validation rules:
        1. Physical constraints (mass, size limits)
        2. Actuator capability checks
        3. Sensor placement validation
        4. Safety parameter verification
        """
        # Check mass distribution
        total_mass = sum(self.params.link_masses) + self.params.end_effector_mass
        if total_mass > 50.0:  # CUSTOMIZE: Maximum robot mass
            print(f"⚠ Warning: Robot mass ({total_mass:.1f} kg) exceeds recommended limit")
            
        # Check actuator sizing
        for i, (max_vel, max_torque) in enumerate(zip(self.params.max_joint_velocities,
                                                     self.params.max_joint_torques)):
            if i == 0:  # Only check actuated joints
                # Simple check for actuator sizing
                required_power = max_torque * np.radians(max_vel)  # Watts
                if required_power > 1000:  # CUSTOMIZE: Power limit
                    print(f"⚠ Warning: Joint {i+1} requires {required_power:.0f}W (high power)")
                    
        print("✓ Robot configuration validated")
        
    def forward_kinematics(self, theta1: float, theta1_dot: float = 0.0, 
                          solution_branch: int = 1) -> Dict[str, Any]:
        """
        Calculate complete forward kinematics including velocities.
        
        This extends the kinematic calculation to include velocity analysis
        and robot-specific outputs.
        
        Parameters:
        -----------
        theta1 : float
            Input crank angle [degrees]
        theta1_dot : float
            Input crank angular velocity [deg/s]  
        solution_branch : int
            Kinematic solution branch (1 or -1)
            
        Returns:
        --------
        dict : Complete robot state including positions, velocities, forces
        
        MATHEMATICAL FORMULATION:
        ------------------------
        Velocity analysis uses differentiation of position equations:
        
        For fourbar linkage: ω₁L₁ + ω₂L₂ = ω₃L₃
        Where ωᵢ are angular velocities of links
        
        Solving for dependent velocities:
        ω₂ = f(ω₁, θ₁, θ₂, θ₃)  
        ω₃ = f(ω₁, θ₁, θ₂, θ₃)
        
        CUSTOMIZATION:
        -------------
        1. Add acceleration analysis:
           - Second derivative of positions
           - Include joint accelerations
           
        2. Force analysis:
           - Include external forces
           - Calculate joint reactions
           
        3. Custom outputs:
           - Additional points on links
           - Tool center point calculations
        """
        # Get basic kinematics
        kinematics_result = self.kinematics.forward_kinematics(theta1, solution_branch)
        
        # Extract angles  
        theta2 = kinematics_result['link_angles']['theta2']
        theta3 = kinematics_result['link_angles']['theta3']
        
        # Calculate velocities if input velocity provided
        if theta1_dot != 0.0:
            velocities = self._calculate_velocities(theta1, theta2, theta3, theta1_dot)
        else:
            velocities = {'theta1_dot': 0.0, 'theta2_dot': 0.0, 'theta3_dot': 0.0,
                         'end_effector_vel': np.array([0.0, 0.0])}
        
        # Combine results with robot-specific information
        robot_state = {
            **kinematics_result,
            'velocities': velocities,
            'robot_properties': {
                'total_mass': sum(self.params.link_masses) + self.params.end_effector_mass,
                'workspace_area': self._estimate_workspace_area(),
                'max_reach': self._calculate_max_reach()
            },
            'control_inputs': {
                'commanded_theta1': theta1,
                'commanded_theta1_dot': theta1_dot
            }
        }
        
        return robot_state
        
    def _calculate_velocities(self, theta1: float, theta2: float, theta3: float, 
                            theta1_dot: float) -> Dict[str, Any]:
        """
        Calculate joint and end effector velocities.
        
        MATHEMATICAL DERIVATION:
        -----------------------
        From vector loop equation: L₁e^(iθ₁) + L₂e^(iθ₂) = L₄ + L₃e^(iθ₃)
        
        Differentiating: L₁iω₁e^(iθ₁) + L₂iω₂e^(iθ₂) = L₃iω₃e^(iθ₃)
        
        Separating real/imaginary parts and solving for ω₂, ω₃
        
        CUSTOMIZATION:
        -------------
        Add acceleration calculations, custom velocity limits, 
        or different velocity computation methods.
        """
        L1, L2, L3 = self.kinematics.params.link1, self.kinematics.params.link2, self.kinematics.params.link3
        
        # Convert to radians
        theta1_rad = np.radians(theta1)
        theta2_rad = np.radians(theta2) 
        theta3_rad = np.radians(theta3)
        theta1_dot_rad = np.radians(theta1_dot)
        
        # Velocity analysis using complex number differentiation
        # Jacobian matrix for velocity transformation
        J = np.array([
            [-L1*np.sin(theta1_rad), L2*np.sin(theta2_rad), -L3*np.sin(theta3_rad)],
            [L1*np.cos(theta1_rad), -L2*np.cos(theta2_rad), L3*np.cos(theta3_rad)]
        ])
        
        # Solve for dependent velocities [theta2_dot, theta3_dot]
        # J[:, 1:] * [theta2_dot, theta3_dot]ᵀ = -J[:, 0] * theta1_dot  
        try:
            J_reduced = J[:, 1:]  # Remove first column
            rhs = -J[:, 0] * theta1_dot_rad
            dependent_vels = np.linalg.solve(J_reduced, rhs)
            
            theta2_dot_rad = dependent_vels[0]
            theta3_dot_rad = dependent_vels[1]
            
        except np.linalg.LinAlgError:
            # Singular configuration - velocities undefined
            theta2_dot_rad = 0.0
            theta3_dot_rad = 0.0
            print("⚠ Warning: Singular configuration - velocities may be incorrect")
        
        # Convert back to degrees
        theta2_dot = np.degrees(theta2_dot_rad)
        theta3_dot = np.degrees(theta3_dot_rad)
        
        # Calculate end effector velocity
        # End effector is offset from coupler link
        coupler_vel = np.array([
            -L2 * theta2_dot_rad * np.sin(theta2_rad),
            L2 * theta2_dot_rad * np.cos(theta2_rad)
        ])
        
        # Add perpendicular velocity component from offset
        ee_offset = self.params.end_effector_offset / 1000  # Convert to m
        perpendicular_vel = np.array([
            -ee_offset * theta2_dot_rad * np.cos(theta2_rad),
            -ee_offset * theta2_dot_rad * np.sin(theta2_rad)  
        ])
        
        end_effector_vel = coupler_vel + perpendicular_vel
        
        return {
            'theta1_dot': theta1_dot,
            'theta2_dot': theta2_dot, 
            'theta3_dot': theta3_dot,
            'end_effector_vel': end_effector_vel * 1000,  # Convert to mm/s
            'joint_velocities_rad': [theta1_dot_rad, theta2_dot_rad, theta3_dot_rad]
        }
        
    def _estimate_workspace_area(self) -> float:
        """
        Estimate the workspace area of the end effector.
        
        CUSTOMIZATION:
        -------------
        - Change sampling resolution for accuracy
        - Add workspace shape analysis
        - Include reachability indices
        """
        # Simple estimation using convex hull of sampled points
        workspace_points = []
        
        for theta1 in np.arange(0, 360, 10):  # CUSTOMIZE: Sampling resolution
            try:
                result = self.kinematics.forward_kinematics(theta1)
                workspace_points.append(result['end_effector_pos'])
            except ValueError:
                continue
                
        if len(workspace_points) > 3:
            from scipy.spatial import ConvexHull
            try:
                hull = ConvexHull(workspace_points)
                return hull.volume  # Area in 2D
            except:
                pass
                
        return 0.0  # Fallback if calculation fails
        
    def _calculate_max_reach(self) -> float:
        """
        Calculate maximum reach distance from robot base.
        
        CUSTOMIZATION:
        -------------
        Add minimum reach, workspace shape characterization.
        """
        L1, L2, ee_offset = (self.kinematics.params.link1, 
                            self.kinematics.params.link2,
                            self.params.end_effector_offset)
        
        # Maximum reach occurs when crank and coupler are aligned
        max_reach = L1 + L2 + ee_offset
        return max_reach
        
    def get_joint_limits(self) -> Dict[str, Dict[str, Tuple[float, float]]]:
        """
        Get current joint limits including physical constraints.
        
        CUSTOMIZATION:
        -------------
        Add dynamic limits based on:
        - Current robot configuration  
        - Load conditions
        - Safety requirements
        """
        limits = self.kinematics.joint_limits.copy()
        
        # Add velocity limits
        vel_limits = {}
        for i, max_vel in enumerate(self.params.max_joint_velocities):
            joint_name = f'theta{i+1}_dot'
            vel_limits[joint_name] = (-max_vel, max_vel)
            
        return {'position': limits, 'velocity': vel_limits}
        
    def set_control_command(self, command_type: str, **kwargs):
        """
        Send control command to robot.
        
        CUSTOMIZATION:
        -------------
        Add different control modes:
        
        # Position control
        robot.set_control_command('position', theta1=45.0)
        
        # Velocity control  
        robot.set_control_command('velocity', theta1_dot=30.0)
        
        # Trajectory following
        robot.set_control_command('trajectory', waypoints=[...])
        
        Parameters:
        -----------
        command_type : str
            Type of control command ('position', 'velocity', 'torque')
        **kwargs : dict
            Command parameters specific to control type
        """
        if command_type not in self.control_modes or not self.control_modes[command_type]:
            raise ValueError(f"Control mode '{command_type}' not available")
            
        if command_type == 'position':
            self._execute_position_command(**kwargs)
        elif command_type == 'velocity':
            self._execute_velocity_command(**kwargs)
        elif command_type == 'torque':
            self._execute_torque_command(**kwargs)
        else:
            raise ValueError(f"Unknown control command: {command_type}")
            
    def _execute_position_command(self, theta1: float, **kwargs):
        """Execute position control command with PID."""
        # Simple PID implementation (CUSTOMIZE for better performance)
        target_pos = theta1
        current_pos = self.current_state['joint_angles'][0] 
        
        error = target_pos - current_pos
        
        # Update PID state
        pid = self.pid_state['theta1']
        pid['error_integral'] += error
        error_derivative = error - pid['last_error']
        pid['last_error'] = error
        
        # PID calculation
        kp, ki, kd = (self.pid_params['theta1']['kp'],
                     self.pid_params['theta1']['ki'], 
                     self.pid_params['theta1']['kd'])
        
        control_output = kp * error + ki * pid['error_integral'] + kd * error_derivative
        
        # Apply control limits
        max_torque = self.params.max_joint_torques[0]
        control_output = np.clip(control_output, -max_torque, max_torque)
        
        self.current_state['joint_torques'][0] = control_output
        
    def _execute_velocity_command(self, theta1_dot: float, **kwargs):
        """Execute velocity control command."""
        # Implement velocity control (CUSTOMIZE)
        pass
        
    def _execute_torque_command(self, torque: float, **kwargs):
        """Execute torque control command.""" 
        # Implement torque control (CUSTOMIZE)
        pass
        
    def get_robot_state(self, theta1: Optional[float] = None, theta1_dot: float = 0.0) -> Dict[str, Any]:
        """
        Get complete robot state information.
        
        CUSTOMIZATION:
        -------------
        Add additional state information:
        - Sensor readings
        - Control system status  
        - Error states
        - Performance metrics
        """
        if theta1 is None or not isinstance(theta1, (float, int)):
            theta1 = float(self.current_state['joint_angles'][0])
        else:
            theta1 = float(theta1)
            
        # Calculate forward kinematics
        fk_result = self.forward_kinematics(theta1, theta1_dot)
        
        # Update internal state
        self.current_state.update({
            'joint_angles': [theta1, fk_result['link_angles']['theta2'], 
                           fk_result['link_angles']['theta3']],
            'joint_velocities': [theta1_dot, 
                               fk_result['velocities']['theta2_dot'],
                               fk_result['velocities']['theta3_dot']],
            'end_effector_pos': fk_result['end_effector_pos'],
            'end_effector_vel': fk_result['velocities']['end_effector_vel']
        })
        
        return {
            'kinematics': fk_result,
            'current_state': self.current_state,
            'robot_info': {
                'name': self.name,
                'link_properties': self.link_properties,
                'control_modes': self.control_modes,
                'joint_limits': self.get_joint_limits()
            }
        }


# CUSTOMIZATION EXAMPLE: Specialized robot configurations
class PickAndPlaceRobot(FourBarRobot):
    """
    Specialized fourbar robot optimized for pick-and-place operations.
    
    This demonstrates how to create task-specific robot configurations
    by inheriting from FourBarRobot and customizing parameters.
    """
    
    def __init__(self, workspace_size: float = 300.0):  # mm
        """
        Initialize pick-and-place robot with optimized parameters.
        
        Parameters:
        -----------
        workspace_size : float
            Desired workspace diameter [mm]
        """
        # Design linkage for specified workspace (CUSTOMIZE these calculations)
        link1 = workspace_size * 0.2   # Short crank for good force transmission
        link2 = workspace_size * 0.4   # Long coupler for workspace coverage
        link3 = workspace_size * 0.3   # Medium rocker
        link4 = workspace_size * 0.35  # Ground link
        
        kinematics_params = LinkageParameters(
            link1=link1, link2=link2, link3=link3, link4=link4
        )
        
        # High-precision, moderate-speed parameters
        robot_params = RobotParameters(
            link_masses=[0.3, 0.8, 0.5, 0.0],           # Lightweight for speed
            max_joint_velocities=[120, 60, 60],          # Moderate speeds
            max_joint_torques=[25, 50, 35],              # High precision torques
            end_effector_mass=0.1,                       # Light gripper
            end_effector_offset=30.0                     # Close to coupler
        )
        
        super().__init__(kinematics_params, robot_params, name="PickAndPlaceRobot")
        
        # Add specialized methods for pick-and-place
        self.gripper_state = 'open'  # 'open' or 'closed'
        
    def pick_object(self, position: Tuple[float, float]):
        """Move to position and close gripper."""
        # Calculate inverse kinematics to reach position
        try:
            theta1_solutions = self.kinematics.inverse_kinematics(position)
            if theta1_solutions:
                self.set_control_command('position', theta1=theta1_solutions[0])
                self.gripper_state = 'closed'
                return True
        except ValueError:
            return False
            
    def place_object(self, position: Tuple[float, float]):
        """Move to position and open gripper."""
        try:
            theta1_solutions = self.kinematics.inverse_kinematics(position)
            if theta1_solutions:
                self.set_control_command('position', theta1=theta1_solutions[0])
                self.gripper_state = 'open'
                return True
        except ValueError:
            return False
