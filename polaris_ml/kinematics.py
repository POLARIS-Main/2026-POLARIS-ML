"""
Fourbar Linkage Kinematics Module
=================================

This module implements the mathematical foundation for fourbar linkage mechanisms.
It provides forward and inverse kinematics calculations with extensive customization options.

CUSTOMIZATION GUIDE:
-------------------

1. LINKAGE GEOMETRY:
   - Modify link lengths in FourBarKinematics.__init__()
   - Change link1, link2, link3, link4 parameters
   - Adjust ground_length for different base configurations

2. COORDINATE SYSTEMS:
   - Default: Origin at first joint, X-axis along ground link
   - To change: Modify transformation matrices in _setup_transforms()
   - Add offset parameters for different mounting configurations

3. JOINT CONSTRAINTS:
   - Modify joint limits in set_joint_limits()
   - Add velocity/acceleration limits
   - Implement custom constraint functions

4. MATHEMATICAL FORMULATION:
   - Forward kinematics uses standard geometric approach
   - Inverse kinematics implements analytical solution
   - For different formulations, modify solve_* methods

5. ADDING NEW LINKAGE TYPES:
   - Inherit from FourBarKinematics
   - Override geometry setup methods
   - Implement specific kinematic equations
"""

import numpy as np
from typing import Tuple, Optional, List
import matplotlib.pyplot as plt
from dataclasses import dataclass


@dataclass
class LinkageParameters:
    """
    Configuration parameters for fourbar linkage.
    
    CUSTOMIZATION EXAMPLES:
    ----------------------
    # Standard fourbar (crank-rocker)
    params = LinkageParameters(
        link1=100.0,  # Crank length (mm)
        link2=200.0,  # Coupler length (mm) 
        link3=150.0,  # Rocker length (mm)
        link4=250.0   # Ground length (mm)
    )
    
    # Double-rocker configuration
    params = LinkageParameters(
        link1=150.0,  # Make crank longer
        link2=200.0,
        link3=150.0, 
        link4=100.0   # Shorter ground link
    )
    """
    link1: float = 100.0  # Crank (input link) length [mm]
    link2: float = 200.0  # Coupler link length [mm]
    link3: float = 150.0  # Rocker (output link) length [mm]
    link4: float = 250.0  # Ground link length [mm]
    
    # Joint positions (for custom mounting)
    joint1_pos: Tuple[float, float] = (0.0, 0.0)
    joint4_pos: Optional[Tuple[float, float]] = None  # Auto-calculated if None


class FourBarKinematics:
    """
    Fourbar linkage kinematics calculator with extensive customization options.
    
    This class implements both forward and inverse kinematics for fourbar mechanisms.
    
    USAGE EXAMPLES:
    --------------
    # Basic setup
    kinematics = FourBarKinematics()
    
    # Custom linkage dimensions
    params = LinkageParameters(link1=50, link2=100, link3=75, link4=125)
    kinematics = FourBarKinematics(params)
    
    # Calculate forward kinematics
    positions = kinematics.forward_kinematics(theta1=45.0)
    
    # Calculate inverse kinematics
    theta1_solutions = kinematics.inverse_kinematics(end_effector_pos=(150, 100))
    """
    
    def __init__(self, parameters: Optional[LinkageParameters] = None):
        """
        Initialize fourbar kinematics calculator.
        
        CUSTOMIZATION:
        -------------
        To create different linkage configurations:
        
        1. Modify link lengths:
           params = LinkageParameters(link1=50, link2=100, link3=75, link4=125)
           
        2. Change mounting points:
           params.joint1_pos = (25.0, 10.0)  # Offset first joint
           
        3. Add custom joint limits:
           kinematics.set_joint_limits(theta1_min=-180, theta1_max=180)
        """
        self.params = parameters or LinkageParameters()
        
        # Set up coordinate system (CUSTOMIZE HERE for different orientations)
        self._setup_coordinate_system()
        
        # Initialize joint limits (CUSTOMIZE for your application)
        self.joint_limits = {
            'theta1': (-360.0, 360.0),  # Crank rotation limits [degrees]
            'theta2': (-180.0, 180.0),  # Coupler angle limits [degrees]  
            'theta3': (-180.0, 180.0),  # Rocker angle limits [degrees]
        }
        
        # Validate linkage geometry
        self._validate_geometry()
        
    def _setup_coordinate_system(self):
        """
        Set up coordinate system and reference frames.
        
        CUSTOMIZATION:
        -------------
        Default coordinate system:
        - Origin at joint 1 (crank pivot)
        - X-axis along ground link toward joint 4
        - Y-axis perpendicular (right-hand rule)
        
        To change coordinate system:
        1. Modify self.origin offset
        2. Change self.rotation_matrix for different orientations
        3. Update joint positions accordingly
        """
        # Origin position (CUSTOMIZE for different mounting)
        self.origin = np.array(self.params.joint1_pos)
        
        # Calculate joint 4 position if not specified
        if self.params.joint4_pos is None:
            self.joint4_pos = np.array([self.params.link4, 0.0])
        else:
            self.joint4_pos = np.array(self.params.joint4_pos)
            
        # Rotation matrix for coordinate system (CUSTOMIZE for orientation)
        self.rotation_matrix = np.eye(2)  # Identity = no rotation
        
    def _validate_geometry(self):
        """
        Validate linkage geometry and check for assembly conditions.
        
        CUSTOMIZATION:
        -------------
        Add custom validation rules:
        1. Manufacturing constraints
        2. Workspace limits  
        3. Mechanical interference checks
        4. Grashof condition verification
        """
        L1, L2, L3, L4 = self.params.link1, self.params.link2, self.params.link3, self.params.link4
        
        # Check basic assembly condition
        max_link = max(L1, L2, L3, L4)
        sum_others = L1 + L2 + L3 + L4 - max_link
        
        if max_link >= sum_others:
            raise ValueError(f"Invalid linkage geometry: longest link ({max_link}) >= sum of others ({sum_others})")
            
        # Check Grashof condition for mechanism type
        links_sorted = sorted([L1, L2, L3, L4])
        s, p, q, l = links_sorted  # shortest, medium1, medium2, longest
        
        self.grashof_condition = s + l <= p + q
        if self.grashof_condition:
            print("✓ Grashof condition satisfied - mechanism will have continuous rotation")
        else:
            print("⚠ Grashof condition not satisfied - mechanism will have oscillatory motion")
    
    def forward_kinematics(self, theta1: float, solution_branch: int = 1) -> dict:
        """
        Calculate forward kinematics given input crank angle.
        
        MATHEMATICAL FORMULATION:
        ------------------------
        For fourbar linkage ABCD with:
        - Joint A at origin (0,0)
        - Joint D at (L4, 0) 
        - Links: AB=L1, BC=L2, CD=L3, DA=L4
        
        Given θ1 (angle of crank AB), solve for θ2, θ3:
        
        Vector loop equation: L1*e^(iθ1) + L2*e^(iθ2) = L4 + L3*e^(iθ3)
        
        Separating real/imaginary parts and solving the system yields
        the positions of all joints and link angles.
        
        Parameters:
        -----------
        theta1 : float
            Input crank angle [degrees]
        solution_branch : int (1 or -1)
            Which solution branch to use (fourbar typically has 2 solutions)
            
        Returns:
        --------
        dict : Kinematic solution containing:
            - joint_positions: (x,y) coordinates of all joints
            - link_angles: angles of all links [degrees]
            - end_effector_pos: position of end effector
            - coupler_point: any point on coupler link
            
        CUSTOMIZATION:
        -------------
        1. Add velocity/acceleration calculations:
           - Differentiate position equations
           - Include joint velocity inputs
           
        2. Custom end effector location:
           - Modify coupler_point calculation
           - Add offset from standard coupler joint
           
        3. Additional output points:
           - Calculate multiple points on coupler link
           - Add link center-of-mass positions
        """
        theta1_rad = np.radians(theta1)
        L1, L2, L3, L4 = self.params.link1, self.params.link2, self.params.link3, self.params.link4
        
        # Joint A (fixed at origin)
        joint_A = self.origin
        
        # Joint B (end of crank)
        joint_B = joint_A + L1 * np.array([np.cos(theta1_rad), np.sin(theta1_rad)])
        
        # Joint D (fixed on ground)
        joint_D = self.joint4_pos
        
        # Solve for joint C using vector loop closure
        # Vector equation: AB + BC = AD + DC
        # |BC| = L2, |DC| = L3
        
        # Distance from B to D
        BD_vector = joint_D - joint_B
        BD_distance = np.linalg.norm(BD_vector)
        
        # Check if solution exists
        if BD_distance > (L2 + L3) or BD_distance < abs(L2 - L3):
            raise ValueError(f"No solution exists for theta1={theta1}°. BD distance = {BD_distance:.2f}")
        
        # Angle of BD vector
        BD_angle = np.arctan2(BD_vector[1], BD_vector[0])
        
        # Law of cosines to find angle at B
        cos_angle_at_B = (L2**2 + BD_distance**2 - L3**2) / (2 * L2 * BD_distance)
        cos_angle_at_B = np.clip(cos_angle_at_B, -1, 1)  # Ensure valid domain
        angle_at_B = np.arccos(cos_angle_at_B)
        
        # Two possible solutions (CUSTOMIZE: choose based on application)
        if solution_branch == 1:
            theta2_rad = BD_angle + angle_at_B
        else:
            theta2_rad = BD_angle - angle_at_B
            
        # Joint C position
        joint_C = joint_B + L2 * np.array([np.cos(theta2_rad), np.sin(theta2_rad)])
        
        # Calculate theta3 (rocker angle)
        DC_vector = joint_C - joint_D
        theta3_rad = np.arctan2(DC_vector[1], DC_vector[0])
        
        # Convert angles to degrees
        theta2 = np.degrees(theta2_rad)
        theta3 = np.degrees(theta3_rad)
        
        # CUSTOMIZATION: Add end effector or coupler point calculation
        # Example: Point at 60% along coupler link BC
        coupler_ratio = 0.6  # CUSTOMIZE: Change this ratio
        coupler_point = joint_B + coupler_ratio * (joint_C - joint_B)
        
        # CUSTOMIZATION: Add offset for end effector
        # Example: End effector 50mm perpendicular to coupler link
        ee_offset = 50.0  # CUSTOMIZE: End effector offset [mm]
        coupler_perpendicular = np.array([-np.sin(theta2_rad), np.cos(theta2_rad)])
        end_effector = coupler_point + ee_offset * coupler_perpendicular
        
        return {
            'joint_positions': {
                'A': joint_A,
                'B': joint_B, 
                'C': joint_C,
                'D': joint_D
            },
            'link_angles': {
                'theta1': theta1,
                'theta2': theta2,
                'theta3': theta3
            },
            'end_effector_pos': end_effector,
            'coupler_point': coupler_point,
            'solution_branch': solution_branch
        }
    
    def inverse_kinematics(self, end_effector_pos: Tuple[float, float], 
                          coupler_ratio: float = 0.6, ee_offset: float = 50.0) -> List[float]:
        """
        Calculate inverse kinematics to reach desired end effector position.
        
        MATHEMATICAL APPROACH:
        ---------------------
        This is a complex problem for fourbar linkages. The approach:
        1. Iterate through possible crank angles (theta1)
        2. Calculate forward kinematics for each angle  
        3. Check if end effector reaches desired position
        4. Return all valid solutions
        
        Parameters:
        -----------
        end_effector_pos : tuple
            Desired (x, y) position of end effector
        coupler_ratio : float
            Ratio along coupler link where end effector attaches (0-1)
        ee_offset : float  
            Perpendicular offset of end effector from coupler link [mm]
            
        Returns:
        --------
        list : All theta1 values [degrees] that reach the target position
        
        CUSTOMIZATION:
        -------------
        1. Change search resolution:
           - Modify angle_step for finer/coarser search
           
        2. Add optimization-based solver:
           - Use scipy.optimize for faster convergence
           - Implement analytical gradients
           
        3. Multiple end effectors:
           - Extend to solve for multiple target points
           - Add constraints for specific orientations
        """
        target_pos = np.array(end_effector_pos)
        tolerance = 1.0  # CUSTOMIZE: Position tolerance [mm]
        angle_step = 1.0  # CUSTOMIZE: Search resolution [degrees]
        
        solutions = []
        
        # Search through all possible crank angles
        for theta1 in np.arange(0, 360, angle_step):
            try:
                # Try both solution branches
                for branch in [1, -1]:
                    result = self.forward_kinematics(theta1, solution_branch=branch)
                    
                    # Check if end effector is close to target
                    error = np.linalg.norm(result['end_effector_pos'] - target_pos)
                    
                    if error < tolerance:
                        solutions.append({
                            'theta1': theta1,
                            'branch': branch,
                            'error': error,
                            'end_effector_pos': result['end_effector_pos']
                        })
                        
            except ValueError:
                # No solution exists for this angle
                continue
                
        if not solutions:
            raise ValueError(f"No inverse kinematic solution found for position {end_effector_pos}")
            
        # Sort by error and return theta1 values
        solutions.sort(key=lambda x: x['error'])
        return [sol['theta1'] for sol in solutions]
    
    def plot_linkage(self, theta1: float, solution_branch: int = 1, 
                    show_workspace: bool = False, figsize: Tuple[int, int] = (10, 8)):
        """
        Visualize the fourbar linkage configuration.
        
        CUSTOMIZATION:
        -------------
        1. Add animation capabilities:
           - Use matplotlib.animation for motion visualization
           - Add trajectory plotting
           
        2. 3D visualization:
           - Extend for spatial linkages
           - Add perspective views
           
        3. Custom styling:
           - Modify colors, line styles
           - Add joint markers, dimensions
           
        4. Workspace analysis:
           - Show reachable workspace boundary
           - Highlight singular configurations
        """
        # Calculate kinematics
        result = self.forward_kinematics(theta1, solution_branch)
        joints = result['joint_positions']
        
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot links
        links = [
            (joints['A'], joints['B'], 'red', 'Crank'),
            (joints['B'], joints['C'], 'blue', 'Coupler'), 
            (joints['C'], joints['D'], 'green', 'Rocker'),
            (joints['D'], joints['A'], 'black', 'Ground')
        ]
        
        for start, end, color, label in links:
            ax.plot([start[0], end[0]], [start[1], end[1]], 
                   color=color, linewidth=3, label=label)
        
        # Plot joints
        for name, pos in joints.items():
            ax.plot(pos[0], pos[1], 'ko', markersize=8)
            ax.annotate(name, pos, xytext=(5, 5), textcoords='offset points')
        
        # Plot end effector
        ee_pos = result['end_effector_pos']
        ax.plot(ee_pos[0], ee_pos[1], 'ro', markersize=10, label='End Effector')
        
        # CUSTOMIZATION: Add workspace visualization
        if show_workspace:
            self._plot_workspace(ax)
        
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_title(f'Fourbar Linkage - θ₁ = {theta1:.1f}°')
        ax.set_xlabel('X [mm]')
        ax.set_ylabel('Y [mm]')
        
        plt.tight_layout()
        return fig, ax
    
    def _plot_workspace(self, ax):
        """
        Plot the reachable workspace of the end effector.
        
        CUSTOMIZATION:
        -------------
        Change workspace calculation parameters:
        - Modify resolution for smoother/faster plotting
        - Add workspace constraints (obstacles, limits)
        - Different visualization styles (contour, filled)
        """
        workspace_points = []
        
        # Sample through all crank angles
        for theta1 in np.arange(0, 360, 5):  # CUSTOMIZE: Resolution
            try:
                for branch in [1, -1]:
                    result = self.forward_kinematics(theta1, solution_branch=branch)
                    workspace_points.append(result['end_effector_pos'])
            except ValueError:
                continue
        
        if workspace_points:
            workspace_points = np.array(workspace_points)
            ax.scatter(workspace_points[:, 0], workspace_points[:, 1], 
                      c='lightgray', s=1, alpha=0.5, label='Workspace')

    def set_joint_limits(self, **limits):
        """
        Set joint angle limits for the mechanism.
        
        CUSTOMIZATION EXAMPLES:
        ----------------------
        # Set crank rotation limits
        kinematics.set_joint_limits(theta1=(-180, 180))
        
        # Set all joint limits
        kinematics.set_joint_limits(
            theta1=(-90, 90),    # Limited crank rotation
            theta2=(-45, 45),    # Coupler angle limits
            theta3=(-60, 60)     # Rocker angle limits
        )
        """
        for joint, (min_val, max_val) in limits.items():
            if joint in self.joint_limits:
                self.joint_limits[joint] = (min_val, max_val)
                print(f"Set {joint} limits: {min_val}° to {max_val}°")
            else:
                print(f"Warning: Unknown joint '{joint}'")


# CUSTOMIZATION EXAMPLE: Creating a specialized linkage class
class CrankRockerMechanism(FourBarKinematics):
    """
    Specialized fourbar linkage configured as crank-rocker mechanism.
    
    This class demonstrates how to create specialized linkage types
    by inheriting from FourBarKinematics and customizing parameters.
    """
    
    def __init__(self, crank_length: float = 50.0, output_ratio: float = 2.0):
        """
        Initialize crank-rocker with specific design rules.
        
        Parameters:
        -----------
        crank_length : float
            Length of input crank [mm]
        output_ratio : float
            Ratio between rocker and crank lengths
        """
        # Design rules for crank-rocker (CUSTOMIZE these rules)
        params = LinkageParameters(
            link1=crank_length,              # Crank (shortest link)
            link2=crank_length * 2.5,        # Coupler 
            link3=crank_length * output_ratio, # Rocker
            link4=crank_length * 2.0          # Ground link
        )
        
        super().__init__(parameters=params)
        
        # Set appropriate joint limits for crank-rocker
        self.set_joint_limits(
            theta1=(-360, 360),  # Crank can rotate continuously
            theta3=(-60, 60)     # Rocker oscillates
        )
