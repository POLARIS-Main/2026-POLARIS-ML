#!/usr/bin/env python3
"""
Alternative simulation example using robotics toolbox visualization.
This works without PyBullet and provides excellent 3D visualization.
"""

import numpy as np
import matplotlib.pyplot as plt
from polaris_ml.kinematics import FourBarKinematics, LinkageParameters
from polaris_ml.robots import FourBarRobot, RobotParameters
try:
    import roboticstoolbox as rtb
    from spatialmath import SE3
    ROBOTICS_TOOLBOX_AVAILABLE = True
except ImportError:
    ROBOTICS_TOOLBOX_AVAILABLE = False
    print("Robotics toolbox not available. Using matplotlib visualization.")

def create_example_robot():
    """Create an example fourbar robot with safe parameters."""
    # Example: Crank-rocker mechanism (safe parameters)
    kinematics_params = LinkageParameters(
        link1=50.0,   # Input crank (mm)
        link2=150.0,  # Coupler (mm)
        link3=120.0,  # Output rocker (mm)
        link4=100.0   # Ground link (mm)
    )
    
    robot_params = RobotParameters(
        link_masses=[0.05, 0.15, 0.12, 0.0],  # kg (ground link has no mass)
        link_densities=[2700, 2700, 2700, 0],  # Aluminum, kg/m³
        max_joint_velocities=[360, 180, 180]   # deg/s
    )
    
    return FourBarRobot(kinematics_params, robot_params)

def visualize_with_robotics_toolbox(robot):
    """Create 3D visualization using robotics toolbox."""
    if not ROBOTICS_TOOLBOX_AVAILABLE:
        print("Robotics toolbox not available. Using matplotlib instead.")
        visualize_with_matplotlib(robot)
        return
    
    print("🔧 Creating 3D robot model with robotics toolbox...")
    
    # Create a simplified robot model for visualization
    # We'll represent the fourbar as a serial chain for display
    
    try:
        # Create robot links using DH parameters
        robot_model = rtb.DHRobot([
            rtb.RevoluteDH(d=0, a=robot.kinematics.params.link2/1000, alpha=0),  # Convert mm to m
            rtb.RevoluteDH(d=0, a=robot.kinematics.params.link3/1000, alpha=0),
        ], name="FourBarRobot")
        
        print("✅ Robot model created successfully!")
        print(f"   - Input link length: {robot.kinematics.params.link1} mm")
        print(f"   - Coupler length: {robot.kinematics.params.link2} mm")
        print(f"   - Output link: {robot.kinematics.params.link3} mm")
        print(f"   - Ground link: {robot.kinematics.params.link4} mm")
        
        # Test different positions
        test_angles = [0, np.pi/6, np.pi/4, np.pi/3, np.pi/2]
        
        print("\n🎯 Testing robot at different positions:")
        for i, theta2 in enumerate(test_angles):
            # Calculate fourbar kinematics
            try:
                result = robot.kinematics.forward_kinematics(np.degrees(theta2))
                if result is not None:
                    theta3_rad = np.radians(result['link_angles']['theta3'])
                    q = [theta2, theta3_rad]
                    
                    # Calculate end effector position
                    T = robot_model.fkine(q)
                    pos = T.t  # Position vector
                    
                    print(f"   Position {i+1}: θ2={np.degrees(theta2):.1f}°, "
                          f"End effector: ({pos[0]*1000:.1f}, {pos[1]*1000:.1f}) mm")
                else:
                    print(f"   Position {i+1}: θ2={np.degrees(theta2):.1f}° - No solution")
            except Exception as e:
                print(f"   Position {i+1}: Error - {str(e)}")
        
        # You can uncomment this line to open 3D visualization
        # robot_model.plot(q=[0, 0])  # This opens interactive 3D plot
        
        print("\n💡 To see 3D visualization, uncomment the robot_model.plot() line in the code")
        
    except Exception as e:
        print(f"Error creating robot model: {e}")
        visualize_with_matplotlib(robot)

def visualize_with_matplotlib(robot):
    """Create 2D visualization using matplotlib."""
    print("\n📊 Creating 2D visualization with matplotlib...")
    
    # Create workspace plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Mechanism configuration
    theta2_degrees = 45  # Test angle
    result = robot.kinematics.forward_kinematics(theta2_degrees)
    
    if result is not None:
        # Calculate all joint positions
        theta2_rad = np.radians(theta2_degrees)
        
        # Joint positions based on fourbar result
        A = np.array([0, 0])  # Ground joint
        B = np.array([robot.kinematics.params.link4, 0])  # Ground joint
        C = robot.kinematics.params.link1 * np.array([np.cos(theta2_rad), np.sin(theta2_rad)])  # Input joint
        D = np.array([result['end_effector_pos'][0], result['end_effector_pos'][1]])  # End effector
        
        # Plot mechanism
        ax1.plot([A[0], C[0]], [A[1], C[1]], 'b-', linewidth=3, label='Input Link')
        ax1.plot([C[0], D[0]], [C[1], D[1]], 'r-', linewidth=3, label='Coupler')
        ax1.plot([D[0], B[0]], [D[1], B[1]], 'g-', linewidth=3, label='Output Link')
        ax1.plot([A[0], B[0]], [A[1], B[1]], 'k-', linewidth=4, label='Ground Link')
        
        # Plot joints
        ax1.plot([A[0], B[0], C[0], D[0]], [A[1], B[1], C[1], D[1]], 'ko', markersize=8)
        
        ax1.set_xlim(-50, 250)
        ax1.set_ylim(-50, 200)
        ax1.set_aspect('equal')
        ax1.grid(True)
        ax1.legend()
        ax1.set_title(f'Fourbar Mechanism (θ2 = {theta2_degrees}°)')
        ax1.set_xlabel('X (mm)')
        ax1.set_ylabel('Y (mm)')
    
    # Plot 2: Workspace analysis
    workspace_points = []
    theta2_range = np.linspace(0, 360, 72)  # Every 5 degrees
    
    for theta2 in theta2_range:
        result = robot.kinematics.forward_kinematics(theta2)
        if result is not None:
            workspace_points.append([result.x, result.y])
    
    if workspace_points:
        workspace_points = np.array(workspace_points)
        ax2.plot(workspace_points[:, 0], workspace_points[:, 1], 'b.', markersize=2)
        ax2.set_aspect('equal')
        ax2.grid(True)
        ax2.set_title('Robot Workspace')
        ax2.set_xlabel('X (mm)')
        ax2.set_ylabel('Y (mm)')
        
        print(f"✅ Workspace calculated: {len(workspace_points)} valid points")
    
    plt.tight_layout()
    plt.show()

def run_simulation_sequence(robot):
    """Run a sequence of robot movements."""
    print("\n🤖 Running simulation sequence...")
    
    # Define a movement sequence
    target_angles = [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330]
    
    positions = []
    velocities = []
    
    print("   Time    θ2      θ3      End-X   End-Y   Status")
    print("   ----    ---     ---     -----   -----   ------")
    
    for i, theta2 in enumerate(target_angles):
        t = i * 0.1  # Time in seconds
        
        # Calculate kinematics
        result = robot.kinematics.forward_kinematics(theta2)
        
        if result is not None:
            # Get robot state (simplified approach since set_joint_positions doesn't exist)
            state = robot.get_robot_state(theta1=theta2, theta1_dot=30.0)
            
            end_pos = result['end_effector_pos']
            positions.append([end_pos[0], end_pos[1]])
            
            # Extract velocities from state
            if 'joint_velocities' in state:
                velocities.append([state['joint_velocities'].get('theta1', 30.0), 
                                 state['joint_velocities'].get('theta2', 0.0)])
            else:
                velocities.append([30.0, 0.0])  # Default values
            
            status = "✅ OK"
            print(f"   {t:.1f}s    {theta2:3.0f}°    {result['link_angles']['theta3']:5.1f}°   "
                  f"{end_pos[0]:5.1f}   {end_pos[1]:5.1f}   {status}")
        else:
            status = "❌ No solution"
            print(f"   {t:.1f}s    {theta2:3.0f}°    ----°   ----   ----   {status}")
    
    print(f"\n📈 Simulation completed: {len(positions)} successful positions")
    return positions, velocities

def analyze_performance(robot):
    """Analyze robot performance characteristics."""
    print("\n📊 Analyzing robot performance...")
    
    # Test mechanical advantage
    angles = np.linspace(0, 360, 36)
    advantages = []
    
    for theta2 in angles:
        try:
            result = robot.kinematics.forward_kinematics(theta2)
            if result is not None:
                # Simple mechanical advantage calculation
                # (This is simplified - real analysis would be more complex)
                input_radius = robot.kinematics.params.link1
                output_radius = robot.kinematics.params.link3
                advantage = output_radius / input_radius
                advantages.append(advantage)
        except:
            pass
    
    if advantages:
        avg_advantage = np.mean(advantages)
        max_advantage = np.max(advantages)
        min_advantage = np.min(advantages)
        
        print(f"   Mechanical Advantage Analysis:")
        print(f"   - Average: {avg_advantage:.2f}")
        print(f"   - Maximum: {max_advantage:.2f}")
        print(f"   - Minimum: {min_advantage:.2f}")
        print(f"   - Ratio: {max_advantage/min_advantage:.2f}")
    
    # Workspace analysis
    try:
        max_reach = robot.kinematics.calculate_max_reach()
    except AttributeError:
        # Calculate manually if method doesn't exist
        max_reach = robot.kinematics.params.link1 + robot.kinematics.params.link2
    print(f"   Maximum reach: {max_reach:.1f} mm")
    
    # Grashof analysis
    try:
        condition = robot.kinematics.grashof_condition
        condition_text = "Satisfied (continuous rotation)" if condition else "Not satisfied (oscillatory motion)"
    except AttributeError:
        condition_text = "Unknown"
    print(f"   Grashof condition: {condition_text}")

def main():
    print("🚀 POLARIS ML Robotics Framework - Alternative Simulation")
    print("=" * 60)
    
    # Create robot
    print("1. Creating fourbar robot...")
    robot = create_example_robot()
    print(f"   ✅ Robot created: {type(robot).__name__}")
    
    # Analyze robot
    analyze_performance(robot)
    
    # Run visualization
    print("\n2. Visualizing robot...")
    if ROBOTICS_TOOLBOX_AVAILABLE:
        visualize_with_robotics_toolbox(robot)
    else:
        visualize_with_matplotlib(robot)
    
    # Run simulation
    print("\n3. Running simulation sequence...")
    positions, velocities = run_simulation_sequence(robot)
    
    print("\n🎯 Simulation completed successfully!")
    print("\nNext steps:")
    print("- Try modifying linkage parameters in create_example_robot()")
    print("- Add more complex control sequences") 
    print("- Integrate with your ML training pipeline")
    print("- Install PyBullet when you need advanced physics simulation")
    
    return robot, positions, velocities

if __name__ == "__main__":
    robot, positions, velocities = main()
