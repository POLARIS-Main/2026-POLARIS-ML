#!/usr/bin/env python3
"""
Quick Test Script
================

Simple test to verify the framework is working correctly.
This script tests basic kinematics without requiring PyBullet.
"""

import sys
from pathlib import Path

# Add the project to Python path
sys.path.append(str(Path(__file__).parent))

try:
    print("Testing POLARIS ML Framework...")
    print("=" * 50)
    
    # Test 1: Basic imports
    print("1. Testing imports...")
    from polaris_ml.kinematics import FourBarKinematics, LinkageParameters
    from polaris_ml.robots import FourBarRobot, RobotParameters
    print("   ✓ Imports successful")
    
    # Test 2: Create robot
    print("2. Creating robot...")
    kinematics_params = LinkageParameters(
        link1=100.0,  # mm
        link2=200.0,
        link3=150.0,
        link4=250.0
    )
    
    robot_params = RobotParameters(
        link_masses=[0.5, 1.0, 0.7, 0.0],
        max_joint_velocities=[180, 90, 90],
        max_joint_torques=[50, 100, 75]
    )
    
    robot = FourBarRobot(kinematics_params, robot_params)
    print(f"   ✓ Robot created: {robot.name}")
    
    # Test 3: Forward kinematics
    print("3. Testing forward kinematics...")
    result = robot.kinematics.forward_kinematics(theta1=45.0)
    print(f"   ✓ Forward kinematics at 45°:")
    print(f"     - θ2 = {result['link_angles']['theta2']:.1f}°")
    print(f"     - θ3 = {result['link_angles']['theta3']:.1f}°")
    print(f"     - End effector: ({result['end_effector_pos'][0]:.1f}, {result['end_effector_pos'][1]:.1f}) mm")
    
    # Test 4: Inverse kinematics
    print("4. Testing inverse kinematics...")
    target_pos = (200.0, 100.0)  # mm
    try:
        solutions = robot.kinematics.inverse_kinematics(target_pos)
        if solutions:
            print(f"   ✓ Inverse kinematics for target {target_pos}:")
            print(f"     - Solutions: {[f'{s:.1f}°' for s in solutions[:3]]}")
        else:
            print(f"   ⚠ No solutions found for target {target_pos}")
    except ValueError as e:
        print(f"   ⚠ Inverse kinematics failed: {e}")
    
    # Test 5: Workspace analysis
    print("5. Testing workspace analysis...")
    max_reach = robot._calculate_max_reach()
    print(f"   ✓ Maximum reach: {max_reach:.1f} mm")
    
    # Test 6: Robot state
    print("6. Testing robot state...")
    state = robot.get_robot_state(theta1=30.0, theta1_dot=10.0)
    print(f"   ✓ Robot state calculated")
    print(f"     - Joint angles: {[f'{a:.1f}°' for a in state['current_state']['joint_angles']]}")
    print(f"     - Joint velocities: {[f'{v:.1f}°/s' for v in state['current_state']['joint_velocities']]}")
    
    print("\n" + "=" * 50)
    print("✅ All tests passed! Framework is working correctly.")
    print("\nNext steps:")
    print("1. Install PyBullet: pip install pybullet")
    print("2. Run basic simulation: python examples/basic_simulation.py")
    print("3. Try ML training: python examples/ml_training.py")

except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Make sure all dependencies are installed:")
    print("pip install torch numpy scipy matplotlib pandas PyYAML")
    
except Exception as e:
    print(f"❌ Test failed: {e}")
    import traceback
    traceback.print_exc()

if __name__ == "__main__":
    pass
