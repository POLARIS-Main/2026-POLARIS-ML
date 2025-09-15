#!/usr/bin/env python3
"""
Jumping Robot Configuration Example
==================================

This example shows how to configure your fourbar robot for jumping behavior
with different gravity settings (Earth vs Moon).
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from polaris_ml.robots import FourBarRobot, LinkageParameters, RobotParameters
from polaris_ml.simulation import PyBulletSimulator
import numpy as np

def setup_jumping_robot():
    """Configure robot optimized for jumping."""
    
    # High-power fourbar for jumping
    kinematics_params = LinkageParameters(
        link1=60.0,   # Powerful crank
        link2=120.0,  # Long coupler for reach
        link3=80.0,   # Quick rocker
        link4=100.0   # Compact base
    )
    
    robot_params = RobotParameters(
        link_masses=[0.3, 0.8, 0.5, 0.0],        # Lightweight but strong
        max_joint_velocities=[720, 360, 360],     # High speed for jumping
        max_joint_torques=[200, 400, 300],       # High torque for takeoff
        end_effector_mass=0.1,                   # Light foot
        end_effector_offset=80.0                 # Leg extension
    )
    
    return FourBarRobot(kinematics_params, robot_params, name="JumpingRobot")

def test_jumping_physics():
    """Test jumping behavior in different gravity conditions."""
    
    print("🚀 Testing Jumping Robot Physics")
    print("=" * 50)
    
    robot = setup_jumping_robot()
    
    # Test scenarios
    gravity_scenarios = [
        ("Earth", -9.81),
        ("Moon", -1.62),
        ("Mars", -3.71)
    ]
    
    for scenario_name, gravity in gravity_scenarios:
        print(f"\n🌍 Testing on {scenario_name} (g = {gravity:.2f} m/s²)")
        
        # Setup simulator for this gravity
        sim_params = {
            'gravity': gravity,
            'time_step': 1/1000,  # High precision for jumping
            'gui': True if scenario_name == "Earth" else False,
            'realtime': False
        }
        
        simulator = PyBulletSimulator(sim_params)
        simulator.initialize()
        
        # Load robot
        robot_id = simulator.load_robot(robot, initial_pose={
            'position': [0, 0, 0.05],  # Start just above ground
            'orientation': [0, 0, 0]
        })
        
        # Simulate jumping sequence
        print("  Executing jump sequence...")
        
        # 1. Crouch phase - compress linkage
        crouch_angle = np.radians(-45)  # Compress
        for step in range(500):  # 0.5 seconds
            simulator.set_robot_command(robot_id, {
                'type': 'position',
                'joint1': crouch_angle,
                'max_force': 100
            })
            simulator.step_simulation()
        
        # 2. Jump phase - explosive extension
        jump_angle = np.radians(45)   # Extend rapidly
        jump_torque = 300  # High torque
        
        for step in range(200):  # 0.2 seconds explosive motion
            simulator.set_robot_command(robot_id, {
                'type': 'position', 
                'joint1': jump_angle,
                'max_force': jump_torque
            })
            simulator.step_simulation()
            
            # Get robot state to check if airborne
            state = simulator.get_robot_state(robot_id)
            position = state.get('base_position', [0, 0, 0])
            
            if step % 50 == 0:  # Print every 0.05s
                print(f"    t={step*0.001:.3f}s: height = {position[2]:.3f}m")
        
        # 3. Flight phase - let physics take over
        max_height = 0
        flight_steps = 0
        for step in range(2000):  # 2 seconds flight time
            simulator.step_simulation()
            flight_steps = step
            
            state = simulator.get_robot_state(robot_id)
            position = state.get('base_position', [0, 0, 0])
            height = position[2]
            
            if height > max_height:
                max_height = height
                
            # Stop if robot lands
            if height < 0.01 and step > 100:
                break
                
        print(f"  ✓ Maximum jump height: {max_height:.3f}m")
        print(f"  ✓ Flight time: {flight_steps*0.001:.2f}s")
        
        # Calculate theoretical max height for comparison
        # Using energy conservation: mgh = 0.5mv²
        # Assuming takeoff velocity proportional to torque/gravity
        theoretical_height = (jump_torque * 0.001) / abs(gravity)  # Simplified
        print(f"  📐 Theoretical comparison: {theoretical_height:.3f}m")
        
        simulator.close()
        
        print(f"  🎯 Jump efficiency: {max_height/theoretical_height*100:.1f}%")

if __name__ == "__main__":
    test_jumping_physics()
