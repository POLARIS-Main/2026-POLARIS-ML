#!/usr/bin/env python3
"""
Simple PyBullet Fourbar Robot Demo

This demonstrates the basic functionality of the POLARIS ML framework
with a working fourbar linkage robot in PyBullet simulation.

Usage:
    python examples/simple_demo.py

Controls (when GUI is active):
    - The robot will automatically demonstrate different motions
    - Press 'q' to quit early
    - Watch the terminal for status updates
"""

import sys
import time
import numpy as np
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent  # Go up to main project directory
sys.path.insert(0, str(project_root))

from polaris_ml.robots import FourBarRobot, LinkageParameters, RobotParameters
from polaris_ml.simulation import PyBulletSimulator

def create_demo_robot():
    """Create a fourbar robot optimized for demonstration"""
    
    # Define linkage geometry for smooth motion
    kinematics_params = LinkageParameters(
        link1=75.0,   # Crank length (mm)
        link2=150.0,  # Coupler length (mm)
        link3=100.0,  # Rocker length (mm)
        link4=175.0   # Ground length (mm)
    )
    
    # Define physical properties for stable simulation
    robot_params = RobotParameters(
        link_masses=[0.3, 0.8, 0.5, 0.0],        # kg
        max_joint_velocities=[120, 60, 60],       # deg/s
        max_joint_torques=[25, 50, 35],           # Nm
        joint_friction=[0.02, 0.02, 0.02],       # Low friction for smooth motion
        end_effector_mass=0.1,                    # kg
        end_effector_offset=30.0                  # mm
    )
    
    robot = FourBarRobot(
        kinematics_params=kinematics_params,
        robot_params=robot_params,
        name="DemoFourBarRobot"
    )
    
    return robot

def demo_position_control(sim, robot_id, duration=10.0):
    """Demonstrate precise position control"""
    print(f"\n🎯 Position Control Demo ({duration}s)")
    print("   Moving to specific joint angles...")
    
    # Target positions in degrees
    targets = [0, 45, 90, 135, 180, 225, 270, 315, 0]
    
    start_time = time.time()
    
    for i, target_deg in enumerate(targets):
        if time.time() - start_time > duration:
            break
            
        target_rad = np.radians(target_deg)
        
        print(f"   → Target {i+1}/{len(targets)}: {target_deg}°")
        
        # Send position command
        sim.set_robot_command(robot_id, {
            'type': 'position',
            'joint1': target_rad
        })
        
        # Wait for motion to complete
        sim.run_simulation(duration=1.5, real_time=True)
        
        # Check final position
        state = sim.get_robot_state(robot_id)
        if 'joint_states' in state and 'joint1' in state['joint_states']:
            actual_rad = state['joint_states']['joint1']['position']
            actual_deg = np.degrees(actual_rad)
            error = abs(actual_deg - target_deg)
            print(f"     Achieved: {actual_deg:.1f}° (error: {error:.1f}°)")

def demo_velocity_control(sim, robot_id, duration=8.0):
    """Demonstrate velocity control"""
    print(f"\n🚀 Velocity Control Demo ({duration}s)")
    print("   Controlling joint velocity directly...")
    
    start_time = time.time()
    
    # Velocity profile: slow → fast → reverse → stop
    velocities = [
        (30, "Slow forward"),      # 30 deg/s
        (60, "Medium forward"),    # 60 deg/s
        (90, "Fast forward"),      # 90 deg/s
        (-60, "Medium reverse"),   # -60 deg/s
        (0, "Stop")               # 0 deg/s
    ]
    
    for velocity_deg, description in velocities:
        if time.time() - start_time > duration:
            break
            
        velocity_rad = np.radians(velocity_deg)
        
        print(f"   → {description}: {velocity_deg}°/s")
        
        # Send velocity command
        sim.set_robot_command(robot_id, {
            'type': 'velocity',
            'joint1': velocity_rad
        })
        
        # Run for a short time
        sim.run_simulation(duration=1.5, real_time=True)
        
        # Check current velocity
        state = sim.get_robot_state(robot_id)
        if 'joint_states' in state and 'joint1' in state['joint_states']:
            actual_vel_rad = state['joint_states']['joint1']['velocity']
            actual_vel_deg = np.degrees(actual_vel_rad)
            print(f"     Achieved: {actual_vel_deg:.1f}°/s")

def demo_workspace_exploration(sim, robot_id, duration=12.0):
    """Demonstrate workspace exploration"""
    print(f"\n🗺️  Workspace Exploration Demo ({duration}s)")
    print("   Tracing the robot's workspace boundary...")
    
    start_time = time.time()
    
    # Sweep through full rotation to show workspace
    total_angle = 720  # Two full rotations
    steps = 72  # 10-degree increments
    
    for i in range(steps):
        if time.time() - start_time > duration:
            break
            
        # Calculate target angle
        progress = i / (steps - 1)
        target_deg = progress * total_angle
        target_rad = np.radians(target_deg)
        
        # Send position command
        sim.set_robot_command(robot_id, {
            'type': 'position',
            'joint1': target_rad
        })
        
        # Small time step for smooth motion
        sim.run_simulation(duration=duration/steps, real_time=True)
        
        # Print progress every 90 degrees
        if i % 9 == 0:
            state = sim.get_robot_state(robot_id)
            if 'end_effector' in state:
                ee_pos = state['end_effector']['position']
                print(f"   → {target_deg:3.0f}°: End effector at ({ee_pos[0]*1000:.0f}, {ee_pos[1]*1000:.0f}) mm")

def demo_physics_interaction(sim, robot_id, duration=8.0):
    """Demonstrate physics interaction with objects"""
    print(f"\n⚗️  Physics Interaction Demo ({duration}s)")
    print("   Interacting with simulated objects...")
    
    # Note: This is a placeholder - full object interaction would require
    # additional objects to be loaded into the simulation
    
    start_time = time.time()
    
    # Demonstrate different motion patterns that would interact with objects
    patterns = [
        ("Gentle tapping", 0.2, 0.5),      # Small amplitude, medium speed
        ("Strong pushing", 0.8, 0.3),      # Large amplitude, slower
        ("Rapid oscillation", 0.3, 0.8),   # Medium amplitude, fast
    ]
    
    for pattern_name, amplitude, frequency in patterns:
        if time.time() - start_time > duration:
            break
            
        print(f"   → {pattern_name}")
        
        # Generate oscillatory motion
        pattern_duration = duration / len(patterns)
        steps = int(pattern_duration * 10)  # 10 Hz update rate
        
        for step in range(steps):
            t = step * (pattern_duration / steps)
            angle = amplitude * np.sin(2 * np.pi * frequency * t)
            
            sim.set_robot_command(robot_id, {
                'type': 'position',
                'joint1': angle
            })
            
            sim.run_simulation(duration=pattern_duration/steps, real_time=True)

def main():
    """Run the complete demonstration"""
    print("="*60)
    print(" POLARIS ML - Simple Fourbar Robot Demo")
    print("="*60)
    print("\nThis demo shows basic fourbar robot functionality in PyBullet.")
    print("The robot will perform several different motion demonstrations.")
    print("\nIf you see the PyBullet GUI, you can:")
    print("  - Rotate the view by dragging with mouse")
    print("  - Zoom with scroll wheel")
    print("  - Press Ctrl+C to stop early")
    
    try:
        # Create robot
        print("\n🔧 Creating fourbar robot...")
        robot = create_demo_robot()
        print(f"✅ Robot '{robot.name}' created successfully")
        print(f"   Grashof condition: {'satisfied' if robot.kinematics.grashof_condition else 'not satisfied'}")
        
        # Setup simulation
        print("\n🔧 Initializing PyBullet simulation...")
        sim_params = {
            'gui': True,              # Show visualization
            'gravity': -9.81,         # Earth gravity
            'time_step': 1/240,       # 240 Hz physics
            'realtime': True          # Real-time simulation
        }
        
        sim = PyBulletSimulator(sim_params)
        sim.initialize()
        print("✅ Simulation initialized with GUI")
        
        # Load robot
        print("\n🔧 Loading robot into simulation...")
        robot_id = sim.load_robot(robot)
        print(f"✅ Robot loaded successfully (ID: {robot_id})")
        
        # Run demonstrations
        print("\n🎬 Starting motion demonstrations...")
        
        # Let user see the initial setup
        print("\n⏱️  Initial setup (3s) - Observe the robot...")
        sim.run_simulation(duration=3.0, real_time=True)
        
        # Run different demos
        demo_position_control(sim, robot_id, duration=12.0)
        demo_velocity_control(sim, robot_id, duration=8.0)
        demo_workspace_exploration(sim, robot_id, duration=15.0)
        demo_physics_interaction(sim, robot_id, duration=8.0)
        
        # Final pause
        print("\n✅ All demonstrations complete!")
        print("   Simulation will continue for 5 more seconds...")
        sim.run_simulation(duration=5.0, real_time=True)
        
        # Cleanup
        print("\n🔧 Closing simulation...")
        sim.close()
        print("✅ Demo completed successfully!")
        
    except KeyboardInterrupt:
        print("\n⏹️  Demo stopped by user")
        try:
            sim.close()
        except:
            pass
    except Exception as e:
        print(f"\n❌ Demo failed: {str(e)}")
        import traceback
        traceback.print_exc()
        try:
            sim.close()
        except:
            pass

if __name__ == "__main__":
    main()
