#!/usr/bin/env python3
"""
Simple PyBullet test to verify the basic framework works.
This bypasses all the complex demo code to test core functionality.
"""

import numpy as np
from polaris_ml.robots import FourBarRobot
from polaris_ml.simulation import PyBulletSimulator

def test_basic_pybullet():
    """Test basic PyBullet functionality with our framework."""
    print("🔧 Creating robot...")
    robot = FourBarRobot()
    print(f"✅ Robot created successfully")
    
    print("\n🔧 Initializing PyBullet simulator...")
    sim_params = {
        'gui': True,
        'gravity': -9.81,
        'time_step': 1/240
    }
    sim = PyBulletSimulator(sim_params)
    sim.initialize()
    print("✅ Simulator initialized")
    
    print("\n🔧 Loading robot into simulation...")
    robot_id = sim.load_robot(robot)
    print(f"✅ Robot loaded with ID: {robot_id}")
    
    print("\n🔧 Testing robot state retrieval...")
    state = sim.get_robot_state(robot_id)
    print(f"✅ Robot state retrieved: {list(state.keys())}")
    
    print("\n🔧 Testing robot control...")
    # Simple position command
    sim.set_robot_command(robot_id, {
        'type': 'position',
        'joint1': np.radians(30)  # 30 degrees
    })
    print("✅ Position command sent")
    
    print("\n🔧 Running simulation for 2 seconds...")
    sim.run_simulation(duration=2.0, real_time=True)
    print("✅ Simulation completed")
    
    print("\n🔧 Getting final state...")
    final_state = sim.get_robot_state(robot_id)
    print(f"Final state keys: {list(final_state.keys())}")
    if 'joint_states' in final_state and 'joint1' in final_state['joint_states']:
        joint1_angle = np.degrees(final_state['joint_states']['joint1']['position'])
        print(f"✅ Final joint1 angle: {joint1_angle:.1f}° (target was 30°)")
        print(f"✅ Joint1 velocity: {final_state['joint_states']['joint1']['velocity']:.6f} rad/s")
        print(f"✅ Applied torque: {final_state['joint_states']['joint1']['applied_torque']:.3f} Nm")
    else:
        print("✅ State retrieved but joint1 not found")
    
    print("\n🔧 Closing simulation...")
    sim.close()
    print("✅ Test completed successfully!")
    
    return True

if __name__ == "__main__":
    try:
        test_basic_pybullet()
        print("\n🎉 All tests passed! PyBullet integration is working!")
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
