#!/usr/bin/env python3
"""
Quick test script for PyBullet fourbar demo.
This will test the basic functionality step by step.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    print("🧪 Testing PyBullet fourbar demo...")
    
    # Test imports
    print("1. Testing imports...")
    from examples.pybullet_fourbar_demo import PyBulletFourBarDemo
    print("  ✓ Demo class imported")
    
    # Test demo creation
    print("2. Creating demo instance...")
    demo = PyBulletFourBarDemo()
    print("  ✓ Demo instance created")
    
    # Test robot setup
    print("3. Setting up robot...")
    robot = demo.setup_robot('demo')
    print("  ✓ Robot setup complete")
    print(f"    - Robot name: {robot.name}")
    print(f"    - Link lengths: {[robot.kinematics.params.link1, robot.kinematics.params.link2, robot.kinematics.params.link3, robot.kinematics.params.link4]} mm")
    
    # Test kinematics
    print("4. Testing kinematics...")
    result = robot.kinematics.forward_kinematics(0.5)  # 0.5 radians
    print(f"  ✓ Forward kinematics result: {result['valid']}")
    if result['valid']:
        print(f"    - End effector position: {result['end_effector_position']}")
    
    # Test simulation setup (without GUI for automated testing)
    print("5. Setting up simulation...")
    simulator = demo.setup_simulation(gui=False)  # No GUI for testing
    print("  ✓ Simulation setup complete")
    
    # Test data logging
    print("6. Setting up data logging...")
    data_logger = demo.setup_data_logging("test_run")
    print("  ✓ Data logging setup complete")
    
    print("\n🎉 All basic tests passed!")
    print("📝 Demo is ready for interactive use")
    print("\nTo run the full demo with GUI:")
    print("   python examples/pybullet_fourbar_demo.py")
    
    # Cleanup
    demo.cleanup()
    
except Exception as e:
    print(f"\n❌ Test failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
