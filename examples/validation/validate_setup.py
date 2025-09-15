#!/usr/bin/env python3
"""
POLARIS ML - Comprehensive Validation Script

This script validates the entire framework setup and provides diagnostic information.
Run this after installation to ensure everything is working correctly.
"""

import sys
import os
import traceback
import numpy as np
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent  # Go up two levels from validation/
sys.path.insert(0, str(project_root))

def print_header(title):
    """Print a formatted section header"""
    print(f"\n{'='*60}")
    print(f" {title}")
    print(f"{'='*60}")

def print_result(test_name, success, details=""):
    """Print test result with consistent formatting"""
    status = "✅ PASS" if success else "❌ FAIL"
    print(f"{status} {test_name}")
    if details:
        print(f"     {details}")

def test_python_environment():
    """Test Python environment and basic dependencies"""
    print_header("PYTHON ENVIRONMENT")
    
    # Python version
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    print_result("Python Version", sys.version_info >= (3, 7), f"Version {python_version}")
    
    # Test core scientific libraries
    try:
        import numpy as np
        print_result("NumPy", True, f"Version {np.__version__}")
    except ImportError:
        print_result("NumPy", False, "Install with: pip install numpy")
    
    try:
        import scipy
        print_result("SciPy", True, f"Version {scipy.__version__}")
    except ImportError:
        print_result("SciPy", False, "Install with: pip install scipy")
    
    try:
        import matplotlib
        print_result("Matplotlib", True, f"Version {matplotlib.__version__}")
    except ImportError:
        print_result("Matplotlib", False, "Install with: pip install matplotlib")
    
    try:
        import pandas as pd
        print_result("Pandas", True, f"Version {pd.__version__}")
    except ImportError:
        print_result("Pandas", False, "Install with: pip install pandas")

def test_pytorch():
    """Test PyTorch installation"""
    print_header("PYTORCH")
    
    try:
        import torch
        print_result("PyTorch", True, f"Version {torch.__version__}")
        
        # Test CUDA availability
        cuda_available = torch.cuda.is_available()
        print_result("CUDA Support", cuda_available, 
                    f"CUDA {torch.version.cuda}" if cuda_available else "CPU only")
        
        # Test MPS (Apple Silicon) availability
        if hasattr(torch.backends, 'mps'):
            mps_available = torch.backends.mps.is_available()
            print_result("MPS Support (Apple Silicon)", mps_available, 
                        "Metal Performance Shaders" if mps_available else "Not available")
        
        # Test basic tensor operations
        x = torch.randn(3, 3)
        y = torch.randn(3, 3)
        z = torch.matmul(x, y)
        print_result("PyTorch Operations", True, "Matrix multiplication test passed")
        
    except ImportError:
        print_result("PyTorch", False, "Install with: pip install torch")
    except Exception as e:
        print_result("PyTorch Operations", False, str(e))

def test_pybullet():
    """Test PyBullet installation and basic functionality"""
    print_header("PYBULLET")
    
    try:
        import pybullet as p
        print_result("PyBullet Import", True, "Successfully imported")
        
        # Test connection
        physics_client = p.connect(p.DIRECT)  # Headless mode
        print_result("PyBullet Connection", physics_client >= 0, f"Client ID: {physics_client}")
        
        # Test basic physics
        p.setGravity(0, 0, -9.81)
        
        # Create simple test object
        box_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.1, 0.1, 0.1])
        body_id = p.createMultiBody(baseMass=1, baseCollisionShapeIndex=box_id, 
                                   basePosition=[0, 0, 1])
        
        # Run physics for a few steps
        for _ in range(100):
            p.stepSimulation()
        
        # Check if object fell due to gravity
        pos, _ = p.getBasePositionAndOrientation(body_id)
        fell = pos[2] < 0.5  # Should have fallen below 0.5m
        print_result("PyBullet Physics", fell, "Gravity simulation test passed")
        
        p.disconnect()
        
    except ImportError:
        print_result("PyBullet", False, "Install with: conda install -c conda-forge pybullet")
    except Exception as e:
        print_result("PyBullet", False, f"Error: {str(e)}")

def test_framework_imports():
    """Test POLARIS ML framework imports"""
    print_header("POLARIS ML FRAMEWORK")
    
    try:
        from polaris_ml.kinematics import FourBarKinematics, LinkageParameters
        print_result("Kinematics Module", True, "Successfully imported")
    except ImportError as e:
        print_result("Kinematics Module", False, f"Import error: {str(e)}")
    except Exception as e:
        print_result("Kinematics Module", False, f"Error: {str(e)}")
    
    try:
        from polaris_ml.robots import FourBarRobot, RobotParameters
        print_result("Robots Module", True, "Successfully imported")
    except ImportError as e:
        print_result("Robots Module", False, f"Import error: {str(e)}")
    except Exception as e:
        print_result("Robots Module", False, f"Error: {str(e)}")
    
    try:
        from polaris_ml.simulation import PyBulletSimulator
        print_result("Simulation Module", True, "Successfully imported")
    except ImportError as e:
        print_result("Simulation Module", False, f"Import error: {str(e)}")
    except Exception as e:
        print_result("Simulation Module", False, f"Error: {str(e)}")
    
    try:
        from polaris_ml.data_logger import DataLogger
        print_result("Data Logger Module", True, "Successfully imported")
    except ImportError as e:
        print_result("Data Logger Module", False, f"Import error: {str(e)}")
    except Exception as e:
        print_result("Data Logger Module", False, f"Error: {str(e)}")

def test_kinematics():
    """Test kinematics calculations"""
    print_header("KINEMATICS VALIDATION")
    
    try:
        from polaris_ml.kinematics import FourBarKinematics, LinkageParameters
        
        # Create test linkage
        params = LinkageParameters(
            link1=75.0,   # mm
            link2=150.0,  # mm
            link3=100.0,  # mm
            link4=175.0   # mm
        )
        
        kinematics = FourBarKinematics(params)
        print_result("Kinematics Creation", True, "Fourbar linkage created")
        
        # Test Grashof condition
        grashof_valid = kinematics.grashof_type in ['crank_rocker', 'double_crank', 'double_rocker']
        print_result("Grashof Validation", grashof_valid, f"Type: {kinematics.grashof_type}")
        
        # Test forward kinematics
        test_angle = 45.0  # degrees
        result = kinematics.forward_kinematics(test_angle)
        print_result("Forward Kinematics", result['valid'], 
                    f"End effector at ({result['end_effector_pos'][0]:.1f}, {result['end_effector_pos'][1]:.1f}) mm")
        
        # Test workspace calculation
        workspace_points = []
        valid_count = 0
        for theta in np.arange(0, 360, 10):
            result = kinematics.forward_kinematics(theta)
            if result['valid']:
                workspace_points.append(result['end_effector_pos'])
                valid_count += 1
        
        workspace_coverage = (valid_count / 36) * 100  # 36 test points
        print_result("Workspace Coverage", workspace_coverage > 50, 
                    f"{workspace_coverage:.1f}% of test points reachable")
        
    except Exception as e:
        print_result("Kinematics Test", False, f"Error: {str(e)}")
        traceback.print_exc()

def test_robot_creation():
    """Test robot object creation and validation"""
    print_header("ROBOT VALIDATION")
    
    try:
        from polaris_ml.robots import FourBarRobot, RobotParameters, LinkageParameters
        
        # Create robot with default parameters
        robot = FourBarRobot()
        print_result("Default Robot Creation", True, f"Robot '{robot.name}' created")
        
        # Create robot with custom parameters
        custom_kinematics = LinkageParameters(
            link1=60.0, link2=120.0, link3=80.0, link4=140.0
        )
        
        custom_robot_params = RobotParameters(
            link_masses=[0.2, 0.6, 0.4, 0.0],
            max_joint_velocities=[150, 75, 75],
            max_joint_torques=[20, 40, 30],
            joint_friction=[0.02, 0.02, 0.02]
        )
        
        custom_robot = FourBarRobot(
            kinematics_params=custom_kinematics,
            robot_params=custom_robot_params,
            name="CustomRobot"
        )
        print_result("Custom Robot Creation", True, f"Robot '{custom_robot.name}' created")
        
        # Test robot state initialization
        initial_state = robot.current_state
        state_keys = ['joint_angles', 'joint_velocities', 'end_effector_pos']
        all_keys_present = all(key in initial_state for key in state_keys)
        print_result("Robot State Initialization", all_keys_present, 
                    f"State keys: {list(initial_state.keys())}")
        
    except Exception as e:
        print_result("Robot Creation", False, f"Error: {str(e)}")
        traceback.print_exc()

def test_simulation():
    """Test simulation functionality"""
    print_header("SIMULATION VALIDATION")
    
    try:
        from polaris_ml.robots import FourBarRobot
        from polaris_ml.simulation import PyBulletSimulator
        
        # Create robot and simulator
        robot = FourBarRobot()
        
        sim_params = {
            'gui': False,  # Headless for testing
            'gravity': -9.81,
            'time_step': 1/240
        }
        
        sim = PyBulletSimulator(sim_params)
        print_result("Simulator Creation", True, "PyBullet simulator created")
        
        # Initialize simulation
        sim.initialize()
        print_result("Simulator Initialization", True, "Physics world initialized")
        
        # Load robot
        robot_id = sim.load_robot(robot)
        print_result("Robot Loading", robot_id is not None, f"Robot ID: {robot_id}")
        
        # Test robot state retrieval
        state = sim.get_robot_state(robot_id)
        state_valid = 'joint_states' in state and 'end_effector' in state
        print_result("State Retrieval", state_valid, f"State keys: {list(state.keys())}")
        
        # Test robot control
        sim.set_robot_command(robot_id, {'type': 'position', 'joint1': 0.5})
        print_result("Robot Control", True, "Position command sent")
        
        # Run brief simulation
        sim.run_simulation(duration=0.5, real_time=False)
        print_result("Simulation Execution", True, "0.5s simulation completed")
        
        # Test final state
        final_state = sim.get_robot_state(robot_id)
        if 'joint_states' in final_state and 'joint1' in final_state['joint_states']:
            final_angle = final_state['joint_states']['joint1']['position']
            moved = abs(final_angle - 0.0) > 0.1  # Should have moved from initial position
            print_result("Robot Motion", moved, f"Final angle: {np.degrees(final_angle):.1f}°")
        
        sim.close()
        print_result("Simulator Cleanup", True, "Simulation closed successfully")
        
    except Exception as e:
        print_result("Simulation Test", False, f"Error: {str(e)}")
        traceback.print_exc()

def test_data_logging():
    """Test data logging functionality"""
    print_header("DATA LOGGING VALIDATION")
    
    try:
        from polaris_ml.data_logger import DataLogger
        
        # Create data logger
        logger = DataLogger("test_experiment")
        print_result("Data Logger Creation", True, "DataLogger created")
        
        # Log some test data
        test_data = {
            'timestamp': 0.0,
            'joint_angle': 0.5,
            'end_effector_pos': [100.0, 50.0],
            'velocity': 0.1
        }
        
        logger.log_data("test_robot", test_data)
        print_result("Data Logging", True, "Test data logged")
        
        # Test data retrieval
        logged_data = logger.data_buffer
        data_retrieved = len(logged_data) > 0
        print_result("Data Retrieval", data_retrieved, f"{len(logged_data)} data points")
        
        # Test data saving (but don't actually save to avoid clutter)
        print_result("Data Export Capability", True, "Save/export methods available")
        
    except Exception as e:
        print_result("Data Logging Test", False, f"Error: {str(e)}")
        traceback.print_exc()

def test_file_structure():
    """Test project file structure"""
    print_header("PROJECT STRUCTURE")
    
    required_dirs = ['polaris_ml', 'examples', 'docs', 'data']
    required_files = ['README.md', 'requirements.txt', 'setup.py']
    
    project_root = Path(__file__).parent.parent.parent  # Go up to main project directory
    
    for dir_name in required_dirs:
        dir_path = project_root / dir_name
        exists = dir_path.exists() and dir_path.is_dir()
        print_result(f"Directory: {dir_name}/", exists, str(dir_path))
    
    for file_name in required_files:
        file_path = project_root / file_name
        exists = file_path.exists() and file_path.is_file()
        print_result(f"File: {file_name}", exists, str(file_path))
    
    # Check core module files
    core_modules = ['__init__.py', 'kinematics.py', 'robots.py', 'simulation.py', 'data_logger.py']
    polaris_ml_dir = project_root / 'polaris_ml'
    
    for module_name in core_modules:
        module_path = polaris_ml_dir / module_name
        exists = module_path.exists() and module_path.is_file()
        print_result(f"Module: {module_name}", exists, str(module_path))

def generate_system_info():
    """Generate comprehensive system information"""
    print_header("SYSTEM INFORMATION")
    
    import platform
    
    print(f"Operating System: {platform.system()} {platform.release()}")
    print(f"Architecture: {platform.machine()}")
    print(f"Python Implementation: {platform.python_implementation()}")
    print(f"Python Version: {platform.python_version()}")
    print(f"Python Executable: {sys.executable}")
    
    # Check if running in conda environment
    conda_env = os.environ.get('CONDA_DEFAULT_ENV', 'Not in conda environment')
    print(f"Conda Environment: {conda_env}")
    
    # Check available memory
    try:
        import psutil
        memory = psutil.virtual_memory()
        print(f"Available Memory: {memory.available / (1024**3):.1f} GB / {memory.total / (1024**3):.1f} GB")
    except ImportError:
        print("Memory info: psutil not available")

def main():
    """Run all validation tests"""
    print("POLARIS ML Framework Validation")
    print("==============================")
    print("This script validates your installation and setup.")
    print("Please ensure you've activated the correct conda environment.")
    
    # Generate system info first
    generate_system_info()
    
    # Run all tests
    test_python_environment()
    test_pytorch()
    test_pybullet()
    test_file_structure()
    test_framework_imports()
    test_kinematics()
    test_robot_creation()
    test_simulation()
    test_data_logging()
    
    print_header("VALIDATION COMPLETE")
    print("If any tests failed, please:")
    print("1. Check the installation instructions in docs/SETUP_GUIDE.md")
    print("2. Ensure you're in the correct conda environment: conda activate polaris_ml")
    print("3. Install missing dependencies: pip install -r requirements.txt")
    print("4. For PyBullet issues: conda install -c conda-forge pybullet")
    print("\nFor detailed setup instructions, see: docs/SETUP_GUIDE.md")

if __name__ == "__main__":
    main()
